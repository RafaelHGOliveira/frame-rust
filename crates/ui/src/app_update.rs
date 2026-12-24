//! Updates in the background: looks for a new release regularly and, if the user asked for it,
//! installs one while nobody is using the computer.

use std::time::{Duration, Instant};

#[cfg(windows)]
use frame_desktop_host::{
    PausePolicy, enumerate_monitors, evaluate_pause_states, icons::input_idle_time,
    sample_live_pause_signals,
};

use super::UiApp;
use crate::ipc::UiToast;
use crate::updater::{UpdateCheckResult, check_for_updates, download_msi_with_progress};

/// Time between two looks at GitHub Releases.
const CHECK_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);
/// Wait after a failed check, or before another try at an automatic installation.
const RETRY_DELAY: Duration = Duration::from_secs(30 * 60);
/// How long the computer must be unused before an update installs by itself.
#[cfg(windows)]
const INSTALL_IDLE_TIME: Duration = Duration::from_secs(10 * 60);

pub(super) struct UpdateSchedule {
    next_check: Instant,
    #[cfg(windows)]
    next_install: Instant,
    /// The version the user was told about, so later checks do not repeat it.
    announced: Option<String>,
    /// The version being downloaded without the user having asked for it.
    automatic: Option<String>,
}

impl UpdateSchedule {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        Self {
            next_check: now,
            #[cfg(windows)]
            next_install: now,
            announced: None,
            automatic: None,
        }
    }

    /// Whether the current download or installation was started without the user.
    pub(super) fn is_automatic(&self) -> bool {
        self.automatic.is_some()
    }

    /// The user asked for the update that is already on its way.
    pub(super) fn take_over(&mut self) {
        self.automatic = None;
    }
}

/// The version to install by itself, if there is one. A version is tried only once: after a
/// failed installation the old program starts again and would otherwise repeat it forever.
#[cfg(any(windows, test))]
fn version_to_install<'a>(
    update: &'a UpdateCheckResult,
    attempted: Option<&str>,
) -> Option<&'a str> {
    let version = update.latest_version.as_deref()?;
    (update.update_available && update.msi_url.is_some() && attempted != Some(version))
        .then_some(version)
}

/// Whether an application covers a whole display. Films and games played with a controller do
/// not count as input, so the idle time alone does not tell.
#[cfg(windows)]
fn fullscreen_app_open() -> bool {
    let signals = sample_live_pause_signals(false, &std::collections::HashSet::new(), false);
    let policy = PausePolicy {
        pause_on_fullscreen: true,
        ..PausePolicy::disabled()
    };
    match enumerate_monitors() {
        Ok(monitors) => evaluate_pause_states(&monitors, &signals, &policy)
            .iter()
            .any(|(_, reason)| reason.is_paused()),
        Err(_) => true,
    }
}

impl UiApp {
    /// Call regularly: starts the check or the installation that is due.
    pub(super) fn tick_updates(&mut self) {
        if self.config.max_seconds.is_some() || !self.settings.check_for_updates {
            return;
        }
        if Instant::now() >= self.updates.next_check {
            self.start_update_check();
        }
        #[cfg(windows)]
        self.tick_automatic_install();
    }

    /// A check the user asked for: its result is always reported.
    pub(super) fn check_updates_now(&mut self) {
        self.updates.announced = None;
        self.start_update_check();
    }

    fn start_update_check(&mut self) {
        self.updates.next_check = Instant::now() + CHECK_INTERVAL;
        let tx = self.update_tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(check_for_updates());
        });
    }

    pub(super) fn receive_update_check(&mut self, update: UpdateCheckResult) {
        if let Some(ref err) = update.error {
            tracing::warn!("update check failed: {err}");
            self.updates.next_check = Instant::now() + RETRY_DELAY;
            // Being offline for a while does not take back the update already found.
            if self.updates.announced.is_some() {
                return;
            }
        }
        let mut toast = None;
        if update.update_available && update.latest_version != self.updates.announced {
            let version = update.latest_version.as_deref().unwrap_or("new");
            toast = Some(UiToast {
                kind: "info".into(),
                message: self.tr_ui_fmt(
                    "toast.updateAvailable",
                    "Update {version} is available",
                    &[("version", version)],
                ),
            });
            self.updates.announced.clone_from(&update.latest_version);
        }
        self.latest_update = Some(update);
        if self.session.is_some() {
            self.push_state_to_ui(toast);
        }
    }

    /// Downloads and verifies the installer; the main loop receives the result.
    pub(super) fn start_update_download(&mut self, url: String, name: Option<String>) {
        self.update_download_in_flight = true;
        let tx = self.install_update_tx.clone();
        let progress_tx = self.update_progress_tx.clone();
        let update = self.latest_update.as_ref();
        let expected_size = update.and_then(|u| u.msi_size_bytes);
        let expected_sha256 = update.and_then(|u| u.msi_sha256.clone());
        let sha256sums_url = update.and_then(|u| u.sha256sums_url.clone());
        std::thread::spawn(move || {
            let result = download_msi_with_progress(
                &url,
                name.as_deref(),
                expected_size,
                expected_sha256.as_deref(),
                sha256sums_url.as_deref(),
                |progress| {
                    let _ = progress_tx.send(progress);
                },
            );
            let _ = tx.send(result);
        });
    }

    #[cfg(windows)]
    fn tick_automatic_install(&mut self) {
        if !self.settings.auto_install_updates
            || self.update_download_in_flight
            || Instant::now() < self.updates.next_install
        {
            return;
        }
        let attempted = self.settings.auto_update_attempted.as_deref();
        let Some((version, url, name)) = self.latest_update.as_ref().and_then(|update| {
            let version = version_to_install(update, attempted)?.to_string();
            Some((version, update.msi_url.clone()?, update.msi_name.clone()))
        }) else {
            return;
        };
        if !self.unused_for_update() || crate::updater::is_portable_install() {
            return;
        }
        tracing::info!(%version, "computer unused; downloading the update");
        self.updates.next_install = Instant::now() + RETRY_DELAY;
        self.updates.automatic = Some(version);
        self.start_update_download(url, name);
    }

    /// Whether closing the program now would go unnoticed.
    #[cfg(windows)]
    fn unused_for_update(&self) -> bool {
        self.session.is_none()
            && !self.trying()
            && !self.yt_task_active
            && self.active_external_downloads.is_empty()
            && input_idle_time() >= INSTALL_IDLE_TIME
            && !fullscreen_app_open()
    }

    /// Whether the downloaded update may be installed now. An automatic one is put off if the
    /// user came back during the download.
    pub(super) fn may_install_update(&mut self) -> bool {
        #[cfg(windows)]
        if let Some(version) = self.updates.automatic.clone() {
            if !self.unused_for_update() {
                tracing::info!(%version, "computer in use again; update put off");
                self.updates.automatic = None;
                return false;
            }
            self.settings.auto_update_attempted = Some(version);
            // Without this note a failing installer would run again and again.
            if let Err(err) = self.settings.save(&self.config_path) {
                tracing::warn!("update put off: {err}");
                self.settings.auto_update_attempted = None;
                self.updates.automatic = None;
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::updater::parse_github_release_json;

    #[test]
    fn an_update_installs_by_itself_only_once_and_only_with_an_installer() {
        let release = r#"{"tag_name":"v9.0.0","html_url":"","assets":[{"name":"a.msi","browser_download_url":"https://github.com/a.msi","size":1}]}"#;
        let update = parse_github_release_json(release, "3.2.0");
        assert_eq!(version_to_install(&update, None), Some("v9.0.0"));
        assert_eq!(version_to_install(&update, Some("v8.0.0")), Some("v9.0.0"));
        assert_eq!(version_to_install(&update, Some("v9.0.0")), None);

        let current = parse_github_release_json(release, "9.0.0");
        assert_eq!(version_to_install(&current, None), None);
        let no_installer = r#"{"tag_name":"v9.0.0","html_url":"","assets":[]}"#;
        let update = parse_github_release_json(no_installer, "3.2.0");
        assert_eq!(version_to_install(&update, None), None);
    }
}
