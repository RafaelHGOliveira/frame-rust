//! "Browse Folder" picker: a bounded scan of a folder (or a set of dropped paths) for
//! playable wallpapers, "already in the library" detection, the per-session file list
//! behind the `browse/<session>/<index>/<role>` preview URLs, and adding picked paths to
//! `imported_wallpapers`. Nothing is copied; only paths are stored.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use frame_scene::{
    AppSettings, VIDEO_EXTENSIONS, WallpaperLibraryEntry, WallpaperProject, WallpaperSource,
    WallpaperType, is_single_wallpaper_project_dir, normalize_wallpaper_key,
};
use serde::{Deserialize, Serialize};
use wry::http::{Response, StatusCode, header};

/// Largest video the preview pane loads. The page fetches it whole (WebKitGTK cannot stream
/// media from a custom protocol), so bigger files show only their still.
pub const MAX_MEDIA_BYTES: u64 = 256 * 1024 * 1024;

/// Image extensions the picker lists and serves.
const IMAGE_EXTENSIONS: [&str; 6] = ["gif", "png", "jpg", "jpeg", "webp", "bmp"];

/// Commands of the picker sent by `picker.js`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum PickerAction {
    /// Ask for a folder and scan it.
    Choose,
    /// Close the picker, cancelling a running scan.
    Close,
    /// Add the ticked items of `session` to the library.
    Add {
        /// Session the indices belong to.
        session: u64,
        /// Indices of the ticked items.
        ids: Vec<usize>,
    },
}

/// What an item plays as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ItemKind {
    /// Video file or video project.
    Video,
    /// Animated GIF file.
    #[serde(rename = "GIF")]
    Gif,
    /// Still or animated picture file.
    Image,
    /// Scene project or `.pkg`.
    Scene,
    /// Web project or HTML page.
    Web,
    /// Live2D model.
    Live2D,
}

/// One thing the user can tick.
#[derive(Debug, Clone)]
pub struct FoundItem {
    /// File or project folder that adding stores.
    pub path: PathBuf,
    /// Canonical folder (or single dropped file) its served files must stay within.
    pub root: PathBuf,
    /// Display name.
    pub title: String,
    /// Parent folder relative to the scanned one; empty at the top.
    pub folder: String,
    /// What it plays as.
    pub kind: ItemKind,
    /// Picture (or video to take a still from) shown in the grid.
    pub preview: Option<PathBuf>,
    /// Video the preview pane plays.
    pub media: Option<PathBuf>,
}

/// Bounds of one scan.
#[derive(Debug, Clone, Copy)]
pub struct ScanLimits {
    /// Folder levels below the chosen one.
    pub max_depth: usize,
    /// Items listed.
    pub max_items: usize,
    /// Folders read.
    pub max_dirs: usize,
}

impl Default for ScanLimits {
    fn default() -> Self {
        Self {
            max_depth: 8,
            max_items: 2000,
            max_dirs: 20_000,
        }
    }
}

/// Outcome of a scan.
#[derive(Debug, Default)]
pub struct ScanReport {
    /// Items in folder and name order.
    pub items: Vec<FoundItem>,
    /// Folders below [`ScanLimits::max_depth`] were left out.
    pub depth_limit_hit: bool,
    /// Stopped at [`ScanLimits::max_items`].
    pub item_limit_hit: bool,
    /// Stopped at [`ScanLimits::max_dirs`].
    pub dir_limit_hit: bool,
    /// Folders that could not be read.
    pub unreadable: usize,
    /// Links that lead outside the chosen folder.
    pub skipped_links: usize,
    /// Names that are not Unicode, which `settings.json` cannot store.
    pub skipped_names: usize,
}

/// Returns `true` when a video of `len` bytes is not loaded into the preview pane.
#[must_use]
pub const fn media_too_large(len: u64) -> bool {
    len > MAX_MEDIA_BYTES
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn is_video(path: &Path) -> bool {
    VIDEO_EXTENSIONS.contains(&extension(path).as_str())
}

fn is_image(path: &Path) -> bool {
    IMAGE_EXTENSIONS.contains(&extension(path).as_str())
}

/// Returns `true` for `project.json`, `scene.json` and `.pkg`, which stand for their folder.
fn means_its_folder(path: &Path) -> bool {
    let name = file_name(path).to_ascii_lowercase();
    name == "project.json" || name == "scene.json" || extension(path) == "pkg"
}

/// The item for a loose file, or `None` when it is not a wallpaper.
fn file_item(path: &Path, root: &Path, folder: &str) -> Option<FoundItem> {
    let name = file_name(path);
    let kind = match extension(path).as_str() {
        "gif" => ItemKind::Gif,
        "html" | "htm" => ItemKind::Web,
        "pkg" => ItemKind::Scene,
        _ if name.to_ascii_lowercase().ends_with(".model3.json") => ItemKind::Live2D,
        _ if is_video(path) => ItemKind::Video,
        _ if is_image(path) => ItemKind::Image,
        _ => return None,
    };
    let title = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(name);
    Some(FoundItem {
        path: path.to_path_buf(),
        root: root.to_path_buf(),
        title,
        folder: folder.to_string(),
        kind,
        preview: (is_video(path) || is_image(path)).then(|| path.to_path_buf()),
        media: is_video(path).then(|| path.to_path_buf()),
    })
}

/// Whether playing the folder `dir` could start a program, judged the way the worker reads
/// it. Presets count: what they launch is named elsewhere.
fn runs_a_program(dir: &Path) -> bool {
    WallpaperProject::load_or_infer_from_dir(dir).is_some_and(|project| {
        // Windows ignores trailing dots and spaces in a file name.
        let file = project.file.trim_end_matches(['.', ' ']);
        matches!(
            project.wallpaper_type(),
            WallpaperType::Application | WallpaperType::Preset
        ) || extension(Path::new(file)) == "exe"
    })
}

/// The single item for a wallpaper project folder; `None` for one that runs a program.
fn project_item(dir: &Path, root: &Path, folder: &str) -> Option<FoundItem> {
    if runs_a_program(dir) {
        return None;
    }
    let entry = WallpaperLibraryEntry::from_dir(dir, WallpaperSource::CustomFolder).ok();
    let kind = match entry.as_ref().map(|e| &e.wallpaper_type) {
        Some(WallpaperType::Video) => ItemKind::Video,
        Some(WallpaperType::Web) => ItemKind::Web,
        Some(WallpaperType::Live2D) => ItemKind::Live2D,
        Some(_) => ItemKind::Scene,
        None if dir.join("index.html").is_file() || dir.join("index.htm").is_file() => {
            ItemKind::Web
        }
        None if fs::read_dir(dir).is_ok_and(|rd| {
            rd.flatten().any(|e| {
                file_name(&e.path())
                    .to_ascii_lowercase()
                    .ends_with(".model3.json")
            })
        }) =>
        {
            ItemKind::Live2D
        }
        None => ItemKind::Scene,
    };
    let media = entry
        .as_ref()
        .filter(|_| kind == ItemKind::Video)
        // Never `entry_file`: it falls back to an unchecked join for a bad path.
        .and_then(|e| e.project.resolve_entry_path(dir).ok())
        .filter(|p| p.is_file() && is_video(p));
    let preview = entry
        .as_ref()
        .and_then(|e| e.preview_path.clone())
        .or_else(|| {
            ["preview.gif", "preview.jpg", "preview.png"]
                .iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file())
        })
        .filter(|p| is_image(p))
        .or_else(|| media.clone());
    let title = entry
        .map(|e| e.project.title.trim().to_string())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| file_name(dir));
    Some(FoundItem {
        path: dir.to_path_buf(),
        root: root.to_path_buf(),
        title,
        folder: folder.to_string(),
        kind,
        preview,
        media,
    })
}

/// Whether the chosen folder itself is one wallpaper. A stray `index.html` or `scene.json`
/// beside videos does not turn a collection into one.
fn chosen_is_project(dir: &Path) -> bool {
    dir.join("project.json").is_file()
        || (is_single_wallpaper_project_dir(dir)
            && !fs::read_dir(dir).is_ok_and(|rd| rd.flatten().any(|e| is_video(&e.path()))))
}

struct Walk<'a, F: FnMut(usize)> {
    limits: ScanLimits,
    cancel: &'a AtomicBool,
    progress: F,
    report: ScanReport,
    seen_dirs: HashSet<PathBuf>,
    seen_items: HashSet<String>,
    dirs_read: usize,
}

impl<F: FnMut(usize)> Walk<'_, F> {
    fn stopped(&self) -> bool {
        self.report.item_limit_hit
            || self.report.dir_limit_hit
            || self.cancel.load(Ordering::Relaxed)
    }

    fn push(&mut self, item: FoundItem) {
        if !self.seen_items.insert(normalize_wallpaper_key(&item.path)) {
            return;
        }
        if self.report.items.len() >= self.limits.max_items {
            self.report.item_limit_hit = true;
            return;
        }
        self.report.items.push(item);
        (self.progress)(self.report.items.len());
    }

    /// Lists `dir`, which lies `depth` levels below `top`; `root` is `top` canonicalized.
    fn folder(&mut self, dir: &Path, top: &Path, root: &Path, depth: usize) {
        if self.stopped() {
            return;
        }
        let Ok(real) = dir.canonicalize() else {
            self.report.unreadable += 1;
            return;
        };
        if !self.seen_dirs.insert(real) {
            return;
        }
        if self.dirs_read >= self.limits.max_dirs {
            self.report.dir_limit_hit = true;
            return;
        }
        self.dirs_read += 1;
        let relative = |path: &Path| {
            path.strip_prefix(top)
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        };
        let is_project = if depth == 0 {
            chosen_is_project(dir)
        } else {
            is_single_wallpaper_project_dir(dir)
        };
        if is_project {
            let parent = dir.parent().filter(|_| depth > 0);
            let folder = parent.map(relative).unwrap_or_default();
            if let Some(item) = project_item(dir, root, &folder) {
                self.push(item);
            }
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            self.report.unreadable += 1;
            return;
        };
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.as_encoded_bytes().first() == Some(&b'.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            let (is_dir, is_file) = if kind.is_symlink() {
                // Only links that stay inside the chosen folder: nothing else may be served.
                let Ok(target) = path.canonicalize() else {
                    continue;
                };
                if !target.starts_with(root) {
                    self.report.skipped_links += 1;
                    continue;
                }
                (target.is_dir(), target.is_file())
            } else {
                (kind.is_dir(), kind.is_file())
            };
            if !is_dir && !is_file {
                continue;
            }
            if name.to_str().is_none() {
                self.report.skipped_names += 1;
            } else if is_dir {
                dirs.push(path);
            } else {
                files.push(path);
            }
        }
        files.sort_by_cached_key(|p| file_name(p).to_lowercase());
        dirs.sort_by_cached_key(|p| file_name(p).to_lowercase());

        let is_preview = |p: &Path| {
            p.file_stem()
                .is_some_and(|s| s.eq_ignore_ascii_case("preview"))
                && is_image(p)
        };
        let folder = relative(dir);
        let mut items: Vec<FoundItem> = files
            .iter()
            .filter_map(|p| file_item(p, root, &folder))
            .collect();
        if items.iter().any(|i| !is_preview(&i.path)) {
            items.retain(|i| !is_preview(&i.path));
        }
        for item in items {
            if self.stopped() {
                return;
            }
            self.push(item);
        }
        for sub in dirs {
            if depth >= self.limits.max_depth {
                self.report.depth_limit_hit = true;
                return;
            }
            self.folder(&sub, top, root, depth + 1);
        }
    }

    /// A path the user picked or dropped.
    fn input(&mut self, path: &Path) {
        if path.to_str().is_none() {
            self.report.skipped_names += 1;
            return;
        }
        let path = match path.parent() {
            Some(parent) if path.is_file() && means_its_folder(path) => parent,
            _ => path,
        };
        let Ok(root) = path.canonicalize() else {
            return;
        };
        if path.is_dir() {
            self.folder(path, path, &root, 0);
        } else if let Some(item) = file_item(path, &root, "") {
            self.push(item);
        }
    }
}

/// Scans the chosen folder, or the dropped files and folders, reporting the running item
/// count. Returns `None` when `cancel` was set.
#[must_use]
pub fn scan(
    inputs: &[PathBuf],
    limits: ScanLimits,
    cancel: &AtomicBool,
    progress: impl FnMut(usize),
) -> Option<ScanReport> {
    let mut walk = Walk {
        limits,
        cancel,
        progress,
        report: ScanReport::default(),
        seen_dirs: HashSet::new(),
        seen_items: HashSet::new(),
        dirs_read: 0,
    };
    for input in inputs {
        if walk.stopped() {
            break;
        }
        walk.input(input);
    }
    (!cancel.load(Ordering::Relaxed)).then_some(walk.report)
}

/// Keys of the wallpapers already in the library, as listed and with links resolved.
#[must_use]
pub fn library_keys<'a>(paths: impl IntoIterator<Item = &'a str>) -> HashSet<String> {
    let mut keys = HashSet::new();
    for path in paths {
        let path = Path::new(path);
        keys.insert(normalize_wallpaper_key(path));
        if let Ok(real) = path.canonicalize() {
            keys.insert(normalize_wallpaper_key(&real));
        }
    }
    keys
}

/// Whether `path` is one of [`library_keys`]: case-sensitive on Linux, not on Windows.
#[must_use]
pub fn in_library(keys: &HashSet<String>, path: &Path) -> bool {
    keys.contains(&normalize_wallpaper_key(path))
        || path
            .canonicalize()
            .is_ok_and(|real| keys.contains(&normalize_wallpaper_key(&real)))
}

/// Whether `path` is something the picker lists, so never a program or a stray file.
fn is_listable(path: &Path) -> bool {
    if path.is_dir() {
        !runs_a_program(path)
    } else {
        file_item(path, path, "").is_some()
    }
}

/// Adds the paths that still exist to `imported_wallpapers` and saves once if any was new.
/// Returns how many were added.
pub fn add_to_library(
    settings: &mut AppSettings,
    paths: &[PathBuf],
    config: &Path,
) -> Result<usize, String> {
    let mut added = 0;
    for path in paths {
        if path.to_str().is_some()
            && path.exists()
            && is_listable(path)
            && settings.add_imported_wallpaper(path.clone())
        {
            added += 1;
        }
    }
    if added > 0 {
        settings.save(config)?;
    }
    Ok(added)
}

/// Whether dropped `paths` open the picker: a folder or several files. One file is imported
/// directly, and archives alone are unpacked as before.
#[must_use]
pub fn opens_picker(paths: &[String]) -> bool {
    match paths {
        [] => false,
        [one] => Path::new(one).is_dir(),
        many => !many.iter().all(|p| is_archive(Path::new(p))),
    }
}

/// Whether `path` is an archive the drop handler unpacks.
#[must_use]
pub fn is_archive(path: &Path) -> bool {
    !path.is_dir() && crate::archive::is_supported_archive(path)
}

/// Which file of an item a preview URL asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileRole {
    /// The picture or the video still.
    Preview,
    /// The playable video.
    Media,
}

#[derive(Debug, Default)]
struct Session {
    id: u64,
    items: Vec<FoundItem>,
}

/// The files of the open picker session. Preview URLs name only a session and an index, so
/// no path from the page is ever opened.
#[derive(Debug, Clone, Default)]
pub struct BrowseRegistry(Arc<RwLock<Session>>);

impl BrowseRegistry {
    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Session> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Session> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts a new session serving `items` and returns its number.
    pub fn open(&self, items: Vec<FoundItem>) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        *self.write() = Session { id, items };
        id
    }

    /// Stops serving anything.
    pub fn close(&self) {
        *self.write() = Session::default();
    }

    /// The canonical file for item `index`, if it is still a media file inside the folder
    /// the user chose.
    #[must_use]
    pub fn resolve(&self, session: u64, index: usize, role: FileRole) -> Option<PathBuf> {
        let guard = self.read();
        if guard.id != session {
            return None;
        }
        let item = guard.items.get(index)?;
        let path = match role {
            FileRole::Preview => item.preview.as_deref()?,
            FileRole::Media => item.media.as_deref()?,
        };
        let real = path.canonicalize().ok()?;
        let playable = is_video(&real) || (role == FileRole::Preview && is_image(&real));
        (playable && real.is_file() && real.starts_with(&item.root)).then_some(real)
    }

    /// The paths to store for the ticked `indices`.
    #[must_use]
    pub fn paths(&self, session: u64, indices: &[usize]) -> Vec<PathBuf> {
        let guard = self.read();
        if guard.id != session {
            return Vec::new();
        }
        indices
            .iter()
            .filter_map(|&i| guard.items.get(i).map(|item| item.path.clone()))
            .collect()
    }
}

fn response(status: StatusCode, mime: &str, body: Vec<u8>) -> Response<Cow<'static, [u8]>> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, mime)
        .header(header::CACHE_CONTROL, "no-store")
        .body(Cow::Owned(body))
        .unwrap_or_else(|_| Response::new(Cow::Borrowed(b"".as_slice())))
}

fn video_mime(path: &Path) -> &'static str {
    match extension(path).as_str() {
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "mov" => "video/quicktime",
        "avi" => "video/x-msvideo",
        "wmv" => "video/x-ms-wmv",
        _ => "video/mp4",
    }
}

/// Answers `browse/<session>/<index>/<thumb|full|media>` (`rest` follows `browse/`).
#[must_use]
pub fn serve(registry: &BrowseRegistry, rest: &str) -> Response<Cow<'static, [u8]>> {
    let answer = || {
        let mut parts = rest.split('/');
        let session = parts.next()?.parse().ok()?;
        let index = parts.next()?.parse().ok()?;
        let kind = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        match kind {
            "thumb" => {
                let path = registry.resolve(session, index, FileRole::Preview)?;
                let key = format!("br_{:016x}", fnv(&normalize_wallpaper_key(&path)));
                let jpeg = crate::protocol::load_or_build_thumbnail(&key, &path)?;
                Some(response(StatusCode::OK, "image/jpeg", jpeg))
            }
            "full" => {
                let path = registry.resolve(session, index, FileRole::Preview)?;
                if !is_image(&path) {
                    return None;
                }
                let mime = crate::protocol::mime_for_image(&path);
                Some(response(StatusCode::OK, mime, fs::read(&path).ok()?))
            }
            "media" => {
                let path = registry.resolve(session, index, FileRole::Media)?;
                if media_too_large(fs::metadata(&path).ok()?.len()) {
                    return None;
                }
                Some(response(
                    StatusCode::OK,
                    video_mime(&path),
                    fs::read(&path).ok()?,
                ))
            }
            _ => None,
        }
    };
    answer().unwrap_or_else(|| {
        response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Not found".to_vec(),
        )
    })
}

/// 64-bit FNV-1a, naming a browsed file's cached thumbnail.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, b| {
        (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use frame_scene::AppSettings;

    use super::*;

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("fr-br-{name}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn file(&self, rel: &str, body: &str) -> PathBuf {
            let path = self.0.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, body).unwrap();
            path
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn run(inputs: &[PathBuf], limits: ScanLimits) -> ScanReport {
        scan(inputs, limits, &AtomicBool::new(false), |_| {}).expect("not cancelled")
    }

    fn names(report: &ScanReport) -> Vec<&str> {
        report.items.iter().map(|i| i.title.as_str()).collect()
    }

    #[test]
    fn scans_media_recursively_and_skips_hidden_and_unplayable() {
        let t = Temp::new("scan");
        t.file("b.mp4", "x");
        t.file("a.gif", "x");
        t.file("notes.txt", "x");
        t.file(".hidden.png", "x");
        t.file(".cache/c.png", "x");
        t.file("deep/er/d é & i.webp", "x");
        t.file("page.html", "x");
        let report = run(std::slice::from_ref(&t.0), ScanLimits::default());
        assert_eq!(names(&report), ["a", "b", "page", "d é & i"]);
        let kinds: Vec<ItemKind> = report.items.iter().map(|i| i.kind).collect();
        assert_eq!(
            kinds,
            [
                ItemKind::Gif,
                ItemKind::Video,
                ItemKind::Web,
                ItemKind::Image
            ]
        );
        assert_eq!(
            report.items[3].folder,
            Path::new("deep").join("er").display().to_string()
        );
        assert!(!report.item_limit_hit && !report.depth_limit_hit);
    }

    #[test]
    fn a_project_folder_is_one_item() {
        let t = Temp::new("project");
        t.file(
            "scene/project.json",
            r#"{"title":"Lighthouse","type":"scene","file":"scene.json","preview":"preview.jpg"}"#,
        );
        t.file("scene/preview.jpg", "x");
        t.file("scene/textures/a.png", "x");
        t.file("web/index.html", "x");
        t.file("web/img.png", "x");
        t.file("vid/project.json", r#"{"type":"video","file":"loop.mp4"}"#);
        t.file("vid/loop.mp4", "x");
        t.file("l2d/m.model3.json", "{}");
        t.file("l2d/tex.png", "x");
        let report = run(std::slice::from_ref(&t.0), ScanLimits::default());
        let mut got: Vec<(&str, ItemKind)> = report
            .items
            .iter()
            .map(|i| (i.title.as_str(), i.kind))
            .collect();
        got.sort_by_key(|g| g.0);
        assert_eq!(
            got,
            [
                ("Lighthouse", ItemKind::Scene),
                ("l2d", ItemKind::Live2D),
                ("vid", ItemKind::Video),
                ("web", ItemKind::Web),
            ]
        );
        let by = |n: &str| report.items.iter().find(|i| i.title == n).unwrap();
        assert_eq!(by("Lighthouse").path, t.0.join("scene"));
        assert_eq!(
            by("Lighthouse").preview,
            Some(t.0.join("scene/preview.jpg"))
        );
        assert_eq!(by("Lighthouse").media, None);
        assert_eq!(by("vid").media, Some(t.0.join("vid/loop.mp4")));
    }

    #[test]
    fn a_stray_page_beside_videos_does_not_swallow_the_chosen_folder() {
        let t = Temp::new("stray");
        t.file("index.html", "x");
        t.file("a.mp4", "x");
        assert_eq!(
            run(std::slice::from_ref(&t.0), ScanLimits::default())
                .items
                .len(),
            2
        );
    }

    #[test]
    fn preview_stills_are_not_wallpapers_when_there_is_other_media() {
        let t = Temp::new("preview");
        t.file("preview.jpg", "x");
        t.file("a.mp4", "x");
        t.file("only/preview.png", "x");
        assert_eq!(
            names(&run(std::slice::from_ref(&t.0), ScanLimits::default())),
            ["a", "preview"]
        );
    }

    #[test]
    fn dropped_files_are_items_and_project_files_mean_their_folder() {
        let t = Temp::new("dropped");
        let a = t.file("x/a.mp4", "x");
        let b = t.file("y/b.png", "x");
        let p = t.file(
            "proj/project.json",
            r#"{"title":"P","type":"scene","file":"scene.json"}"#,
        );
        let txt = t.file("z.txt", "x");
        let report = run(
            &[a.clone(), b.clone(), p, txt, a.clone()],
            ScanLimits::default(),
        );
        assert_eq!(names(&report), ["a", "b", "P"]);
        assert_eq!(report.items[2].path, t.0.join("proj"));
    }

    #[test]
    fn limits_stop_the_scan_and_say_so() {
        let t = Temp::new("limits");
        for i in 0..5 {
            t.file(&format!("{i}.png"), "x");
        }
        t.file("a/b/c/deep.png", "x");
        let few = run(
            std::slice::from_ref(&t.0),
            ScanLimits {
                max_items: 3,
                ..ScanLimits::default()
            },
        );
        assert_eq!(few.items.len(), 3);
        assert!(few.item_limit_hit);
        let exact = run(
            std::slice::from_ref(&t.0),
            ScanLimits {
                max_items: 6,
                ..ScanLimits::default()
            },
        );
        assert!(!exact.item_limit_hit);
        let shallow = run(
            std::slice::from_ref(&t.0),
            ScanLimits {
                max_depth: 2,
                ..ScanLimits::default()
            },
        );
        assert_eq!(shallow.items.len(), 5);
        assert!(shallow.depth_limit_hit);
        let dirs = run(
            std::slice::from_ref(&t.0),
            ScanLimits {
                max_dirs: 1,
                ..ScanLimits::default()
            },
        );
        assert!(dirs.dir_limit_hit);
    }

    #[test]
    fn cancel_and_progress() {
        let t = Temp::new("cancel");
        for i in 0..4 {
            t.file(&format!("{i}.png"), "x");
        }
        let mut seen = Vec::new();
        let _ = scan(
            std::slice::from_ref(&t.0),
            ScanLimits::default(),
            &AtomicBool::new(false),
            |n| seen.push(n),
        );
        assert_eq!(seen.last(), Some(&4));
        let cancel = AtomicBool::new(true);
        assert!(
            scan(
                std::slice::from_ref(&t.0),
                ScanLimits::default(),
                &cancel,
                |_| {}
            )
            .is_none()
        );
    }

    #[cfg(unix)]
    #[test]
    fn links_loops_unreadable_folders_and_odd_names() {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::{PermissionsExt, symlink};
        let outside = Temp::new("outside");
        outside.file("secret.png", "x");
        let t = Temp::new("links");
        t.file("sub/a.png", "x");
        symlink(&t.0, t.0.join("sub/loop")).unwrap();
        symlink(t.0.join("sub/a.png"), t.0.join("again.png")).unwrap();
        symlink(outside.0.join("secret.png"), t.0.join("leak.png")).unwrap();
        symlink(&outside.0, t.0.join("leakdir")).unwrap();
        symlink(t.0.join("gone"), t.0.join("dangling.png")).unwrap();
        fs::write(t.0.join(std::ffi::OsStr::from_bytes(b"bad\xff.png")), "x").unwrap();
        let locked = t.0.join("locked");
        fs::create_dir(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let report = run(std::slice::from_ref(&t.0), ScanLimits::default());
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(names(&report), ["again", "a"]);
        assert_eq!(report.skipped_links, 2);
        assert_eq!(report.skipped_names, 1);
        // Running as root reads the folder anyway.
        assert!(report.unreadable <= 1);
    }

    #[test]
    fn library_detection_follows_the_platform_case_rule() {
        let t = Temp::new("known");
        let cat = t.file("Cat.png", "x");
        let keys = library_keys([cat.to_string_lossy().as_ref()]);
        assert!(in_library(&keys, &cat));
        assert!(!in_library(&keys, &t.0.join("dog.png")));
        let lower = t.0.join("cat.png");
        assert_eq!(in_library(&keys, &lower), cfg!(windows));
    }

    #[cfg(unix)]
    #[test]
    fn library_detection_sees_through_links() {
        let t = Temp::new("known-link");
        let real = t.file("real/a.png", "x");
        std::os::unix::fs::symlink(t.0.join("real"), t.0.join("alias")).unwrap();
        let keys = library_keys([real.to_string_lossy().as_ref()]);
        assert!(in_library(&keys, &t.0.join("alias/a.png")));
    }

    #[test]
    fn adds_several_with_one_save_and_nothing_twice() {
        let t = Temp::new("add");
        let a = t.file("a.png", "x");
        let b = t.file("b.png", "x");
        let config = t.0.join("cfg/settings.json");
        let mut settings = AppSettings::default();
        let gone = t.0.join("gone.png");
        let added = add_to_library(
            &mut settings,
            &[a.clone(), b.clone(), a.clone(), gone],
            &config,
        );
        assert_eq!(added, Ok(2));
        let saved = AppSettings::load_or_recover(&config).unwrap().0;
        assert_eq!(saved.imported_wallpapers, [a.clone(), b]);
        fs::remove_file(&config).unwrap();
        assert_eq!(add_to_library(&mut settings, &[a], &config), Ok(0));
        assert!(!config.exists(), "nothing new, nothing written");
    }

    #[test]
    fn registry_serves_only_this_sessions_files_inside_the_chosen_folder() {
        let t = Temp::new("serve");
        t.file("a.png", "x");
        t.file(
            "p/project.json",
            r#"{"type":"scene","file":"scene.json","preview":"preview.jpg"}"#,
        );
        let preview = t.file("p/preview.jpg", "x");
        let report = run(std::slice::from_ref(&t.0), ScanLimits::default());
        let registry = BrowseRegistry::default();
        assert_eq!(registry.resolve(1, 0, FileRole::Preview), None);
        let session = registry.open(report.items);
        assert_eq!(
            registry.resolve(session, 0, FileRole::Preview),
            Some(t.0.join("a.png").canonicalize().unwrap())
        );
        assert!(registry.resolve(session, 1, FileRole::Preview).is_some());
        assert_eq!(registry.resolve(session, 1, FileRole::Media), None);
        assert_eq!(registry.resolve(session, 2, FileRole::Preview), None);
        assert_eq!(registry.resolve(session + 1, 0, FileRole::Preview), None);
        assert_eq!(registry.paths(session, &[1, 7, 0]).len(), 2);

        // The file is swapped for a link that leaves the folder after the scan.
        #[cfg(unix)]
        {
            let outside = Temp::new("serve-outside");
            let secret = outside.file("secret.png", "x");
            fs::remove_file(&preview).unwrap();
            std::os::unix::fs::symlink(&secret, &preview).unwrap();
            assert_eq!(registry.resolve(session, 1, FileRole::Preview), None);
            // Nor may a media name be used to reach a file that is not media.
            let note = t.file("note.txt", "x");
            fs::remove_file(t.0.join("a.png")).unwrap();
            std::os::unix::fs::symlink(&note, t.0.join("a.png")).unwrap();
            assert_eq!(registry.resolve(session, 0, FileRole::Preview), None);
        }
        let _ = preview;

        let next = registry.open(Vec::new());
        assert_ne!(next, session);
        registry.close();
        assert_eq!(registry.resolve(next, 0, FileRole::Preview), None);
    }

    #[test]
    fn preview_urls_reject_anything_but_a_session_and_an_index() {
        let t = Temp::new("urls");
        t.file("a.png", "bytes");
        let registry = BrowseRegistry::default();
        let session = registry.open(run(std::slice::from_ref(&t.0), ScanLimits::default()).items);
        let status = |rest: &str| serve(&registry, rest).status().as_u16();
        assert_eq!(status(&format!("{session}/0/full")), 200);
        assert_eq!(
            serve(&registry, &format!("{session}/0/full"))
                .body()
                .as_ref(),
            b"bytes"
        );
        for bad in [
            format!("{session}/0/media"),
            format!("{session}/1/full"),
            format!("{session}/0/other"),
            format!("{session}/0/full/x"),
            format!("{session}/../full"),
            "%2Fetc%2Fpasswd".to_string(),
            "/etc/passwd".to_string(),
            String::new(),
        ] {
            assert_eq!(status(&bad), 404, "{bad}");
        }
    }

    #[test]
    fn several_paths_or_a_folder_open_the_picker() {
        let t = Temp::new("drop");
        let a = t.file("a.mp4", "x").to_string_lossy().into_owned();
        let zip = t.file("a.zip", "x").to_string_lossy().into_owned();
        let dir = t.0.to_string_lossy().into_owned();
        assert!(!opens_picker(std::slice::from_ref(&a)));
        assert!(!opens_picker(&[]));
        assert!(!opens_picker(&[zip.clone(), zip.clone()]));
        assert!(opens_picker(&[dir]));
        assert!(opens_picker(&[a.clone(), a.clone()]));
        assert!(opens_picker(&[a, zip]));
    }

    #[test]
    fn oversized_videos_are_not_previewed() {
        assert!(!media_too_large(MAX_MEDIA_BYTES));
        assert!(media_too_large(MAX_MEDIA_BYTES + 1));
    }

    #[test]
    fn programs_are_never_listed() {
        let t = Temp::new("programs");
        t.file("setup.exe", "x");
        t.file("UPPER.EXE", "x");
        t.file(
            "app/project.json",
            r#"{"type":"Application","file":"a.exe"}"#,
        );
        t.file("app/a.exe", "x");
        t.file("app/preview.jpg", "x");
        t.file("untyped/project.json", r#"{"file":"a.exe"}"#);
        t.file("bare/project.json", "{}");
        t.file("bare/a.exe", "x");
        t.file("broken/project.json", "not json");
        t.file("broken/a.exe", "x");
        t.file(
            "disguised/project.json",
            r#"{"type":"scene","file":"a.EXE"}"#,
        );
        t.file(
            "preset/project.json",
            r#"{"type":"preset","dependency":"123"}"#,
        );
        t.file("ok.png", "x");
        assert_eq!(
            names(&run(std::slice::from_ref(&t.0), ScanLimits::default())),
            ["ok"]
        );
        // Nor when the application itself is what was chosen or dropped.
        for input in ["app", "app/project.json", "setup.exe"] {
            let report = run(&[t.0.join(input)], ScanLimits::default());
            assert!(report.items.is_empty(), "{input}");
        }
        // A lone program keeps the direct import.
        let lone = t.0.join("setup.exe").to_string_lossy().into_owned();
        assert!(!opens_picker(&[lone]));
    }

    #[test]
    fn adding_refuses_programs_and_unlisted_files() {
        let t = Temp::new("add-programs");
        let exe = t.file("setup.exe", "x");
        t.file(
            "app/project.json",
            r#"{"type":"application","file":"a.exe"}"#,
        );
        let script = t.file("run.bat", "x");
        let config = t.0.join("cfg/settings.json");
        let mut settings = AppSettings::default();
        let added = add_to_library(&mut settings, &[exe, t.0.join("app"), script], &config);
        assert_eq!(added, Ok(0));
        assert!(settings.imported_wallpapers.is_empty());
    }

    #[test]
    fn project_paths_leaving_the_folder_are_dropped() {
        let t = Temp::new("escape");
        let outside_video = t.file("outside.mp4", "x");
        let outside_image = t.file("outside.png", "x");
        let cases = |inside: PathBuf, relative: &str| {
            [
                inside.to_string_lossy().into_owned(),
                relative.to_string(),
                r"\\server\share\x.mp4".to_string(),
                r"C:\x.mp4".to_string(),
            ]
        };
        let videos = cases(outside_video, "../../outside.mp4");
        let images = cases(outside_image, "../../outside.png");
        for (i, (file, preview)) in videos.iter().zip(&images).enumerate() {
            t.file(
                &format!("walls/{i}/project.json"),
                &serde_json::json!({"type": "video", "file": file, "preview": preview}).to_string(),
            );
        }
        let report = run(&[t.0.join("walls")], ScanLimits::default());
        assert_eq!(report.items.len(), 4);
        for item in &report.items {
            assert_eq!(item.media, None, "{}", item.title);
            assert_eq!(item.preview, None, "{}", item.title);
        }
    }

    #[test]
    fn the_page_cannot_name_dropped_paths() {
        let json = r#"{"cmd":"pickerDrop","paths":["/"]}"#;
        assert!(serde_json::from_str::<crate::ipc::UiRequest>(json).is_err());
    }
}
