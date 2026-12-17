//! Workspace-policy-controlled snapshots of dirty file buffers.

pub use super::draft_policy::DraftPolicy;
use super::{
    draft_policy::{DraftAccess, WorkspacePolicy},
    recovery::Instance,
    session::{prepare_checkpoint, remove_checkpoint},
};
use crate::{
    compositor::{Component, Context, DrawContext, Event, EventResult},
    job::Callback,
    key,
    ui::{change_review::ReviewView, overlay::overlaid, Picker, PickerColumn, Popup},
};
use anyhow::{bail, Context as _};
use command_line::Args;
use editor_core::{Rope, Transaction};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs::{self, File},
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};
use tui::{buffer::Buffer, widgets::Cell};
use view::{
    editor::{Action, FileLoader, LoadedFile, SelectionSnapshot},
    events::{DocumentDidClose, DocumentDidSave},
    features::change_review::Review,
    graphics::Rect,
    Document, DocumentId, Editor,
};

const MAX_BYTES: usize = 1024 * 1024;
const MAX_RECORD_BYTES: u64 = 8 * MAX_BYTES as u64;
const MAX_DRAFTS: usize = 32;
const PREVIEW_ID: &str = "draft-recovery";

pub(super) struct Drafts {
    access: DraftAccess,
    task: Option<tokio::task::JoinHandle<anyhow::Result<()>>>,
    hooks: Option<[event::HookRegistration; 2]>,
}

#[derive(Clone)]
pub(super) struct DraftWriter(Arc<Writer>);

struct Writer {
    directory: PathBuf,
    workspace: PathBuf,
    policy: WorkspacePolicy,
    state: Mutex<WriteState>,
}

#[derive(Default)]
struct WriteState {
    closed: bool,
    enabled: bool,
    slots: HashMap<DocumentId, Slot>,
}

#[derive(Default)]
struct Slot {
    requested: Option<Version>,
    written: Option<Version>,
}

#[derive(Clone, PartialEq, Eq)]
struct Version {
    change: i32,
    path: PathBuf,
}

struct Capture {
    id: DocumentId,
    version: Version,
    text: Rope,
    selection: Option<SelectionSnapshot>,
}

impl Capture {
    fn new(doc: &Document, path: &Path) -> Self {
        Self {
            id: doc.id(),
            version: Version {
                change: doc.version(),
                path: path.to_owned(),
            },
            text: doc.text().clone(),
            selection: None,
        }
    }

    fn with_selection(mut self, editor: &Editor, doc: &Document) -> Self {
        self.selection = doc
            .try_selection(editor.tree.focus())
            .or_else(|| doc.selections().next())
            .map(|selection| SelectionSnapshot::capture(self.text.slice(..), selection));
        self
    }
}

impl Drafts {
    pub(super) fn new(directory: PathBuf, workspace: PathBuf, policy_file: PathBuf) -> Self {
        Self {
            access: DraftAccess::load(DraftWriter::new(
                directory,
                workspace,
                WorkspacePolicy::new(policy_file),
            )),
            task: None,
            hooks: None,
        }
    }

    pub(super) fn bind(&mut self, editor: &Editor) -> DraftAccess {
        let closed = self.access.writer.clone();
        let saved = self.access.writer.clone();
        self.hooks = Some([
            editor
                .events()
                .register_owned_hook::<DocumentDidClose>(Box::new(move |event| {
                    Ok(closed.expire(event.doc.id(), None)?)
                })),
            editor
                .events()
                .register_owned_hook::<DocumentDidSave>(Box::new(move |event| {
                    Ok(saved.expire(event.write.doc_id, Some(event.write.version))?)
                })),
        ]);
        self.access.clone()
    }

    pub(super) fn checkpoint(&mut self, editor: &Editor) {
        if let Err(error) = self.schedule(editor) {
            log::warn!("Could not schedule buffer draft: {error:#}");
        }
    }

    fn schedule(&mut self, editor: &Editor) -> anyhow::Result<()> {
        if !self.access.enabled() || self.task.as_ref().is_some_and(|task| !task.is_finished()) {
            return Ok(());
        }
        let writer = self.access.writer.clone();
        let eligible: Vec<_> = editor
            .documents()
            .filter_map(|doc| {
                let path = draft_path(doc)?;
                writer.accepts(path).then_some((doc, path))
            })
            .collect();
        let wanted: HashSet<_> = eligible.iter().map(|(doc, _)| doc.id()).collect();
        let mut state = writer.0.state.lock().unwrap();
        let mut result = Ok(());
        // Keep eligible drafts when buffer order changes or the limit is reached.
        state.slots.retain(|&id, _| {
            if wanted.contains(&id) {
                return true;
            }
            if let Err(error) = remove_checkpoint(&checkpoint_path(writer.directory(), id)) {
                result = Err(anyhow::Error::from(error).context("Could not remove buffer draft"));
                return true;
            }
            false
        });
        let pending: Vec<_> = eligible
            .into_iter()
            .filter_map(|(doc, path)| {
                let capture = Capture::new(doc, path);
                state
                    .request(&capture)
                    .then(|| capture.with_selection(editor, doc))
            })
            .collect();
        drop(state);
        if !pending.is_empty() {
            self.task = Some(tokio::task::spawn_blocking(move || {
                let mut result = Ok(());
                for capture in pending {
                    if let Err(error) = writer.write(capture) {
                        log::warn!("Could not checkpoint buffer draft: {error:#}");
                        result = Err(error);
                    }
                }
                result
            }));
        }
        result
    }

    async fn wait_for_writer(&mut self) -> anyhow::Result<()> {
        let Some(task) = &mut self.task else {
            return Ok(());
        };
        let result = task.await;
        self.task = None;
        result?
    }

    pub(super) async fn flush(&mut self, editor: &Editor) -> anyhow::Result<()> {
        // Even after a failed write, give every current version a chance to persist.
        let previous = self.wait_for_writer().await;
        let scheduled = self.schedule(editor);
        let current = self.wait_for_writer().await;
        current.and(scheduled).and(previous)
    }

    pub(super) async fn quit(mut self) {
        self.access.writer.invalidate();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        for entry in draft_files(self.access.writer.directory()) {
            if let Err(error) = remove_checkpoint(&entry.path()) {
                log::warn!("Could not remove buffer draft: {error}");
            }
        }
    }
}

impl Drop for Drafts {
    fn drop(&mut self) {
        self.access.writer.invalidate();
    }
}

impl WriteState {
    fn request(&mut self, capture: &Capture) -> bool {
        if self.closed
            || !self.enabled
            || (self.slots.len() >= MAX_DRAFTS && !self.slots.contains_key(&capture.id))
        {
            return false;
        }
        let slot = self.slots.entry(capture.id).or_default();
        slot.requested = Some(capture.version.clone());
        slot.written.as_ref() != Some(&capture.version)
    }
}

impl DraftWriter {
    pub(super) fn new(directory: PathBuf, workspace: PathBuf, policy: WorkspacePolicy) -> Self {
        Self(Arc::new(Writer {
            directory,
            workspace,
            policy,
            state: Mutex::new(WriteState::default()),
        }))
    }

    pub(super) fn policy(&self) -> &WorkspacePolicy {
        &self.0.policy
    }

    fn directory(&self) -> &Path {
        &self.0.directory
    }

    pub(super) fn workspace(&self) -> &Path {
        &self.0.workspace
    }

    pub(super) fn accepts(&self, path: &Path) -> bool {
        if !path.is_absolute()
            || path
                .components()
                .any(|part| part == std::path::Component::ParentDir)
        {
            return false;
        }
        // A new file may have missing parents. Never treat a dangling symlink
        // or an inaccessible ancestor as a missing name inside the workspace.
        for ancestor in path.ancestors() {
            match ancestor.canonicalize() {
                Ok(real) => return real.starts_with(self.workspace()),
                Err(error)
                    if error.kind() == io::ErrorKind::NotFound
                        && ancestor
                            .symlink_metadata()
                            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound) => {}
                Err(_) => return false,
            }
        }
        false
    }

    fn review_permission(&self) -> anyhow::Result<File> {
        let permission = self.policy().acquire_write_permission()?;
        let state = self.0.state.lock().unwrap();
        permission
            .filter(|_| state.enabled && !state.closed)
            .context("Draft recovery is disabled for this workspace")
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        let mut state = self.0.state.lock().unwrap();
        state.enabled = enabled;
        if !enabled {
            state.slots.clear();
            for entry in draft_files(self.directory()) {
                if let Err(error) = remove_checkpoint(&entry.path()) {
                    log::warn!("Could not remove buffer draft: {error}");
                }
            }
        }
    }

    fn invalidate(&self) {
        self.0.state.lock().unwrap().closed = true;
    }

    fn expire(&self, id: DocumentId, saved: Option<i32>) -> io::Result<()> {
        let mut state = self.0.state.lock().unwrap();
        let Some(slot) = state.slots.get_mut(&id) else {
            return Ok(());
        };
        let obsolete =
            |version: &Version| saved.is_none_or(|change| change.wrapping_sub(version.change) >= 0);
        if slot.requested.as_ref().is_some_and(obsolete) {
            slot.requested = None;
        }
        if slot.written.as_ref().is_some_and(obsolete) {
            remove_checkpoint(&checkpoint_path(self.directory(), id))?;
            slot.written = None;
        }
        if slot.requested.is_none() && slot.written.is_none() {
            state.slots.remove(&id);
        }
        Ok(())
    }

    fn write(&self, capture: Capture) -> anyhow::Result<bool> {
        if !self.accepts(&capture.version.path) {
            return Ok(false);
        }
        let Some(_permission) = self.policy().acquire_write_permission()? else {
            return Ok(false);
        };
        self.write_permitted(capture)
    }

    fn write_permitted(&self, mut capture: Capture) -> anyhow::Result<bool> {
        let path = checkpoint_path(self.directory(), capture.id);
        let record = Draft {
            path: capture.version.path.as_os_str().to_owned(),
            text: capture.text.to_string(),
            selection: capture.selection.take(),
        };
        let temporary = prepare_checkpoint(&path, &record)?;
        self.publish(&capture, temporary, &path)
    }

    fn publish(
        &self,
        capture: &Capture,
        temporary: tempfile::NamedTempFile,
        path: &Path,
    ) -> anyhow::Result<bool> {
        // Serialize the final rename with save and close cleanup. The expensive
        // serialization and fsync happen before taking this lock.
        let mut state = self.0.state.lock().unwrap();
        if state.closed || !state.enabled {
            return Ok(false);
        }
        let Some(slot) = state
            .slots
            .get_mut(&capture.id)
            .filter(|slot| slot.requested.as_ref() == Some(&capture.version))
        else {
            return Ok(false);
        };
        temporary.persist(path)?;
        slot.written = Some(capture.version.clone());
        Ok(true)
    }

    fn checkpoint_recovered(
        &self,
        editor: &Editor,
        doc: &Document,
        path: &Path,
    ) -> anyhow::Result<bool> {
        if !self.accepts(path) || draft_path(doc) != Some(path) {
            return Ok(false);
        }
        let capture = Capture::new(doc, path);
        if self.0.state.lock().unwrap().request(&capture) {
            // The transfer already holds the workspace's shared policy lock.
            self.write_permitted(capture.with_selection(editor, doc))
        } else {
            Ok(false)
        }
    }
}

fn draft_path(doc: &Document) -> Option<&Path> {
    doc.path().filter(|path| {
        path.is_absolute() && doc.is_modified() && !doc.is_binary() && doc.text().len() <= MAX_BYTES
    })
}

fn checkpoint_path(directory: &Path, id: DocumentId) -> PathBuf {
    directory.join(checkpoint_name(id))
}

fn checkpoint_name(id: DocumentId) -> OsString {
    format!("draft-{id}.json").into()
}

fn draft_files(directory: &Path) -> impl Iterator<Item = fs::DirEntry> + use<> {
    fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_file())
                && entry.file_name().to_str().is_some_and(|name| {
                    name.strip_prefix("draft-")
                        .and_then(|name| name.strip_suffix(".json"))
                        .is_some_and(|id| id.parse::<usize>().is_ok())
                })
        })
}

#[derive(Deserialize, Serialize)]
struct Draft {
    path: OsString,
    text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    selection: Option<SelectionSnapshot>,
}

impl Draft {
    fn read(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() > MAX_RECORD_BYTES {
            bail!("Invalid draft file");
        }
        let draft: Self = serde_json::from_reader(BufReader::new(file.take(MAX_RECORD_BYTES)))?;
        if !Path::new(&draft.path).is_absolute() || draft.text.len() > MAX_BYTES {
            bail!("Invalid draft contents");
        }
        Ok(draft)
    }
}

#[derive(Clone, Debug)]
pub struct DraftEntry {
    file: PathBuf,
    path: PathBuf,
    modified: SystemTime,
}

impl DraftEntry {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn modified(&self) -> SystemTime {
        self.modified
    }

    fn list(writer: &DraftWriter) -> Vec<Self> {
        let current = writer.directory();
        let mut candidates = Vec::new();
        let Some(root) = current.parent() else {
            return candidates;
        };
        let Ok(_permission) = writer.review_permission() else {
            return candidates;
        };
        for directory in Instance::directories(root).filter(|directory| directory != current) {
            let mut files = draft_files(&directory).peekable();
            if files.peek().is_none() {
                continue;
            }
            let Ok(Some(_instance)) = Instance::try_claim(directory) else {
                continue;
            };
            candidates.extend(files.filter_map(|entry| {
                let file = entry.path();
                let modified = entry.metadata().ok()?.modified().ok()?;
                let draft = Draft::read(&file).ok()?;
                let path = PathBuf::from(draft.path);
                if !writer.accepts(&path) {
                    return None;
                }
                Some(Self {
                    file,
                    path,
                    modified,
                })
            }));
        }
        candidates.sort_unstable_by_key(|draft| std::cmp::Reverse(draft.modified));
        candidates
    }

    fn claim(&self, writer: &DraftWriter) -> anyhow::Result<(Instance, File, Draft)> {
        let directory = self
            .file
            .parent()
            .expect("candidate has an instance directory");
        if directory.parent() != writer.directory().parent()
            || directory == writer.directory()
            || !directory.symlink_metadata()?.is_dir()
            || !writer.accepts(self.path())
        {
            bail!("Draft is not in the approved workspace");
        }
        let permission = writer.review_permission()?;
        let instance = Instance::try_claim(directory.to_owned())?
            .context("Draft is in use by another editor")?;
        let metadata = self.file.symlink_metadata()?;
        if !metadata.is_file() || metadata.modified()? != self.modified {
            bail!("Draft changed. Open :recover again");
        }
        let draft = Draft::read(&self.file)?;
        if Path::new(&draft.path) != self.path() {
            bail!("Draft changed. Open :recover again");
        }
        Ok((instance, permission, draft))
    }
}

impl super::persistence::Persistence {
    pub fn draft_policy(&self) -> Option<DraftPolicy> {
        self.drafts().map(DraftAccess::decision)
    }

    pub fn set_draft_policy(&self, policy: DraftPolicy) -> anyhow::Result<()> {
        self.drafts()
            .context("Unsaved recovery is disabled for this launch")?
            .choose(policy)
    }

    fn draft_writer(&self) -> anyhow::Result<&DraftWriter> {
        enabled_writer(self.drafts())
    }

    pub fn scan_drafts(&self) -> anyhow::Result<tokio::task::JoinHandle<Vec<DraftEntry>>> {
        let writer = self.draft_writer()?.clone();
        Ok(tokio::task::spawn_blocking(move || {
            DraftEntry::list(&writer)
        }))
    }

    pub fn list_drafts(&self) -> anyhow::Result<Vec<DraftEntry>> {
        Ok(DraftEntry::list(self.draft_writer()?))
    }

    pub fn review(&self, editor: &Editor, entry: &DraftEntry) -> anyhow::Result<DraftReview> {
        DraftReview::new(entry.clone(), &editor.file_loader(), self.draft_writer()?)
    }

    pub fn recover(&self, editor: &mut Editor, review: &DraftReview) -> anyhow::Result<()> {
        review.apply(editor, self.draft_writer()?)
    }

    pub fn discard(&self, review: &DraftReview) -> anyhow::Result<()> {
        review.discard(self.draft_writer()?)
    }
}

fn enabled_writer(access: Option<&DraftAccess>) -> anyhow::Result<&DraftWriter> {
    let access = access.context("Unsaved recovery is disabled for this launch")?;
    if !access.enabled() {
        bail!("Unsaved recovery is disabled in this workspace. Run :recover-policy to change it");
    }
    Ok(&access.writer)
}

pub(crate) fn recover(cx: &mut Context, _args: Args) -> anyhow::Result<()> {
    let writer = enabled_writer(cx.interaction.draft_access.as_ref())?.clone();
    cx.jobs.callback(async move {
        let candidates = tokio::task::spawn_blocking(move || DraftEntry::list(&writer)).await?;
        Ok(Callback::ui(move |compositor, cx| {
            if !cx
                .interaction
                .draft_access
                .as_ref()
                .is_some_and(DraftAccess::enabled)
            {
                return;
            }
            if candidates.is_empty() {
                cx.editor.set_status("No unsaved drafts to recover");
                return;
            }
            let columns = [PickerColumn::new("file", |item: &DraftEntry, _| {
                Cell::from(item.path.to_string_lossy())
            })];
            let picker = Picker::new(
                cx.editor.redraw().clone(),
                columns,
                0,
                candidates,
                (),
                |cx, candidate, _| show_preview(cx, candidate.clone()),
            )
            .with_title("Recover unsaved edits");
            compositor.push(Box::new(overlaid(picker)));
        }))
    });
    Ok(())
}

pub(super) fn has_abandoned_drafts(writer: &DraftWriter) -> bool {
    !DraftEntry::list(writer).is_empty()
}

fn show_preview(cx: &mut Context, candidate: DraftEntry) {
    let Ok(writer) = enabled_writer(cx.interaction.draft_access.as_ref()).cloned() else {
        return;
    };
    let loader = cx.editor.file_loader();
    cx.jobs.callback(async move {
        let preview = tokio::task::spawn_blocking(move || {
            DraftReview::new(candidate, &loader, &writer).map(RecoveryPreview::new)
        })
        .await??;
        Ok(Callback::ui(move |compositor, cx| {
            if enabled_writer(cx.interaction.draft_access.as_ref()).is_err() {
                return;
            }
            compositor
                .replace_or_push(PREVIEW_ID, Popup::new(PREVIEW_ID, preview).auto_close(true));
        }))
    });
}

fn load_disk(loader: &FileLoader, path: &Path) -> anyhow::Result<(LoadedFile, bool)> {
    let missing = match path.metadata() {
        Ok(stat) if stat.len() > MAX_BYTES as u64 => bail!("File exceeds the recovery size limit"),
        Ok(_) => false,
        Err(error) if error.kind() == io::ErrorKind::NotFound => true,
        Err(error) => return Err(error.into()),
    };
    let mut tasks = event::TaskController::new();
    let file = loader.load(path, &tasks.restart())?;
    file.text().context("File is binary")?;
    Ok((file, missing))
}

struct DiskBase {
    text: Rope,
    missing: bool,
}

pub struct DraftReview {
    candidate: DraftEntry,
    text: String,
    base: Result<DiskBase, String>,
}

impl DraftReview {
    fn new(
        candidate: DraftEntry,
        loader: &FileLoader,
        writer: &DraftWriter,
    ) -> anyhow::Result<Self> {
        let (_, _permission, draft) = candidate.claim(writer)?;
        let base = load_disk(loader, candidate.path())
            .map(|(file, missing)| DiskBase {
                text: file.text().expect("validated text file").clone(),
                missing,
            })
            .map_err(|error| error.to_string());
        Ok(Self {
            candidate,
            text: draft.text,
            base,
        })
    }

    pub fn path(&self) -> &Path {
        self.candidate.path()
    }

    /// Absent for both new files and unreadable files; only the latter have an error.
    pub fn disk(&self) -> Option<&Rope> {
        self.base
            .as_ref()
            .ok()
            .filter(|base| !base.missing)
            .map(|base| &base.text)
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn error(&self) -> Option<&str> {
        self.base.as_ref().err().map(String::as_str)
    }

    fn reclaim(
        &self,
        writer: &DraftWriter,
    ) -> anyhow::Result<(Instance, File, Option<SelectionSnapshot>)> {
        let (previous, permission, draft) = self.candidate.claim(writer)?;
        if draft.text != self.text {
            bail!("Draft changed. Open :recover again");
        }
        Ok((previous, permission, draft.selection))
    }

    fn apply(&self, editor: &mut Editor, writer: &DraftWriter) -> anyhow::Result<()> {
        let Ok(snapshot) = &self.base else {
            bail!("Disk text is unavailable for recovery review");
        };
        let (previous, _permission, mut selection) = self.reclaim(writer)?;
        let base = &snapshot.text;
        let path = self.path();
        let (file, missing) = load_disk(&editor.file_loader(), path)?;
        if file.text() != Some(base) || missing != snapshot.missing {
            bail!("File changed on disk. Open :recover again");
        }
        // Reuse a restored split instead of replacing the user's other pane.
        let open = editor.document_by_path(path);
        if open.is_some_and(|doc| doc.is_modified() || doc.text() != base) {
            bail!("Open buffer differs from disk. Save, reload, or close it before recovery");
        }
        let visible = open.and_then(|doc| {
            editor
                .tree
                .views()
                .filter(|(view, _)| view.document_id() == doc.id())
                .max_by_key(|(_, focused)| *focused)
                .map(|(view, _)| (view.id, doc.id()))
        });
        let id = if let Some((view, id)) = visible {
            editor.focus(view);
            id
        } else {
            editor.finish_file_open(file, Action::Replace)?
        };
        let doc = editor.document(id).expect("file opened for recovery");
        if doc.is_modified() || doc.text() != base {
            bail!("Open buffer differs from disk. Save, reload, or close it before recovery");
        }
        let version = doc.version();
        if snapshot.missing || base != self.text() {
            // Mapping a whole-buffer replacement normally expands a single cursor
            // to cover all inserted text. Restore each split's own selection instead.
            let panes: Vec<_> = editor
                .tree
                .views()
                .filter(|(view, _)| view.document_id() == id)
                .map(|(view, focused)| {
                    let saved = if focused { selection.take() } else { None };
                    let saved = saved.unwrap_or_else(|| {
                        SelectionSnapshot::capture(base.slice(..), doc.selection(view.id))
                    });
                    (view.id, saved)
                })
                .collect();
            let changes = Transaction::change(
                base,
                [(0, base.len_chars(), Some(self.text().into()))].into_iter(),
            );
            editor.apply_document_changes(id, version, changes.changes())?;
            editor
                .document_mut(id)
                .expect("recovered buffer is still open")
                .mark_recovered();
            for (view, saved) in panes {
                let doc = editor
                    .document_mut(id)
                    .expect("recovered buffer is still open");
                if let Some(selection) = saved.resolve(doc.text().slice(..)) {
                    doc.set_open_selection(view, selection);
                } else {
                    doc.reset_selection(view);
                }
                editor.ensure_cursor_in_view(view);
            }
            // Transfer ownership only after the newly recovered buffer is checkpointed.
            let doc = editor.document(id).expect("recovered buffer is still open");
            if !writer
                .checkpoint_recovered(editor, doc, path)
                .unwrap_or_else(|error| {
                    log::warn!("Could not transfer recovery draft: {error:#}");
                    false
                })
            {
                editor.set_status(
                    "Draft recovered into the buffer. The original checkpoint was retained",
                );
                return Ok(());
            }
            editor.set_status("Draft recovered into the buffer. Write it to save");
        } else {
            editor.set_status("Draft already matches the file on disk");
        }
        remove_checkpoint(&self.candidate.file)?;
        previous.clean_if_empty();
        Ok(())
    }

    fn discard(&self, writer: &DraftWriter) -> anyhow::Result<()> {
        let (previous, _permission, _) = self.reclaim(writer)?;
        fs::remove_file(&self.candidate.file)?;
        previous.clean_if_empty();
        Ok(())
    }
}

struct RecoveryPreview {
    review: DraftReview,
    diff: ReviewView,
}

impl RecoveryPreview {
    fn new(review: DraftReview) -> Self {
        let title = match review.error() {
            Some(error) => format!("Draft · d discard · {error}"),
            None => format!(
                "Disk → draft · r recover · d discard · {}",
                review.path().display()
            ),
        };
        let changes = Review::new(
            review.disk().cloned().unwrap_or_else(Rope::new),
            Rope::from(review.text()),
            None,
        );
        Self {
            review,
            diff: ReviewView::new(title, changes),
        }
    }
}

impl Component for RecoveryPreview {
    fn required_size(&mut self, viewport: (u16, u16)) -> Option<(u16, u16)> {
        self.diff.required_size(viewport)
    }

    fn render(&mut self, area: Rect, surface: &mut Buffer, cx: &mut DrawContext) {
        self.diff.render(area, surface, cx);
    }

    fn has_pending_keys(&self) -> bool {
        self.diff.has_pending_keys()
    }

    fn handle_event(&mut self, event: &Event, cx: &mut Context) -> EventResult {
        if self.diff.has_pending_keys() {
            return self.diff.handle_event(event, cx);
        }
        let result = if matches!(event, Event::Key(key) if *key == key!('r')) {
            enabled_writer(cx.interaction.draft_access.as_ref())
                .and_then(|writer| self.review.apply(cx.editor, writer))
        } else if matches!(event, Event::Key(key) if *key == key!('d')) {
            enabled_writer(cx.interaction.draft_access.as_ref())
                .and_then(|writer| self.review.discard(writer))
                .map(|()| cx.editor.set_status("Draft discarded"))
        } else {
            return self.diff.handle_event(event, cx);
        };
        if let Err(error) = result {
            cx.editor.set_error(|| error.to_string());
            return EventResult::Consumed(None);
        }
        EventResult::Consumed(Some(Box::new(|compositor, _| {
            compositor.remove(PREVIEW_ID);
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app(root: &Path) -> anyhow::Result<crate::application::TestApplication> {
        let mut config = crate::config::Config::default();
        config.editor.lsp.enable = false;
        config.editor.files.watch.enable = false;
        crate::application::App::with_backend(
            tui::backend::TestBackend::new(80, 24),
            crate::args::Args::default(),
            config,
            language::syntax::Loader::new(
                toml::from_str("language = []")?,
                loader::syntax::Resources::default(),
            )?,
            workspace::WorkspaceTrust::fully_trusted(root.join("trust")),
            event::EventHub::default(),
            |_, _| {},
        )
    }

    fn abandoned_draft(root: &Path, path: &Path) -> anyhow::Result<(Instance, Drafts, DraftEntry)> {
        let current = Instance::new(root)?;
        let drafts = Drafts::new(
            current.directory.clone(),
            root.canonicalize()?,
            root.join("policy.json"),
        );
        let previous = Instance::new(root)?;
        let file = previous.directory.join("draft-1.json");
        super::super::session::write_checkpoint(
            &file,
            &Draft {
                path: path.as_os_str().to_owned(),
                text: "recovered\n".into(),
                selection: None,
            },
        )?;
        drop(previous);
        let entry = DraftEntry::list(&drafts.access.writer).pop().unwrap();
        Ok((current, drafts, entry))
    }

    #[tokio::test]
    async fn review_rejects_disk_changes_and_dirty_buffers_without_consuming_draft(
    ) -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("notes.txt");
        fs::write(&path, "original\n")?;
        let (_current, drafts, entry) = abandoned_draft(root.path(), &path)?;
        let writer = &drafts.access.writer;
        let mut app = test_app(root.path())?;
        let editor = &mut app.editor;
        let review = DraftReview::new(entry.clone(), &editor.file_loader(), writer)?;
        assert_eq!(review.disk().unwrap(), "original\n");
        fs::write(&path, "external\n")?;
        assert!(review.apply(editor, writer).is_err());
        assert_eq!(fs::read_to_string(&path)?, "external\n");
        assert!(entry.file.exists());

        let review = DraftReview::new(entry.clone(), &editor.file_loader(), writer)?;
        let id = editor.open(&path, Action::Replace)?;
        let doc = editor.document(id).unwrap();
        let changes = Transaction::change(doc.text(), [(0, 0, Some("local ".into()))].into_iter());
        editor.apply_document_changes(id, doc.version(), changes.changes())?;
        assert!(review.apply(editor, writer).is_err());
        assert_eq!(editor.document(id).unwrap().text(), "local external\n");
        assert_eq!(Draft::read(&entry.file)?.text, "recovered\n");
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn missing_file_transfers_only_into_dirty_buffer_and_flush_keeps_latest_edit(
    ) -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("new.txt");
        let (current, mut drafts, entry) = abandoned_draft(root.path(), &path)?;
        let mut app = test_app(root.path())?;
        let editor = &mut app.editor;
        let writer = &drafts.access.writer;
        let review = DraftReview::new(entry.clone(), &editor.file_loader(), writer)?;
        assert!(review.disk().is_none() && review.error().is_none());
        // Creating a file matching the loader's initial newline is still a conflict.
        fs::write(&path, "\n")?;
        assert!(review.apply(editor, writer).is_err());
        assert!(entry.file.exists());
        fs::remove_file(&path)?;
        review.apply(editor, writer)?;
        let doc = editor.document_by_path(&path).unwrap();
        assert!(doc.is_modified());
        assert_eq!(doc.text(), "recovered\n");
        assert!(!entry.file.exists());
        let id = doc.id();
        let checkpoint = checkpoint_path(&current.directory, id);
        assert_eq!(Draft::read(&checkpoint)?.text, "recovered\n");
        for edit in ["one ", "two "] {
            drafts.checkpoint(editor);
            let doc = editor.document(id).unwrap();
            let changes = Transaction::change(doc.text(), [(0, 0, Some(edit.into()))].into_iter());
            editor.apply_document_changes(id, doc.version(), changes.changes())?;
        }
        drafts.flush(editor).await?;
        assert_eq!(Draft::read(&checkpoint)?.text, "two one recovered\n");
        assert!(!path.exists());
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn stale_review_cannot_discard_live_disabled_or_replaced_draft() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("draft.txt");
        let (_current, drafts, entry) = abandoned_draft(root.path(), &path)?;
        let writer = &drafts.access.writer;
        let mut app = test_app(root.path())?;
        let review = DraftReview::new(entry.clone(), &app.editor.file_loader(), writer)?;
        let owner = Instance::try_claim(entry.file.parent().unwrap().to_owned())?.unwrap();
        assert!(review.discard(writer).is_err());
        assert!(review.apply(&mut app.editor, writer).is_err());
        drop(owner);
        drafts.access.choose(DraftPolicy::Skip)?;
        assert!(review.discard(writer).is_err());
        assert!(DraftEntry::list(writer).is_empty());
        drafts.access.choose(DraftPolicy::Allow)?;
        writer.policy().remember(false)?;
        assert!(review.apply(&mut app.editor, writer).is_err());
        assert!(review.discard(writer).is_err());
        assert!(entry.file.exists());
        writer.policy().remember(true)?;
        super::super::session::write_checkpoint(
            &entry.file,
            &Draft {
                path: path.into_os_string(),
                text: "replacement".into(),
                selection: None,
            },
        )?;
        assert!(review.discard(writer).is_err());
        assert_eq!(Draft::read(&entry.file)?.text, "replacement");
        let fresh = DraftEntry::list(writer).pop().unwrap();
        DraftReview::new(fresh, &app.editor.file_loader(), writer)?.discard(writer)?;
        assert!(!entry.file.exists());
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn workspace_escape_after_review_blocks_recovery_and_discard() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let external = tempfile::tempdir()?;
        let link = root.path().join("new.txt");
        let (_current, drafts, entry) = abandoned_draft(root.path(), &link)?;
        let writer = &drafts.access.writer;
        let mut app = test_app(root.path())?;
        let review = DraftReview::new(entry.clone(), &app.editor.file_loader(), writer)?;
        std::os::unix::fs::symlink(external.path().join("missing.txt"), &link)?;
        assert!(review.apply(&mut app.editor, writer).is_err());
        assert!(review.discard(writer).is_err());
        assert!(entry.file.exists());
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn flush_reports_failed_publication_and_retries_the_version() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let current = Instance::new(root.path())?;
        let mut drafts = Drafts::new(
            current.directory.clone(),
            root.path().canonicalize()?,
            root.path().join("policy.json"),
        );
        let mut app = test_app(root.path())?;
        let editor = &mut app.editor;
        let id = editor.open(&root.path().join("new.txt"), Action::Replace)?;
        let doc = editor.document(id).unwrap();
        let changes = Transaction::change(doc.text(), [(0, 0, Some("dirty".into()))].into_iter());
        editor.apply_document_changes(id, doc.version(), changes.changes())?;
        let checkpoint = checkpoint_path(&current.directory, id);
        fs::create_dir(&checkpoint)?;
        assert!(drafts.flush(editor).await.is_err());
        fs::remove_dir(&checkpoint)?;
        drafts.flush(editor).await?;
        assert_eq!(
            Draft::read(&checkpoint)?.text,
            editor.document(id).unwrap().text().to_string()
        );
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_newly_dirty_buffer_keeps_existing_drafts_at_capacity() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let mut app = test_app(root.path())?;
        let mut drafts = Drafts::new(
            root.path().to_owned(),
            root.path().canonicalize()?,
            root.path().join("policy.json"),
        );
        let editor = &mut app.editor;
        let first = editor.open(&root.path().join("first.txt"), Action::Replace)?;
        let edit = |editor: &mut Editor, id| -> anyhow::Result<()> {
            let doc = editor.document(id).unwrap();
            let changes =
                Transaction::change(doc.text(), [(0, 0, Some("draft".into()))].into_iter());
            editor.apply_document_changes(id, doc.version(), changes.changes())?;
            Ok(())
        };
        let mut last = first;
        for index in 0..MAX_DRAFTS {
            last = editor.open(&root.path().join(format!("{index}.txt")), Action::Replace)?;
            edit(editor, last)?;
        }
        drafts.checkpoint(editor);
        drafts.task.take().unwrap().await??;
        let last_file = checkpoint_path(root.path(), last);
        assert!(last_file.is_file());

        edit(editor, first)?;
        drafts.checkpoint(editor);
        if let Some(task) = drafts.task.take() {
            task.await??;
        }
        assert!(last_file.is_file());
        let first_file = checkpoint_path(root.path(), first);
        assert!(!first_file.exists());
        assert_eq!(draft_files(root.path()).count(), MAX_DRAFTS);

        assert!(editor.close_document(last, true).is_ok());
        drafts.checkpoint(editor);
        drafts.task.take().unwrap().await??;
        assert!(first_file.is_file());
        assert!(!last_file.exists());
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[test]
    fn a_save_expires_old_drafts_without_cancelling_a_newer_write() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let policy = WorkspacePolicy::new(root.path().join("policy.json"));
        let writer = DraftWriter::new(root.path().to_owned(), root.path().canonicalize()?, policy);
        writer.set_enabled(true);
        let id = DocumentId::default();
        let capture = |change, text| Capture {
            id,
            version: Version {
                change,
                path: root.path().join("notes.txt"),
            },
            text: Rope::from(text),
            selection: None,
        };
        let previous = capture(1, "saved");
        let next = capture(2, "still editing");
        let file = checkpoint_path(root.path(), id);
        assert!(writer.0.state.lock().unwrap().request(&previous));
        assert!(writer.write(capture(1, "saved"))?);
        assert!(writer.0.state.lock().unwrap().request(&next));

        writer.expire(id, Some(1))?;
        assert!(!file.exists());
        assert!(!writer.write(previous)?);
        assert!(writer.write(next)?);
        assert_eq!(Draft::read(&file)?.text, "still editing");

        writer.expire(id, Some(1))?;
        assert!(file.exists());
        writer.expire(id, None)?;
        assert!(!writer.write(capture(2, "still editing"))?);
        assert!(!file.exists());
        Ok(())
    }

    #[test]
    fn a_workspace_denial_stops_pending_writes_from_another_editor() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let instance = Instance::new(root.path())?;
        let workspace = root.path().canonicalize()?;
        let file = root.path().join("policy.json");
        let drafts = Drafts::new(instance.directory.clone(), workspace.clone(), file.clone());
        let writer = &drafts.access.writer;
        let other_editor_policy = WorkspacePolicy::new(file);
        let id = DocumentId::default();
        let capture = |change, text| Capture {
            id,
            version: Version {
                change,
                path: workspace.join("notes.txt"),
            },
            text: Rope::from(text),
            selection: None,
        };
        let original = capture(1, "before denial");
        assert!(writer.0.state.lock().unwrap().request(&original));
        assert!(writer.write(original)?);

        let pending = capture(2, "queued before denial");
        assert!(writer.0.state.lock().unwrap().request(&pending));
        other_editor_policy.remember(false)?;
        assert!(!writer.write(pending)?);
        let checkpoint = checkpoint_path(&instance.directory, id);
        assert_eq!(Draft::read(&checkpoint)?.text, "before denial");
        assert!(!drafts.access.enabled());
        assert!(!checkpoint.exists());

        other_editor_policy.remember(true)?;
        assert!(drafts.access.enabled());
        Ok(())
    }

    #[test]
    fn picker_skips_live_and_invalid_drafts() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let current = Instance::new(root.path())?;
        let previous = Instance::new(root.path())?;
        let policy = WorkspacePolicy::new(root.path().join("policy.json"));
        let writer = DraftWriter::new(
            current.directory.clone(),
            root.path().canonicalize()?,
            policy,
        );
        writer.set_enabled(true);
        let path = root.path().join("buffer.txt");
        let draft = Draft {
            path: path.clone().into_os_string(),
            text: "unsaved".into(),
            selection: None,
        };
        let file = previous.directory.join("draft-1.json");
        super::super::session::write_checkpoint(&file, &draft)?;
        assert!(DraftEntry::list(&writer).is_empty());

        fs::write(previous.directory.join("draft-2.json"), b"bad JSON")?;
        drop(previous);
        let candidates = DraftEntry::list(&writer);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].file, file);
        assert_eq!(candidates[0].path, path);
        Ok(())
    }
}
