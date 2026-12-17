//! Workspace persistence for hosts that drive the editor's event loop themselves.

use super::{
    recovery::{Instance, Recovery},
    session::{Session, SessionHook, SessionStore},
};
use std::path::Path;
use view::Editor;

pub use super::drafts::{DraftEntry, DraftPolicy, DraftReview};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restore {
    /// Resume the interrupted workspace, falling back to the saved session.
    Checkpoint,
    /// Use the saved session and discard the interrupted layout, not its drafts.
    Saved,
    /// Use the saved session without dismissing the interrupted layout.
    Later,
}

/// Owns a live recovery instance and, during startup, the exclusive claim on
/// the checkpoint being offered. Keep this alive until pending writes drain.
pub struct Persistence {
    session: SessionStore,
    hook: Option<SessionHook>,
    previous: Option<(Instance, Session)>,
    startup: bool,
    recovery: Recovery,
    drafts: Option<super::DraftAccess>,
}

impl Persistence {
    /// Pass `layout = false` for explicit file launches. Draft policy and
    /// recovery remain independent of workspace layout restoration.
    pub fn new(
        editor: &Editor,
        state: &Path,
        root: &Path,
        layout: bool,
        drafts: bool,
    ) -> anyhow::Result<Self> {
        let session = SessionStore::new(state, root)?;
        let mut recovery = Recovery::new(&session, layout, drafts)?;
        let drafts = recovery.bind_drafts(editor);
        let previous = if layout { recovery.latest() } else { None };
        // Editor::quit tears down all panes before finish(). Don't install the
        // exit hook while the recovery prompt still owns the startup scratch.
        let hook = (layout && previous.is_none()).then(|| {
            session
                .clone()
                .bind_with_checkpoint(editor, Some(recovery.store.clone()))
        });
        Ok(Self {
            session,
            hook,
            previous,
            startup: layout,
            recovery,
            drafts,
        })
    }

    pub(super) fn drafts(&self) -> Option<&super::DraftAccess> {
        self.drafts.as_ref()
    }

    pub fn has_checkpoint(&self) -> bool {
        self.previous.is_some()
    }

    /// Call once, after removing the startup scratch pane. Returns whether
    /// the session provided a view; otherwise the host supplies its welcome view.
    pub fn restore(&mut self, editor: &mut Editor, choice: Restore) -> anyhow::Result<bool> {
        if !std::mem::take(&mut self.startup) {
            return Ok(false);
        }
        let previous = self.previous.take();
        if editor.tree.views().next().is_some() {
            // The host already opened a view. Treat this as an explicit launch
            // rather than allowing it to replace the workspace on shutdown.
            self.hook = None;
            self.recovery.disable_layout();
            return Ok(false);
        }
        let Some((instance, snapshot)) = previous else {
            return Ok(self.session.restore(editor));
        };
        self.hook = Some(
            self.session
                .clone()
                .bind_with_checkpoint(editor, Some(self.recovery.store.clone())),
        );
        if choice == Restore::Checkpoint && self.session.open_files(editor, snapshot) {
            // Never surrender the last usable checkpoint on a failed handoff.
            if self.recovery.save_layout(editor)? {
                instance.discard_layout()?;
            }
            return Ok(true);
        }
        if choice == Restore::Saved {
            let loaded = self.session.load()?;
            let restored = loaded.is_some_and(|session| self.session.open_files(editor, session));
            instance.discard_layout()?;
            return Ok(restored);
        }
        Ok(self.session.restore(editor))
    }

    /// Cancellation-safe timer for a host select loop. Capture only after the
    /// timer branch wins, outside the select's mutable borrow.
    pub async fn tick(&mut self) {
        self.recovery.timer.tick().await;
    }

    pub fn checkpoint(&mut self, editor: &Editor) {
        if !self.has_checkpoint() {
            self.recovery.checkpoint(editor);
        }
    }

    /// Call after draining writes. An interrupted host leaves recovery data
    /// rather than replacing the last clean workspace with a dirty session.
    pub async fn finish(self, editor: &Editor, keep_drafts: bool) -> anyhow::Result<()> {
        drop(self.previous);
        let live = editor.tree.views().next().is_some();
        let failed = self.hook.as_ref().is_some_and(SessionHook::save_failed);
        let save = if failed {
            Err(anyhow::anyhow!("Could not save workspace on editor exit"))
        } else if !keep_drafts
            && live
            && let Some(hook) = &self.hook
        {
            self.session
                .save(editor, hook.initial_quicklist, Some(&self.recovery.store))
        } else {
            Ok(())
        };
        if keep_drafts {
            self.recovery
                .interrupt(editor, live && self.hook.is_some())
                .await?;
        } else {
            self.recovery.quit(save.is_err()).await;
        }
        save
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::TestApplication;
    use std::fs;
    use view::editor::Action;

    fn start(root: &Path, layout: bool) -> anyhow::Result<(TestApplication, Persistence)> {
        let mut config = crate::config::Config::default();
        config.editor.lsp.enable = false;
        config.editor.files.watch.enable = false;
        config.editor.files.reload.poll.enable = false;
        let mut app = TestApplication::new(
            crate::args::Args::default(),
            config,
            language::syntax::Loader::new(
                toml::from_str("language = []")?,
                loader::syntax::Resources::default(),
            )?,
            workspace::WorkspaceTrust::fully_trusted(root.join("trust")),
        )?;
        let persistence = Persistence::new(&app.editor, &root.join("state"), root, layout, false)?;
        app.editor.close(app.editor.tree.focus());
        Ok((app, persistence))
    }

    #[tokio::test]
    async fn clean_layout_survives_explicit_file_and_empty_launches() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let root = stdx::path::canonicalize(directory.path().canonicalize()?);
        let saved = root.join("saved.txt");
        let explicit = root.join("explicit.txt");
        fs::write(&saved, "saved")?;
        fs::write(&explicit, "explicit")?;
        let (mut app, persistence) = start(&root, true)?;
        app.editor.open(&saved, Action::VerticalSplit)?;
        app.editor.open(&saved, Action::HorizontalSplit)?;
        app.editor.quit();
        persistence.finish(&app.editor, false).await?;

        for layout in [false, true] {
            let (mut app, mut persistence) = start(&root, layout)?;
            app.editor.open(&explicit, Action::VerticalSplit)?;
            assert!(!persistence.restore(&mut app.editor, Restore::Saved)?);
            assert!(app.editor.document_by_path(&saved).is_none());
            persistence.checkpoint(&app.editor);
            persistence.finish(&app.editor, false).await?;
        }

        let (mut app, persistence) = start(&root, true)?;
        app.editor.new_file_welcome();
        persistence.finish(&app.editor, false).await?;
        let (mut app, mut persistence) = start(&root, true)?;
        assert!(!persistence.has_checkpoint());
        assert!(persistence.restore(&mut app.editor, Restore::Saved)?);
        assert_eq!(doc!(app.editor).path(), Some(saved.as_path()));
        assert_eq!(app.editor.tree.views().count(), 2);
        persistence.finish(&app.editor, false).await
    }

    #[tokio::test]
    async fn pending_and_deferred_choices_leave_checkpoint_and_drafts_available(
    ) -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let root = stdx::path::canonicalize(directory.path().canonicalize()?);
        let saved = root.join("saved.txt");
        let interrupted = root.join("interrupted.txt");
        for (path, keep) in [(&saved, false), (&interrupted, true)] {
            fs::write(path, "text")?;
            let (mut app, persistence) = start(&root, true)?;
            app.editor.open(path, Action::VerticalSplit)?;
            persistence.finish(&app.editor, keep).await?;
        }

        let (mut app, pending) = start(&root, true)?;
        let instance = &pending.previous.as_ref().unwrap().0;
        let draft = instance.directory.join("draft-1.json");
        fs::write(&draft, "retained")?;
        let (other, competitor) = start(&root, true)?;
        assert!(!competitor.has_checkpoint());
        competitor.finish(&other.editor, false).await?;
        app.editor.new_file_welcome();
        app.editor.quit();
        pending.finish(&app.editor, false).await?;

        for choice in [Restore::Later, Restore::Saved] {
            let (mut app, mut persistence) = start(&root, true)?;
            assert!(persistence.has_checkpoint());
            assert!(persistence.restore(&mut app.editor, choice)?);
            assert_eq!(doc!(app.editor).path(), Some(saved.as_path()));
            persistence.finish(&app.editor, false).await?;
        }
        let (app, persistence) = start(&root, true)?;
        assert!(!persistence.has_checkpoint());
        assert_eq!(fs::read_to_string(draft)?, "retained");
        persistence.finish(&app.editor, false).await
    }

    #[tokio::test]
    async fn failed_save_and_interrupted_handoff_retain_recoverable_layout() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let root = stdx::path::canonicalize(directory.path().canonicalize()?);
        let path = root.join("notes.txt");
        fs::write(&path, "notes")?;
        let (mut app, persistence) = start(&root, true)?;
        app.editor.open(&path, Action::VerticalSplit)?;
        let destination = persistence
            .session
            .recovery_directory()
            .with_extension("json");
        fs::create_dir(&destination)?;
        app.editor.quit();
        assert!(persistence.finish(&app.editor, false).await.is_err());
        fs::remove_dir(destination)?;

        let (mut app, mut persistence) = start(&root, true)?;
        assert!(persistence.has_checkpoint());
        let blocked = persistence
            .recovery
            .store
            .recovery_directory()
            .with_extension("json");
        fs::create_dir(&blocked)?;
        assert!(persistence
            .restore(&mut app.editor, Restore::Checkpoint)
            .is_err());
        fs::remove_dir(blocked)?;
        drop(persistence);

        let (mut app, mut persistence) = start(&root, true)?;
        assert!(persistence.restore(&mut app.editor, Restore::Checkpoint)?);
        assert_eq!(doc!(app.editor).path(), Some(path.as_path()));
        // Another interruption must leave the replacement, not the old claim.
        drop(persistence);
        let (mut app, mut persistence) = start(&root, true)?;
        assert!(persistence.has_checkpoint());
        assert!(persistence.restore(&mut app.editor, Restore::Checkpoint)?);
        persistence.finish(&app.editor, false).await?;
        let (app, persistence) = start(&root, true)?;
        assert!(!persistence.has_checkpoint());
        persistence.finish(&app.editor, false).await
    }
}
