//! Editor and presentation services for a host that owns input, drawing and the runtime.

mod layers;

use std::{num::NonZeroUsize, path::Path, sync::Arc};

use arc_swap::{access::Map, ArcSwap};
use futures_util::StreamExt;
use tokio::sync::mpsc::{self, UnboundedSender};
use ui_core::input::Event;
use view::{
    callbacks::CallbackOutcome,
    editor::{ConfigRequests, EditorEvent},
    graphics::Rect,
    handlers::Handlers,
    Editor,
};
use workspace::trust::{self, ImplicitTrustLevel, WorkspaceTrust};

use crate::{
    compositor::{Compositor, Context, InteractionState},
    config::{self, Config, ConfigEvent},
    handlers,
    job::{Callback, Jobs},
    keymap::{Keymaps, MappableCommand},
    ui::EditorView,
};

pub struct Headless {
    pub editor: Editor,
    pub compositor: Compositor,
    pub interaction: InteractionState,
    pub jobs: Jobs,
    pub config: Arc<ArcSwap<Config>>,
    pub(crate) updates: UnboundedSender<ConfigEvent>,
    _presentation_hooks: event::HookRegistration,
}

/// Apply a selected event to its originating application before waiting again.
#[must_use]
pub enum PendingEvent {
    Callback(Callback),
    Required(anyhow::Result<Option<Callback>>),
    Editor(EditorEvent),
}

impl Headless {
    /// Construct independent services without opening a document or consulting user settings.
    pub fn new(config: Config, area: Rect) -> Self {
        Self::with_file_watching(config, area, false)
    }

    /// Watch opened documents, including files outside the process workspace.
    /// External changes reload clean buffers and warn without discarding dirty edits.
    pub fn workspace(config: Config, area: Rect) -> Self {
        Self::with_file_watching(config, area, true)
    }

    /// Opt into bundled language definitions and native servers for this root only.
    /// The host owns consent: no user or project configuration or trust store is read.
    pub fn language_workspace(mut config: Config, area: Rect, root: &Path) -> anyhow::Result<Self> {
        let trust = WorkspaceTrust::language_session(root)?;
        let languages =
            language::loader::default_lang_loader(loader::syntax::Resources::new(Vec::new()));
        config.editor.lsp.enable = true;
        config.editor.lsp.code_lenses.enable = false;
        config.editor.lsp.inlay_hints.enable = false;
        config.editor.lsp.document_highlight.auto_trigger = false;
        config.editor.lsp.color_swatches.enable = false;
        config.editor.lsp.semantic_tokens.enable = false;
        config.editor.format.on_save = false;
        config.editor.format.on_type = false;
        config.editor.inline_completion.auto_trigger = false;
        config.editor.auto_info = false;
        Ok(Self::build(config, area, true, languages, trust))
    }

    fn with_file_watching(config: Config, area: Rect, enabled: bool) -> Self {
        let trust = WorkspaceTrust::new(
            trust::Config {
                level: ImplicitTrustLevel::None,
                prompt: false,
                ..Default::default()
            },
            Default::default(),
        );
        Self::build(config, area, enabled, language::Loader::default(), trust)
    }

    fn build(
        mut config: Config,
        area: Rect,
        enabled: bool,
        languages: language::Loader,
        trust: WorkspaceTrust,
    ) -> Self {
        config.editor.files.watch.enable = enabled;
        config.editor.files.watch.watch_vcs = false;
        config.editor.files.reload.enable = enabled;
        config.editor.files.reload.poll.enable = enabled;
        config.editor.files.reload.prompt_if_modified = false;
        config.editor.files.editor_config = false;
        let config = Arc::new(ArcSwap::from_pointee(config));
        let mut jobs = Jobs::new();
        // Interactive expansion must fail immediately, not wait for a terminal owner.
        jobs.interactive_requests.close();
        let mut handlers = Handlers::new(&config.load().editor, jobs.editor_callback_sender());
        handlers.watch_open_documents_only = true;
        // Commands cannot publish settings until a host opts into handling them.
        let (updates, _) = mpsc::unbounded_channel();
        handlers.config_requests = Some(ConfigRequests::new(|_| {
            anyhow::bail!("Embedded editor configuration is fixed")
        }));
        handlers::register_hooks(handlers.events());
        let editor = Editor::new(
            area,
            Arc::new(theme::Loader::new(
                loader::theme::Resources::new(Vec::new()),
            )),
            Arc::new(ArcSwap::from_pointee(languages)),
            Arc::new(Map::new(config.clone(), |c: &Config| &c.editor)),
            handlers,
            trust,
        );
        let mut compositor = Compositor::new(area);
        let presentation_hooks =
            handlers::bind_editor(&editor, jobs.sender(), compositor.prompt_sessions());
        let keys = Box::new(Map::new(config.clone(), |c: &Config| &c.keys));
        compositor.push(Box::new(EditorView::new(Keymaps::new(keys))));
        Self {
            editor,
            compositor,
            interaction: InteractionState::default(),
            jobs,
            config,
            updates,
            _presentation_hooks: presentation_hooks,
        }
    }

    /// Return whether the compositor consumed the host's input.
    pub fn dispatch(&mut self, event: &Event) -> bool {
        self.dispatch_input(|compositor, cx| {
            if let Event::Resize(width, height) = *event {
                compositor.resize(Rect::new(0, 0, width, height));
            }
            compositor.handle_event(event, cx)
        })
    }

    /// Receive proposed settings from commands such as :set and :toggle.
    /// The host owns approval and publication. Trust and configuration reload
    /// requests from the editor remain disabled.
    pub fn config_updates(&mut self) -> mpsc::UnboundedReceiver<ConfigEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.updates = tx;
        rx
    }

    /// Invoke an editor command directly, consuming any pending count and register
    /// unless overridden. Like key input, callbacks run before ready write barriers.
    pub fn execute(
        &mut self,
        command: &MappableCommand,
        count: Option<NonZeroUsize>,
        register: Option<char>,
    ) -> bool {
        self.dispatch_input(|compositor, cx| {
            let Some(view) = compositor.find::<EditorView>() else {
                return false;
            };
            let result = view.execute(cx, command, count, register);
            match result {
                crate::compositor::EventResult::Consumed(callback) => {
                    if let Some(callback) = callback {
                        callback(compositor, cx);
                    }
                    true
                }
                crate::compositor::EventResult::Ignored(_) => false,
            }
        })
    }

    fn dispatch_input(
        &mut self,
        input: impl FnOnce(&mut Compositor, &mut Context) -> bool,
    ) -> bool {
        if self.editor.should_close() {
            return false;
        }
        self.jobs.smooth_scroll.finish(&mut self.editor);
        let handled = self.handle_input(input);
        self.jobs.smooth_scroll.shown = None;
        self.run_ready_barriers();
        handled
    }

    fn handle_input<T>(&mut self, input: impl FnOnce(&mut Compositor, &mut Context) -> T) -> T {
        input(
            &mut self.compositor,
            &mut Context {
                config: config::Context {
                    current: &self.config.load(),
                    updates: &self.updates,
                },
                editor: &mut self.editor,
                interaction: &mut self.interaction,
                jobs: &mut self.jobs,
                scroll: None,
                image_picker: None,
                is_cursor_owner: false,
            },
        )
    }

    /// Cancellation-safe selection for use alongside the host's input stream. Do not
    /// run callbacks or dispatch protocol messages inside the cancellable wait.
    pub async fn wait(&mut self) -> PendingEvent {
        tokio::select! {
            Some(callback) = self.jobs.callbacks.recv() => PendingEvent::Callback(callback),
            Some(result) = self.jobs.wait_futures.next() => PendingEvent::Required(result),
            event = self.editor.wait_event() => PendingEvent::Editor(event),
            _ = self.compositor.wait_for_auxiliary_frame() => PendingEvent::Editor(EditorEvent::Redraw),
        }
    }

    /// Finish one selected event, returning whether the host should redraw.
    pub async fn apply(&mut self, event: PendingEvent) -> bool {
        let redraw = match event {
            PendingEvent::Callback(callback) => self.apply_callback(Ok(Some(callback))),
            PendingEvent::Required(result) => {
                let redraw = self.apply_callback(result);
                // Even a job with no callback can release a deferred view change.
                redraw || self.jobs.wait_futures.is_empty()
            }
            PendingEvent::Editor(event) => self.apply_editor_event(event).await,
        };
        self.run_ready_barriers();
        redraw
    }

    fn run_ready_barriers(&mut self) {
        if self.jobs.wait_futures.is_empty() {
            self.editor.run_after_writes();
        }
    }

    fn apply_callback(&mut self, result: anyhow::Result<Option<Callback>>) -> bool {
        self.jobs.handle_callback(
            config::Context {
                current: &self.config.load(),
                updates: &self.updates,
            },
            &mut self.editor,
            &mut self.interaction,
            &mut self.compositor,
            result,
        ) != CallbackOutcome::None
    }

    async fn apply_editor_event(&mut self, event: EditorEvent) -> bool {
        match event {
            EditorEvent::DocumentSaved(Ok(write)) => self.editor.complete_document_write(&write),
            EditorEvent::DocumentSaved(Err(error)) => self.editor.set_error(|| error.to_string()),
            EditorEvent::WorkspaceTrust(request) => {
                view::features::workspace_trust::dismiss_request(&mut self.editor, &request);
            }
            EditorEvent::WorkspaceEditConfirmation(request) => {
                if self
                    .editor
                    .workspace_trust
                    .language_session_root()
                    .is_some()
                {
                    request.resolve(&mut self.editor, false);
                } else {
                    handlers::workspace_edit::prompt(
                        &mut self.editor,
                        &mut self.compositor,
                        request,
                    );
                }
            }
            EditorEvent::ReloadConfirmation(request) => {
                handlers::auto_reload::prompt_reload_modified(&mut self.compositor, request);
            }
            EditorEvent::Completion(update) => {
                handlers::completion::apply_update(&mut self.editor, &mut self.compositor, update);
            }
            EditorEvent::Navigation(update) => handlers::navigation::show(
                &mut self.editor,
                &mut self.compositor,
                &mut self.jobs,
                update,
            ),
            EditorEvent::Hover(update) => {
                handlers::hover::show(&mut self.editor, &mut self.compositor, update);
            }
            EditorEvent::BlameDetails(update) => crate::ui::blame::show(
                &mut self.editor,
                &mut self.compositor,
                update,
                &self.config.load(),
            ),
            EditorEvent::SignatureHelp(update) => handlers::signature_help::show_signature_help(
                &mut self.editor,
                &mut self.compositor,
                update,
            ),
            EditorEvent::ConfigEvent(_) => return false,
            EditorEvent::LanguageServerMessage((id, call)) => {
                self.handle_language_server_message(call, id).await;
            }
            EditorEvent::DebuggerEvent((id, payload)) => {
                return self.editor.handle_debugger_event(id, payload).await;
            }
            EditorEvent::Redraw => self.editor.begin_frame(),
            EditorEvent::IdleTimer => {
                self.editor.clear_idle_timer();
                return !self.editor.should_close()
                    && self.handle_input(|compositor, cx| {
                        compositor.handle_event(&Event::IdleTimeout, cx)
                    });
            }
        }
        true
    }

    /// Continue servicing reverse requests and follow-up callbacks until all
    /// accepted writes and required jobs finish, even if individual steps fail.
    pub async fn close(&mut self) -> Vec<anyhow::Error> {
        let mut errors = Vec::new();
        self.editor.stop_file_watching();
        self.editor.cancel_after_writes();
        while !self.jobs.wait_futures.is_empty()
            || self.editor.has_pending_writes()
            || !self.jobs.callbacks.is_empty()
        {
            let result = match self.wait().await {
                PendingEvent::Callback(callback) => Ok(Some(callback)),
                PendingEvent::Required(result) => result,
                PendingEvent::Editor(EditorEvent::DocumentSaved(Err(error))) => {
                    errors.push(error);
                    continue;
                }
                PendingEvent::Editor(EditorEvent::WorkspaceEditConfirmation(request)) => {
                    request.resolve(&mut self.editor, false);
                    continue;
                }
                PendingEvent::Editor(event) => {
                    self.apply_editor_event(event).await;
                    continue;
                }
            };
            if let Err(error) = self.jobs.try_handle_callback(
                config::Context {
                    current: &self.config.load(),
                    updates: &self.updates,
                },
                &mut self.editor,
                &mut self.interaction,
                &mut self.compositor,
                result,
            ) {
                errors.push(error);
            }
        }
        self.editor.close_language_servers(None).await;
        errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::Job;
    use editor_core::Rope;
    use futures_util::FutureExt;
    use view::editor::Action;

    fn application() -> Headless {
        let mut config = Config::default();
        config.editor.lsp.enable = false;
        Headless::new(config, Rect::new(0, 0, 80, 24))
    }

    #[tokio::test]
    async fn direct_insert_commands_repeat_and_commit_as_one_edit() {
        let mut app = application();
        let id = app
            .editor
            .new_file_from_rope(Rope::from("base\n"), Action::VerticalSplit);
        assert!(app.execute(&MappableCommand::insert_mode, None, None));
        app.dispatch(&Event::Key(crate::key!('x')));
        app.dispatch(&Event::Key(crate::key!('y')));
        app.execute(&MappableCommand::delete_char_backward, None, None);
        app.execute(&MappableCommand::normal_mode, None, None);
        assert_eq!(app.editor.document(id).unwrap().text(), "xbase\n");
        app.dispatch(&Event::Key(crate::key!('.')));
        assert_eq!(app.editor.document(id).unwrap().text(), "xxbase\n");
        assert_eq!(app.editor.mode(), view::document::Mode::Normal);
        app.execute(&MappableCommand::undo, None, None);
        assert_eq!(app.editor.document(id).unwrap().text(), "xbase\n");
    }

    #[tokio::test]
    async fn direct_commands_apply_callbacks_and_consume_count_and_register() {
        let mut app = application();
        let id = app
            .editor
            .new_file_from_rope(Rope::from("abc\n"), Action::VerticalSplit);
        app.execute(&MappableCommand::yank, None, Some('q'));
        app.execute(
            &MappableCommand::move_char_right,
            NonZeroUsize::new(2),
            None,
        );
        app.execute(&MappableCommand::select_register, None, None);
        app.dispatch(&Event::Key(crate::key!('q')));
        assert_eq!(app.interaction.selected_register, Some('q'));
        app.execute(&MappableCommand::paste_before, NonZeroUsize::new(2), None);
        assert_eq!(app.editor.document(id).unwrap().text(), "abaac\n");
        assert_eq!(app.interaction.selected_register, None);
        app.execute(&"@ix<esc>".parse().unwrap(), None, None);
        assert!(app
            .editor
            .document(id)
            .unwrap()
            .text()
            .chars()
            .any(|ch| ch == 'x'));
        assert!(app.interaction.macro_replaying.is_empty());
    }

    #[tokio::test]
    async fn language_workspace_refuses_external_server_launch_and_restart() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path().join("project");
        std::fs::create_dir_all(root.join(".mitos"))?;
        std::fs::write(root.join(".mitos/languages.toml"), "invalid [toml")?;
        let outside = directory.path().join("other.c");
        std::fs::write(&outside, "int main(void) {}\n")?;
        let mut app =
            Headless::language_workspace(Config::default(), Rect::new(0, 0, 80, 24), &root)?;
        let id = app.editor.open(&outside, Action::VerticalSplit)?;
        let doc = app.editor.document(id).unwrap();
        assert_eq!(doc.language_name(), Some("c"));
        assert!(!doc.has_attached_language_servers());
        let error = app
            .editor
            .restart_language_servers(id, &["clangd"])
            .unwrap_err();
        assert!(error.to_string().contains("outside the language workspace"));
        assert!(app.editor.language_servers().next().is_none());
        assert!(app.close().await.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn workspace_reloads_clean_files_and_preserves_dirty_edits() -> anyhow::Result<()> {
        use std::{fs, time::Duration};
        use view::file_watcher::{CanonicalPathBuf, Event, EventType, Events};

        let dir = tempfile::tempdir()?;
        let path = dir.path().canonicalize()?.join(".hidden.txt");
        fs::write(&path, "initial\n")?;
        let mut config = Config::default();
        config.editor.lsp.enable = false;
        let mut app = Headless::workspace(config, Rect::new(0, 0, 80, 24));
        let id = app.editor.open(&path, Action::VerticalSplit)?;
        let events = Events::from(vec![Event {
            path: CanonicalPathBuf::assert_canonicalized(&path),
            ty: EventType::Modified,
        }]);
        let change = |editor: &mut Editor, text: &str| -> anyhow::Result<()> {
            let saved = editor.document(id).unwrap().last_saved_time();
            fs::write(&path, text)?;
            fs::File::options()
                .write(true)
                .open(&path)?
                .set_modified(saved + Duration::from_secs(10))?;
            editor.handle_file_events(&events);
            Ok(())
        };
        change(&mut app.editor, "updated\n")?;
        let doc = app.editor.document(id).unwrap();
        assert_eq!(doc.text(), "updated\n");
        assert!(!doc.is_modified());
        let saved = doc.last_saved_time();

        let (view, doc) = view::current!(app.editor);
        let edit = editor_core::Transaction::change(
            doc.text(),
            std::iter::once((0, 0, Some("local ".into()))),
        );
        view::editing::apply(doc, &edit, view.id).unwrap();
        doc.commit_changes();
        view.sync_changes(doc);
        change(&mut app.editor, "external\n")?;
        let doc = app.editor.document(id).unwrap();
        assert_eq!(doc.text(), "local updated\n");
        assert!(doc.is_modified());
        assert_eq!(doc.last_saved_time(), saved);
        let (message, severity) = app.editor.get_status().unwrap();
        assert_eq!(*severity, diagnostics::Severity::Warning);
        assert!(message.contains("changed externally"));
        assert!(view::features::auto_reload::next_reload_request(&mut app.editor).is_none());
        assert_eq!(fs::read_to_string(&path)?, "external\n");

        let deletion = Events::from(vec![Event {
            path: CanonicalPathBuf::assert_canonicalized(&path),
            ty: EventType::Delete,
        }]);
        fs::remove_file(&path)?;
        app.editor.handle_file_events(&deletion);
        assert_eq!(app.editor.document(id).unwrap().text(), "local updated\n");
        assert!(app.editor.get_status().unwrap().0.contains("deleted"));
        assert!(app.close().await.is_empty());
        assert!(!app.editor.file_watcher.is_watching(&path));
        assert!(!path.exists());
        Ok(())
    }

    #[tokio::test]
    async fn selected_callback_waits_for_apply_and_idle_is_one_shot() {
        let mut app = application();
        app.editor.clear_idle_timer();
        app.editor.begin_frame();
        assert!(app.wait().now_or_never().is_none());
        app.editor.redraw().request();
        let redraw = app.wait().await;
        assert!(matches!(redraw, PendingEvent::Editor(EditorEvent::Redraw)));
        assert!(app.apply(redraw).await);
        assert!(app.wait().now_or_never().is_none());
        app.jobs
            .sender()
            .send(|_, cx| cx.editor.exit_code = 7)
            .await;
        let event = app.wait().await;
        assert_eq!(app.editor.exit_code, 0);
        assert!(app.apply(event).await);
        assert_eq!(app.editor.exit_code, 7);
        app.editor
            .idle_timer
            .as_mut()
            .reset(tokio::time::Instant::now());
        let idle = app.wait().await;
        assert!(matches!(idle, PendingEvent::Editor(EditorEvent::IdleTimer)));
        app.apply(idle).await;
        assert!(app.wait().now_or_never().is_none());
    }

    #[tokio::test]
    async fn required_jobs_release_or_cancel_deferred_actions() -> anyhow::Result<()> {
        let mut app = application();
        app.jobs
            .add(Job::new(async { Ok(()) }).wait_before_exiting());
        app.jobs.after_writes(
            &mut app.editor,
            Box::new(|editor| {
                editor.exit_code = 1;
                Ok(())
            }),
        )?;
        while !app.jobs.wait_futures.is_empty() {
            let event = app.wait().await;
            assert_eq!(app.editor.exit_code, 0);
            app.apply(event).await;
        }
        assert_eq!(app.editor.exit_code, 1);
        app.jobs
            .add(Job::new(async { anyhow::bail!("save failed") }).wait_before_exiting());
        app.jobs.after_writes(
            &mut app.editor,
            Box::new(|editor| {
                editor.exit_code = 2;
                Ok(())
            }),
        )?;
        while !app.jobs.wait_futures.is_empty() {
            let event = app.wait().await;
            app.apply(event).await;
        }
        assert!(app.editor.is_err());
        assert_eq!(app.editor.exit_code, 1);
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_drains_followup_jobs_and_writes_across_documents() -> anyhow::Result<()> {
        let mut app = application();
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("first.txt");
        let second = dir.path().join("second.txt");
        let a = app
            .editor
            .new_file_from_rope(Rope::from("first\n"), Action::VerticalSplit);
        let b = app
            .editor
            .new_file_from_rope(Rope::from("second\n"), Action::HorizontalSplit);
        app.editor.save(a, Some(first.clone()), false)?;
        let target = second.clone();
        app.jobs
            .sender()
            .send(move |_, cx| {
                cx.jobs.add(
                    Job::with_callback(async move {
                        Ok(Callback::Ui(Box::new(move |_, cx| {
                            cx.editor.save(b, Some(target), false)?;
                            anyhow::bail!("follow-up failed")
                        })))
                    })
                    .wait_before_exiting(),
                );
            })
            .await;
        app.jobs
            .add(Job::new(async { anyhow::bail!("job failed") }).wait_before_exiting());
        let mut errors: Vec<_> = app
            .close()
            .await
            .into_iter()
            .map(|e| e.to_string())
            .collect();
        errors.sort();
        assert_eq!(errors, ["follow-up failed", "job failed"]);
        assert_eq!(std::fs::read_to_string(&first)?, "first\n");
        assert_eq!(std::fs::read_to_string(&second)?, "second\n");
        assert_eq!(
            app.editor.document(a).unwrap().path(),
            Some(first.as_path())
        );
        assert_eq!(
            app.editor.document(b).unwrap().path(),
            Some(second.as_path())
        );
        Ok(())
    }
}
