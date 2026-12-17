use std::{
    borrow::Cow,
    collections::HashSet,
    fmt,
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
};

use editor_core::Uri;
use language_config::LanguageServerFeature;
use lsp_client::{
    lsp::{self, CodeActionKind, CodeActionOrCommand, CodeActionTriggerKind},
    util::range_to_lsp_range,
    LanguageServerId,
};

use crate::features::diagnostics::diagnostic_to_lsp_diagnostic;
use crate::{Document, DocumentId, Editor};

/// A titled action against the editor, shown in the code action menu.
///
/// LSP code actions are converted into `Action`s, but the type is provider-agnostic: internal
/// features (for example the spell checker) produce `Action`s the same way, so they appear in the
/// same menu without the menu knowing where they came from.
pub struct Action {
    title: Cow<'static, str>,
    tooltip: Option<String>,
    llm_generated: bool,
    /// Sort key; higher priority actions are shown first. See `lsp_code_action_priority`.
    pub priority: u8,
    // A lazy secondary-only action must not acquire a command on resolve.
    pub(crate) primary: bool,
    pub(crate) kind: ActionKind,
}

type Run = Box<dyn Fn(&mut Editor) -> anyhow::Result<()> + Send + Sync>;

pub(crate) enum ActionKind {
    Custom(Box<dyn Fn(&mut Editor) + Send + Sync>),
    Local(Run),
    Persistent(Run),
    Command(LspActionContext, LanguageServerId, lsp::Command),
    Lsp(LspActionContext, LanguageServerId, Vec<lsp::CodeAction>),
}

/// A reviewing frontend must see commands and workspace edits before accepting them.
/// Never expose opaque custom callbacks as safe local actions.
pub enum ReviewAction {
    Local(Run),
    Persistent(Run),
    Command(LanguageServerId, lsp::Command),
    Lsp {
        server: LanguageServerId,
        items: Vec<lsp::CodeAction>,
        primary: bool,
    },
}

impl fmt::Debug for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Action")
            .field("title", &self.title)
            .field("priority", &self.priority)
            .finish_non_exhaustive()
    }
}

impl Action {
    pub fn new<T: Into<Cow<'static, str>>, F: Fn(&mut Editor) + Send + Sync + 'static>(
        title: T,
        priority: u8,
        action: F,
    ) -> Self {
        Self {
            title: title.into(),
            tooltip: None,
            llm_generated: false,
            priority,
            primary: true,
            kind: ActionKind::Custom(Box::new(action)),
        }
    }

    /// Only for synchronous in-memory operations, never commands or persistent writes.
    pub(crate) fn local(
        title: impl Into<Cow<'static, str>>,
        priority: u8,
        action: impl Fn(&mut Editor) -> anyhow::Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            title: title.into(),
            tooltip: None,
            llm_generated: false,
            priority,
            primary: true,
            kind: ActionKind::Local(Box::new(action)),
        }
    }

    pub(crate) fn persistent(
        title: String,
        priority: u8,
        action: impl Fn(&mut Editor) -> anyhow::Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            title: title.into(),
            tooltip: None,
            llm_generated: false,
            priority,
            primary: true,
            kind: ActionKind::Persistent(Box::new(action)),
        }
    }

    pub fn into_review(self) -> Option<ReviewAction> {
        Some(match self.kind {
            ActionKind::Local(run) => ReviewAction::Local(run),
            ActionKind::Persistent(run) => ReviewAction::Persistent(run),
            ActionKind::Command(_, id, command) => ReviewAction::Command(id, command),
            ActionKind::Lsp(_, server, items) => ReviewAction::Lsp {
                server,
                items,
                primary: self.primary,
            },
            ActionKind::Custom(_) => return None,
        })
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    pub fn tooltip(&self) -> Option<&str> {
        self.tooltip.as_deref()
    }

    pub fn is_llm_generated(&self) -> bool {
        self.llm_generated
    }

    pub fn execute(&self, editor: &mut Editor) {
        match &self.kind {
            ActionKind::Custom(run) => run(editor),
            ActionKind::Command(context, id, command) => {
                if context.is_current(editor, *id) {
                    editor.execute_lsp_command(command.clone(), *id);
                } else {
                    editor.set_error(|| "Code action is no longer current");
                }
            }
            ActionKind::Local(run) | ActionKind::Persistent(run) => {
                if let Err(error) = run(editor) {
                    editor.set_error(|| error.to_string());
                }
            }
            ActionKind::Lsp(context, server_id, actions) => {
                if !context.is_current(editor, *server_id) {
                    editor.set_error(|| "Code action is no longer current");
                    return;
                }
                if let [action] = actions.as_slice() {
                    execute_single(editor, context, *server_id, action, self.primary);
                } else {
                    execute_batch(editor, context, *server_id, actions);
                }
            }
        }
    }

    /// Resolve all occurrences against the same snapshot before applying any edits.
    pub(crate) fn lsp_batch(
        context: LspActionContext,
        server_id: LanguageServerId,
        actions: Vec<lsp::CodeAction>,
    ) -> Self {
        if actions.len() == 1 {
            return Self::lsp(
                context,
                server_id,
                CodeActionOrCommand::CodeAction(actions.into_iter().next().unwrap()),
            );
        }
        let title = actions[0].title.clone();
        let llm_generated = actions.iter().any(is_llm_generated);
        let priority = actions
            .iter()
            .map(|a| lsp_code_action_priority(&CodeActionOrCommand::CodeAction(a.clone())))
            .max()
            .unwrap();
        Self {
            title: title.into(),
            tooltip: None,
            llm_generated,
            priority,
            primary: false,
            kind: ActionKind::Lsp(context, server_id, actions),
        }
    }

    /// Builds an action bound to the document snapshot used to request it.
    pub fn lsp(
        context: LspActionContext,
        server_id: LanguageServerId,
        action: lsp::CodeActionOrCommand,
    ) -> Self {
        let title = match &action {
            lsp::CodeActionOrCommand::CodeAction(action) => action.title.clone(),
            lsp::CodeActionOrCommand::Command(command) => command.title.clone(),
        };
        let priority = lsp_code_action_priority(&action);
        let (tooltip, llm_generated) = match &action {
            CodeActionOrCommand::Command(command) => (command.tooltip.clone(), false),
            CodeActionOrCommand::CodeAction(action) => (
                action
                    .command
                    .as_ref()
                    .and_then(|command| command.tooltip.clone()),
                is_llm_generated(action),
            ),
        };

        match action {
            CodeActionOrCommand::Command(command) => Self {
                title: title.into(),
                tooltip,
                llm_generated,
                priority,
                primary: true,
                kind: ActionKind::Command(context, server_id, command),
            },
            CodeActionOrCommand::CodeAction(action) => Self {
                title: title.into(),
                tooltip,
                llm_generated,
                priority,
                primary: true,
                kind: ActionKind::Lsp(context, server_id, vec![action]),
            },
        }
    }
}

fn execute_single(
    editor: &mut Editor,
    context: &LspActionContext,
    server_id: LanguageServerId,
    action: &lsp::CodeAction,
    primary: bool,
) {
    if action.disabled.is_some() {
        return;
    }
    let server = editor.language_server_by_id(server_id).unwrap();
    let resolve = (action.edit.is_none() || action.command.is_none())
        .then(|| server.resolve_code_action(action))
        .flatten();
    let context = context.clone();
    let Some(resolve) = resolve else {
        apply_lsp_action(editor, server_id, action, context);
        return;
    };
    let callbacks = editor.handlers.callbacks.clone();
    tokio::spawn(async move {
        let result = resolve.await;
        callbacks
            .send(move |editor| {
                if !context.is_current(editor, server_id) {
                    editor.set_error(|| "Code action is no longer current");
                    return;
                }
                match result {
                    Ok(action) if !primary && action.command.is_some() => {
                        editor.set_error(|| "Commands require the primary selection");
                    }
                    Ok(action) => apply_lsp_action(editor, server_id, &action, context),
                    Err(err) => {
                        editor.set_error(|| format!("Failed to resolve code action: {err}"))
                    }
                }
            })
            .await;
    });
}

pub(crate) fn resolve_actions(
    server: &lsp_client::Client,
    actions: &[lsp::CodeAction],
) -> impl Future<Output = Result<Vec<lsp::CodeAction>, lsp_client::Error>> + use<> {
    use futures_util::future::{ready, try_join_all, Either};

    try_join_all(actions.iter().map(|action| {
        match (action.edit.is_none() || action.command.is_none())
            .then(|| server.resolve_code_action(action))
            .flatten()
        {
            Some(resolve) => Either::Left(resolve),
            None => Either::Right(ready(Ok(action.clone()))),
        }
    }))
}

fn execute_batch(
    editor: &mut Editor,
    context: &LspActionContext,
    server_id: LanguageServerId,
    actions: &[lsp::CodeAction],
) {
    let server = editor.language_server_by_id(server_id).unwrap();
    let requests = resolve_actions(server, actions);
    let callbacks = editor.handlers.callbacks.clone();
    let context = context.clone();
    tokio::spawn(async move {
        let result = requests.await;
        callbacks
            .send(move |editor| {
                if !context.is_current(editor, server_id) {
                    editor.set_error(|| "Code action is no longer current");
                    return;
                }
                let result = result.map_err(anyhow::Error::from).and_then(|actions| {
                    let mut edits = Vec::new();
                    for action in actions {
                        anyhow::ensure!(
                            action.disabled.is_none(),
                            "Code action is no longer available"
                        );
                        anyhow::ensure!(
                            action.command.is_none(),
                            "Command-based code actions cannot be applied across selections"
                        );
                        if let Some(edit) = action.edit {
                            edits.push(edit);
                        }
                    }
                    Ok(edits)
                });
                match result {
                    Ok(edits) => editor.request_code_action_edits(
                        server_id,
                        edits,
                        Some(context),
                        |editor, result| {
                            if let Err(error) = result {
                                editor
                                    .set_error(|| format!("Failed to apply code actions: {error}"));
                            }
                        },
                    ),
                    Err(error) => {
                        editor.set_error(|| format!("Failed to apply code actions: {error}"))
                    }
                }
            })
            .await;
    });
}

fn is_llm_generated(action: &lsp::CodeAction) -> bool {
    action
        .tags
        .as_ref()
        .is_some_and(|tags| tags.contains(&lsp::CodeActionTag::LLM_GENERATED))
}

/// The originating document snapshot, captured before requesting LSP code actions.
///
/// Focus may move while an action resolves; document identity and version must not.
/// Clones share the immutable snapshot across menu items, save stages, and queued callbacks.
#[derive(Clone, Debug)]
pub struct LspActionContext(Arc<LspActionSnapshot>);

#[derive(Debug)]
struct LspActionSnapshot {
    doc: DocumentId,
    buffer: buffer::Snapshot,
    uri: Option<Uri>,
    language: Option<String>,
    servers: Vec<Weak<lsp_client::Client>>,
}

impl LspActionContext {
    pub fn new(doc: &Document) -> Self {
        Self(Arc::new(LspActionSnapshot {
            doc: doc.id(),
            buffer: doc.snapshot(),
            uri: doc.uri(),
            language: doc
                .language_config()
                .map(|language| language.language_id.clone()),
            servers: doc
                .language_servers
                .values()
                .map(|attachment| Arc::downgrade(&attachment.client))
                .collect(),
        }))
    }

    pub(crate) fn is_current(&self, editor: &Editor, server_id: LanguageServerId) -> bool {
        // IDs are editor-local. Retain instance identity without keeping a
        // disconnected server alive merely because its action menu is open.
        let snapshot = &self.0;
        snapshot
            .servers
            .iter()
            .filter_map(Weak::upgrade)
            .any(|server| {
                server.id() == server_id
                    && editor
                        .language_server_by_id(server_id)
                        .is_some_and(|current| std::ptr::eq(current, server.as_ref()))
            })
            && editor.document(snapshot.doc).is_some_and(|doc| {
                snapshot.buffer.is_current(&doc.buffer)
                    && doc.path() == snapshot.uri.as_ref().and_then(Uri::as_path)
                    && snapshot.language.as_deref()
                        == doc
                            .language_config()
                            .map(|language| language.language_id.as_str())
                    && doc.supports_language_server(server_id)
            })
    }
}

/// Bind a host review to the originating selection, even if the user moves
/// away and back before a deferred command reaches the frontend.
pub struct ActionOrigin {
    context: LspActionContext,
    owner: crate::callbacks::EditorCallbackSender,
    view: crate::ViewId,
    selection: editor_core::Selection,
    stale: Arc<AtomicBool>,
    _hooks: [event::HookRegistration; 4],
}

impl fmt::Debug for ActionOrigin {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("ActionOrigin")
            .field("view", &self.view)
            .finish_non_exhaustive()
    }
}

impl ActionOrigin {
    pub fn capture(editor: &Editor) -> Arc<Self> {
        use crate::events::{
            ConfigDidChange, DocumentFocusLost, ModeDidChange, SelectionDidChange,
        };
        let (view, doc) = crate::current_ref!(editor);
        let id = doc.id();
        let view = view.id;
        let stale = Arc::new(AtomicBool::new(false));
        let (selected, configured, focused, mode) =
            (stale.clone(), stale.clone(), stale.clone(), stale.clone());
        let events = doc.events();
        let hooks = [
            event::register_owned_hook!(events => move |e: &mut SelectionDidChange<'_>| {
                if e.doc.id() == id && e.view == view {
                    selected.store(true, Ordering::Release);
                }
                Ok(())
            }),
            event::register_owned_hook!(events => move |_event: &mut ConfigDidChange<'_>| {
                configured.store(true, Ordering::Release);
                Ok(())
            }),
            event::register_owned_hook!(events => move |e: &mut DocumentFocusLost<'_>| {
                if e.doc == id {
                    focused.store(true, Ordering::Release);
                }
                Ok(())
            }),
            event::register_owned_hook!(events => move |_event: &mut ModeDidChange<'_>| {
                mode.store(true, Ordering::Release);
                Ok(())
            }),
        ];
        Arc::new(Self {
            context: LspActionContext::new(doc),
            owner: editor.callback_sender().clone(),
            view,
            selection: doc.selection(view).clone(),
            stale,
            _hooks: hooks,
        })
    }

    pub fn is_current(&self, editor: &Editor) -> bool {
        let (view, doc) = crate::current_ref!(editor);
        !self.stale.load(Ordering::Acquire)
            && self.owner.same_destination(editor.callback_sender())
            && view.id == self.view
            && doc.id() == self.context.0.doc
            && self.context.0.buffer.is_current(&doc.buffer)
            && doc.uri() == self.context.0.uri
            && doc.language_name() == self.context.0.language.as_deref()
            && doc.try_selection(self.view) == Some(&self.selection)
    }

    pub fn provider<'a>(
        &self,
        editor: &'a Editor,
        id: LanguageServerId,
    ) -> Option<&'a lsp_client::Client> {
        if !editor.config().lsp.enable
            || !self.is_current(editor)
            || !self.context.is_current(editor, id)
        {
            return None;
        }
        editor
            .language_server_by_id(id)
            .filter(|client| client.is_initialized())
    }
}

fn apply_lsp_action(
    editor: &mut Editor,
    server_id: LanguageServerId,
    action: &lsp::CodeAction,
    context: LspActionContext,
) {
    if action.disabled.is_some() {
        return;
    }
    if let Some(edit) = &action.edit {
        let command = action.command.clone();
        editor.request_workspace_edit(
            server_id,
            edit.clone(),
            Some(context),
            move |editor, result| match result {
                Ok(true) => {
                    if let Some(command) = command {
                        editor.execute_lsp_command(command, server_id);
                    }
                }
                Ok(false) => (),
                Err(error) => editor.set_error(|| format!("Failed to apply code action: {error}")),
            },
        );
        return;
    }
    // Commands may depend on the edit, so never execute one after an edit failure.
    if let Some(command) = &action.command {
        editor.execute_lsp_command(command.clone(), server_id);
    }
}

/// Computes the sort priority for an LSP code action; higher is shown first.
///
/// This roughly matches VSCode's ordering: code actions are sorted first by the category declared
/// on the `kind` field, then by whether they fix a diagnostic, then by whether they are marked
/// preferred. See <https://github.com/microsoft/vscode/blob/eaec601dd69aeb4abb63b9601a6f44308c8d8c6e/src/vs/editor/contrib/codeAction/browser/codeActionWidget.ts>.
fn lsp_code_action_priority(action: &lsp::CodeActionOrCommand) -> u8 {
    // The `kind` field is open ended in the LSP spec, but in practice a closed set of common values
    // (mostly suggested by the spec) is used. VSCode shows these as menu headers; we don't, but we
    // sort by them the same way.
    let category = if let lsp::CodeActionOrCommand::CodeAction(lsp::CodeAction {
        kind: Some(kind),
        ..
    }) = action
    {
        let mut components = kind.as_str().split('.');
        match components.next() {
            Some("quickfix") => 7,
            Some("refactor") => match components.next() {
                Some("extract") => 6,
                Some("inline") => 5,
                Some("rewrite") => 4,
                Some("move") => 3,
                Some("surround") => 2,
                _ => 1,
            },
            Some("source") => 1,
            _ => 0,
        }
    } else {
        0
    };
    let fixes_diagnostic = matches!(
        action,
        lsp::CodeActionOrCommand::CodeAction(lsp::CodeAction {
            diagnostics: Some(diagnostics),
            ..
        }) if !diagnostics.is_empty()
    );
    let is_preferred = matches!(
        action,
        lsp::CodeActionOrCommand::CodeAction(lsp::CodeAction {
            is_preferred: Some(true),
            ..
        })
    );

    // Weight the criteria so their scores can't overlap: two actions in the same category sort
    // closer than actions in different categories, with `fixes_diagnostic` and `is_preferred`
    // breaking ties.
    let mut priority = category * 4;
    if fixes_diagnostic {
        priority += 2;
    }
    if is_preferred {
        priority += 1;
    }
    priority
}

/// Request code actions for a character range from each distinct supporting server.
/// Used by automatic hints, interactive actions, and actions on save.
// Extracting this to a type alias would require boxing this future
#[allow(clippy::type_complexity)]
pub fn code_actions_for_range(
    doc: &Document,
    range: editor_core::Range,
    only: Option<Vec<CodeActionKind>>,
    trigger_kind: CodeActionTriggerKind,
) -> Vec<(
    impl Future<Output = Result<Option<Vec<CodeActionOrCommand>>, lsp_client::Error>> + use<>,
    LanguageServerId,
)> {
    code_actions_for_range_filtered(doc, range, only, trigger_kind, None)
}

/// Select live providers before constructing requests: the client sends them immediately.
#[allow(clippy::type_complexity)]
pub(crate) fn code_actions_for_range_filtered(
    doc: &Document,
    range: editor_core::Range,
    only: Option<Vec<CodeActionKind>>,
    trigger_kind: CodeActionTriggerKind,
    servers: Option<&HashSet<LanguageServerId>>,
) -> Vec<(
    impl Future<Output = Result<Option<Vec<CodeActionOrCommand>>, lsp_client::Error>> + use<>,
    LanguageServerId,
)> {
    doc.language_servers_with_feature(LanguageServerFeature::CodeAction)
        .filter(|ls| servers.is_none_or(|servers| servers.contains(&ls.id())))
        // TODO this should probably already been filtered in something like "language_servers_with_feature"
        .filter_map(|language_server| {
            let offset_encoding = language_server.offset_encoding();
            let language_server_id = language_server.id();
            let lsp_range = range_to_lsp_range(doc.text(), range, offset_encoding);
            // Filter and convert overlapping diagnostics
            let code_action_context = lsp::CodeActionContext {
                diagnostics: doc
                    .diagnostics()
                    .iter()
                    .filter(|&diag| {
                        range.overlaps(&editor_core::Range::new(diag.range.start, diag.range.end))
                    })
                    .map(|diag| diagnostic_to_lsp_diagnostic(doc.text(), diag, offset_encoding))
                    .collect(),
                only: only.clone(),
                trigger_kind: Some(trigger_kind),
            };
            let code_action_request =
                language_server.code_actions(doc.identifier(), lsp_range, code_action_context)?;
            Some((code_action_request, language_server_id))
        })
        .collect::<Vec<_>>()
}
