//! Interactive code-action gathering shared by editor frontends.

use std::{future::Future, path::Path, sync::Arc};

use anyhow::{ensure, Context as _};
use event::{cancelable_future, register_hook};
use futures_util::{future::BoxFuture, stream::FuturesUnordered, FutureExt, StreamExt};
use lsp_client::lsp::{self, CodeActionOrCommand};

use super::request::SelectionRequest;
use crate::{
    action::{code_actions_for_range, resolve_actions, Action, ActionKind, LspActionContext},
    callbacks::EditorCallbackSender,
    document::Mode,
    events::{
        ConfigDidChange, DocumentDidChange, DocumentFocusLost, LanguageServerExited, ModeDidChange,
        SelectionDidChange,
    },
    Editor,
};

struct Context {
    owner: EditorCallbackSender,
    target: Arc<SelectionRequest>,
    mode: Mode,
}

impl Context {
    fn is_current(&self, editor: &Editor) -> bool {
        self.owner.same_destination(editor.callback_sender())
            && editor.mode() == self.mode
            && self
                .target
                .get(editor)
                .is_some_and(|(view, _)| editor.tree.focus() == view.id)
    }
}

/// An owned provider aggregation. Dropping it releases in-flight LSP requests.
pub struct CodeActionsTask {
    context: Context,
    future: BoxFuture<'static, (Vec<Action>, Vec<String>)>,
}

impl CodeActionsTask {
    pub async fn run(self) -> Option<CodeActionsUpdate> {
        let (actions, errors) =
            cancelable_future(self.future, self.context.target.cancel_handle()).await?;
        Some(CodeActionsUpdate {
            context: self.context,
            actions,
            errors,
        })
    }
}

/// Results are validated when the frontend is ready to present them.
pub struct CodeActionsUpdate {
    context: Context,
    actions: Vec<Action>,
    pub errors: Vec<String>,
}

impl CodeActionsUpdate {
    pub fn into_actions(self, editor: &Editor) -> Option<Vec<Action>> {
        self.context.is_current(editor).then_some(self.actions)
    }

    /// Only actions that can run in memory without commands or persistent writes.
    /// The original selection stays bound through acceptance and lazy resolution.
    pub fn into_text_actions(
        self,
        editor: &Editor,
    ) -> Option<impl Iterator<Item = TextAction> + '_> {
        if !self.context.is_current(editor) {
            return None;
        }
        let context = Arc::new(self.context);
        let actions = self
            .actions
            .into_iter()
            .filter(move |action| match &action.kind {
                ActionKind::Custom(_) | ActionKind::Command(..) | ActionKind::Persistent(_) => {
                    false
                }
                ActionKind::Local(_) => true,
                ActionKind::Lsp(origin, id, items) => {
                    let Some(server) = provider(editor, origin, *id) else {
                        return false;
                    };
                    let lazy = matches!(
                        server.capabilities().code_action_provider,
                        Some(lsp::CodeActionProviderCapability::Options(
                            lsp::CodeActionOptions {
                                resolve_provider: Some(true),
                                ..
                            }
                        ))
                    );
                    items.iter().all(|item| {
                        item.disabled.is_none()
                            && item.command.is_none()
                            && item.edit.as_ref().map_or(lazy, |edit| {
                                crate::workspace_edit::validate_text_edit(edit).is_ok()
                            })
                    })
                }
            });
        Some(actions.map(move |action| TextAction {
            context: context.clone(),
            action: Arc::new(action),
        }))
    }
}

fn provider<'a>(
    editor: &'a Editor,
    origin: &LspActionContext,
    id: lsp_client::LanguageServerId,
) -> Option<&'a lsp_client::Client> {
    if !editor.config().lsp.enable || !origin.is_current(editor, id) {
        return None;
    }
    let (_, doc) = crate::current_ref!(editor);
    doc.language_servers_with_feature(language_config::LanguageServerFeature::CodeAction)
        .find(|server| server.id() == id)
        .and_then(|_| editor.language_server_by_id(id))
}

const STALE: &str = "Code action is no longer current";

#[derive(Clone)]
pub struct TextAction {
    context: Arc<Context>,
    action: Arc<Action>,
}

impl std::fmt::Debug for TextAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.action.fmt(f)
    }
}

impl TextAction {
    pub fn title(&self) -> &str {
        self.action.title()
    }

    pub fn is_llm_generated(&self) -> bool {
        self.action.is_llm_generated()
    }

    /// Dropping the returned future cancels resolution; no callback escapes the frontend.
    pub fn resolve(
        &self,
        editor: &Editor,
    ) -> anyhow::Result<impl Future<Output = anyhow::Result<ResolvedTextAction>> + Send + use<>>
    {
        ensure!(self.context.is_current(editor), STALE);
        let request = match &self.action.kind {
            ActionKind::Lsp(origin, id, items) => {
                let server = provider(editor, origin, *id).context(STALE)?;
                Some(resolve_actions(server, items))
            }
            ActionKind::Local(_) => None,
            ActionKind::Custom(_) | ActionKind::Command(..) | ActionKind::Persistent(_) => {
                unreachable!()
            }
        };
        let action = self.clone();
        Ok(async move {
            let mut edits = Vec::new();
            if let Some(request) = request {
                for item in request.await.context("Failed to resolve code action")? {
                    ensure!(
                        item.disabled.is_none(),
                        "Code action is no longer available"
                    );
                    ensure!(
                        item.command.is_none(),
                        "Code action requires command execution"
                    );
                    edits.push(item.edit.context("Code action supplied no edit")?);
                }
            }
            Ok(ResolvedTextAction { action, edits })
        })
    }
}

pub struct ResolvedTextAction {
    action: TextAction,
    edits: Vec<lsp::WorkspaceEdit>,
}

impl ResolvedTextAction {
    pub fn apply(self, editor: &mut Editor, root: &Path) -> anyhow::Result<()> {
        ensure!(self.action.context.is_current(editor), STALE);
        match &self.action.action.kind {
            ActionKind::Local(run) => run(editor),
            ActionKind::Lsp(origin, id, _) => {
                let server = provider(editor, origin, *id).context(STALE)?;
                editor.apply_workspace_edit_in_root(server.offset_encoding(), self.edits, root)
            }
            ActionKind::Custom(_) | ActionKind::Command(..) | ActionKind::Persistent(_) => {
                unreachable!()
            }
        }
    }
}

impl Editor {
    /// Gather LSP actions across selections, plus focused spelling and conflict actions.
    /// Disabled LSP actions are removed and higher-priority actions are returned first.
    pub fn request_code_actions(&mut self) -> CodeActionsTask {
        let owner = self.callback_sender().clone();
        let mode = self.mode();
        let lsp_enabled = self.config().lsp.enable;
        let spelling = self.spelling_actions();
        let (view, doc) = crate::current!(self);
        let action_context = LspActionContext::new(doc);
        let mut providers = FuturesUnordered::new();
        if lsp_enabled {
            let documentation: Vec<_> = doc
                .language_servers_with_feature(language_config::LanguageServerFeature::CodeAction)
                .filter_map(|server| match &server.capabilities().code_action_provider {
                    Some(lsp::CodeActionProviderCapability::Options(options)) => {
                        Some((server.id(), options.documentation.clone()?))
                    }
                    _ => None,
                })
                .collect();
            let mut requests = FuturesUnordered::new();
            let primary = doc.selection(view.id).primary_index();
            for (selection, &range) in doc.selection(view.id).iter().enumerate() {
                for (request, server) in
                    code_actions_for_range(doc, range, None, lsp::CodeActionTriggerKind::INVOKED)
                {
                    requests.push(async move { (selection, server, request.await) });
                }
            }
            providers.push(
                async move {
                    let mut responses = Vec::new();
                    let mut failed = std::collections::HashSet::new();
                    let mut errors = Vec::new();
                    while let Some((selection, server, result)) = requests.next().await {
                        match result {
                            Ok(items) => {
                                responses.push((selection, server, items.unwrap_or_default()))
                            }
                            Err(error) => {
                                if failed.insert(server) {
                                    errors.push(format!(
                                        "Code actions from server {server}: {error}"
                                    ));
                                }
                            }
                        }
                    }
                    // A failed selection is not an empty reply. Never offer a partial batch.
                    responses.retain(|(_, id, _)| !failed.contains(id));
                    // Prefer the primary selection's representative, independent of reply order.
                    responses.sort_by_key(|(selection, ..)| (*selection != primary, *selection));
                    let documentation: Vec<_> = documentation
                        .into_iter()
                        .filter_map(|(server, entries)| {
                            let kinds = responses
                                .iter()
                                .filter(|(_, id, _)| *id == server)
                                .flat_map(|(_, _, items)| items.iter())
                                .filter_map(|item| match item {
                                    CodeActionOrCommand::CodeAction(action)
                                        if action.disabled.is_none() =>
                                    {
                                        Some(
                                            action
                                                .kind
                                                .as_ref()
                                                .map_or("", lsp::CodeActionKind::as_str),
                                        )
                                    }
                                    _ => None,
                                });
                            matching_documentation(&entries, kinds).map(|entry| {
                                Action::lsp(
                                    action_context.clone(),
                                    server,
                                    CodeActionOrCommand::Command(entry.command.clone()),
                                )
                            })
                        })
                        .collect();
                    let mut actions = group_lsp_actions(action_context, primary, responses);
                    actions.extend(documentation);
                    (actions, errors)
                }
                .boxed(),
            );
        }
        providers.push(
            async move {
                match spelling.await {
                    Ok(actions) => (actions, Vec::new()),
                    Err(error) => (Vec::new(), vec![format!("Spelling actions: {error}")]),
                }
            }
            .boxed(),
        );
        let cancel = doc
            .view_state_mut(view.id)
            .code_actions
            .get_or_insert_default()
            .restart();
        let context = Context {
            owner,
            target: Arc::new(SelectionRequest::new(doc, view.id, cancel, Vec::new())),
            mode,
        };
        let conflicts = super::conflicts::actions(self, context.target.clone());
        CodeActionsTask {
            context,
            future: async move {
                let mut actions = conflicts;
                let mut errors = Vec::new();
                while let Some((items, failures)) = providers.next().await {
                    actions.extend(items);
                    for error in failures {
                        log::error!("{error}");
                        errors.push(error);
                    }
                }
                actions.sort_by_key(|action| std::cmp::Reverse(action.priority));
                (actions, errors)
            }
            .boxed(),
        }
    }
}

/// Prefer the most specific documented kind across the provider's available actions.
/// Dot boundaries distinguish an ancestor from a similarly prefixed sibling kind.
fn matching_documentation<'a, 'b>(
    entries: &'a [lsp::CodeActionKindDocumentation],
    kinds: impl Iterator<Item = &'b str>,
) -> Option<&'a lsp::CodeActionKindDocumentation> {
    let kinds: Vec<_> = kinds.collect();
    entries
        .iter()
        .filter(|entry| {
            kinds.iter().any(|kind| {
                let documented = entry.kind.as_str();
                documented.is_empty()
                    || *kind == documented
                    || kind
                        .strip_prefix(documented)
                        .is_some_and(|suffix| suffix.starts_with('.'))
            })
        })
        .max_by_key(|entry| entry.kind.as_str().len())
}

/// LSP has no cross-location action identity. Match conservatively within one server
/// by exact title and kind, and never batch ambiguous duplicates at one selection.
fn group_lsp_actions(
    context: LspActionContext,
    primary: usize,
    responses: Vec<(
        usize,
        lsp_client::LanguageServerId,
        Vec<CodeActionOrCommand>,
    )>,
) -> Vec<Action> {
    let mut actions = Vec::new();
    let mut groups: Vec<(lsp_client::LanguageServerId, Vec<(usize, lsp::CodeAction)>)> = Vec::new();
    for (selection, server, items) in responses {
        for item in items {
            match item {
                CodeActionOrCommand::CodeAction(action) if action.disabled.is_some() => {}
                CodeActionOrCommand::CodeAction(action) if action.command.is_none() => {
                    if let Some((_, entries)) = groups.iter_mut().find(|(id, entries)| {
                        *id == server
                            && entries[0].1.title == action.title
                            && entries[0].1.kind == action.kind
                    }) {
                        entries.push((selection, action));
                    } else {
                        groups.push((server, vec![(selection, action)]));
                    }
                }
                // Commands can have arbitrary side effects. Preserve primary-only execution.
                item if selection == primary => {
                    actions.push(Action::lsp(context.clone(), server, item))
                }
                _ => {}
            }
        }
    }
    for (server, entries) in groups {
        let representative = entries[0].0;
        let first = actions.len();
        let mut seen = std::collections::HashSet::new();
        if entries
            .iter()
            .any(|(selection, _)| !seen.insert(*selection))
        {
            actions.extend(
                entries
                    .into_iter()
                    .filter(|(selection, _)| *selection == representative)
                    .map(|(_, action)| {
                        Action::lsp(
                            context.clone(),
                            server,
                            CodeActionOrCommand::CodeAction(action),
                        )
                    }),
            );
        } else {
            actions.push(Action::lsp_batch(
                context.clone(),
                server,
                entries.into_iter().map(|(_, action)| action).collect(),
            ));
        }
        if representative != primary {
            for action in &mut actions[first..] {
                action.primary = false;
            }
        }
    }
    actions
}

pub(crate) fn register_hooks(events: &event::EventHub) {
    register_hook!(events => move |event: &mut LanguageServerExited<'_>| {
        for doc in event.editor.lsp_documents_mut(event.server_id) {
            doc.cancel_view_requests(|state| &mut state.code_actions);
        }
        Ok(())
    });
    register_hook!(events => move |event: &mut ModeDidChange<'_>| {
        for doc in event.editor.documents_mut() {
            doc.cancel_view_requests(|state| &mut state.code_actions);
        }
        Ok(())
    });
    register_hook!(events => move |event: &mut DocumentDidChange<'_>| {
        event
            .doc
            .cancel_view_requests(|state| &mut state.code_actions);
        Ok(())
    });
    register_hook!(events => move |event: &mut SelectionDidChange<'_>| {
        event
            .doc
            .cancel_view_request(event.view, |state| &mut state.code_actions);
        Ok(())
    });
    register_hook!(events => move |event: &mut DocumentFocusLost<'_>| {
        if let Some(doc) = event.editor.document_mut(event.doc) {
            doc.cancel_view_request(event.view, |state| &mut state.code_actions);
        }
        Ok(())
    });
    register_hook!(events => move |event: &mut ConfigDidChange<'_>| {
        for doc in event.editor.documents_mut() {
            doc.cancel_view_requests(|state| &mut state.code_actions);
        }
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::matching_documentation;
    use lsp_client::lsp;

    #[tokio::test]
    async fn ambiguous_secondary_actions_preserve_only_the_primary_representative() {
        use crate::action::{LspActionContext, ReviewAction};
        let (editor, _store) = crate::editor::tests::editor("#[|a]#bc\n");
        let context = LspActionContext::new(crate::doc!(editor));
        let server = Default::default();
        let fix = |index| {
            lsp::CodeActionOrCommand::CodeAction(lsp::CodeAction {
                title: "Fix".into(),
                data: Some(serde_json::json!(index)),
                ..Default::default()
            })
        };
        let mut actions = super::group_lsp_actions(
            context,
            2,
            vec![
                (2, server, vec![fix(2)]),
                (0, server, vec![fix(0)]),
                (1, server, vec![fix(1), fix(1)]),
            ],
        );
        assert_eq!(actions.len(), 1);
        let Some(ReviewAction::Lsp {
            items,
            primary: true,
            ..
        }) = actions.remove(0).into_review()
        else {
            panic!("expected primary action")
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].data, Some(serde_json::json!(2)));
    }

    #[test]
    fn documentation_selects_one_closest_ancestor_and_respects_kind_boundaries() {
        let entries: Vec<lsp::CodeActionKindDocumentation> = [
            "",
            "refactor",
            "refactor.extract",
            "refactor.extract.variable",
        ]
        .into_iter()
        .map(|kind| lsp::CodeActionKindDocumentation {
            kind: lsp::CodeActionKind::new(kind),
            command: lsp::Command::new(kind.into(), "help".into(), None),
        })
        .collect();
        for (kind, expected) in [
            (
                "refactor.extract.variable.local",
                "refactor.extract.variable",
            ),
            ("refactor.extract", "refactor.extract"),
            ("refactor.extractor", "refactor"),
            ("quickfix", ""),
        ] {
            let kind = lsp::CodeActionKind::new(kind);
            assert_eq!(
                matching_documentation(&entries, [kind.as_str()].into_iter())
                    .unwrap()
                    .kind
                    .as_str(),
                expected
            );
        }
        assert!(matching_documentation(&entries, [].into_iter()).is_none());
        let kind = lsp::CodeActionKind::QUICKFIX;
        assert!(matching_documentation(&entries[1..], [kind.as_str()].into_iter()).is_none());
    }
}
