//! Present host actions returned by the editor’s inbound LSP dispatcher.
use super::{App, ArcSwap, Compositor, Config, Editor, Headless};
use crate::ui;
use lsp_client::UriExt as _;
use lsp_client::{lsp, LanguageServerId};
use serde_json::json;
use view::{features::lsp_progress::ProgressUpdate, handlers::lsp::HostAction};

fn show_progress(editor: &mut Editor, compositor: &Compositor, update: ProgressUpdate) {
    if !compositor.has_component::<ui::Prompt>() && editor.config().lsp.progress.enable {
        if let Some(message) = update.message {
            editor.set_status(message);
        } else if update.completed {
            editor.clear_status();
        }
    }
}

fn show_message(editor: &mut Editor, config: &ArcSwap<Config>, params: lsp::ShowMessageParams) {
    if config.load().editor.lsp.messages.enable {
        match params.typ {
            lsp::MessageType::ERROR => editor.set_error(|| params.message),
            lsp::MessageType::WARNING => editor.set_warning(|| params.message),
            _ => editor.set_status(params.message),
        }
    }
}

impl Headless {
    pub(super) async fn handle_language_server_message(
        &mut self,
        call: lsp_client::Call,
        server_id: LanguageServerId,
    ) {
        match self
            .editor
            .handle_language_server_message(call, server_id)
            .await
        {
            Some(HostAction::Progress(update)) => {
                show_progress(&mut self.editor, &self.compositor, update);
            }
            Some(HostAction::ShowMessage(params)) => {
                show_message(&mut self.editor, &self.config, params);
            }
            // The embedding host owns modal choices, navigation and external launches.
            Some(HostAction::ShowMessageRequest { reply, .. }) => {
                reply.complete(&self.editor, Ok(serde_json::Value::Null));
            }
            Some(HostAction::ShowDocument { reply, .. }) => {
                let result = lsp::ShowDocumentResult { success: false };
                reply.complete(&self.editor, Ok(json!(result)));
            }
            None => {}
        }
    }
}

impl<B: tui::backend::Backend + tui::backend::BackendExt> App<B>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    pub async fn handle_language_server_message(
        &mut self,
        call: lsp_client::Call,
        server_id: LanguageServerId,
    ) {
        match self
            .editor
            .handle_language_server_message(call, server_id)
            .await
        {
            Some(HostAction::Progress(update)) => {
                show_progress(&mut self.editor, &self.compositor, update);
            }
            Some(HostAction::ShowMessage(params)) => {
                show_message(&mut self.editor, &self.config, params);
            }
            Some(HostAction::ShowMessageRequest {
                message,
                actions,
                reply,
            }) => {
                let reply = std::cell::Cell::new(Some(reply));
                let select = ui::Select::new(message, actions, (), move |editor, action, event| {
                    let result = match event {
                        ui::PromptEvent::Update => return,
                        ui::PromptEvent::Validate => Some(action.clone()),
                        ui::PromptEvent::Abort => None,
                    };
                    if let Some(reply) = reply.take() {
                        reply.complete(editor, Ok(json!(result)));
                    }
                });
                self.compositor
                    .replace_or_push("lsp-show-message-request", select);
            }
            Some(HostAction::ShowDocument {
                params,
                offset_encoding,
                reply,
            }) => {
                let result = self.handle_show_document(params, offset_encoding);
                reply.complete(&self.editor, Ok(json!(result)));
            }
            None => {}
        }
    }

    fn handle_show_document(
        &mut self,
        params: lsp::ShowDocumentParams,
        offset_encoding: lsp_client::OffsetEncoding,
    ) -> lsp::ShowDocumentResult {
        if let lsp::ShowDocumentParams {
            external: Some(true),
            uri,
            ..
        } = params
        {
            let Ok(uri) = uri.to_editor_url() else {
                return lsp::ShowDocumentResult { success: false };
            };
            self.jobs.callback(crate::open_external_url_callback(uri));
            return lsp::ShowDocumentResult { success: true };
        };

        let lsp::ShowDocumentParams {
            uri,
            selection,
            take_focus,
            ..
        } = params;

        let uri = match uri.to_editor_uri() {
            Ok(uri) => uri,
            Err(err) => {
                log::error!("{err}");
                return lsp::ShowDocumentResult { success: false };
            }
        };
        // Determine the focus strategy based on the current UI state and LSP request:
        // 1. If there is no pop-up overlay, jump directly (Replace).
        // 2. If there is a pop-up overlay, unless the LSP forces take_focus, only load in the background (Load) to prevent interruption of input.
        // Note: We assume layer_count() == 1 means only the EditorView is present (no popups/overlays).
        let action = if self.compositor.layer_count() == 1 {
            view::editor::Action::Replace
        } else {
            match take_focus {
                Some(true) => view::editor::Action::Replace,
                _ => view::editor::Action::Load,
            }
        };

        let success =
            match self
                .editor
                .open_document_location(&uri, selection, offset_encoding, action)
            {
                Ok(_) => true,
                Err(err) => {
                    log::error!("failed to open document {uri}: {err}");
                    false
                }
            };
        lsp::ShowDocumentResult { success }
    }
}

impl ui::menu::Item for lsp::MessageActionItem {
    type Data = ();
    fn format(&self, _data: &Self::Data) -> tui::widgets::Row<'_> {
        tui::widgets::Row::new([self.title.as_str()])
    }
}
