use super::{Compositor, Headless};
use crate::compositor::Cursor;
use tui::buffer::{Buffer, CellWidth};

impl Headless {
    /// Collect deferred results and resume input in host-painted prompts. Do not
    /// run EditorView's terminal layout pass over the host's pane geometry.
    pub fn update_layers(&mut self) {
        if !self.editor.should_close() {
            self.handle_input(Compositor::update_prompts);
        }
    }

    /// Prepare and paint extra compositor layers, preserving the live components
    /// for subsequent dispatch. The host supplies its own document and prompt.
    pub fn auxiliary_layer(&mut self) -> Option<Vec<String>> {
        if self.editor.should_close() {
            return None;
        }
        let (surface, cursor) = self.handle_input(Compositor::render_auxiliary)?;
        visible_lines(&surface, cursor)
    }
}

/// Crop empty margins, retaining the native selection markers, borders and
/// relative column alignment. A wide glyph already fills its continuation cells.
fn visible_lines(surface: &Buffer, cursor: Cursor) -> Option<Vec<String>> {
    let area = surface.area;
    let cursor = match cursor {
        Cursor::Native(pos, _) | Cursor::Software(pos) if area.contains(pos) => {
            Some((pos.x, pos.y))
        }
        _ => None,
    };
    let visible = |x, y| cursor == Some((x, y)) || surface[(x, y)].symbol() != " ";
    let mut left = area.right();
    let mut top = area.bottom();
    let mut bottom = area.top();
    for y in area.top()..area.bottom() {
        if let Some(x) = (area.left()..area.right()).find(|&x| visible(x, y)) {
            left = left.min(x);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if top >= bottom {
        return None;
    }
    let mut lines = Vec::with_capacity(usize::from(bottom - top));
    for y in top..bottom {
        let Some(last) = (left..area.right()).rfind(|&x| visible(x, y)) else {
            lines.push(String::new());
            continue;
        };
        let mut line = String::with_capacity(usize::from(last - left + 1));
        let mut x = left;
        while x <= last {
            let cell = &surface[(x, y)];
            if cursor == Some((x, y)) {
                line.push('▏');
                if cell.symbol() == " " {
                    x += 1;
                    continue;
                }
            }
            line.push_str(cell.symbol());
            x = x.saturating_add(cell.cell_width().max(1));
        }
        lines.push(line);
    }
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use editor_core::{Rope, Selection};
    use ui_core::input::Event;
    use view::{editor::Action, graphics::Rect};

    #[test]
    fn wide_text_retains_column_alignment_and_cursor_without_empty_margins() {
        let mut surface = Buffer::empty(Rect::new(2, 3, 12, 5));
        surface[(4, 4)].set_symbol("界");
        surface[(6, 4)].set_symbol("x");
        surface[(6, 6)].set_symbol("y");
        let cursor = Cursor::Software((5, 6).into());
        assert_eq!(visible_lines(&surface, cursor).unwrap(), ["界x", "", " ▏y"]);
    }

    #[tokio::test]
    async fn jumplist_keeps_keyboard_focus_and_host_layout_until_escape() -> anyhow::Result<()> {
        let mut app = Headless::new(Config::default(), Rect::new(0, 0, 100, 30));
        app.editor.new_file_from_rope(
            Rope::from("alpha\nbeta\nhost-only\n"),
            Action::VerticalSplit,
        );
        let (view, doc) = view::current!(app.editor);
        let original = view.inner_area(doc);
        view.push_jump(doc, (doc.id(), Selection::single(0, 5)));
        view.push_jump(doc, (doc.id(), Selection::single(6, 10)));
        app.compositor.resize(Rect::new(0, 0, 64, 16));
        assert!(app.auxiliary_layer().is_none());
        for key in ["space", "j"] {
            assert!(app.dispatch(&Event::Key(key.parse()?)));
        }
        assert!(app.compositor.auxiliary_focused());
        let lines = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let lines = app.auxiliary_layer().unwrap();
                if lines.iter().any(|line| line.contains("alpha")) {
                    break lines;
                }
                let event = app.wait().await;
                app.apply(event).await;
            }
        })
        .await?;
        assert!(lines.iter().any(|line| line.contains("Jump List")));
        assert!(lines.iter().any(|line| line.contains('▏')));
        assert!(lines
            .iter()
            .any(|line| line.contains(" > ") && line.contains("beta")));
        assert!(lines.iter().all(|line| !line.contains("host-only")));
        assert!(app.dispatch(&Event::Key("down".parse()?)));
        let lines = app.auxiliary_layer().unwrap();
        assert!(lines
            .iter()
            .any(|line| line.contains(" > ") && line.contains("alpha")));
        assert!(app.dispatch(&Event::Key("esc".parse()?)));
        assert!(!app.compositor.auxiliary_focused());
        assert!(app.auxiliary_layer().is_none());
        assert!(app.dispatch(&Event::Key(":".parse()?)));
        app.update_layers();
        assert!(app.compositor.has_component::<crate::ui::Prompt>());
        assert!(app.auxiliary_layer().is_none());
        let (view, doc) = view::current_ref!(app.editor);
        assert_eq!(view.inner_area(doc), original);
        assert!(app.close().await.is_empty());
        Ok(())
    }
}
