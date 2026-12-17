//! Editor view state that can be restored against the current file contents.

use editor_core::{
    coords_at_pos, line_ending::line_end_char_index, pos_at_coords, Position, Range, RopeSlice,
    Selection,
};
use serde::{Deserialize, Serialize};
use stdx::rope::LINE_TYPE;

use std::collections::HashMap;

use crate::{
    editor::Documents,
    tree::LayoutSnapshot,
    view::{JumpList, ViewPosition, JUMP_LIST_CAPACITY},
    DocumentId, Editor, View,
};

/// A character boundary expressed as a line and grapheme column.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextPosition {
    row: usize,
    col: usize,
}

impl TextPosition {
    pub(super) fn row(&self) -> usize {
        self.row
    }
    pub fn capture(text: RopeSlice, position: usize) -> Self {
        let Position { row, col } = coords_at_pos(text, position);
        Self { row, col }
    }

    pub fn resolve(&self, text: RopeSlice) -> usize {
        let row = self.row.min(text.len_lines(LINE_TYPE) - 1);
        pos_at_coords(text, Position::new(row, self.col), false)
            .min(line_end_char_index(&text, row))
    }
}

/// The selection, viewport, and navigation history of a single pane.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewSnapshot {
    cursor: TextPosition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    selection: Option<SelectionSnapshot>,
    anchor: TextPosition,
    horizontal_offset: usize,
    vertical_offset: usize,
    #[serde(default, skip_serializing_if = "JumpListSnapshot::is_empty")]
    jumplist: JumpListSnapshot,
}

impl ViewSnapshot {
    pub fn capture(
        editor: &Editor,
        view: &View,
        file_index: impl Fn(DocumentId) -> Option<usize>,
    ) -> Self {
        let doc = doc!(editor, &view.document_id());
        let text = doc.text().slice(..);
        let selection = doc.selection(view.id);
        let offset = doc.view_offset(view.id);
        Self {
            cursor: TextPosition::capture(text, selection.primary().cursor(text)),
            selection: SelectionSnapshot::capture_extra(text, selection),
            anchor: TextPosition::capture(text, offset.anchor),
            horizontal_offset: offset.horizontal_offset,
            vertical_offset: offset.vertical_offset,
            jumplist: JumpListSnapshot::capture(&view.jumps, &editor.documents, file_index),
        }
    }
}

// Bound snapshots even when a command creates thousands of selections.
const MAX_SELECTION_RANGES: usize = 64;

/// Directed selection endpoints in grapheme coordinates, independent of file revisions.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionSnapshot {
    ranges: Vec<(TextPosition, TextPosition)>,
    primary: usize,
}

impl SelectionSnapshot {
    /// Omit the selection when the legacy cursor already describes it exactly.
    pub fn capture_extra(text: RopeSlice, selection: &Selection) -> Option<Self> {
        let range = selection.primary();
        if selection.len() == 1
            && range.anchor <= range.head
            && (range.is_empty() || range.is_single_grapheme(text))
        {
            return None;
        }
        Some(Self::capture(text, selection))
    }

    /// Keep just the directed primary range for oversized selections.
    pub fn capture(text: RopeSlice, selection: &Selection) -> Self {
        let ranges = selection.ranges();
        let primary = selection.primary_index();
        let (ranges, primary) = if ranges.len() > MAX_SELECTION_RANGES {
            (std::slice::from_ref(&ranges[primary]), 0)
        } else {
            (ranges, primary)
        };
        let position = |pos: usize| TextPosition::capture(text, pos.min(text.len_chars()));
        Self {
            ranges: ranges
                .iter()
                .map(|range| (position(range.anchor), position(range.head)))
                .collect(),
            primary,
        }
    }

    /// Resolve against the text now on disk, merging ranges that collapsed together.
    pub fn resolve(self, text: RopeSlice) -> Option<Selection> {
        if self.ranges.len() > MAX_SELECTION_RANGES || self.primary >= self.ranges.len() {
            return None;
        }
        let ranges = self
            .ranges
            .into_iter()
            .map(|(anchor, head)| Range::new(anchor.resolve(text), head.resolve(text)))
            .collect();
        Some(Selection::new(ranges, self.primary))
    }
}

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct JumpListSnapshot {
    entries: Vec<JumpSnapshot>,
    current: usize,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct JumpSnapshot {
    file: usize,
    #[serde(flatten)]
    selection: SelectionSnapshot,
}

impl JumpListSnapshot {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn capture(
        jumps: &JumpList,
        documents: &Documents,
        file_index: impl Fn(DocumentId) -> Option<usize>,
    ) -> Self {
        let mut snapshot = Self::default();
        let mut changes = HashMap::new();
        for (index, (id, selection)) in jumps.iter().enumerate() {
            let Some((file, doc)) = file_index(*id).zip(documents.get(id)) else {
                continue;
            };
            let mut selection = if selection.len() <= MAX_SELECTION_RANGES {
                selection.clone()
            } else {
                let primary = selection.primary();
                Selection::single(primary.anchor, primary.head)
            };
            if let Some(transaction) = changes
                .entry(*id)
                .or_insert_with(|| jumps.changes_since_sync(doc))
                .as_ref()
            {
                selection = selection.map(transaction.changes());
            }
            if !doc.changes().is_empty() {
                selection = selection.map(doc.changes());
            }
            let text = doc.text().slice(..);
            snapshot.current += usize::from(index < jumps.current_index());
            snapshot.entries.push(JumpSnapshot {
                file,
                selection: SelectionSnapshot::capture(text, &selection),
            });
        }
        snapshot
    }

    fn restore(
        self,
        documents: &Documents,
        resolve_file: impl Fn(usize) -> Option<DocumentId>,
    ) -> Option<JumpList> {
        let skip = self.entries.len().saturating_sub(JUMP_LIST_CAPACITY);
        let mut current = 0;
        let entries = self
            .entries
            .into_iter()
            .enumerate()
            .skip(skip)
            .filter_map(|(index, jump)| {
                let id = resolve_file(jump.file)?;
                let text = documents.get(&id)?.text().slice(..);
                let selection = jump.selection.resolve(text)?.ensure_invariants(text);
                current += usize::from(index < self.current);
                Some((id, selection))
            })
            .collect();
        JumpList::from_restored_entries(entries, current, documents)
    }
}

impl Editor {
    /// Restore views for already loaded documents during startup.
    pub fn restore_view_layout<T>(
        &mut self,
        snapshot: LayoutSnapshot<T>,
        mut unpack: impl FnMut(T) -> (usize, ViewSnapshot),
        resolve_file: impl Fn(usize) -> Option<DocumentId>,
    ) -> bool {
        let gutters = self.config().gutters.clone();
        let redraw = self.redraw().clone();
        let panes = self.tree.restore_snapshot(snapshot, |state| {
            let (file, state) = unpack(state);
            let id = resolve_file(file)?;
            self.documents
                .contains_key(&id)
                .then(|| (View::new(id, gutters.clone(), redraw.clone()), state))
        });
        if panes.is_empty() {
            return false;
        }
        for (id, snapshot) in panes {
            if let Some(jumps) = snapshot.jumplist.restore(&self.documents, &resolve_file) {
                self.tree.get_mut(id).jumps = jumps;
            }
            let view = self.tree.get(id);
            let doc = doc_mut!(self, &view.document_id());
            let text = doc.text().slice(..);
            let selection = snapshot
                .selection
                .and_then(|selection| selection.resolve(text))
                .unwrap_or_else(|| Selection::point(snapshot.cursor.resolve(text)));
            let offset = ViewPosition {
                anchor: snapshot.anchor.resolve(text),
                // Leave room for viewport dimensions in layout arithmetic.
                horizontal_offset: snapshot.horizontal_offset.min(isize::MAX as usize),
                vertical_offset: snapshot.vertical_offset.min(isize::MAX as usize),
            };
            doc.set_view_offset(id, offset);
            doc.set_open_selection(id, selection);
            doc.ensure_view_init(id);
        }
        doc_mut!(self).mark_as_focused();
        self._refresh();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{tests::editor, Action};
    use editor_core::Rope;

    fn restore(editor: &mut Editor, layout: LayoutSnapshot<ViewSnapshot>) {
        let id = doc!(editor).id();
        editor.close(editor.tree.focus());
        assert!(editor.restore_view_layout(layout, |state| (0, state), |_| Some(id)));
    }

    #[tokio::test]
    async fn panes_restore_independent_directed_unicode_selections() {
        let input = "#[|a]#e\u{301}界\nb𝄞cd\n";
        let (mut source, _store) = editor(input);
        let id = doc!(source).id();
        let first = Selection::new(
            [Range::new(1, 4), Range::new(8, 5)].into_iter().collect(),
            1,
        );
        let second = Selection::single(3, 1);
        let view = source.tree.focus();
        doc_mut!(source).set_selection(view, first.clone());
        source.switch(id, Action::VerticalSplit);
        let view = source.tree.focus();
        doc_mut!(source).set_selection(view, second.clone());

        let layout = source
            .tree
            .snapshot(|view| Some(ViewSnapshot::capture(&source, view, |_| Some(0))))
            .unwrap();
        let bytes = serde_json::to_vec(&layout).unwrap();
        let (mut target, _target_store) = editor(input);
        restore(&mut target, serde_json::from_slice(&bytes).unwrap());
        assert_eq!(target.tree.views().count(), 2);
        for (view, focused) in target.tree.views() {
            assert_eq!(
                doc!(target).selection(view.id),
                if focused { &second } else { &first }
            );
        }
    }

    #[tokio::test]
    async fn shortened_and_deleted_rows_clamp_and_merge_at_eof() {
        let (mut source, _store) = editor("#[|a]#bcdef\nabc\nxyz\n");
        let view = source.tree.focus();
        let ranges = [Range::new(5, 0), Range::new(8, 10), Range::new(14, 12)];
        doc_mut!(source).set_selection(view, Selection::new(ranges.into_iter().collect(), 2));
        let layout = source
            .tree
            .snapshot(|view| Some(ViewSnapshot::capture(&source, view, |_| Some(0))))
            .unwrap();
        let (mut target, _target_store) = editor("#[|e\u{301}]#\n");
        restore(&mut target, layout);
        let selection = doc!(target).selection(target.tree.focus());
        assert_eq!(selection.ranges(), &[Range::new(2, 0), Range::point(3)]);
        assert_eq!(selection.primary_index(), 1);
    }

    #[tokio::test]
    async fn legacy_pane_uses_grapheme_cursor() {
        let (mut target, _store) = editor("#[|e\u{301}]#界z\n");
        let layout = target
            .tree
            .snapshot(|_| {
                Some(
                    serde_json::from_value(serde_json::json!({
                        "cursor": {"row": 0, "col": 1},
                        "anchor": {"row": 0, "col": 0},
                        "horizontal_offset": 0,
                        "vertical_offset": 0
                    }))
                    .unwrap(),
                )
            })
            .unwrap();
        restore(&mut target, layout);
        assert_eq!(
            doc!(target).selection(target.tree.focus()),
            &Selection::single(2, 3)
        );
    }

    #[test]
    fn oversized_selection_keeps_the_directed_primary_only() {
        let text = Rope::from("ab".repeat(MAX_SELECTION_RANGES + 1));
        let ranges = (0..=MAX_SELECTION_RANGES)
            .map(|i| Range::new(i * 2 + 1, i * 2))
            .collect();
        let selection = Selection::new(ranges, MAX_SELECTION_RANGES);
        let saved = SelectionSnapshot::capture(text.slice(..), &selection);
        let restored = saved.resolve(text.slice(..)).unwrap();
        assert_eq!(restored.ranges(), &[selection.primary()]);
    }
}
