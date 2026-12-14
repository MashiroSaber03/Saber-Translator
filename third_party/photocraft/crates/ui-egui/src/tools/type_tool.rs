//! Type tool: click to add point text, drag to add paragraph text, edit inline with a caret.
//!
//! Every edit is an engine `type.*` command carrying the session's `coalesce` key, so a whole
//! typing session is one "Edit Type" history step and automation sees exactly what the user does.
//! Offsets in [`TextEdit`] are character indices (the engine's unit); the layout works in bytes.

use std::sync::{Arc, PoisonError};

use photocraft_doc::{Document, LayerContent, LayerId, TextLayer};
use photocraft_geom::{Affine, Point};
use photocraft_text::TextLayout;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::TextEdit;

mod controls;
mod defaults;
mod editing;
mod fonts;
mod glyph_alternates;
mod host;
mod insertion_style;
mod layout;
mod options_bar;
mod panel;
mod pointer;
pub mod task_bar;
mod values;
mod vertical_cursor;

pub(crate) use controls::{canvas_controls, mask_tint};
#[cfg(test)]
pub(crate) use craft::text::ui::editor::CharToggle;
#[cfg(test)]
use defaults::apply;
#[cfg(test)]
use defaults::{default_style_params, default_styles, shown_scale};
pub use defaults::{foreground_changed, open_color_picker};
pub(crate) use defaults::{formatting_params, target, target_text};
pub(crate) use editing::special_mode_mask_layer;
pub use editing::{cancel, commit, commit_with, edit_active, edit_at, end_if_left};
pub(crate) use editing::{commit_before_selecting, end_find_match, focus_editor, step_bare_caret_size};
#[cfg(test)]
pub(crate) use editing::{step_char_metric, toggle_char_style, toggle_hyphenate};
pub(crate) use fonts::families_key;
#[cfg(test)]
use fonts::preview_text;
pub use fonts::{families, style_label, styles, warm_fonts};
pub(crate) use fonts::{finish_font_state, font_state, selected_style};
pub(crate) use host::LayerHost;
pub use layout::layout;
pub(crate) use layout::{hit_layer, offset_at, shows_own_layout};
pub use options_bar::options_bar;
pub(crate) use options_bar::styles_at;
#[cfg(test)]
pub(crate) use panel::toggle_opentype;
pub use panel::{character_panel, type_properties};
#[cfg(test)]
pub(crate) use pointer::{PathClick, path_target};
pub(crate) use pointer::{TypeSnapshot, TypeState, box_shape, create_layer, create_params, drain, tool};
pub use task_bar::show as show_task_bar;
pub(crate) use values::doc_unit;

pub const PLACEHOLDER: &str = "Lorem Ipsum";
/// The placeholder of a new paragraph box made by dragging with the Type tools, measured in Photoshop (#12046). Point
/// text keeps [`PLACEHOLDER`].
pub const PARAGRAPH_PLACEHOLDER: &str = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Quis ipsum suspendisse ultrices gravida. Risus commodo viverra maecenas accumsan lacus vel facilisis.";

fn text_layer(doc: &Document, id: LayerId) -> Option<&TextLayer> {
    match &doc.layer(id)?.content {
        LayerContent::Text(t) => Some(t),
        _ => None,
    }
}

fn byte_of(text: &str, ci: usize) -> usize {
    photocraft_text::byte_index(text, ci)
}

fn hex(c: [f32; 4]) -> String {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]))
}

fn session_key(app: &mut PhotocraftApp) -> String {
    format!("type-{}", app.ui.alloc_id())
}

fn active_doc_id(app: &PhotocraftApp) -> Option<u64> {
    app.session.active().map(|st| st.doc.id.0)
}

fn current_text(app: &PhotocraftApp, id: LayerId) -> Option<String> {
    Some(text_layer(&app.session.active()?.doc, id)?.text.clone())
}

/// The selected characters, clamped after undo/redo may have shortened the text.
pub(crate) fn selected_range(app: &PhotocraftApp) -> Option<[usize; 2]> {
    let ed = app.ui.text_edit.as_ref()?;
    let n = text_layer(&app.session.active()?.doc, LayerId(ed.layer))?.text.chars().count();
    let (a, b) = (ed.caret.min(ed.anchor).min(n), ed.caret.max(ed.anchor).min(n));
    (a < b).then_some([a, b])
}

/// The byte range of characters `a..b` of `text`.
fn byte_range(text: &str, a: usize, b: usize) -> (usize, usize) {
    let at = |c: usize| text.char_indices().nth(c).map_or(text.len(), |(i, _)| i);
    (at(a.min(b)), at(a.max(b)))
}

#[cfg(test)]
mod baseline_shift_overlay_tests;

#[cfg(test)]
mod vertical_align_buttons_tests;

#[cfg(test)]
mod vertical_cursor_tests;

#[cfg(test)]
mod canvas_tests;
#[cfg(test)]
mod ctrl_period_cancel_tests;

#[cfg(test)]
mod font_commit_tests;
#[cfg(test)]
mod font_picker_tests;
#[cfg(test)]
mod panels_toggle_tests;
#[cfg(test)]
mod paragraph_mixed_alignment_tests;

#[cfg(test)]
mod tab_key_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mask_replace_selection_tests;

#[cfg(test)]
mod commit_tests;
#[cfg(test)]
mod locked_layer_alert_tests;

#[cfg(test)]
mod ime_tests;
#[cfg(test)]
mod mask_escape_tests;

#[cfg(test)]
mod unchanged_edit_history_tests;

#[cfg(test)]
mod vertical_mask_alt_drag_tests;

#[cfg(test)]
mod special_modes_overlay_tests;

/// Enter Type mode with the byte range returned by the engine selected. A search is a view
/// operation, so opening the selection does not re-render an imported type layer or add history.
pub(crate) fn select_find_match(app: &mut PhotocraftApp, id: LayerId, range: std::ops::Range<usize>) -> Option<(String, usize, usize)> {
    let st = app.session.active()?;
    let document = st.doc.id;
    let text = text_layer(&st.doc, id)?;
    text.text.get(range.clone())?;
    if app.ui.text_edit.as_ref().is_some_and(|edit| {
        // An edit of another document (the same file opened twice repeats layer ids) does not block this one. A Type
        // Mask edit on any layer stays open: committing it would write a selection and a history state.
        edit.document.is_none_or(|doc| doc == document.0)
            && (edit.mask || edit.layer == id.0 && edit.created && photocraft_engine::type_cmds::commits_as_selection(st.doc.mode, text))
    }) {
        return None;
    }
    commit(app);
    let st = app.session.active().filter(|st| st.doc.id == document)?;
    let text = text_layer(&st.doc, id)?;
    let selected = text.text.get(range.clone())?;
    let anchor = text.text.get(..range.start)?.chars().count();
    let caret = anchor + selected.chars().count();
    let vertical = text.orientation == photocraft_doc::text::Orientation::Vertical;
    let previous_tool = app.ui.tool;
    let session = session_key(app);
    app.ui.text_edit = Some(TextEdit { layer: id.0, document: Some(document.0), caret, anchor, session: session.clone(), created: false, mask: false });
    app.ui.text_edit_return_tool = (!previous_tool.is_type()).then_some(previous_tool);
    app.ui.type_insertion_style = None;
    app.ui.tool = if vertical { crate::state::Tool::VerticalType } else { crate::state::Tool::Type };
    app.ui.mask_target = false;
    app.ui.vector_mask_target = false;
    Some((session, anchor, caret))
}
