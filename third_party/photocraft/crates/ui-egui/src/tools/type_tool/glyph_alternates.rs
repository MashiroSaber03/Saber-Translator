//! Preferences ▸ Type ▸ Enable Type layer glyph alternates (#17395): with it on, a mouse drag that selects exactly one
//! character of the text being edited shows, after a short wait, a flyout under the selection with that glyph's
//! OpenType alternates (the face's `aalt`, `salt` and stylistic-set substitutes), four to a row. Keyboard selections
//! and word double-clicks show none, and a glyph without alternates shows none.
//!
//! A pick replaces only the alternate feature on the selected character.

use std::hash::{Hash, Hasher};

use craft::behavior::{DisplayOrder, ItemSource, Selection};
use craft::font_manager::glyphs::{GlyphCell, GlyphSource, glyph_painter};
use craft::ui::contract::{Bind, SelectMode, ShowCollection as _, ShowContainer as _};
use craft::ui::list::{ThumbAspect, ThumbSize};
use craft::ui::popover::Popover;
use craft::ui::runtime::focus::Initial;
use craft::ui::tile_grid::{CaptionPlace, Tile, TileGrid};
use photocraft_doc::text::{CharStyle, FontFeature};

use super::layout::{doc_point, layout, path_warp};
use super::{LayerId, PhotocraftApp, text_layer};

/// How long the pointer's selection stays before the flyout shows, in seconds: the reference application shows it
/// after one to three seconds.
const DELAY_S: f64 = 1.0;
/// The cells in a row of the flyout, as in the reference application.
pub(crate) const COLUMNS: usize = 4;

/// The flyout's state between passes, kept in `TypeState::glyph_flyout`.
#[derive(Clone, Debug, Default)]
pub(crate) struct FlyoutState {
    /// Whether the editor was being dragged in the last pass: the pass it stops is the drag's end.
    dragging: bool,
    flyout: Option<Flyout>,
}

/// The flyout of one selected character: armed by the drag that selected it, shown once the wait is over.
#[derive(Clone, Debug)]
struct Flyout {
    /// The edit session, the type layer and the selected character's index.
    session: String,
    layer: u64,
    at: usize,
    /// The document's revision at the drag: an edit of the text under the selection (an undo) drops the flyout.
    revision: u64,
    /// When the drag ended, in the context's input time.
    since: f64,
    /// The character, its style and its alternates, read when the wait is over.
    cells: Option<Cells>,
    /// Whether the flyout is open: false once a close rule (Escape, a press outside) closed it.
    open: bool,
}

#[derive(Clone, Debug)]
struct Cells {
    c: char,
    style: CharStyle,
    alternates: Vec<FontFeature>,
}

/// Runs after the text editor each pass: arms the flyout when the editor's drag ended on one selected character, drops
/// it when the selection moved off that character, and shows it once the wait is over.
pub(super) fn after_editor(app: &mut PhotocraftApp, ui: &mut egui::Ui, view: &craft::behavior::CanvasView, id: LayerId, editor: &egui::Response) {
    let dragging = editor.dragged_by(egui::PointerButton::Primary);
    let drag_ended = std::mem::replace(&mut app.canvas_tools.type_tool.glyph_flyout.dragging, dragging) && !dragging;
    if !app.session.prefs().type_.enable_glyph_alternates {
        app.canvas_tools.type_tool.glyph_flyout.flyout = None;
        return;
    }
    let one = super::selected_range(app).filter(|[a, b]| b - a == 1).map(|[a, _]| a);
    let now = ui.input(|i| i.time);
    let session = app.ui.text_edit.as_ref().map(|ed| ed.session.clone()).unwrap_or_default();
    let revision = app.session.active().map_or(0, |st| st.revision);
    if drag_ended && let Some(at) = one {
        let flyout = Flyout { session: session.clone(), layer: id.0, at, revision, since: now, cells: None, open: true };
        app.canvas_tools.type_tool.glyph_flyout.flyout = Some(flyout);
    }
    let Some(mut flyout) = app.canvas_tools.type_tool.glyph_flyout.flyout.take() else { return };
    if flyout.session != session || flyout.layer != id.0 || flyout.revision != revision || one != Some(flyout.at) || !flyout.open {
        return;
    }
    let wait = DELAY_S - (now - flyout.since);
    if wait > 0.0 {
        craft::ui::runtime::frame::request_repaint_after(ui.ctx(), wait);
        app.canvas_tools.type_tool.glyph_flyout.flyout = Some(flyout);
        return;
    }
    if flyout.cells.is_none() {
        flyout.cells = read_cells(app, id, flyout.at);
    }
    let Some(cells) = flyout.cells.clone() else { return };
    if cells.alternates.is_empty() {
        return;
    }
    let Some(at) = below_character(app, view, id, flyout.at) else { return };
    if let Some(i) = show(ui, &cells, at, &mut flyout.open)
        && let Some(feature) = cells.alternates.get(i)
    {
        let mut features = serde_json::Map::new();
        for f in &cells.style.features {
            if photocraft_text::glyphs::is_alternate_feature(&f.tag) {
                features.insert(f.tag.clone(), serde_json::Value::Null);
            }
        }
        features.insert(feature.tag.clone(), serde_json::json!(feature.value));
        super::defaults::apply(app, serde_json::json!({"features": features}), None);
        return;
    }
    app.canvas_tools.type_tool.glyph_flyout.flyout = Some(flyout);
}

/// Character `at` of layer `id`, the style of its run, and its alternates in that style's face.
fn read_cells(app: &PhotocraftApp, id: LayerId, at: usize) -> Option<Cells> {
    let layer = text_layer(&app.session.active()?.doc, id)?;
    let (byte, c) = layer.text.char_indices().nth(at)?;
    let mut start = 0;
    let style = layer
        .char_runs()
        .iter()
        .find(|run| {
            let end = start + run.len;
            let inside = (start..end).contains(&byte);
            start = end;
            inside
        })
        .map(|run| run.style.clone())?;
    let alternates = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).fonts.glyph_alternates(&style, c);
    Some(Cells { c, style, alternates })
}

/// The screen point under the middle of character `at`: its line's descent below the baseline, along the path for
/// type on a path.
fn below_character(app: &mut PhotocraftApp, view: &craft::behavior::CanvasView, id: LayerId, at: usize) -> Option<egui::Pos2> {
    let (l, aff, text) = layout(app, id)?;
    let byte = text.char_indices().nth(at)?.0;
    let cluster = l.clusters.iter().find(|c| c.range.contains(&byte))?;
    let line = l.lines.get(cluster.line)?;
    // Type on a path: the point bends along the path, as the caret and selection do.
    let warp = path_warp(app, id, &l);
    let p = doc_point(&l, &aff, warp.as_ref(), cluster.x + cluster.advance / 2.0, line.baseline + line.descent);
    Some(view.to_screen(craft::behavior::kurbo::Point::new(p.x, p.y)))
}

/// The flyout: a grid of the alternates, [`COLUMNS`] to a row, hung under the character.
fn show(ui: &mut egui::Ui, cells: &Cells, at: egui::Pos2, open: &mut bool) -> Option<usize> {
    let source = Alternates(cells.clone());
    let family = if cells.style.font_family.is_empty() { photocraft_text::fonts::DEFAULT_FAMILY } else { &cells.style.font_family };
    // The pictures are cached by family, style and cell: the style names the character too, so the alternates of
    // another character in the same face are not taken for these.
    let key = format!("{} {:?} U+{:04X}", super::selected_style(&cells.style), cells.style.features, u32::from(cells.c));
    let ctx = ui.ctx().clone();
    let label = tl!("Glyph alternates");
    let mut selected = Selection::default();
    let _ = Popover::new(label.to_owned(), Bind::bound(open)).at_point(at).initial_focus(Initial::Keep).show(ui, |ui, _| {
        let _ = TileGrid::<usize>::new(label.to_owned())
            .thumb_size(ThumbSize::Medium)
            .caption(CaptionPlace::None)
            .select(SelectMode::Single)
            .selection(Bind::bound(&mut selected))
            .card_columns(cells.alternates.len().min(COLUMNS))
            .natural_height(true)
            .show_items(ui, &Indices(cells.alternates.len()), &mut |i, _| {
                let name = crate::i18n::fmt(tl!("Alternate {n} of {count}"), &[("n", &(i + 1).to_string()), ("count", &cells.alternates.len().to_string())]);
                Tile::new(name).thumb(ThumbAspect::SQUARE, glyph_painter(&ctx, &source, family, &key, GlyphCell::Glyph(*i as u32)))
            });
    });
    selected.items.first().copied()
}

/// The style of alternate `feature` of a character in `style`: the alternate features `style` already sets give way
/// to it.
fn alternate_style(style: &CharStyle, feature: &FontFeature) -> CharStyle {
    let mut style = style.clone();
    style.features.retain(|f| !photocraft_text::glyphs::is_alternate_feature(&f.tag));
    style.features.push(feature.clone());
    style
}

/// The pictures of the flyout's cells: cell `Glyph(i)` is alternate `i`.
struct Alternates(Cells);

impl GlyphSource for Alternates {
    fn cells(&self, _family: &str, _style: &str, _category: &str) -> Vec<GlyphCell> {
        (0..self.0.alternates.len()).map(|i| GlyphCell::Glyph(i as u32)).collect()
    }

    fn glyph(&self, _family: &str, _style: &str, cell: GlyphCell, px: u32) -> Option<egui::ColorImage> {
        let GlyphCell::Glyph(i) = cell else { return None };
        let feature = self.0.alternates.get(i as usize)?;
        let style = alternate_style(&self.0.style, feature);
        let (n, alpha) = {
            let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
            photocraft_text::glyphs::preview(&mut engine, &style, self.0.c, px)
        };
        if n == 0 {
            return None;
        }
        let pixels: Vec<u8> = alpha.iter().flat_map(|a| [255, 255, 255, *a]).collect();
        Some(egui::ColorImage::from_rgba_unmultiplied([n as usize, n as usize], &pixels))
    }

    fn ready(&self) -> bool {
        photocraft_text::try_shared().is_some()
    }

    fn revision(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (photocraft_text::fonts::shared_generation(), photocraft_text::served::generation()).hash(&mut hasher);
        hasher.finish()
    }
}

/// The flyout's cells by index.
struct Indices(usize);

impl DisplayOrder<usize> for Indices {
    fn len(&self) -> usize {
        self.0
    }

    fn key(&self, at: usize) -> usize {
        at
    }

    fn index_of(&self, key: &usize) -> Option<usize> {
        (*key < self.0).then_some(*key)
    }
}

impl ItemSource<usize> for Indices {}

#[cfg(test)]
#[path = "glyph_alternates_flyout_tests.rs"]
mod glyph_alternates_flyout_tests;
