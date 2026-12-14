//! Preferences ▸ Type ▸ Enable Type layer glyph alternates (#17395), through the real canvas: a mouse drag over one
//! character shows the flyout of its alternates, four to a row; a keyboard selection, a word double-click, a glyph
//! without alternates and the preference off show none.

use egui::{Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::LayerId;
use photocraft_geom::Point;
use serde_json::json;

use super::COLUMNS;
use crate::PhotocraftApp;
use crate::app::framework::BuildApp;
use crate::tools::type_tool::layout;

/// Bundled Inter maps both: "1" has eight alternates (`aalt`, `salt`, `ss05`, `ss06`), "$" has none.
const TEXT: &str = "1$ 1 word";

/// A type layer of [`TEXT`] in edit mode on the canvas, with the preference set to `on`.
fn editing(on: bool) -> (Harness<'static, Box<PhotocraftApp>>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1600, "height": 900})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = crate::state::Tool::Type;
    app.run("prefs.set", json!({"path": "type.enableGlyphAlternates", "value": on})).unwrap();
    let id = LayerId(app.run("type.create", json!({"text": TEXT, "size": 120, "x": 300, "y": 420})).unwrap()["layer"].as_u64().unwrap());
    let ctx = app.ctx().clone();
    super::super::edit_active(&mut app, &ctx).unwrap();
    let mut h = Harness::builder().allow_missing_glyphs().with_step_dt(1.0 / 60.0).with_context(app.ctx().clone()).with_size(vec2(1200.0, 800.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    h.run_steps(4);
    (h, id)
}

/// A point inside character `i`, `f` of the way along its advance, in the upper half of its line.
fn glyph(h: &mut Harness<'static, Box<PhotocraftApp>>, id: LayerId, i: usize, f: f32) -> Pos2 {
    let app = h.state_mut();
    let (l, aff, text) = layout(app, id).unwrap();
    let b = text.char_indices().nth(i).unwrap().0;
    let c = l.clusters.iter().find(|c| c.range.start == b).unwrap().clone();
    let ln = &l.lines[c.line];
    let p = aff.apply(Point::new(f64::from(c.x + c.advance * f), f64::from(ln.baseline - ln.ascent * 0.35)));
    crate::canvas::testing::to_screen(app, [p.x, p.y])
}

fn button(h: &mut Harness<'static, Box<PhotocraftApp>>, p: Pos2, pressed: bool, modifiers: Modifiers) {
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers });
    h.run_steps(1);
}

/// A mouse drag from character `from` to character `to` (inclusive): from the left of one to the right of the other.
fn drag_over(h: &mut Harness<'static, Box<PhotocraftApp>>, id: LayerId, from: usize, to: usize) {
    let (a, b) = (glyph(h, id, from, 0.15), glyph(h, id, to, 0.85));
    h.hover_at(a);
    h.run_steps(1);
    button(h, a, true, Modifiers::NONE);
    for k in 1..=6 {
        h.hover_at(a + (b - a) * (k as f32 / 6.0));
        h.run_steps(1);
    }
    button(h, b, false, Modifiers::NONE);
}

fn key(h: &mut Harness<'static, Box<PhotocraftApp>>, key: egui::Key, modifiers: Modifiers) {
    h.event(egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.run_steps(1);
}

/// Passes enough for the flyout's wait, at 60 a second.
fn wait(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.run_steps(240);
}

fn selection(h: &Harness<'static, Box<PhotocraftApp>>) -> (usize, usize) {
    let e = h.state().ui.text_edit.clone().expect("the edit stays open");
    (e.anchor.min(e.caret), e.anchor.max(e.caret))
}

/// Whether the flyout is in the accessibility tree.
fn flyout(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.query_all_by_label("Glyph alternates").next().is_some()
}

/// The flyout's cells on screen, in the grid's order.
fn cells(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<egui::Rect> {
    let mut out = Vec::new();
    for n in 1.. {
        let name = format!("Alternate {n} of ");
        let Some(node) = h.query_by_label_contains(&name) else { break };
        out.push(node.rect());
    }
    out
}

#[test]
fn mouse_selection_of_one_character_shows_its_alternates_four_to_a_row() {
    let (mut h, id) = editing(true);
    drag_over(&mut h, id, 0, 0);
    assert_eq!(selection(&h), (0, 1), "the drag selects the one character");
    wait(&mut h);
    assert!(flyout(&h), "the flyout shows after the wait");
    let cells = cells(&h);
    assert!(cells.len() > COLUMNS, "more than one row of alternates: {}", cells.len());
    // Four to a row: the first row runs left to right, and the fifth cell starts the next row under the first.
    for w in cells[..COLUMNS].windows(2) {
        assert!(w[1].left() > w[0].left() && (w[1].center().y - w[0].center().y).abs() < 1.0, "one row: {w:?}");
    }
    assert!(cells[COLUMNS].top() > cells[0].bottom() - 1.0 && (cells[COLUMNS].left() - cells[0].left()).abs() < 1.0, "row two: {cells:?}");
    // The flyout hangs under the character.
    let char_bottom = glyph(&mut h, id, 0, 0.5).y;
    assert!(cells[0].top() > char_bottom, "under the selection: {} vs {char_bottom}", cells[0].top());
    // Typing goes on in the editor while it shows.
    assert!(h.state().ui.text_edit.is_some());
}

#[test]
fn no_flyout_for_a_glyph_without_alternates_or_more_than_one_character() {
    let (mut h, id) = editing(true);
    drag_over(&mut h, id, 1, 1);
    assert_eq!(selection(&h), (1, 2));
    wait(&mut h);
    assert!(!flyout(&h), "\"$\" has no alternates in the face");
    drag_over(&mut h, id, 0, 2);
    assert_eq!(selection(&h), (0, 3));
    wait(&mut h);
    assert!(!flyout(&h), "three characters selected");
}

#[test]
fn keyboard_selection_and_word_double_click_show_no_flyout() {
    let (mut h, id) = editing(true);
    // Shift+Right Arrow over the first character, from a click before it.
    let p = glyph(&mut h, id, 0, 0.1);
    h.hover_at(p);
    h.run_steps(1);
    button(&mut h, p, true, Modifiers::NONE);
    button(&mut h, p, false, Modifiers::NONE);
    h.run_steps(30);
    assert_eq!(selection(&h), (0, 0));
    key(&mut h, egui::Key::ArrowRight, Modifiers::SHIFT);
    assert_eq!(selection(&h), (0, 1), "Shift+Right selects the character");
    wait(&mut h);
    assert!(!flyout(&h), "a keyboard selection");
    // A double-click on the one-character word "1" selects that one character.
    let p = glyph(&mut h, id, 3, 0.5);
    h.hover_at(p);
    h.run_steps(1);
    for pressed in [true, false, true, false] {
        button(&mut h, p, pressed, Modifiers::NONE);
    }
    h.run_steps(1);
    assert_eq!(selection(&h), (3, 4), "the double-click selects the word");
    wait(&mut h);
    assert!(!flyout(&h), "a word double-click");
}

#[test]
fn preference_off_shows_no_flyout() {
    let (mut h, id) = editing(false);
    drag_over(&mut h, id, 0, 0);
    assert_eq!(selection(&h), (0, 1));
    wait(&mut h);
    assert!(!flyout(&h));
}

#[test]
fn choosing_an_alternate_only_changes_the_selected_glyphs_style() {
    let (mut h, id) = editing(true);
    drag_over(&mut h, id, 0, 0);
    wait(&mut h);
    let tile = cells(&h)[0].center();
    h.hover_at(tile);
    h.run_steps(2);
    button(&mut h, tile, true, Modifiers::NONE);
    button(&mut h, tile, false, Modifiers::NONE);
    h.run_steps(2);
    let layer = super::text_layer(&h.state().session.active().unwrap().doc, id).unwrap();
    assert_eq!(layer.text, TEXT);
    let runs = layer.char_runs();
    assert_eq!(runs[0].len, 1);
    assert!(runs[0].style.features.iter().any(|f| photocraft_text::glyphs::is_alternate_feature(&f.tag)));
    assert!(runs[1..].iter().all(|r| r.style.features.is_empty()));
}
