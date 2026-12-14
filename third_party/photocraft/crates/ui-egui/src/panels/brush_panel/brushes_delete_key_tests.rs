//! Delete and Backspace in the Brushes panel leave the presets alone and reach the document, where they delete the
//! active layer as from the canvas; the row menu's Delete still deletes the preset (#17650).

use craft::ui::patterns::presets::PresetView;
use egui::{Key, Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::*;
use crate::input::shortcut_dispatch::tests::{app_harness, tap};

fn kit(name: &str) -> paint::BrushPreset {
    paint::BrushPreset { name: name.into(), brush: Default::default(), builtin: false, group: "Kit".into(), folder: Vec::new(), captures: Default::default() }
}

/// The whole app over a document with Layer 1 above the Background, Layer 1 active, and the Brushes panel in front
/// listing Kit: Alpha, Beta.
fn app() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 150, "background": "white"})).expect("a document");
    app.run("layer.new.layer", json!({"name": "Layer 1"})).expect("a layer");
    *app.session.tools.presets = std::sync::Arc::new(vec![kit("Alpha"), kit("Beta")]);
    app.ui.brushes_panel.view = PresetView::List;
    app.run("window.panel.brushes", json!({})).expect("the Brushes panel shows");
    let mut h = app_harness(app);
    h.run_steps(4);
    h
}

/// The middle of the Brushes panel's row whose accessible name is `name`.
fn row(h: &Harness<'_, Box<PhotocraftApp>>, name: &str) -> Pos2 {
    let panel = crate::panel_docking::probe::group_rect(h, "brushes").expect("the Brushes panel is drawn");
    h.query_all(egui_kittest::kittest::by().label(name))
        .map(|node| node.rect())
        .find(|rect| panel.contains(rect.center()))
        .unwrap_or_else(|| panic!("the Brushes panel lists {name}"))
        .center()
}

fn click(h: &mut Harness<'_, Box<PhotocraftApp>>, at: Pos2, button: PointerButton) {
    h.hover_at(at);
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn layers(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().expect("the document").doc.layers.len()
}

fn ran(h: &Harness<'_, Box<PhotocraftApp>>, id: &str) -> usize {
    h.state().session.journal.iter().filter(|(ran, _)| ran == id).count()
}

#[test]
fn delete_and_backspace_in_the_panel_delete_the_active_layer_not_the_preset() {
    for key in [Key::Delete, Key::Backspace] {
        let mut h = app();
        let before = layers(&h);
        let at = row(&h, "Beta, 20 px");
        click(&mut h, at, PointerButton::Primary);
        assert_eq!(h.state().session.tools.current_preset.as_deref(), Some("Beta"), "the click picks Beta");
        tap(&mut h, key, Modifiers::NONE);
        let names: Vec<String> = h.state().session.tools.presets.iter().map(|p| p.name.clone()).collect();
        assert_eq!(names, ["Alpha", "Beta"], "{key:?} keeps every preset");
        assert_eq!(ran(&h, "brush.presets.delete") + ran(&h, "brush.presets.deleteGroup"), 0, "{key:?} deletes no preset or group");
        assert_eq!(layers(&h), before - 1, "{key:?} deletes the active layer, as on the canvas");
        assert_eq!(ran(&h, "layer.delete"), 1, "{key:?} is one layer deletion");
    }
}

#[test]
fn the_row_menu_delete_still_deletes_the_preset() {
    let mut h = app();
    let at = row(&h, "Beta, 20 px");
    click(&mut h, at, PointerButton::Secondary);
    let item = h.get_by_role_and_label(egui::accesskit::Role::MenuItem, "Delete").rect().center();
    click(&mut h, item, PointerButton::Primary);
    let names: Vec<String> = h.state().session.tools.presets.iter().map(|p| p.name.clone()).collect();
    assert_eq!(names, ["Alpha"], "the menu's Delete deletes Beta");
}
