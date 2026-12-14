//! #17359: the eye's right-click menu starts with Hide this layer (Show this layer on a hidden row) and Show/Hide all
//! other layers; the first runs as a click on the eye, the second as Alt-click on it. #18489: the colour entries still
//! colour the layer.

use egui::Modifiers;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, click, layer_id, menu_item, right_click};

/// 400 × 300 with Background, "Middle" and "Top"; the Layers panel showing.
fn harness() -> H {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Middle"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    crate::layers_panel_nodes::harness(s)
}

fn visible(h: &H, name: &str) -> bool {
    let id = layer_id(h.state(), name);
    h.state().session.active().unwrap().doc.layer(id).unwrap().visible
}

fn history_len(h: &H) -> usize {
    h.state().session.active().unwrap().history.entries().len()
}

/// Right-clicks `layer`'s eye and picks the menu entry `entry`.
fn pick_in_eye_menu(h: &mut H, layer: &str, entry: &str) {
    let eye = h.get_by_label(&format!("Visibility {layer}")).rect().center();
    right_click(h, eye);
    let at = menu_item(h, entry).unwrap_or_else(|| panic!("the eye menu of {layer} has no entry {entry:?}"));
    click(h, at, Modifiers::NONE);
    h.run_steps(3);
}

#[test]
fn hide_this_layer_hides_the_row_and_show_this_layer_brings_it_back() {
    let mut h = harness();
    let before = history_len(&h);
    pick_in_eye_menu(&mut h, "Middle", "Hide this layer");
    assert!(!visible(&h, "Middle"), "Hide this layer hid the row's layer");
    assert!(visible(&h, "Top") && visible(&h, "Background"), "the other layers stay shown");
    assert_eq!(history_len(&h), before + 1, "one history state, as a click on the eye");

    pick_in_eye_menu(&mut h, "Middle", "Show this layer");
    assert!(visible(&h, "Middle"), "Show this layer showed the hidden row again");
}

#[test]
fn show_hide_all_other_layers_hides_the_others_and_restores_them() {
    let mut h = harness();
    pick_in_eye_menu(&mut h, "Middle", "Show/Hide all other layers");
    assert!(visible(&h, "Middle"), "the row's layer stays shown");
    assert!(!visible(&h, "Top") && !visible(&h, "Background"), "every other layer is hidden");

    pick_in_eye_menu(&mut h, "Middle", "Show/Hide all other layers");
    assert!(visible(&h, "Top") && visible(&h, "Background"), "the second pick shows the others again, as a second Alt-click does");
}

#[test]
fn a_colour_in_the_eye_menu_still_colours_the_layer() {
    let mut h = harness();
    pick_in_eye_menu(&mut h, "Middle", "Red");
    let id = layer_id(h.state(), "Middle");
    let label = h.state().session.active().unwrap().doc.layer(id).unwrap().label;
    assert_eq!(label, photocraft_doc::LabelColor::Red, "the pick coloured the layer");
}
