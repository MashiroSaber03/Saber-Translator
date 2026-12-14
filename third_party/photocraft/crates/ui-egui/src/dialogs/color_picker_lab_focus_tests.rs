//! #19716: in a Lab document the Color Picker opens with `L:` focused, elsewhere with `#`.

use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::*;

fn app_harness() -> egui_kittest::Harness<'static, Box<PhotocraftApp>> {
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
    });
    h.run_steps(8);
    h
}

/// The accessible name of the field with keyboard focus once the foreground picker opened over a new document in
/// `mode`, and after Tab.
fn focused_on_open(mode: &str) -> (String, String) {
    let mut h = app_harness();
    h.state_mut().run("file.new", json!({"width": 64, "height": 64, "mode": "rgb", "depth": 8})).unwrap();
    if mode != "rgb" {
        h.state_mut().run(&format!("image.mode.{mode}"), json!({})).unwrap();
    }
    open(h.state_mut(), "foreground");
    h.run_steps(6);
    let focused = |h: &egui_kittest::Harness<'static, Box<PhotocraftApp>>| {
        h.root().query_all(egui_kittest::kittest::by()).find(|node| node.is_focused()).and_then(|node| node.accesskit_node().label()).unwrap_or_default()
    };
    let first = focused(&h);
    h.key_press(egui::Key::Tab);
    h.run_steps(2);
    (first, focused(&h))
}

#[test]
fn a_lab_document_opens_the_picker_on_lightness_and_tab_goes_to_a() {
    let (first, next) = focused_on_open("lab");
    assert_eq!(first, "Lightness");
    assert_eq!(next, "Green-red");
}

#[test]
fn rgb_and_indexed_documents_keep_the_hex_field_focused() {
    for mode in ["rgb", "indexedColor"] {
        let (first, _) = focused_on_open(mode);
        assert_eq!(first, "Hex color", "{mode}");
    }
}
