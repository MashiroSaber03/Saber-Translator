//! #17868: Info reports the active document's memory sizes in the normal and Quick Mask views.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::super::chrome_ui::{fmt_bytes, status_values};
use super::info_panel;
use crate::PhotocraftApp;

#[test]
fn info_shows_status_bar_document_sizes_and_updates_the_layered_total() {
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(420.0, 440.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| info_panel(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.step();
    assert!(h.query_by_label_contains("Doc:").is_none(), "no document has no size line");

    h.state_mut().run("file.new", json!({"width": 400, "height": 300, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    h.step();
    let (flat, layered) = status_values(h.state()).document_sizes.expect("the status bar has document sizes");
    assert_eq!(fmt_bytes(flat), "351.6K");
    let initial = format!("Doc: {}/{}", fmt_bytes(flat), fmt_bytes(layered));
    assert!(h.query_by_label(&initial).is_some(), "the Info line exposes {initial}");

    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().run("edit.fill", json!({"color": "#336699"})).unwrap();
    h.step();
    let (next_flat, next_layered) = status_values(h.state()).document_sizes.unwrap();
    assert_eq!(next_flat, flat, "a new layer leaves the flattened size alone");
    assert!(next_layered > layered, "a populated layer increases the layered size");
    let updated = format!("Doc: {}/{}", fmt_bytes(next_flat), fmt_bytes(next_layered));
    assert!(h.query_by_label(&updated).is_some(), "the Info line updates to {updated}");
    assert!(h.query_by_label(&initial).is_none());

    h.state_mut().run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    h.step();
    assert!(h.query_by_label(&updated).is_some(), "Quick Mask keeps the same size line");
}
