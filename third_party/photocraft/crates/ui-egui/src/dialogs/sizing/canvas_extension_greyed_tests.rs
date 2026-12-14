//! #14546: Canvas Size greys the "Canvas extension color" label and dropdown in a document
//! without a Background layer, and the new canvas area stays transparent there.

use craft::ui::dialog::DialogId;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::*;

const LABEL: &str = "Canvas extension color";

fn app_with(background: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 400, "height": 300, "background": background})).unwrap();
    app
}

/// Opens Canvas Size in a rendered app and returns whether every extension colour control is disabled.
fn extension_disabled(background: &str) -> bool {
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_max_steps(8).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("prefs.set", json!({"path": "interface.language", "value": "en"})).unwrap();
        app.session.execute("file.new", json!({"width": 400, "height": 300, "background": background})).unwrap();
        app
    });
    h.run_steps(4);
    open(h.state_mut(), CANVAS_COMMAND).expect("a document is open");
    h.run_steps(6);
    let controls: Vec<_> = h.query_all_by_label(LABEL).collect();
    assert!(!controls.is_empty(), "the extension colour control is shown");
    controls.iter().all(|n| n.accesskit_node().is_disabled())
}

/// Writes the extension colour as `ui.dialog.set` does.
fn set_extension(app: &mut PhotocraftApp, id: DialogId) -> Result<(), String> {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "extension", json!("white")).map(|_| ()).map_err(|e| e.to_string())
}

#[test]
fn extension_colour_is_greyed_without_a_background() {
    let mut app = app_with("transparent");
    assert!(app.session.active().unwrap().doc.background().is_none(), "the transparent document has no Background");
    let id = open(&mut app, CANVAS_COMMAND).expect("a document is open");
    assert!(set_extension(&mut app, id).is_err(), "automation can't pick an extension colour without a Background");
    assert!(extension_disabled("transparent"), "the extension colour dropdown is disabled without a Background");
}

#[test]
fn extension_colour_is_enabled_with_a_background() {
    let mut app = app_with("white");
    assert!(app.session.active().unwrap().doc.background().is_some(), "the white document has a Background");
    let id = open(&mut app, CANVAS_COMMAND).expect("a document is open");
    assert_eq!(set_extension(&mut app, id), Ok(()));
    assert!(!extension_disabled("white"), "the extension colour dropdown is enabled with a Background");
}

#[test]
fn growing_without_a_background_leaves_the_new_area_transparent() {
    let mut app = app_with("transparent");
    let id = open(&mut app, CANVAS_COMMAND).expect("a document is open");
    let ctx = app.ctx().clone();
    for (field, value) in [("width", json!(500)), ("height", json!(400)), ("anchor", serde_json::to_value(craft::behavior::Anchor9::TopLeft).unwrap())] {
        app.framework.dialogs.set_json_field(&ctx, id, field, value).unwrap_or_else(|e| panic!("{field}: {e}"));
    }
    crate::dialogs::testing::confirm(&mut app, id).unwrap();
    let doc = &app.session.active().unwrap().doc;
    assert_eq!(doc.size, photocraft_doc::Size::new(500, 400));
    assert!(doc.background().is_none());
    let mut seen = 0;
    for layer in &doc.layers {
        if let Some(surface) = layer.surface() {
            for (x, y) in [(499, 0), (0, 399), (499, 399), (450, 350)] {
                assert_eq!(surface.pixel(x, y).last().copied(), Some(0.0), "alpha at ({x}, {y})");
                seen += 1;
            }
        }
    }
    assert!(seen > 0, "the document has a pixel layer to look at");
}
