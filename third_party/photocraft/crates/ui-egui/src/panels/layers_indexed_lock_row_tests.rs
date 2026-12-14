//! The Lock row is greyed in an Indexed Color document only (#17606).

use craft::layers::ui::tree::LayerTree;
use serde_json::json;

use super::PhotoLayers;
use crate::PhotocraftApp;

/// Whether the Layers panel offers the locks for the active layer of a new transparent document in `mode`.
fn locks_enabled(mode: &str) -> bool {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let made = if mode == "indexed" { "rgb" } else { mode };
    app.run("file.new", json!({"width": 8, "height": 8, "mode": made, "background": "transparent"})).unwrap();
    if mode == "indexed" {
        app.run("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": true})).unwrap();
    }
    let st = app.session.active().expect("open document");
    PhotoLayers::new(&app, st, &Default::default(), false, None).properties().expect("an active layer").locks_enabled
}

#[test]
fn the_lock_row_is_greyed_in_indexed_color_only() {
    assert!(!locks_enabled("indexed"), "Indexed Color greys the Lock row");
    for mode in ["rgb", "grayscale", "cmyk", "lab"] {
        assert!(locks_enabled(mode), "{mode} keeps the Lock row");
    }
}
