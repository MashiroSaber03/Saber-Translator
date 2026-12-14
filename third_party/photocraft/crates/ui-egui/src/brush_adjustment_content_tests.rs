//! #17640: with an adjustment layer's own content targeted (not its mask), a Brush click opens the
//! alert "Could not use the brush tool because the content of the layer is not directly editable."
//! with OK; the mask is unchanged and no History state is added. With the mask targeted the Brush
//! paints the mask as before.

use serde_json::json;

use super::brush_refusal_alert_tests::{alerts, app, refused, steps, stroke};
use super::*;

const CONTENT_ALERT: &str = "Could not use the brush tool because the content of the layer is not directly editable.";

/// The fixture's painted layer, then a Levels adjustment layer above it with its Reveal All mask.
fn levels(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = app(tool);
    app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    app.sync_views();
    let st = app.session.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    assert!(matches!(layer.content, photocraft_doc::LayerContent::Adjustment(_)) && layer.mask.is_some());
    app
}

fn mask_level(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().mask.as_ref().unwrap().surface.pixel(x, y)[0]
}

#[test]
fn the_content_targeted_gets_the_alert_and_the_mask_stays() {
    let mut app = levels(Tool::Brush);
    app.run("channel.target.composite", json!({})).unwrap();
    assert!(!app.ui.mask_target, "the content is targeted");
    refused(&mut app, CONTENT_ALERT);
    assert_eq!(mask_level(&app, 32, 32), 1.0, "the mask stays white");
}

#[test]
fn the_mask_targeted_is_painted_as_before() {
    let mut app = levels(Tool::Brush);
    assert!(app.ui.mask_target, "a new adjustment layer targets its mask");
    // The mask's own colour pair (white on black until picked) is in use: paint black.
    app.run("tools.setColors", json!({"foreground": "#000000"})).unwrap();
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty(), "no alert: {:?}", alerts(&app));
    assert_eq!(steps(&app), before + 1, "one Brush Tool state");
    assert_eq!(mask_level(&app, 32, 32), 0.0, "the mask is painted black");
}

#[test]
fn targeting_the_mask_again_paints_it() {
    let mut app = levels(Tool::Brush);
    app.run("channel.target.composite", json!({})).unwrap();
    app.run("channel.target.layerMask", json!({})).unwrap();
    assert!(app.ui.mask_target);
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    assert_eq!(steps(&app), before + 1);
}

#[test]
fn other_tools_keep_painting_the_mask() {
    // Measured for the Brush only: the Pencil (#17563) and the others keep today's behaviour.
    let mut app = levels(Tool::Pencil);
    app.run("channel.target.composite", json!({})).unwrap();
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    assert_eq!(steps(&app), before + 1);
}
