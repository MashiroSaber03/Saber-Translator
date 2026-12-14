//! The Layers panel underlines a clipping base's name while a layer is clipped onto it, and leaves the clipped layers
//! plain (#20352).
use craft::layers::ui::tree::LayerTree;
use craft::ui::list::LabelUnderline;
use photocraft_doc::LayerId;
use serde_json::json;

use super::PhotoLayers;
use crate::PhotocraftApp;

/// Adds a layer above the active one and returns its id.
fn new_layer(app: &mut PhotocraftApp) -> LayerId {
    app.run("layer.new.layer", json!({})).unwrap();
    app.session.active().and_then(|st| st.active_layer()).expect("the new layer is active")
}

fn underlined(app: &PhotocraftApp, id: LayerId) -> bool {
    let st = app.session.active().expect("a document");
    PhotoLayers::new(app, st, &Default::default(), false, None).info(&id).underline != LabelUnderline::None
}

#[test]
fn a_clipping_base_is_underlined_until_its_last_clipped_layer_is_released() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    let background = app.session.active().and_then(|st| st.active_layer()).expect("the Background");
    let base = new_layer(&mut app);
    let clipped = new_layer(&mut app);
    let top = new_layer(&mut app);
    assert!(![background, base, clipped, top].iter().any(|id| underlined(&app, *id)), "no row is underlined before any clipping");

    app.run("layer.createClippingMask", json!({"layer": clipped.0})).unwrap();
    app.run("layer.createClippingMask", json!({"layer": top.0})).unwrap();
    assert!(underlined(&app, base), "the base of two clipped layers is underlined");
    assert!(!underlined(&app, clipped) && !underlined(&app, top), "the clipped layers themselves are not underlined");
    assert!(!underlined(&app, background), "the layer below the base is not underlined");

    app.run("layer.releaseClippingMask", json!({"layer": top.0})).unwrap();
    assert!(underlined(&app, base), "the base stays underlined while one layer is still clipped onto it");

    app.run("layer.releaseClippingMask", json!({"layer": clipped.0})).unwrap();
    assert!(!underlined(&app, base), "releasing the last clipped layer removes the underline");
}
