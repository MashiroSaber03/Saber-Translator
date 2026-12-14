//! #18634: with a layer mask targeted, the Classic gradient's Mode list greys Behind, Darker Color, Lighter Color, Hue,
//! Saturation, Color and Luminosity, the modes that need colour or transparency; every other entry stays enabled. With
//! the layer's pixels targeted again, this rule greys nothing.

use photocraft_doc::BlendMode;
use serde_json::json;

use super::mode_entries;
use crate::PhotocraftApp;
use crate::state::Tool;

const GREYED_ON_A_MASK: [BlendMode; 6] =
    [BlendMode::DarkerColor, BlendMode::LighterColor, BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity];

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = true;
    app
}

/// The greyed entries of the Mode list: `None` is Behind.
fn greyed(app: &PhotocraftApp) -> Vec<Option<BlendMode>> {
    mode_entries(app).iter().filter(|e| !e.is_enabled()).filter_map(|e| e.value().copied()).collect()
}

fn expected_on_a_mask() -> Vec<Option<BlendMode>> {
    let mut v: Vec<Option<BlendMode>> = vec![None];
    v.extend(GREYED_ON_A_MASK.map(Some));
    v.sort_by_key(|m| format!("{m:?}"));
    v
}

fn sorted(mut v: Vec<Option<BlendMode>>) -> Vec<Option<BlendMode>> {
    v.sort_by_key(|m| format!("{m:?}"));
    v
}

#[test]
fn a_targeted_layer_mask_greys_the_seven_modes() {
    let cases: [(&str, &[(&str, serde_json::Value)]); 3] = [
        ("a pixel layer's mask", &[("layer.new.layer", json!({})), ("layer.layerMask.revealAll", json!({})), ("channel.target", json!({"channel": "mask"}))]),
        ("a solid colour fill layer's mask", &[("layer.newFillLayer.solidColor", json!({"color": "#336699"})), ("channel.target", json!({"channel": "mask"}))]),
        ("a Curves adjustment layer's mask", &[("layer.newAdjustmentLayer.curves", json!({})), ("channel.target", json!({"channel": "mask"}))]),
    ];
    for (case, steps) in cases {
        let mut app = app();
        for (id, params) in steps {
            app.run(id, params.clone()).unwrap_or_else(|e| panic!("{case}: {id}: {e}"));
        }
        assert_eq!(sorted(greyed(&app)), expected_on_a_mask(), "{case}");
    }
}

#[test]
fn the_layers_pixels_targeted_again_grey_none_of_them() {
    let mut app = app();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert!(greyed(&app).is_empty(), "{:?}", greyed(&app));
}
