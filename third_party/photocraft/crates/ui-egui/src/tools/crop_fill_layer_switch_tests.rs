//! #17687: Fill: Content-Aware Fill goes back to the default entry once a layer that can't use it becomes active (a
//! smart object, an adjustment layer, the Background among other layers, #17686), and stays there when a pixel layer is
//! active again. Switching between pixel layers keeps it; several selected layers keep today's behaviour.

use craft::draw::ui::crop::CropFill;
use photocraft_doc::{Color, ColorMode, Document, SampleType, Size};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// 200 × 100: Background, "A" and "B" (pixel layers) and "Smart" (a smart object, active); the Crop tool current.
fn app() -> Box<PhotocraftApp> {
    let mut app = lone_background();
    for name in ["A", "B", "Smart"] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
    }
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app
}

/// A document of one Background layer, the Crop tool current.
fn lone_background() -> Box<PhotocraftApp> {
    let doc = Document::with_background("crop", Size::new(200, 100), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    let mut s = photocraft_engine::Session::new();
    s.add_document(doc, None);
    let mut app = PhotocraftApp::new(s, crate::Services::default());
    app.ui.tool = Tool::Crop;
    app
}

fn id(app: &PhotocraftApp, name: &str) -> u64 {
    let st = app.session.active().unwrap();
    st.doc.layers.iter().find(|l| l.name == name).map(|l| l.id.0).unwrap_or_else(|| panic!("no layer {name}"))
}

/// Makes `name` the active (and only selected) layer through `layer.select`.
fn select(app: &mut PhotocraftApp, name: &str) {
    let layer = id(app, name);
    app.run("layer.select", json!({"layer": layer})).unwrap();
}

fn fill(app: &PhotocraftApp) -> CropFill {
    app.ui.tool_options.crop.fill
}

/// Content-Aware Fill chosen on pixel layer "A".
fn content_aware_on_a() -> Box<PhotocraftApp> {
    let mut app = app();
    select(&mut app, "A");
    app.ui.tool_options.crop.fill = CropFill::ContentAware;
    app
}

#[test]
fn a_smart_object_becoming_active_resets_fill_and_it_stays_after_going_back() {
    let mut app = content_aware_on_a();
    select(&mut app, "Smart");
    assert_eq!(fill(&app), CropFill::Background, "the smart object can't use Content-Aware Fill");
    select(&mut app, "A");
    assert_eq!(fill(&app), CropFill::Background, "back on the pixel layer, Fill stays on the default entry");
}

#[test]
fn switching_between_pixel_layers_keeps_content_aware_fill() {
    let mut app = content_aware_on_a();
    select(&mut app, "B");
    assert_eq!(fill(&app), CropFill::ContentAware);
    select(&mut app, "A");
    assert_eq!(fill(&app), CropFill::ContentAware);
}

#[test]
fn the_background_among_other_layers_and_an_adjustment_layer_reset_fill() {
    let mut app = content_aware_on_a();
    select(&mut app, "Background");
    assert_eq!(fill(&app), CropFill::Background, "the Background while other layers exist");

    let mut app = content_aware_on_a();
    app.run("layer.newAdjustmentLayer.invert", json!({})).unwrap();
    assert_eq!(fill(&app), CropFill::Background, "a new adjustment layer becomes active");
}

#[test]
fn the_only_background_keeps_content_aware_fill() {
    let mut app = lone_background();
    app.ui.tool_options.crop.fill = CropFill::ContentAware;
    let background = id(&app, "Background");
    app.run("layer.select", json!({"layer": background})).unwrap();
    assert_eq!(fill(&app), CropFill::ContentAware);
}

/// Several selected layers are not measured: Fill keeps its entry, as before.
#[test]
fn several_selected_layers_keep_content_aware_fill() {
    let mut app = content_aware_on_a();
    let smart = id(&app, "Smart");
    app.run("layer.select", json!({"layer": smart, "mode": "add"})).unwrap();
    assert!(app.session.active().unwrap().selected_layers().len() > 1);
    assert_eq!(fill(&app), CropFill::ContentAware);
}
