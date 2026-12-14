//! #17688: with Delete Cropped Pixels on, the Crop options bar's Fill select reads "Transparent (default)" in a
//! document without a Background layer and "Background (default)" in one with it, and follows the Background as it
//! comes and goes while the tool is picked. With Delete Cropped Pixels off it reads "Transparent (default)" as before.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const BACKGROUND: &str = "Background (default)";
const TRANSPARENT: &str = "Transparent (default)";

/// The options bar of the Crop tool over a white document with a Background layer, Delete Cropped Pixels set to
/// `delete`.
fn bar(delete: bool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.delete_pixels = delete;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1800.0, 300.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(move |ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

/// The Fill select's shown entry.
fn fill(h: &H) -> String {
    h.get_by_role_and_label(Role::ComboBox, "Fill").accesskit_node().value().unwrap_or_default().to_owned()
}

fn has_background(h: &H) -> bool {
    h.state().session.active().is_some_and(|st| st.doc.background().is_some())
}

fn run(h: &mut H, id: &str, p: serde_json::Value) {
    h.state_mut().run(id, p).unwrap();
    h.run_steps(3);
}

#[test]
fn delete_on_reads_background_only_while_the_document_has_one() {
    let mut h = bar(true);
    assert_eq!(fill(&h), BACKGROUND, "a document with a Background layer");
    run(&mut h, "layer.new.layerFromBackground", json!({}));
    assert!(!has_background(&h));
    assert_eq!(fill(&h), TRANSPARENT, "the Background turned into a normal layer while the tool is picked");
    run(&mut h, "layer.new.backgroundFromLayer", json!({}));
    assert!(has_background(&h));
    assert_eq!(fill(&h), BACKGROUND, "a Background made from the layer while the tool is picked");
}

#[test]
fn delete_on_reads_transparent_when_the_only_layer_is_a_smart_object() {
    let mut h = bar(true);
    run(&mut h, "layer.smartObjects.convertToSmartObject", json!({}));
    assert!(!has_background(&h), "the Background became a smart object");
    assert_eq!(fill(&h), TRANSPARENT);
}

#[test]
fn delete_off_reads_transparent_with_or_without_a_background() {
    let mut h = bar(false);
    assert_eq!(fill(&h), TRANSPARENT, "a document with a Background layer");
    run(&mut h, "layer.new.layerFromBackground", json!({}));
    assert!(!has_background(&h));
    assert_eq!(fill(&h), TRANSPARENT, "a document without one");
}
