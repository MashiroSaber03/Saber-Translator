//! #17686: the Crop options bar's Fill entry Content-Aware Fill is greyed unless a plain pixel layer is active, or the
//! Background while it is the only layer; `ui.set {cropFill: "contentAware"}` is refused with the reason while it is.
//! A selection of several layers was not measured and keeps the entry enabled.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const ENTRY: &str = "Content-Aware Fill";

/// The Crop tool's options bar over a 120 × 90 document with a Background only.
fn bar() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 120, "height": 90, "background": "white"})).unwrap();
    app.ui.tool = Tool::Crop;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1800.0, 400.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(move |ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

fn run(h: &mut H, id: &str, p: Value) -> Value {
    let out = h.state_mut().run(id, p).unwrap();
    h.run_steps(3);
    out
}

/// The id of the active layer.
fn active(h: &H) -> u64 {
    h.state().session.active().unwrap().active_layer().unwrap().0
}

/// Whether the Fill select offers Content-Aware Fill as a pickable entry: opens the select, reads the entry, closes it.
fn offered(h: &mut H) -> bool {
    h.get_by_role_and_label(Role::ComboBox, "Fill").click();
    h.run_steps(3);
    let enabled = !h.get_by_label(ENTRY).accesskit_node().is_disabled();
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    enabled
}

/// `ui.set {cropFill: "contentAware"}`: the reply's error, `None` when it was taken.
fn set_content_aware(h: &mut H) -> Option<String> {
    let ctx = h.ctx.clone();
    let (req, _rx) = ControlRequest::new("ui.set", json!({"cropFill": "contentAware"}));
    let Reply::Done(reply) = crate::control::handle(h.state_mut(), &ctx, &req) else { panic!("ui.set: expected an immediate reply") };
    let refused = reply["error"].as_str().map(str::to_owned);
    assert_eq!(reply["ok"] == json!(true), refused.is_none(), "{reply}");
    refused
}

/// Checks the entry and `ui.set` agree on `enabled` for the current active layer, and `ui.set` keeps the stored fill
/// when it refuses.
fn expect(h: &mut H, enabled: bool, case: &str) {
    h.state_mut().ui.tool_options.crop.fill = craft::draw::ui::crop::CropFill::Background;
    h.run_steps(2);
    assert_eq!(offered(h), enabled, "{case}: the entry is {}", if enabled { "enabled" } else { "greyed" });
    match set_content_aware(h) {
        None => assert!(enabled, "{case}: ui.set took the greyed entry"),
        Some(error) => {
            assert!(!enabled, "{case}: ui.set refused an enabled entry: {error}");
            assert!(error.contains(ENTRY), "{case}: the refusal names the entry: {error}");
            assert_eq!(h.state().ui.tool_options.crop.fill, craft::draw::ui::crop::CropFill::Background, "{case}: unchanged");
        }
    }
}

#[test]
fn the_background_alone_and_pixel_layers_offer_it() {
    let mut h = bar();
    expect(&mut h, true, "Background, the only layer");
    run(&mut h, "layer.new.layer", json!({"name": "Paint"}));
    expect(&mut h, true, "pixel layer");
    run(&mut h, "layer.layerMask.revealAll", json!({}));
    expect(&mut h, true, "pixel layer with a mask");
}

#[test]
fn the_background_among_other_layers_greys_it() {
    let mut h = bar();
    let background = active(&h);
    run(&mut h, "layer.new.layer", json!({"name": "Paint"}));
    run(&mut h, "layer.select", json!({"layer": background}));
    expect(&mut h, false, "Background with other layers");
}

/// A named layer kind and how to make it the active layer.
type Case = (&'static str, fn(&mut H));

#[test]
fn non_pixel_layers_grey_it() {
    let kinds: [Case; 5] = [
        ("smart object", |h| {
            run(h, "layer.new.layerViaCopy", json!({}));
            run(h, "layer.smartObjects.convertToSmartObject", json!({}));
        }),
        ("smart object with a smart filter", |h| {
            run(h, "layer.new.layerViaCopy", json!({}));
            run(h, "layer.smartObjects.convertToSmartObject", json!({}));
            run(h, "image.adjustments.invert", json!({}));
            let st = h.state().session.active().unwrap();
            let layer = st.doc.layer(st.active_layer().unwrap()).unwrap();
            assert!(matches!(&layer.content, photocraft_doc::LayerContent::Smart(so) if !so.smart_filters.is_empty()), "a smart filter");
        }),
        ("shape layer", |h| {
            run(h, "shape.create", json!({"kind": "rect", "rect": [4, 4, 20, 20], "fill": "#ff0000"}));
        }),
        ("type layer", |h| {
            run(h, "type.create", json!({"x": 4, "y": 20, "text": "A", "size": 12}));
        }),
        ("adjustment layer", |h| {
            run(h, "layer.newAdjustmentLayer.invert", json!({}));
        }),
    ];
    for (case, make) in kinds {
        let mut h = bar();
        make(&mut h);
        expect(&mut h, false, case);
    }
}

#[test]
fn a_document_of_one_smart_object_greys_it() {
    let mut h = bar();
    run(&mut h, "layer.smartObjects.convertToSmartObject", json!({}));
    assert!(h.state().session.active().unwrap().doc.background().is_none(), "no Background left");
    expect(&mut h, false, "document of one smart object");
}

/// Not measured: a selection of several layers keeps today's behaviour, even with a smart object among them.
#[test]
fn a_selection_of_several_layers_keeps_it() {
    let mut h = bar();
    run(&mut h, "layer.new.layer", json!({}));
    let paint = active(&h);
    run(&mut h, "type.create", json!({"x": 4, "y": 20, "text": "A", "size": 12}));
    run(&mut h, "layer.select", json!({"layer": paint, "mode": "add"}));
    assert!(h.state().session.active().unwrap().selected_layers().len() > 1);
    expect(&mut h, true, "several layers");
}

/// Switching the active layer re-greys the entry without another change to the options.
#[test]
fn a_layer_switch_updates_the_entry() {
    let mut h = bar();
    run(&mut h, "layer.new.layer", json!({}));
    let paint = active(&h);
    run(&mut h, "type.create", json!({"x": 4, "y": 20, "text": "A", "size": 12}));
    assert!(!offered(&mut h), "type layer: greyed");
    run(&mut h, "layer.select", json!({"layer": paint}));
    assert!(offered(&mut h), "back on the pixel layer: enabled");
}
