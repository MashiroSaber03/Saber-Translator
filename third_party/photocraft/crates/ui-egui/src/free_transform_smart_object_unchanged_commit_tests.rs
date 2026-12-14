//! An untouched Free Transform box applied on a smart object adds one "Free Transform" step with the layer unchanged,
//! as the reference's does; on a pixel layer, and on Esc, nothing (measured 2026-11-29: an embedded smart object,
//! History 20 → 21 on Enter and 21 → 22 on the options bar's commit; a pixel layer 19 → 19 on both; Esc no step).

use egui::{Key, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::{PhotocraftApp, Services, Tool};

type H = Harness<'static, Box<PhotocraftApp>>;

/// A 400 × 300 document with a 200 × 150 layer at 100, 100 (the maintainer's test layer), as a smart object when
/// `smart`, under the Move tool.
fn harness(smart: bool) -> H {
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_pixels_per_point(1.0).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.run("layer.new.layer", json!({"name": "L"})).unwrap();
        app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
        app.run("edit.fill", json!({"color": "#cc6644"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        if smart {
            app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        }
        app.ui.tool = Tool::Move;
        app
    });
    h.run_steps(5);
    h
}

fn open(h: &mut H) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "edit.freeTransform", json!({})).unwrap();
    h.run_steps(4);
    assert!(h.state().ui.transform.is_some(), "Free Transform is open");
}

fn key(h: &mut H, key: Key) {
    h.key_press(key);
    h.run_steps(6);
    assert!(h.state().ui.transform.is_none(), "the box is closed: {}", h.state().ui.status);
}

/// The History steps, oldest first.
fn steps(h: &H) -> Vec<String> {
    h.state().session.active().unwrap().history.entries().iter().map(ToString::to_string).collect()
}

/// The layer as the document holds it: what any step may not change.
fn layer(h: &H) -> photocraft_doc::Layer {
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().clone()
}

#[test]
fn an_untouched_box_on_a_smart_object_adds_one_free_transform_step() {
    let mut h = harness(true);
    let (before, was) = (steps(&h), layer(&h));
    open(&mut h);
    key(&mut h, Key::Enter);
    let after = steps(&h);
    assert_eq!(after.len(), before.len() + 1, "one step: {after:?}");
    assert_eq!(after.last().map(String::as_str), Some("Free Transform"));
    assert_eq!(layer(&h), was, "the layer, its contents and its placement are unchanged");
    // The options bar's commit (the same commit as Done) adds another.
    open(&mut h);
    crate::transform_tool::commit(h.state_mut());
    h.run_steps(4);
    assert!(h.state().ui.transform.is_none());
    assert_eq!(steps(&h).len(), before.len() + 2, "{:?}", steps(&h));
    assert_eq!(layer(&h), was);
}

#[test]
fn esc_on_an_untouched_smart_object_and_enter_on_an_untouched_pixel_layer_add_no_step() {
    let mut h = harness(true);
    let before = steps(&h);
    open(&mut h);
    key(&mut h, Key::Escape);
    assert_eq!(steps(&h), before, "Esc adds no step");

    let mut h = harness(false);
    let (before, was) = (steps(&h), layer(&h));
    open(&mut h);
    key(&mut h, Key::Enter);
    assert_eq!(steps(&h), before, "a pixel layer's untouched box adds no step");
    open(&mut h);
    key(&mut h, Key::Escape);
    assert_eq!(steps(&h), before);
    assert_eq!(layer(&h), was);
}
