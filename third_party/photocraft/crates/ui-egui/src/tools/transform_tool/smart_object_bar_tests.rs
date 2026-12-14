//! Free Transform on a smart object: the options bar has no skew fields and no Interpolation menu, and shows a
//! greyed Anti-alias box in their place (#17883).

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const SKEW: &str = "Horizontal skew";
const INTERPOLATION: &str = "Interpolation";
const ANTI_ALIAS: &str = "Anti-alias";

fn harness(smart: bool) -> AppHarness {
    let mut h = Harness::builder().with_size(egui::vec2(2400.0, 1000.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.run("shape.create", json!({"kind": "rect", "rect": [100, 100, 100, 80], "fill": "#ff0000"})).unwrap();
        if smart {
            app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        }
        app
    });
    h.run_steps(4);
    h
}

fn open(h: &mut AppHarness, id: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, id, json!({})).unwrap();
    h.run_steps(4);
    assert!(h.state().ui.transform.is_some(), "{id} opens a transform box");
}

fn shown(h: &AppHarness, label: &str) -> bool {
    h.query_all_by_label_contains(label).next().is_some()
}

#[test]
fn a_smart_object_bar_swaps_skew_and_interpolation_for_a_greyed_anti_alias_box() {
    let mut pixels = harness(false);
    open(&mut pixels, "edit.freeTransform");
    assert!(shown(&pixels, SKEW) && shown(&pixels, INTERPOLATION), "a shape layer keeps the skew fields and the Interpolation menu");
    assert!(!shown(&pixels, ANTI_ALIAS));

    let mut smart = harness(true);
    open(&mut smart, "edit.freeTransform");
    assert!(!shown(&smart, SKEW) && !shown(&smart, INTERPOLATION));
    let anti_alias = smart.get_by_role_and_label(Role::CheckBox, ANTI_ALIAS);
    assert!(anti_alias.accesskit_node().is_disabled(), "the Anti-alias box is greyed");
}

#[test]
fn only_free_transform_changes_a_smart_objects_bar() {
    let mut smart = harness(true);
    open(&mut smart, "edit.transform.skew");
    assert!(shown(&smart, SKEW), "Edit > Transform > Skew keeps today's bar");
    assert!(!shown(&smart, ANTI_ALIAS));
}

#[test]
fn a_warped_smart_object_still_gets_the_smart_object_bar_while_its_mask_does_not() {
    let mut smart = harness(true);
    smart.state_mut().run("edit.transform.warp", json!({"style": "arc", "bend": 30})).unwrap();
    smart.run_steps(2);
    open(&mut smart, "edit.freeTransform");
    assert!(smart.state().ui.transform.as_ref().unwrap().placed.is_none(), "a stored warp opens without a placed box");
    assert!(!shown(&smart, SKEW) && !shown(&smart, INTERPOLATION));
    let anti_alias = smart.get_by_role_and_label(Role::CheckBox, ANTI_ALIAS);
    assert!(anti_alias.accesskit_node().is_disabled());
    crate::transform_tool::cancel(smart.state_mut());

    // Transforming an unlinked layer mask on that smart object keeps the ordinary pixel/mask bar.
    smart.state_mut().run("layer.layerMask.revealAll", json!({})).unwrap();
    smart.state_mut().run("layer.layerMask.linked", json!({"linked": false})).unwrap();
    smart.state_mut().ui.mask_target = true;
    open(&mut smart, "edit.freeTransform");
    assert!(shown(&smart, SKEW) && shown(&smart, INTERPOLATION));
    assert!(!shown(&smart, ANTI_ALIAS));
}
