//! #18364: a Color Lookup layer's Properties lay out as the reference application's: 3DLUT File, Abstract and Device
//! Link radio rows with their dropdowns, the Dither checkbox, Data Order and Table Order for a `.cube`, and no
//! interpolation choice; their Reset returns the layer to a new layer's state.

use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{Adjustment, LayerContent};
use serde_json::json;

use super::*;

/// The Properties panel over a document with one new Color Lookup layer, drawn in the Pro theme.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
    session.execute("layer.newAdjustmentLayer.colorLookup", json!({})).unwrap();
    let app = PhotocraftApp::new(session, crate::Services::default());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(800.0, 1200.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| super::properties::panel(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    frames(&mut h, 4);
    h
}

/// `n` frames as the app's frame runs them, so the commands a frame fired have run.
fn frames(h: &mut Harness<'_, Box<PhotocraftApp>>, n: usize) {
    for _ in 0..n {
        let ctx = h.ctx.clone();
        h.state_mut().framework_before_input(&ctx);
        h.step();
        h.state_mut().framework_before_input(&ctx);
    }
}

/// The active layer's LUT, interpolation and dither.
fn look(h: &Harness<'_, Box<PhotocraftApp>>) -> (bool, bool, bool) {
    let s = h.state().session.active().unwrap();
    match &s.doc.layer(s.active_layer.unwrap()).unwrap().content {
        LayerContent::Adjustment(Adjustment::ColorLookup { lut, tetrahedral, dither, .. }) => (lut.is_some(), *tetrahedral, *dither),
        other => panic!("not a Color Lookup layer: {}", other.kind_name()),
    }
}

/// The rows as the reference application lists them: 3DLUT File, Abstract and Device Link radios, each beside its
/// dropdown, then the Dither checkbox, and no interpolation choice.
#[test]
fn the_rows_are_three_radios_with_dropdowns_then_a_dither_checkbox() {
    let h = harness();
    let role = |label: &str| h.get_by_label(label).accesskit_node().role();
    for radio in ["3DLUT File", "Abstract", "Device Link"] {
        assert_eq!(role(radio), egui::accesskit::Role::RadioButton, "{radio}");
    }
    assert_eq!(role("Dither"), egui::accesskit::Role::CheckBox, "Dither is a checkbox, not a switch");
    let pickers: Vec<_> = h.query_all_by_role(egui::accesskit::Role::ComboBox).map(|n| n.rect()).collect();
    assert_eq!(pickers.len(), 3, "a dropdown beside each radio");
    let lut = h.get_by_label("3DLUT File").rect();
    assert!(pickers[0].min.x > lut.max.x && pickers[0].top() < lut.bottom(), "the LUT dropdown sits beside its radio");
    assert!(pickers.iter().all(|p| p.max.y <= h.get_by_label("Dither").rect().min.y), "Dither comes after the rows");
    for gone in ["Trilinear", "Tetrahedral", "Interpolation", "Data Order"] {
        assert!(h.query_by_label(gone).is_none(), "{gone} does not show for a new layer");
    }
}

/// The Abstract radio asks for a profile, as the reference application opens its Load dialog; the layer keeps its
/// LUT and the 3DLUT File radio, since no profile is applied yet.
#[test]
fn the_abstract_radio_asks_for_a_profile_and_keeps_the_lut() {
    let mut h = harness();
    let before = look(&h);
    h.get_by_label("Abstract").click();
    frames(&mut h, 3);
    assert!(h.state().file_dialog_open(), "the Load dialog opens");
    assert_eq!(look(&h), before, "nothing is applied");
}

/// `swap2.cube`: a 2³ table whose output is (b, g, r).
fn swap2() -> String {
    let mut cube = String::from("LUT_3D_SIZE 2\n");
    for b in 0..2 {
        for g in 0..2 {
            for r in 0..2 {
                cube.push_str(&format!("{b} {g} {r}\n"));
            }
        }
    }
    cube
}

/// The orders of the layer's kept file.
fn orders(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<(bool, bool)> {
    let s = h.state().session.active().unwrap();
    match &s.doc.layer(s.active_layer.unwrap()).unwrap().content {
        LayerContent::Adjustment(Adjustment::ColorLookup { source, .. }) => source.as_ref().map(|s| (s.data_order_bgr, s.table_order_rgb)),
        other => panic!("not a Color Lookup layer: {}", other.kind_name()),
    }
}

/// With a `.cube` loaded, Data Order and Table Order show as RGB / BGR radio pairs at their defaults, and a click reads
/// the file again in the new order.
#[test]
fn a_cube_shows_its_orders_and_a_click_changes_them() {
    let mut h = harness();
    let layer = h.state().session.active().unwrap().active_layer.unwrap().0;
    h.state_mut().run("layer.setAdjustment", json!({"layer": layer, "data": swap2(), "fileName": "swap2.cube"})).unwrap();
    frames(&mut h, 3);
    assert!(h.query_by_label("Data Order").is_some() && h.query_by_label("Table Order").is_some());
    assert_eq!(orders(&h), Some((false, false)));
    let data_bgr = h.query_all_by_label("BGR").next().expect("Data Order's BGR").rect().center();
    h.event(egui::Event::PointerMoved(data_bgr));
    h.get_all_by_label("BGR").next().unwrap().click();
    frames(&mut h, 3);
    assert_eq!(orders(&h), Some((true, false)), "Data Order BGR, Table Order kept");
}

#[test]
fn reset_clears_the_lut_and_restores_dither_and_tetrahedral() {
    let mut h = harness();
    let layer = h.state().session.active().unwrap().active_layer.unwrap().0;
    let edit = json!({"layer": layer, "lut": "warm", "interpolation": "trilinear", "dither": false});
    h.state_mut().run("layer.setAdjustment", edit).unwrap();
    frames(&mut h, 2);
    assert_eq!(look(&h), (true, false, false));
    h.get_by_label("Reset to defaults").click();
    frames(&mut h, 4);
    assert_eq!(look(&h), (false, true, true), "no LUT, tetrahedral, Dither on");
}

/// A 1D `.cube` has no Data Order or Table Order: the engine reads it as written whatever they say.
#[test]
fn a_1d_cube_shows_no_orders() {
    let mut h = harness();
    let layer = h.state().session.active().unwrap().active_layer.unwrap().0;
    let curve = "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n";
    h.state_mut().run("layer.setAdjustment", json!({"layer": layer, "data": curve, "fileName": "curve.cube"})).unwrap();
    frames(&mut h, 3);
    assert!(look(&h).0, "the 1D table is loaded");
    assert!(h.query_by_label("Data Order").is_none() && h.query_by_label("Table Order").is_none());
}
