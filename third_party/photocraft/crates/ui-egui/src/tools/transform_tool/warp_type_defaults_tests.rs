//! #12499: Warp on an unwarped type layer opens as Arc, Bend 0, H 0, V 0. Enter without a change
//! adds no step; a stored Warp Text still opens as stored. The canvas side (no mesh over type) is
//! `draw.rs`'s `warp_grid_type_tests`.

use super::*;

/// A 200 × 100 document with a type layer "Hello".
fn type_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
    app.sync_views();
    app.run("type.create", json!({"x": 10, "y": 60, "text": "Hello"})).unwrap();
    app
}

fn past(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn unwarped_type_opens_as_arc_at_zero_and_enter_adds_no_step() {
    let mut app = type_app();
    let ctx = app.ctx().clone();
    let before = past(&app);
    crate::menus::invoke(&mut app, &ctx, "edit.transform.warp", json!({})).unwrap();
    let w = session_warp(&app).warp.clone();
    assert_eq!((w.style, w.bend, w.h_distort, w.v_distort, w.vertical), (WarpStyle::Arc, 0.0, 0.0, 0.0, false));
    commit(&mut app);
    assert!(app.ui.transform.is_none(), "the box closed");
    assert_eq!(past(&app), before, "no history step");
    let st = app.session.active().unwrap();
    assert!(matches!(&st.doc.layer(st.active_layer.unwrap()).unwrap().content, LayerContent::Text(t) if t.warp.is_none()), "no Warp Text stored");
}

#[test]
fn a_stored_warp_text_still_opens_as_stored() {
    let mut app = type_app();
    let ctx = app.ctx().clone();
    let id = app.session.active().unwrap().active_layer.unwrap().0;
    app.run("type.warpText", json!({"layer": id, "style": "flag", "bend": 30, "horizontalDistortion": 10, "verticalDistortion": -5})).unwrap();
    crate::menus::invoke(&mut app, &ctx, "edit.transform.warp", json!({})).unwrap();
    let w = &session_warp(&app).warp;
    assert_eq!((w.style, w.bend, w.h_distort, w.v_distort), (WarpStyle::Flag, 30.0, 10.0, -5.0));
}
