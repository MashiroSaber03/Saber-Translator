//! #17579: a warp committed from a Free Transform session's warp toggle on a pixel layer is one
//! History step named "Free Transform"; Edit › Transform › Warp stays "Warp". The cases the issue
//! did not measure (Edit › Transform › Warp on an open box, a box scaled before the toggle) keep
//! today's "Warp".

use craft::behavior::geometry::quad::BoxState;
use craft::behavior::kurbo::{Point, Vec2};
use craft::behavior::{EditEvent, EditEvents, GestureId, Mixed};
use craft::draw::ui::transform::{TransformEdit, TransformRequest};
use craft::imaging::ui::warp::WarpMesh;
use serde_json::json;

use super::super::warp::grid_edit;
use crate::PhotocraftApp;
use crate::transform_tool::{begin, begin_warp, commit, enter_warp};

/// A 64 px document with a pixel layer holding a red square over 8..32.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.sync_views();
    app.session.execute("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("paint", |doc, a| {
            doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(8, 8, 32, 32), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app
}

/// Ctrl+T, then the options bar's warp toggle: the session asks for a warp and gets one.
fn free_transform_then_toggle(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    begin(app, &ctx).unwrap();
    toggle(app);
}

/// The warp toggle of the open box, as the options bar sends it.
fn toggle(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    let request = app.ui.transform.as_mut().unwrap().session.apply(TransformEdit::WarpRequested, 0.0);
    assert!(matches!(request, Some(TransformRequest::NeedWarp { .. })), "the toggle asks for a warp");
    enter_warp(app, &ctx);
    assert!(app.ui.transform.as_ref().unwrap().session.warp().is_some(), "Warp mode");
}

/// A mesh drag: the bottom-right anchor (point 15) and its two handles by (+10, +6), then Enter.
/// Returns the History step names it added.
fn drag_and_commit(app: &mut PhotocraftApp) -> Vec<String> {
    let before = app.session.active().unwrap().history.entries();
    let mesh: WarpMesh = app.ui.transform.as_ref().unwrap().session.warp().unwrap().mesh.clone();
    let mut to = mesh.clone();
    for k in [15, 14, 11] {
        to.points[k] += Vec2::new(10.0, 6.0);
    }
    let gesture = GestureId::new(1);
    let mut events = EditEvents::new();
    events.push(EditEvent::begin(gesture, Mixed::Same(mesh.clone()), "Warp".into(), None));
    events.push(EditEvent::update(gesture, to.clone()));
    events.push(EditEvent::commit(gesture, Mixed::Same(mesh), to));
    grid_edit(app, &events, false);
    commit(app);
    assert!(app.ui.transform.is_none(), "committed: {}", app.ui.status);
    let after = app.session.active().unwrap().history.entries();
    after[before.len()..].to_vec()
}

fn pixels(app: &PhotocraftApp) -> Vec<f32> {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(photocraft_geom::Rect::new(0, 0, 64, 64))
}

#[test]
fn free_transform_warp_toggle_is_one_free_transform_step() {
    let mut app = app();
    free_transform_then_toggle(&mut app);
    assert_eq!(drag_and_commit(&mut app), ["Free Transform"]);
}

#[test]
fn edit_transform_warp_stays_warp() {
    let mut app = app();
    let ctx = app.ctx().clone();
    begin_warp(&mut app, &ctx).unwrap();
    assert_eq!(drag_and_commit(&mut app), ["Warp"]);
}

/// Both ways paint the same pixels: only the step's name differs.
#[test]
fn both_warps_paint_the_same_pixels() {
    let mut toggled = app();
    free_transform_then_toggle(&mut toggled);
    drag_and_commit(&mut toggled);
    let mut menu = app();
    let ctx = menu.ctx().clone();
    begin_warp(&mut menu, &ctx).unwrap();
    drag_and_commit(&mut menu);
    assert_eq!(pixels(&toggled), pixels(&menu));
}

/// Not measured, so today's "Warp": Edit › Transform › Warp while a Free Transform box is open.
#[test]
fn edit_transform_warp_on_an_open_box_stays_warp() {
    let mut app = app();
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx).unwrap();
    begin_warp(&mut app, &ctx).unwrap();
    assert_eq!(drag_and_commit(&mut app), ["Warp"]);
}

/// Not measured, so today's "Warp": a box scaled before the toggle.
#[test]
fn a_box_scaled_before_the_toggle_stays_warp() {
    let mut app = app();
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx).unwrap();
    let t = app.ui.transform.as_mut().unwrap();
    t.edit_box(|b| {
        let q = b.quad;
        *b = BoxState::new([q[0], Point::new(q[1].x + 8.0, q[1].y), Point::new(q[2].x + 8.0, q[2].y), q[3]], b.pivot);
    });
    toggle(&mut app);
    assert_eq!(drag_and_commit(&mut app), ["Warp"]);
}
