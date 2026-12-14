//! #22370: a preset warp style shows its bend handle in Warp mode, and a pointer drag on it changes Bend while the
//! style stays the preset.

use super::*;
use crate::canvas::document_display::active_view;

/// Warp mode over a 480 px square, its style `style` at Bend 50, run in the desktop app.
fn preset_harness(style: WarpStyle, vertical: bool) -> Harness {
    let mut app = app_with_square(640, photocraft_geom::Rect::new(80, 80, 560, 560));
    let ctx = app.ctx().clone();
    begin_warp(&mut app, &ctx).unwrap();
    let b = rect_of(open(&app));
    set_warp(&mut app, Warp { vertical, ..Warp::preset(style, 50.0, b) });
    settle(&mut app);
    let mut h = harness(app, egui::vec2(1400.0, 900.0));
    h.run_steps(3);
    h
}

/// Presses on `from` (a document point) and drags by `by` screen points.
fn drag_from(h: &mut Harness, from: Point, by: egui::Vec2) {
    let p = active_view(h.state()).unwrap().to_screen(from);
    h.hover_at(p);
    h.run_steps(1);
    h.drag_at(p);
    h.run_steps(1);
    for i in 1..=4 {
        h.hover_at(p + by * (i as f32 / 4.0));
        h.run_steps(1);
    }
    h.drop_at(p + by);
    h.run_steps(2);
}

#[test]
fn dragging_a_presets_bend_handle_changes_the_bend_and_keeps_the_style() {
    let mut h = preset_harness(WarpStyle::Arch, false);
    let w = session_warp(h.state()).warp.clone();
    let [x0, y0, x1, _] = w.bounds;
    let (at, _) = warp::bend_handle(&w).expect("a preset shows a bend handle");
    assert!((at.x - (x0 + x1) / 2.0).abs() < 1e-6 && at.y < y0, "an arched box's handle sits above its top centre: {at:?}");
    {
        use egui_kittest::kittest::Queryable as _;
        let handle = h.query_by_role_and_label(egui::accesskit::Role::GraphicsObject, "Bend");
        assert!(handle.is_some(), "the handle is in the accessibility tree as a graphics object named Bend");
    }
    drag_from(&mut h, at, egui::vec2(0.0, -30.0));
    let after = session_warp(h.state()).warp.clone();
    assert_eq!(after.style, WarpStyle::Arch, "the drag keeps the preset");
    assert!(after.bend > w.bend, "dragged up, the arch bends more: {} -> {}", w.bend, after.bend);
    assert!(h.state().ui.transform.is_some(), "the drag leaves Warp mode open");
    drag_from(&mut h, warp::bend_handle(&after).unwrap().0, egui::vec2(0.0, 60.0));
    assert!(session_warp(h.state()).warp.bend < after.bend, "dragged down, it bends less");
}

#[test]
fn a_vertical_presets_bend_handle_sits_on_its_left_side() {
    let h = preset_harness(WarpStyle::Arc, true);
    let w = session_warp(h.state()).warp.clone();
    let [x0, y0, _, y1] = w.bounds;
    let (at, per_unit) = warp::bend_handle(&w).expect("a preset shows a bend handle");
    assert!((at.y - (y0 + y1) / 2.0).abs() < 1e-6 && at.x < x0, "a vertical arc's handle sits left of its middle: {at:?}");
    assert!(per_unit.x.abs() > per_unit.y.abs(), "and moves sideways: {per_unit:?}");
}
