//! #12069: a canvas right-click with the Zoom tool lists Fit on Screen, 100%, 200%, Print Size, a
//! separator, Zoom In and Zoom Out, as measured in the reference application: no Fill Screen, with
//! or without a selection. The other rows keep their results and add no history state.

use serde_json::json;

use super::count_tests::{call, listed, right_click};
use super::*;

/// A 400 × 300 document, everything selected when `selection`, the Zoom tool's menu open on it.
fn zoom_menu(selection: bool) -> (Box<PhotocraftApp>, egui::Context) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    if selection {
        app.run("select.all", json!({})).unwrap();
    }
    app.sync_views();
    app.ui.tool = Tool::Zoom;
    let ctx = app.ctx().clone();
    right_click(&mut app, 100.0, 100.0);
    (app, ctx)
}

#[test]
fn the_zoom_menu_lists_the_fixed_zooms_then_the_steps_without_fill_screen() {
    for selection in [false, true] {
        let (mut app, ctx) = zoom_menu(selection);
        assert_eq!(
            listed(&mut app, &ctx),
            ["view.fitOnScreen", "view.actualPixels", "view.twoHundredPercent", "view.printSize", "―", "view.zoomIn", "view.zoomOut"],
            "selection {selection}"
        );
    }
}

#[test]
fn fill_screen_cannot_be_run_through_the_zoom_menu() {
    let (mut app, ctx) = zoom_menu(false);
    let zoom = app.ui.views[0].zoom;
    assert_eq!(call(&mut app, &ctx, "ui.context.choose", json!({"id": "view.fillScreen"}))["ok"], false);
    crate::canvas::testing::frame(&mut app);
    assert_eq!(app.ui.views[0].zoom, zoom, "the view stays where it was");
}

#[test]
fn the_remaining_rows_zoom_without_a_history_state() {
    for id in ["view.twoHundredPercent", "view.zoomIn"] {
        let (mut app, ctx) = zoom_menu(true);
        let zoom = app.ui.views[0].zoom;
        let before = app.session.active().unwrap().history.past_len();
        assert_eq!(call(&mut app, &ctx, "ui.context.choose", json!({"id": id}))["ok"], true, "{id}");
        // The canvas runs the view command the row asked of it in its next frame.
        crate::canvas::testing::frame(&mut app);
        assert!(app.ui.views[0].zoom > zoom, "{id} zooms in");
        assert_eq!(app.session.active().unwrap().history.past_len(), before, "{id} adds no history state");
    }
}
