//! #17927 (EPIC-ZOOM-TOOL #12065): a new document opens on the greatest zoom stop not above its Fit on Screen zoom, at
//! most 100 %, or at the least zoom when that raises the fit; View › Fit on Screen afterwards still fits exactly.

use craft::behavior::canvas::ZoomScheme;
use craft::behavior::kurbo::Size;
use craft::ui::canvas::{ViewCommands, ViewRequest};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{ctx, shown, view, window};

fn app(width: u32, height: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("prefs.set", json!({"path": "general.animatedZoom", "value": false})).unwrap();
    window(&mut app, egui::vec2(1400.0, 900.0));
    app.run("file.new", json!({"width": width, "height": height})).unwrap();
    app.sync_views();
    app
}

/// The device zoom the new document's first pass and then Fit on Screen give in a canvas of `canvas` points with
/// 16 point scroll bars, as the canvas runs the requests.
fn opened_and_fitted(app: &PhotocraftApp, canvas: egui::Vec2) -> (f64, f64) {
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, canvas);
    let target = super::view_target(app, 0, 1.0, 16.0);
    let mut v = app.ui.views[0].canvas_view(rect, 1.0, false, 1.0);
    for request in &app.ui.views[0].pending {
        request.apply(&mut v, &target, None, 1.0, &ZoomScheme::PHOTOSHOP);
    }
    let opened = v.zoom;
    ViewRequest::Command(ViewCommands::FitOnScreen).apply(&mut v, &target, None, 1.0, &ZoomScheme::PHOTOSHOP);
    (opened, v.zoom)
}

#[test]
fn a_new_document_opens_on_the_stop_below_its_fit() {
    // A view whose fit for 3000 x 2000 is 45.05 % (901 px of height for the image, 11 px above and below).
    let (opened, fit) = opened_and_fitted(&app(3000, 2000), egui::vec2(1491.0, 939.0));
    assert!((fit - 0.4505).abs() < 1e-4, "the fit itself stays unsnapped: {fit}");
    assert!((opened - 1.0 / 3.0).abs() < 1e-6, "opens at 33.333 %: {opened}");
}

#[test]
fn a_document_whose_fit_is_its_least_zoom_opens_there() {
    let (opened, fit) = opened_and_fitted(&app(300_000, 10), egui::vec2(1491.0, 939.0));
    assert!((opened - 0.2).abs() < 1e-6 && (fit - 0.2).abs() < 1e-6, "300000 x 10 opens at its least zoom, 20 %: {opened}, fit {fit}");
}

#[test]
fn the_canvas_opens_a_new_document_on_a_zoom_stop_and_fit_on_screen_still_fits() {
    let mut app = app(3000, 2000);
    shown(&mut app);
    let context = ctx(&app);
    let ppp = f64::from(context.pixels_per_point());
    let opened = view(&app).unwrap().zoom * ppp;
    crate::menus::invoke(&mut app, &context, "view.fitOnScreen", json!({})).unwrap();
    shown(&mut app);
    let fit = view(&app).unwrap().zoom * ppp;
    let (scheme, size) = (ZoomScheme::PHOTOSHOP, Size::new(3000.0, 2000.0));
    assert!(opened < fit && scheme.step(opened, 1, size) > fit, "opened at {opened}, below the fit {fit} by less than a stop");
    assert!((scheme.rung_at_or_below(opened, size) - opened).abs() < 1e-6, "{opened} is a stop");
}

#[test]
fn a_document_that_opens_in_a_floating_window_keeps_the_exact_fit() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 3000, "height": 2000})).unwrap();
    app.sync_views();
    assert_eq!(app.ui.views[0].pending, [ViewRequest::Open], "a docked tab opens on a zoom stop");
    app.session.prefs.edit(|prefs| prefs.workspace.open_documents_as_tabs = false);
    app.run("file.new", json!({"width": 3000, "height": 2000})).unwrap();
    app.sync_views();
    let floating = app.session.active_index().unwrap();
    assert!(crate::view_cmds::document_is_floating(&app, app.session.documents()[floating].doc.id), "the new document floats");
    assert_eq!(app.ui.views[floating].pending, [ViewRequest::Place(ViewCommands::FitOnScreen)], "a floating window keeps the exact fit");
}
