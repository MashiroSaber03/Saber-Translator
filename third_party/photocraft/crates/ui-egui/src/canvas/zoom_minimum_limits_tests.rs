//! #17925 (EPIC-ZOOM-TOOL #12065): the least zoom is 200 / the shorter side in percent, never above 50 % and never below
//! 0.1 %, for `ui.set` and View › Zoom Out alike.

use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{control, ctx, shown};

fn app(width: u32, height: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("prefs.set", json!({"path": "general.animatedZoom", "value": false})).unwrap();
    app.run("file.new", json!({"width": width, "height": height})).unwrap();
    app.sync_views();
    shown(&mut app);
    app
}

fn zoom(app: &PhotocraftApp) -> f64 {
    f64::from(app.ui.views[app.session.active_index().unwrap()].zoom)
}

/// The zoom `ui.set` lands on when it asks for far less than any document allows.
fn least(width: u32, height: u32) -> f64 {
    let mut app = app(width, height);
    control(&mut app, "ui.set", json!({"zoom": 0.000_01}));
    zoom(&app)
}

#[test]
fn the_least_zoom_is_capped_at_fifty_percent_and_floored_at_a_tenth_of_a_percent() {
    // Measured in the reference application; 2500 x 2500 stands for the large sizes (200 / 2500 = 0.08 %).
    for (width, height, percent) in [(1, 1, 50.0), (2, 2, 50.0), (1, 100, 50.0), (5, 5, 40.0), (1473, 817, 0.2448), (2500, 2500, 0.1)] {
        let got = least(width, height) * 100.0;
        assert!((got / percent - 1.0).abs() < 1e-3, "{width} x {height}: least zoom {got} %, expected {percent} %");
    }
}

#[test]
fn zoom_out_on_a_one_pixel_document_steps_to_the_cap_and_stops() {
    let mut app = app(1, 1);
    control(&mut app, "ui.set", json!({"zoom": 1.0}));
    let context = ctx(&app);
    let mut steps = Vec::new();
    for _ in 0..3 {
        crate::menus::invoke(&mut app, &context, "view.zoomOut", json!({})).unwrap();
        shown(&mut app);
        steps.push(zoom(&app) * 100.0);
    }
    let expected = [200.0 / 3.0, 50.0, 50.0];
    assert!(steps.iter().zip(expected).all(|(got, want)| (got / want - 1.0).abs() < 1e-3), "Zoom Out from 100 %: {steps:?}");
}
