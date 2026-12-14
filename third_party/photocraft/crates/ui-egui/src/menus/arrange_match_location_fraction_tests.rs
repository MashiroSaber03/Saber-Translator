use serde_json::json;

use crate::{PhotocraftApp, Services};

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    for (width, height) in [(3000, 2000), (2000, 1500), (4000, 3000), (3000, 2000)] {
        app.run("file.new", json!({"width": width, "height": height, "background": "transparent"})).unwrap();
    }
    app.sync_views();
    app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 700.0));
    app.session.set_active(0);
    app
}

fn invoke(app: &mut PhotocraftApp, name: &str) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, name, json!({})).unwrap();
}

fn assert_center(view: &crate::state::View, expected: [f32; 2]) {
    for (actual, expected) in view.center.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 0.001, "expected {expected}, got {actual}");
    }
}

#[test]
fn match_location_uses_document_fractions_and_preserves_each_view() {
    let mut app = app();
    let settings = [(1.0, 0.0), (2.0, 15.0), (0.667, -30.0), (1.0, 90.0)];
    for (view, (zoom, rotation)) in app.ui.views.iter_mut().zip(settings) {
        view.zoom = zoom;
        view.rotation = rotation;
    }
    let histories: Vec<_> = app.session.documents().iter().map(|doc| doc.history.past_len()).collect();
    for (source, small, large) in [
        ([750.0, 468.0], [500.0, 351.0], [1000.0, 702.0]),
        ([2274.0, 1548.0], [1516.0, 1161.0], [3032.0, 2322.0]),
        ([2202.0, 1380.0], [1468.0, 1035.0], [2936.0, 2070.0]),
    ] {
        app.ui.views[0].center = source;
        invoke(&mut app, "window.arrange.matchLocation");
        for ((view, center), (zoom, rotation)) in app.ui.views.iter().zip([source, small, large, source]).zip(settings) {
            assert_center(view, center);
            assert_eq!((view.zoom, view.rotation), (zoom, rotation));
        }
        assert_eq!(app.ui.views[0].center, source);
        assert_eq!(app.ui.views[3].center, source, "same-size documents get the exact source center");
    }
    assert_eq!(app.session.active_index(), Some(0));
    assert!(app.session.documents().iter().map(|doc| doc.history.past_len()).eq(histories));
}

#[test]
fn match_all_uses_the_fraction_for_a_second_window_too() {
    let mut app = app();
    app.session.set_active(1);
    invoke(&mut app, "window.arrange.newWindowForDocument");
    let window = app.ui.document_windows.floating.last().unwrap().0.id;
    app.session.set_active(0);
    app.ui.views[0].center = [2202.0, 1380.0];
    app.ui.views[0].zoom = 1.5;
    app.ui.views[0].rotation = 15.0;

    invoke(&mut app, "window.arrange.matchAll");

    let second = &app.ui.window_views[&window];
    assert_center(second, [1468.0, 1035.0]);
    assert_center(&app.ui.views[1], [1468.0, 1035.0]);
    assert_eq!((second.zoom, second.rotation), (1.5, 15.0));
    assert_eq!(app.ui.views[0].center, [2202.0, 1380.0]);
}
