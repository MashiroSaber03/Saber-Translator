//! #17520: a Gradient tool drag starts only once the pointer has moved at least 4 screen pixels
//! from the press. A press, a move of 3 pixels and a release change nothing (no layer, no History
//! state), in both the live and the Classic gradient mode; 4 pixels or more draw as before.

use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::ToolEvent;
use crate::state::Tool;

/// An 800x600 RGB document with an empty pixel layer "Top" active, the Gradient tool and the
/// view at `zoom` (1 = 100 %).
fn app(classic: bool, zoom: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = classic;
    app.sync_views();
    let v = &mut app.ui.views[0];
    v.zoom = zoom;
    // The press point in the middle of the view, so it is on the canvas at every zoom.
    v.center = [100.0, 300.0];
    v.clear_pending();
    app
}

fn none() -> egui::Modifiers {
    egui::Modifiers::NONE
}

/// Press at (100, 300) in document pixels, move `moves` along x, release at the last one.
fn drag(app: &mut PhotocraftApp, moves: &[f64]) {
    crate::canvas::tool_event(app, ToolEvent::Down { x: 100.0, y: 300.0, pressure: 1.0 }, none());
    for &x in moves {
        crate::canvas::tool_event(app, ToolEvent::Move { x, y: 300.0, pressure: 1.0 }, none());
    }
    let x = moves.last().copied().unwrap_or(100.0);
    crate::canvas::tool_event(app, ToolEvent::Up { x, y: 300.0 }, none());
}

/// (layer count, History length, the Top layer's pixels as painted bounds).
fn state(app: &PhotocraftApp) -> (usize, usize, photocraft_geom::Rect) {
    let st = app.session.active().unwrap();
    let top = st.doc.layers.iter().find(|l| l.name == "Top").and_then(|l| l.surface()).map_or(photocraft_geom::Rect::EMPTY, |s| s.content_bounds());
    (st.doc.layers.len(), st.history.past_len(), top)
}

#[test]
fn a_drag_under_4_pixels_changes_nothing() {
    for classic in [false, true] {
        for moves in [&[101.0][..], &[103.0], &[101.0, 103.0]] {
            let mut app = app(classic, 1.0);
            let before = state(&app);
            drag(&mut app, moves);
            assert_eq!(state(&app), before, "classic {classic}, moves {moves:?}: no layer, no History state, no pixels");
        }
    }
}

#[test]
fn a_drag_of_4_pixels_or_more_draws() {
    for classic in [false, true] {
        for moves in [&[104.0][..], &[105.0], &[110.0], &[103.0, 106.0]] {
            let mut app = app(classic, 1.0);
            let before = state(&app);
            drag(&mut app, moves);
            let after = state(&app);
            assert_eq!(after.1, before.1 + 1, "classic {classic}, moves {moves:?}: one History state");
            if classic {
                assert_ne!(after.2, before.2, "classic {classic}, moves {moves:?}: the Top layer is painted");
            } else {
                assert_eq!(after.0, before.0 + 1, "moves {moves:?}: a Gradient Fill layer");
            }
        }
    }
}

#[test]
fn a_drag_that_started_draws_even_when_it_comes_back() {
    let mut app = app(false, 1.0);
    let before = state(&app);
    drag(&mut app, &[110.0, 102.0]);
    assert_eq!(state(&app).0, before.0 + 1);
}

#[test]
fn a_drag_that_started_and_ends_on_the_press_point_changes_nothing() {
    // A zero-length gradient has no direction; main drew nothing for it either.
    for classic in [false, true] {
        let mut app = app(classic, 1.0);
        let before = state(&app);
        drag(&mut app, &[110.0, 100.0]);
        assert_eq!(state(&app), before, "classic {classic}: no layer, no History state, no pixels");
    }
}

#[test]
fn the_threshold_is_in_screen_pixels_at_other_zooms() {
    // At 200 % two document pixels are 4 screen pixels: the drag starts.
    let mut app = app(false, 2.0);
    let before = state(&app);
    drag(&mut app, &[102.0]);
    assert_eq!(state(&app).0, before.0 + 1, "200 %: 2 px = 4 screen pixels draws");
    // At 50 % six document pixels are 3 screen pixels: nothing happens.
    let mut app = self::app(false, 0.5);
    let before = state(&app);
    drag(&mut app, &[106.0]);
    assert_eq!(state(&app), before, "50 %: 6 px = 3 screen pixels changes nothing");
}

#[test]
fn on_a_2x_display_100_percent_still_takes_4_document_pixels() {
    // 100 % shows one document pixel per screen pixel, half a point at 2 pixels per point: the threshold is 4 screen
    // pixels, as the reference application measures it at 100 %.
    for (moves, draws) in [(&[103.0][..], false), (&[104.0], true)] {
        let mut app = app(false, 1.0);
        app.ctx().set_pixels_per_point(2.0);
        crate::canvas::testing::frame(&mut app);
        let before = state(&app);
        drag(&mut app, moves);
        assert_eq!(state(&app).0 == before.0 + 1, draws, "moves {moves:?} at 2 pixels per point");
    }
}
