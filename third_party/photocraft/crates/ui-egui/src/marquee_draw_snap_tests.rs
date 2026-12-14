//! #16862: a drawn Rectangular Marquee's corners don't snap to other layers' edges and centres or to the canvas edge,
//! as in the reference application; guides and the grid still pull them.

use serde_json::json;

use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// The epic's test document: 1000 x 800, white Background, A red (100,100)-(300,260), C green (400,100)-(500,200)
/// and B blue (600,400)-(750,520) on top and active; the Rectangular Marquee with View > Snap and Smart Guides on, the
/// view fitted (below 100 %, so each snap reaches further in document pixels than at 100 %).
fn test_document() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, rect, color) in [("A", [100, 100, 200, 160], "#ff0000"), ("C", [400, 100, 100, 100], "#00ff00"), ("B", [600, 400, 150, 120], "#0000ff")] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        app.run("edit.fill", json!({"color": color})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::RectMarquee;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    app
}

/// Draws a marquee from `from` to `to` and returns the selection's bounds as `[x0, y0, x1, y1]`.
fn marquee(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) -> Option<[i32; 4]> {
    let m = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
    let r = app.session.active().unwrap().doc.selection.as_ref()?.content_bounds();
    Some([r.x0, r.y0, r.x1, r.y1])
}

/// `got` is where the pointer went (`drawn`, give or take the pixel a fitted view rounds to) and not on `target`.
fn stays(got: i32, drawn: f64, target: i32, what: &str) {
    assert!((f64::from(got) - drawn).abs() <= 1.0, "{what}: drawn at {drawn}, selected at {got}");
    assert_ne!(got, target, "{what}: pulled onto {target}");
}

#[test]
fn corners_beside_a_layers_edges_stay_where_drawn() {
    let mut app = test_document();
    let [x0, _, x1, _] = marquee(&mut app, [104.0, 150.0], [298.0, 200.0]).unwrap();
    stays(x0, 104.0, 100, "4 px right of A's left edge");
    stays(x1, 298.0, 300, "2 px left of A's right edge");
    // 3 px below A's and C's top edges and 3 px right of C's centre line (x 450).
    let [x0, y0, _, _] = marquee(&mut app, [453.0, 103.0], [700.0, 300.0]).unwrap();
    stays(x0, 453.0, 450, "beside C's centre line");
    stays(y0, 103.0, 100, "below the top edges");
}

#[test]
fn a_corner_three_pixels_inside_the_canvas_edge_is_not_pulled_to_it() {
    let mut app = test_document();
    let [_, _, x1, y1] = marquee(&mut app, [800.0, 600.0], [997.0, 797.0]).unwrap();
    stays(x1, 997.0, 1000, "3 px inside the right edge");
    stays(y1, 797.0, 800, "3 px inside the bottom edge");
}

#[test]
fn guides_still_pull_the_corners() {
    let mut app = test_document();
    app.run("view.newGuide", json!({"orientation": "vertical", "position": 320})).unwrap();
    app.run("view.newGuide", json!({"orientation": "horizontal", "position": 320})).unwrap();
    let [_, _, x1, y1] = marquee(&mut app, [104.0, 150.0], [317.0, 317.0]).unwrap();
    assert_eq!([x1, y1], [320, 320], "the corner on both guides");
}

#[test]
fn the_grid_still_pulls_the_corners() {
    let mut app = test_document();
    app.ui.view.snap_to.grid = true;
    app.ui.extras.grid = true;
    let step = {
        let prefs = app.session.prefs();
        let g = &prefs.guides_grid_and_slices;
        let st = app.session.active().unwrap();
        let size = [st.doc.size.width as f64, st.doc.size.height as f64];
        let major = crate::rulers::grid_major_px(g, st.doc.resolution_dpi.max(1.0) as f64, size, prefs.units_and_rulers.point_size.per_inch());
        major[0] / g.subdivisions.max(1) as f64
    };
    // A grid line well away from the layers and the canvas edge, approached from 2 px short of it.
    let line = (step * (850.0 / step).floor()).round();
    assert!(line > 760.0 && line < 990.0, "a grid line between B and the canvas edge: {line}");
    let got = marquee(&mut app, [770.0, 600.0], [line - 2.0, 700.0]).unwrap();
    assert_eq!(got[2], line as i32, "the right edge on the grid line at {line}");
}
