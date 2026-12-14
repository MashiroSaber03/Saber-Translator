//! #16858: a Move-tool drag pulls a layer edge onto a target from up to 7 screen pixels away, from either side, and
//! not from 8; the reach is in screen pixels, so at 200 % it is 3 document pixels and 4 do not snap.

use serde_json::json;

use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// The epic's test document: 1000 x 800, white Background, A red (100,100)-(300,260), C green (400,100)-(500,200)
/// and B blue (600,400)-(750,520) on top and active; the Move tool without Auto-Select, View > Snap and Smart Guides
/// on, the view at `zoom` centred on `center`.
fn test_document(zoom: f32, center: [f32; 2]) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, rect, color) in [("A", [100, 100, 200, 160], "#ff0000"), ("C", [400, 100, 100, 100], "#00ff00"), ("B", [600, 400, 150, 120], "#0000ff")] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        app.run("edit.fill", json!({"color": color})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    let view = &mut app.ui.views[0];
    view.zoom = zoom;
    view.center = center;
    view.clear_pending();
    app
}

/// B's left edge.
fn b_left(app: &PhotocraftApp) -> i32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().content_bounds().x0
}

/// Drags B horizontally from its centre (675, 460) so its left edge would land on `to`, and returns where it lands.
fn drag_b_left_to(zoom: f32, center: [f32; 2], to: f64) -> i32 {
    let mut app = test_document(zoom, center);
    let m = egui::Modifiers::NONE;
    let x = 675.0 + to - 600.0;
    tool_event(&mut app, ToolEvent::Down { x: 675.0, y: 460.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: (675.0 + x) / 2.0, y: 460.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x, y: 460.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x, y: 460.0 }, m);
    assert_eq!(app.ui.views[0].zoom, zoom, "the view stayed at the zoom under test");
    b_left(&app)
}

#[test]
fn at_100_percent_seven_pixels_snap_from_either_side_and_eight_do_not() {
    // Between A's left (100) and B's centre, so the whole drag is on screen.
    let center = [390.0, 400.0];
    for to in [107.0, 93.0] {
        assert_eq!(drag_b_left_to(1.0, center, to), 100, "B's left dragged to {to} snaps onto A's at 100");
    }
    for to in [108.0, 92.0] {
        assert_eq!(drag_b_left_to(1.0, center, to), to as i32, "B's left dragged to {to} stays there");
    }
}

#[test]
fn at_200_percent_three_document_pixels_snap_and_four_do_not() {
    // C's left (400) is the target; B's left starts at 600.
    let center = [500.0, 400.0];
    for to in [403.0, 397.0] {
        assert_eq!(drag_b_left_to(2.0, center, to), 400, "B's left dragged to {to} snaps onto C's at 400");
    }
    for to in [404.0, 396.0] {
        assert_eq!(drag_b_left_to(2.0, center, to), to as i32, "B's left dragged to {to} stays there");
    }
}
