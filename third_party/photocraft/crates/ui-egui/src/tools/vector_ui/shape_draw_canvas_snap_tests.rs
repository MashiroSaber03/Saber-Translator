//! #19816 (and #16864): a Shape-tool drag snaps to guides, not to other layers' edges or the canvas edges, as in the
//! reference application. Measured on a 1000 × 800 document with pixel layers A 100,100 to 300,260, C 400,100 to
//! 500,200 and B 600,400 to 750,520, Snap To Guides, Layers and Document Bounds on: a drag from 104,300 to 298,387 keeps
//! 104 and 298, one ending at 996,796 is not pulled to the canvas corner, and a vertical guide pulls the start
//! and the end with every shape tool unless View › Snap is off. The grid and the canvas centre were not measured and
//! keep snapping.

use photocraft_doc::LayerContent;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const TOOLS: [Tool; 7] = [Tool::Rectangle, Tool::EllipseShape, Tool::Triangle, Tool::Polygon, Tool::Star, Tool::Line, Tool::CustomShape];

/// The test document fitted in the window with `tool` picked and every Snap To kind of the measurement on.
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    crate::canvas::testing::open_fitted(&mut app);
    for (name, [x, y, w, h]) in [("A", [100, 100, 200, 160]), ("C", [400, 100, 100, 100]), ("B", [600, 400, 150, 120])] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": w, "height": h})).unwrap();
        app.run("edit.fill", json!({"color": "#808080"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.extras.snap = true;
    app.ui.extras.guides = true;
    app.ui.view.snap_to.guides = true;
    app.ui.view.snap_to.layers = true;
    app.ui.view.snap_to.document_bounds = true;
    app.ui.view.show.smart_guides = true;
    app.ui.tool = tool;
    app
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
}

/// The outline's bounds `[x0, y0, x1, y1]` of the shape `tool` draws from `from` to `to`, with View › Snap `snap`.
fn drawn(tool: Tool, from: [f64; 2], to: [f64; 2], snap: bool, guide: Option<f64>) -> [f64; 4] {
    let mut app = app(tool);
    if let Some(x) = guide {
        app.run("view.newGuide", json!({"orientation": "vertical", "position": x})).unwrap();
    }
    app.ui.extras.snap = snap;
    drag(&mut app, from, to);
    let st = app.session.active().unwrap();
    match &st.doc.layer(st.active_layer.unwrap()).unwrap().content {
        LayerContent::Shape(s) => {
            let (x0, y0, x1, y1) = s.path.control_bounds().unwrap();
            [x0, y0, x1, y1]
        }
        other => panic!("{tool:?}: a shape layer, got {other:?}"),
    }
}

/// A drag from 4 px inside A's left edge to 2 px inside its right edge is not pulled onto A's edges.
#[test]
fn a_drag_near_another_layer_s_edges_keeps_its_points() {
    for tool in TOOLS {
        let (from, to) = ([104.0, 300.0], [298.0, 387.0]);
        assert_eq!(drawn(tool, from, to, true, None), drawn(tool, from, to, false, None), "{tool:?}: Snap on draws as Snap off");
    }
}

/// A drag ending 4 px from the canvas corner is not pulled onto the canvas edges.
#[test]
fn a_drag_near_the_canvas_edge_keeps_its_end() {
    for tool in TOOLS {
        let (from, to) = ([800.0, 600.0], [996.0, 796.0]);
        assert_eq!(drawn(tool, from, to, true, None), drawn(tool, from, to, false, None), "{tool:?}: Snap on draws as Snap off");
    }
}

/// A vertical guide pulls the end from 3 px before it. The guide is away from the canvas centre.
#[test]
fn a_guide_pulls_the_end_of_each_shape_drag() {
    for tool in TOOLS {
        let end = drawn(tool, [520.0, 600.0], [647.0, 700.0], true, Some(650.0));
        assert_eq!(end, drawn(tool, [520.0, 600.0], [650.0, 700.0], false, None), "{tool:?}: the end on the guide");
    }
}

/// A vertical guide pulls the start from 4 px past it.
#[test]
fn a_guide_pulls_the_start_of_each_shape_drag() {
    for tool in TOOLS {
        let start = drawn(tool, [654.0, 600.0], [800.0, 700.0], true, Some(650.0));
        assert_eq!(start, drawn(tool, [650.0, 600.0], [800.0, 700.0], false, None), "{tool:?}: the start on the guide");
    }
}

/// With View > Snap off, the same drag ignores the nearby guide.
#[test]
fn snap_off_leaves_each_shape_drag_off_the_guide() {
    for tool in TOOLS {
        let off = drawn(tool, [520.0, 600.0], [647.0, 700.0], false, Some(650.0));
        assert_eq!(off, drawn(tool, [520.0, 600.0], [647.0, 700.0], false, None), "{tool:?}: Snap off ignores the guide");
    }
}

/// The canvas centre (not measured) still pulls a drag's end, as before.
#[test]
fn the_canvas_centre_still_pulls() {
    for tool in TOOLS {
        let snapped = drawn(tool, [300.0, 600.0], [497.0, 700.0], true, None);
        assert_eq!(snapped, drawn(tool, [300.0, 600.0], [500.0, 700.0], false, None), "{tool:?}: the end on the centre");
    }
}
