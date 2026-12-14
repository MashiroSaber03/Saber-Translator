//! #19831: with View > Snap and Smart Guides on, a layer the Move tool drags is pulled to where it makes two equal gaps
//! with the layers beside it, from 8 screen pixels away (one more than an edge), as measured at 100 %. A nearer edge
//! or centre target wins; Snap off and Snap To > Layers off pull nothing.

use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A 1000 x 800 document at 100 % with white Background and the pixel layers `layers` (name, x, y, width, height),
/// the last on top and active; the Move tool without Auto-Select, Snap and Smart Guides on.
fn document(layers: &[(&str, [i64; 4])]) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    app.ui.views[0].zoom = 1.0;
    // The document centred in the frames' window: every point these tests use lands on the canvas.
    app.ui.views[0].center = [500.0, 400.0];
    app.ui.views[0].clear_pending();
    for (name, [x, y, width, height]) in layers {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#3366ff"})).unwrap();
    }
    if !layers.is_empty() {
        app.run("select.deselect", json!({})).unwrap();
    }
    app.sync_views();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    app
}

/// The issue's column: A 100,50 to 300,150, C 120,250 to 220,310 and B (150 x 80) at 600,560, away from both across
/// the column so its start position is no neighbour. Equal gaps of 100 with B's top at 410.
fn column() -> Box<PhotocraftApp> {
    document(&[("A", [100, 50, 200, 100]), ("C", [120, 250, 100, 60]), ("B", [600, 560, 150, 80])])
}

/// The issue's row: A 100,100 to 300,260, C 400,100 to 500,200 and B (150 x 120) at 600,600, away from both across
/// the row. Equal gaps of 100 with B's left edge at 600.
fn row() -> Box<PhotocraftApp> {
    document(&[("A", [100, 100, 200, 160]), ("C", [400, 100, 100, 100]), ("B", [600, 600, 150, 120])])
}

/// Drags the active layer by `by` from its centre `from` and releases it.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], by: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    let [x, y] = from;
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: x + by[0] / 2.0, y: y + by[1] / 2.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: x + by[0], y: y + by[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: x + by[0], y: y + by[1] }, m);
}

fn bounds_of(app: &PhotocraftApp, name: &str) -> photocraft_geom::Rect {
    let st = app.session.active().unwrap();
    st.doc.walk().into_iter().find(|(_, _, l)| l.name == name).unwrap().2.surface().unwrap().content_bounds()
}

/// B of the column released with its left edge at 145 and its top at `top`: where its top ends.
fn column_top_after(app: &mut PhotocraftApp, top: f64) -> i32 {
    drag(app, [675.0, 600.0], [145.0 - 600.0, top - 560.0]);
    bounds_of(app, "B").y0
}

#[test]
fn a_layer_released_up_to_8_px_from_equal_gaps_ends_on_them() {
    for top in [408.0, 412.0, 415.0, 418.0] {
        let mut app = column();
        assert_eq!(column_top_after(&mut app, top), 410, "released with its top at {top}");
    }
}

#[test]
fn a_layer_released_9_px_or_more_from_equal_gaps_stays() {
    for top in [419.0, 425.0] {
        let mut app = column();
        assert_eq!(column_top_after(&mut app, top), top as i32, "released with its top at {top}");
    }
}

#[test]
fn a_row_pulls_the_same_8_px() {
    for (left, ends) in [(608, 600), (609, 609)] {
        let mut app = row();
        drag(&mut app, [675.0, 660.0], [f64::from(left) - 600.0, 120.0 - 600.0]);
        assert_eq!(bounds_of(&app, "B").x0, ends, "released with its left edge at {left}");
    }
}

#[test]
fn a_nearer_edge_or_centre_wins() {
    // The document's centre line 400 is 4 px from the top at 404, the equal gap 6 px.
    let mut app = column();
    assert_eq!(column_top_after(&mut app, 404.0), 400);
}

/// A view setting a case turns off.
type Setting = fn(&mut PhotocraftApp);

#[test]
fn snap_off_layers_off_or_smart_guides_off_pull_nothing() {
    let cases: [(&str, Setting); 3] = [
        ("Snap off", |app| app.ui.extras.snap = false),
        ("Snap To > Layers off", |app| app.ui.view.snap_to.layers = false),
        // Not measured: keeps today's snapping, which has no equal-gap pull.
        ("Smart Guides off", |app| app.ui.view.show.smart_guides = false),
    ];
    for (what, set) in cases {
        let mut app = column();
        set(&mut app);
        assert_eq!(column_top_after(&mut app, 415.0), 415, "{what}");
    }
}

#[test]
fn the_drag_start_position_is_no_neighbour_for_equal_spacing() {
    // A 100,100 to 200,200; B starts at 350,100. Released with its left edge at 606, B would make gaps of 150 and 150
    // with A and its own start position at 600: that pull is not measured, so B stays.
    let mut app = document(&[("A", [100, 100, 100, 100]), ("B", [350, 100, 100, 100])]);
    drag(&mut app, [400.0, 150.0], [256.0, 0.0]);
    assert_eq!(bounds_of(&app, "B").x0, 606);
}

#[test]
fn stationary_point_type_layers_are_neighbours_for_equal_spacing() {
    // Two upright point-type layers in a row, B (60 x 40) beside them: B is pulled to where it makes the gap between
    // their glyph boxes again, as it is beside two raster layers.
    let mut app = document(&[]);
    let mut glyphs = Vec::new();
    for x in [100, 400] {
        let created = app.run("type.create", json!({"x": x, "y": 300, "text": "Hxg", "font": "Inter", "size": 60})).unwrap();
        let id = photocraft_doc::LayerId(created["layer"].as_u64().unwrap());
        let st = app.session.active().unwrap();
        let guides = photocraft_engine::snap::point_type_guides(&st.doc, st.doc.layer(id).unwrap()).expect("upright point type");
        glyphs.push(guides.glyphs.map(f64::round));
    }
    app.run("layer.new.layer", json!({"name": "B"})).unwrap();
    app.run("select.rect", json!({"x": 700, "y": 600, "width": 60, "height": 40})).unwrap();
    app.run("edit.fill", json!({"color": "#3366ff"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.sync_views();
    let (first, second) = (glyphs[0], glyphs[1]);
    let equal = second[2] + (second[0] - first[2]);
    // B's top 5 px below the glyph tops, so it lies across the row without lining up with an edge of either text.
    let top = first[1] + 5.0;
    drag(&mut app, [730.0, 620.0], [equal + 5.0 - 700.0, top - 600.0]);
    assert_eq!(f64::from(bounds_of(&app, "B").x0), equal, "released 5 px past the equal gap");
}
