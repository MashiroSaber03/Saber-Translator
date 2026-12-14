//! #18123: Marquee inside-selection hit is one document pixel right and down of the mask.

use craft::behavior::kurbo::Point;
use craft::imaging::ui::select::SelectionProbe;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::tools::selection::PcSelection;

#[test]
fn inside_selection_is_shifted_one_pixel_right_and_down() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    // Selected columns 450..749 and rows 250..449 (width/height exclusive of the far edge).
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.run("select.rect", json!({"x": 450, "y": 250, "width": 300, "height": 200})).unwrap();
    set_zoom(&mut app, 1.0);
    let probe = PcSelection::classified_for_test(&app);

    let inside = |x: f64, y: f64| probe.inside_selection(Point::new(x, y));

    // First selected column/row: crosshair (not inside for the move cursor).
    assert!(!inside(450.5, 300.0), "column 450 stays the crosshair");
    assert!(!inside(500.0, 250.5), "row 250 stays the crosshair");

    // One pixel further in: move-selection cursor.
    assert!(inside(451.5, 300.0), "column 451 is inside");
    assert!(inside(500.0, 251.5), "row 251 is inside");

    // Last selected and one past it: still move; two past: crosshair.
    assert!(inside(749.5, 300.0), "last selected column is inside");
    assert!(inside(750.5, 300.0), "one past the selection is still inside");
    assert!(!inside(751.5, 300.0), "two past the selection is outside");
    assert!(inside(500.0, 449.5), "last selected row is inside");
    assert!(inside(500.0, 450.5), "one past the last row is still inside");
    assert!(!inside(500.0, 451.5), "two past the last row is outside");
}

/// The active view's zoom, `1.0` being 100%.
fn set_zoom(app: &mut PhotocraftApp, zoom: f32) {
    let i = app.session.active_index().unwrap();
    app.ui.views[i].zoom = zoom;
}

#[test]
fn other_zooms_and_shapes_keep_the_plain_hit() {
    let rect = json!({"x": 450, "y": 250, "width": 300, "height": 200});
    let ellipse = json!({"x": 450, "y": 250, "width": 300, "height": 200, "ellipse": true});
    let feathered = json!({"x": 450, "y": 250, "width": 300, "height": 200, "feather": 4});
    // A small hole away from the bounds' corners and edge midpoints.
    let hole = json!({"x": 650, "y": 400, "width": 10, "height": 10, "mode": "subtract"});
    let cases = [
        ("200% rectangle", vec![rect.clone()], 2.0),
        ("50% rectangle", vec![rect.clone()], 0.5),
        ("ellipse", vec![ellipse], 1.0),
        ("feathered", vec![feathered], 1.0),
        ("holed rectangle", vec![rect, hole], 1.0),
    ];
    for (what, selects, zoom) in cases {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
        for select in selects {
            app.run("select.rect", select).unwrap();
        }
        set_zoom(&mut app, zoom);
        let probe = PcSelection::classified_for_test(&app);
        let mask = app.session.active().unwrap().doc.selection.clone().unwrap();
        // Across the selection's left and top edges, and the hole's, the hit reads the pixel under the pointer,
        // unshifted.
        let edges = [(446.5, 350.0), (449.5, 350.0), (450.5, 350.0), (451.5, 350.0), (600.0, 249.5), (600.0, 250.5), (600.0, 252.5)];
        for at in edges.into_iter().chain([(649.5, 405.0), (655.5, 405.0), (660.5, 405.0), (655.0, 410.5)]) {
            let mut v = [0.0f32];
            mask.read_pixel(at.0 as i32, at.1 as i32, &mut v);
            assert_eq!(probe.inside_selection(Point::new(at.0, at.1)), v[0] > 0.0, "{what} at {at:?}");
        }
    }
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    use crate::canvas::{ToolEvent, tool_event};
    let mods = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, mods);
}

fn selection_bounds(app: &PhotocraftApp) -> Option<photocraft_geom::Rect> {
    app.session.active()?.doc.selection.as_ref().map(|s| s.content_bounds()).filter(|b| !b.is_empty())
}

/// Done when 2: a press drags the outline exactly where the move-selection cursor shows, and draws elsewhere.
#[test]
fn a_press_follows_the_shifted_cursor() {
    let start = photocraft_geom::Rect::new(450, 250, 750, 450);
    for (from, moves) in [([450.5, 300.0], false), ([451.5, 300.0], true), ([750.5, 300.0], true), ([751.5, 300.0], false)] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
        app.run("select.rect", json!({"x": 450, "y": 250, "width": 300, "height": 200})).unwrap();
        // The command, not the view field: the harness's first frame would fit the view on screen again.
        app.run("view.actualPixels", json!({})).unwrap();
        app.sync_views();
        app.ui.tool = crate::state::Tool::RectMarquee;
        drag(&mut app, from, [from[0] - 40.0, from[1] + 60.0]);
        let after = selection_bounds(&app).expect("a selection after the drag");
        if moves {
            assert_eq!(after.width(), start.width(), "a press at {from:?} moves the outline");
            assert!(after.x0 < start.x0 && after.y0 > start.y0, "the outline moved left and down from {from:?}");
        } else {
            assert_ne!(after.width(), start.width(), "a press at {from:?} draws a new selection");
        }
    }
}

/// A floating layer-mask piece has no outline of its own; its hit keeps the plain test like every floating piece.
#[test]
fn a_floating_mask_piece_keeps_the_plain_hit() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.all", json!({})).unwrap();
    app.run("layer.layerMask.revealSelection", json!({})).unwrap();
    app.run("select.rect", json!({"x": 450, "y": 250, "width": 300, "height": 200})).unwrap();
    app.run("select.float", json!({"target": "mask"})).unwrap();
    set_zoom(&mut app, 1.0);
    let probe = PcSelection::classified_for_test(&app);
    assert!(probe.floating(), "the mask part floats");
    assert!(probe.on_floating(Point::new(450.5, 300.0)), "the first selected column is on the piece");
    assert!(!probe.on_floating(Point::new(750.5, 300.0)), "the first column past it is off the piece");
}

/// A hole or an edge notch away from the eight sampled points is not a hard rectangle.
#[test]
fn a_selection_with_a_hole_or_notch_keeps_the_unshifted_hit() {
    for (x, y, at) in [(500, 300, (501.5, 301.5)), (450, 280, (450.5, 281.5))] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
        app.run("select.rect", json!({"x": 450, "y": 250, "width": 300, "height": 200})).unwrap();
        app.session
            .edit("make irregular selection", |doc, _| {
                doc.selection.as_mut().unwrap().write_pixel(x, y, &[0.0]);
                Ok(())
            })
            .unwrap();
        set_zoom(&mut app, 1.0);
        let probe = PcSelection::classified_for_test(&app);
        assert!(probe.inside_selection(Point::new(at.0, at.1)), "the selected pixel beside ({x}, {y}) uses its own coverage");
    }
}

/// Completing the shape check after the press must not change the already chosen drag kind.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn classification_completion_during_a_press_keeps_the_drag_kind() {
    use crate::canvas::{ToolEvent, tool_event};
    use craft::imaging::ui::select::{DragKind, SelectPhase};
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    // Load the rectangle as pixel data so it has no proof from the marquee constructor.
    app.session
        .edit("load selection pixels", |doc, _| {
            let rect = photocraft_geom::Rect::new(450, 250, 750, 450);
            let pixels = vec![255; (rect.width() * rect.height()) as usize];
            doc.selection = Some(photocraft_raster::Surface::from_interleaved(photocraft_color::PixelFormat::GRAY8, rect, &pixels));
            Ok(())
        })
        .unwrap();
    app.run("view.actualPixels", json!({})).unwrap();
    app.sync_views();
    app.ui.tool = crate::state::Tool::RectMarquee;
    let st = app.session.active().unwrap();
    let document = st.doc.id.0 ^ app.session.active_generation();
    let selection = st.doc.selection.clone().unwrap();
    let pending = app.canvas_tools.selection.hold_rectangle_result_for_test(document, &selection);
    // Pending uses the unshifted hit, so the first selected column starts an outline drag.
    tool_event(&mut app, ToolEvent::Down { x: 450.5, y: 300.0, pressure: 1.0 }, egui::Modifiers::NONE);
    assert!(matches!(app.canvas_tools.selection.marquee.phase(), SelectPhase::Dragging(d) if d.kind == DragKind::Outline));
    pending.send(Ok(true)).unwrap();
    tool_event(&mut app, ToolEvent::Move { x: 410.5, y: 340.0, pressure: 1.0 }, egui::Modifiers::NONE);
    assert!(matches!(app.canvas_tools.selection.marquee.phase(), SelectPhase::Dragging(d) if d.kind == DragKind::Outline));
    tool_event(&mut app, ToolEvent::Up { x: 410.5, y: 340.0 }, egui::Modifiers::NONE);
}
