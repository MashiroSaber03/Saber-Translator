//! Point-type origins and unpadded glyph edges as Smart Guides targets (#19858).

use super::{Axis, PhotocraftApp, SnapKind, targets};
use crate::canvas::{ToolEvent, testing, tool_event, tool_event_response};
use crate::state::Tool;
use craft::behavior::kurbo::Rect;
use craft::keymap::{Mods, Platform};
use egui::Modifiers;
use photocraft_doc::LayerId;
use photocraft_engine::snap::{point_type_guides, target_rect_of};
use serde_json::json;

#[test]
fn upright_point_type_offers_its_baseline_origin_and_rounded_glyph_edges() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 900, "height": 700})).expect("open the document");
    let created = app.run("type.create", json!({"x": 400.25, "y": 300.25, "text": "Hxg", "font": "Inter", "size": 60})).expect("create upright point type");
    let id = LayerId(created["layer"].as_u64().expect("the created layer id"));
    let st = app.session.active().expect("the active document");
    let layer = st.doc.layer(id).expect("the created type layer");
    let geometry = point_type_guides(&st.doc, layer).expect("point type geometry");
    let previous = target_rect_of(&st.doc, layer).expect("the old layer bounds");
    assert_eq!(geometry.origin, [400.25, 300.25]);
    let glyphs = geometry.glyphs.map(f64::round);
    assert_ne!(glyphs, previous, "round the glyph outline instead of using the padded layer bounds");

    let current = targets(&app, 0, &[]);
    for (along, origin, start) in [(Axis::Y, 400.25, 300.25), (Axis::X, 300.25, 400.25)] {
        let target = current.nearest(along, origin, 0.01).expect("the type origin is a target");
        assert_eq!((target.kind, target.position), (SnapKind::LayerEdge, origin));
        assert_eq!(target.span.expect("an anchored guide").0, start);
        assert!(targets(&app, 0, &[id]).nearest(along, origin, 0.01).is_none(), "the dragged text cannot snap to itself");
    }
    for (along, edge) in [(Axis::Y, glyphs[0]), (Axis::Y, glyphs[2]), (Axis::X, glyphs[1]), (Axis::X, glyphs[3])] {
        let target = current.nearest(along, edge, 0.01).expect("a rounded glyph edge is a target");
        assert_eq!((target.kind, target.position), (SnapKind::LayerEdge, edge));
    }
}

#[test]
fn moving_point_type_can_snap_its_baseline_to_another_layers_edge() {
    for suspended in [false, true] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 900, "height": 700, "resolution": 72, "background": "transparent"})).expect("open a document");
        app.run("layer.new.layer", json!({"name": "Alignment target"})).expect("add the target layer");
        app.run("select.rect", json!({"x": 650, "y": 400, "width": 100, "height": 200})).expect("select the alignment area");
        app.run("edit.fill", json!({"color": "#ff0000"})).expect("make the target");
        app.run("select.deselect", json!({})).expect("clear the selection before moving a layer");
        let created = app.run("type.create", json!({"x": 400, "y": 300, "text": "Hxg", "font": "Inter", "size": 60})).expect("make the moving text");
        let id = LayerId(created["layer"].as_u64().expect("the moving layer id"));
        app.sync_views();
        app.ui.views[0].zoom = 1.0;
        app.ui.views[0].center = [450.0, 350.0];
        app.ui.views[0].clear_pending();
        app.ui.tool = Tool::Move;
        app.ui.tool_options.move_auto_select = false;
        app.ui.view.show.smart_guides = true;
        app.ui.view.snap_to.layers = true;
        app.ui.view.snap_to.guides = false;
        app.ui.view.snap_to.grid = false;
        app.ui.view.snap_to.document_bounds = false;
        app.ui.extras.snap = true;

        // Only the moving baseline comes within 3 px of the target, so a glyph anchor can't
        // provide the same positive result. The target is far enough right to leave x unchanged.
        let st = app.session.active().expect("the active document");
        assert_eq!(st.selected_layers(), &[id], "only the point type moves");
        let guides = point_type_guides(&st.doc, st.doc.layer(id).expect("the moving type")).expect("the original point type geometry");
        assert_eq!(guides.origin, [400.0, 300.0]);
        let current = targets(&app, 0, &[id]);
        let target = current.nearest(Axis::X, 400.0, 0.01).expect("the target layer has an edge at y=400");
        assert_eq!((target.kind, target.position), (SnapKind::LayerEdge, 400.0));
        let [left, top, right, bottom] = guides.glyphs;
        let (_, glyph_lines) = current.snap_rect(Rect::new(left, top + 103.0, right, bottom + 103.0), 3.0);
        assert!(glyph_lines.is_empty(), "the moved glyph box must not supply the nearest alignment: {glyph_lines:?}");

        let [x, start_y, end_y] = [421.0, 280.0, 383.0];
        testing::shown(&mut app);
        let viewport = testing::view(&app).expect("the document's canvas is visible").rect;
        for y in [start_y, end_y] {
            assert!(viewport.contains(testing::to_screen(&app, [x, y])), "the pointer must land inside the canvas");
        }
        tool_event(&mut app, ToolEvent::Down { x, y: start_y, pressure: 1.0 }, Modifiers::NONE);
        let mods = Mods { ctrl: suspended, ..Default::default() }.to_egui(Platform::current());
        let response = tool_event_response(&mut app, ToolEvent::Move { x, y: end_y, pressure: 1.0 }, mods);
        assert!(response.readout.is_some(), "the real Move gesture reports its offset");
        let baseline = response.snapped.iter().any(|line| line.along == Axis::X && line.kind == SnapKind::LayerEdge && line.position == 400.0);
        assert_eq!(baseline, !suspended, "only a real snap draws the baseline guide, got {:?}", response.snapped);
        tool_event(&mut app, ToolEvent::Up { x, y: end_y }, mods);
        let st = app.session.active().expect("the active document");
        let geometry = point_type_guides(&st.doc, st.doc.layer(id).expect("the moved type")).expect("the moved text geometry");
        assert_eq!(geometry.origin, [400.0, if suspended { 403.0 } else { 400.0 }]);
    }
}

#[test]
fn moving_point_type_still_snaps_the_previous_layer_center() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 900, "height": 700, "resolution": 72, "background": "transparent"})).expect("open the document");
    let created = app.run("type.create", json!({"x": 400, "y": 300, "text": "Hxg", "font": "Inter", "size": 60})).expect("make the moving text");
    let id = LayerId(created["layer"].as_u64().expect("the moving layer id"));
    let st = app.session.active().expect("the active document");
    let [_, top, _, bottom] = super::tree_rect(&st.doc, id).expect("the previous moving box");
    let target = top.midpoint(bottom) + 100.0;
    let guides = point_type_guides(&st.doc, st.doc.layer(id).expect("the moving type")).expect("the type geometry");
    assert!([guides.glyphs[1], guides.glyphs[3], guides.origin[1]].into_iter().all(|y| (y + 103.0 - target).abs() > 8.0));
    app.run("view.newGuide", json!({"orientation": "horizontal", "position": target})).expect("place a guide at the legacy center alignment");
    app.sync_views();
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [450.0, 350.0];
    app.ui.views[0].clear_pending();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.view.show.canvas_guides = true;
    app.ui.view.snap_to.guides = true;
    app.ui.view.snap_to.layers = false;
    app.ui.view.snap_to.grid = false;
    app.ui.view.snap_to.document_bounds = false;
    app.ui.extras.guides = true;
    app.ui.extras.snap = true;

    tool_event(&mut app, ToolEvent::Down { x: 421.0, y: 280.0, pressure: 1.0 }, Modifiers::NONE);
    let moved = tool_event_response(&mut app, ToolEvent::Move { x: 421.0, y: 383.0, pressure: 1.0 }, Modifiers::NONE);
    assert!(moved.snapped.iter().any(|line| line.along == Axis::X && line.kind == SnapKind::Guide && line.position == target));
    tool_event(&mut app, ToolEvent::Up { x: 421.0, y: 383.0 }, Modifiers::NONE);
    let st = app.session.active().expect("the active document");
    let [_, top, _, bottom] = super::tree_rect(&st.doc, id).expect("the translated moving box");
    assert_eq!(top.midpoint(bottom), target);
}

#[test]
fn paragraph_and_vertical_type_keep_the_existing_target_geometry() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 900, "height": 700})).expect("open the document");
    for params in [
        json!({"box": [440, 440, 200, 120], "font": "Inter", "size": 30, "text": "Paragraph"}),
        json!({"x": 220, "y": 280, "orientation": "vertical", "font": "Inter", "size": 30, "text": "Vertical"}),
    ] {
        let created = app.run("type.create", params).expect("create an unaffected text layer");
        let id = LayerId(created["layer"].as_u64().expect("the created layer id"));
        let st = app.session.active().expect("the active document");
        let layer = st.doc.layer(id).expect("the created layer");
        assert!(point_type_guides(&st.doc, layer).is_none());
        let previous = target_rect_of(&st.doc, layer).expect("the previous target bounds");
        let edge = targets(&app, 0, &[]).nearest(Axis::Y, previous[0], 0.01).expect("the existing edge target");
        assert_eq!((edge.kind, edge.position), (SnapKind::LayerEdge, previous[0]));
    }
}
