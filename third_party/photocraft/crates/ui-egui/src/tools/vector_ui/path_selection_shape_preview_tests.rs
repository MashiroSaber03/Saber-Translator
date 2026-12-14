use egui::Modifiers;
use photocraft_doc::{LayerContent, LayerId, LiveShape};
use photocraft_geom::Affine;
use serde_json::json;

use super::overlay::overlay_paths;
use super::path_ops::{MovedPath, path_selection_preview};
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::direct_select::PathRef;
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::PathSelection;
    app.ui.extras.snap = false;
    app
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
    assert!(testing::in_gesture(app));
}

#[test]
fn a_shape_outline_moves_in_the_overlay_before_the_filled_shape_commits_once() {
    let mut app = app();
    let reply = app.run("shape.create", json!({"kind": "ellipse", "rect": [40, 40, 60, 60], "fill": "#ff0000"})).unwrap();
    let layer = LayerId(reply["layer"].as_u64().unwrap());
    let state = app.session.active().unwrap();
    let before = state.doc.clone();
    let history = state.history.entries().len();
    let LayerContent::Shape(shape) = &before.layer(layer).unwrap().content else { panic!("expected the ellipse") };
    let translated = shape.path.transform(&Affine::translate(13.0, 9.0));
    let to = [83.4, 78.6];
    // Drag inside the ellipse so the selected shape's edge scale handle does not take the press.
    drag(&mut app, [70.0, 70.0], to);

    let state = app.session.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&state.doc, &before), "the filled document stays in place");
    assert_eq!(state.history.entries().len(), history);
    let (which, preview) = path_selection_preview(&app, &state.doc).expect("the shape has a drag outline");
    assert_eq!(which, MovedPath::Shape(layer.0));
    assert_eq!(preview, translated);
    let drawn: Vec<_> =
        overlay_paths(&app, state.doc.id).into_iter().filter(|(which, ..)| *which == PathRef::Layer(layer.0)).map(|(_, path, _)| path.subpaths).collect();
    let expected = super::path_ops::edit_path(&translated, PathRef::Layer(layer.0).key());
    assert_eq!(drawn, [expected.subpaths], "the moved outline replaces the old outline in the overlay");

    tool_event(&mut app, ToolEvent::Up { x: to[0], y: to[1] }, Modifiers::NONE);
    let state = app.session.active().unwrap();
    assert_eq!(state.history.entries().len(), history + 1);
    let LayerContent::Shape(after) = &state.doc.layer(layer).unwrap().content else { panic!("the released layer remains a shape") };
    assert_eq!(after.path, translated);
    assert_eq!(after.live, Some(LiveShape::Ellipse { rect: [53.0, 49.0, 60.0, 60.0] }));
    assert_eq!(after.fill, shape.fill);
    assert!(path_selection_preview(&app, &state.doc).is_none());
    app.run("history.undo", json!({})).unwrap();
    let restored = &app.session.active().unwrap().doc.layer(layer).unwrap().content;
    let LayerContent::Shape(restored) = restored else { panic!("undo restores the original shape") };
    assert_eq!(restored.path, shape.path);
}

#[test]
fn a_targeted_vector_mask_keeps_its_stationary_outline_during_a_drag() {
    let mut app = app();
    app.run("layer.new.layer", json!({})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap();
    let mask = json!({"subpaths": [{"closed": true, "knots": [[40, 40], [100, 40], [100, 100], [40, 100]]}]});
    app.run("layer.vectorMask.add", json!({"layer": layer.0, "path": mask})).unwrap();
    app.ui.vector_mask_target = true;
    let before = app.session.active().unwrap().doc.clone();
    drag(&mut app, [40.0, 70.0], [53.4, 78.6]);
    let state = app.session.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&state.doc, &before));
    assert!(path_selection_preview(&app, &state.doc).is_none());
    assert!(overlay_paths(&app, state.doc.id).iter().any(|(which, ..)| *which == PathRef::Layer(layer.0)));
}
