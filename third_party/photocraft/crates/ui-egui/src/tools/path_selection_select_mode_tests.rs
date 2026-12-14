//! #13272: Path Selection's Select: All Layers picks any shape and, on a click on empty canvas, deselects every layer;
//! Active Layers picks only shapes of the selected layers and keeps them on an empty click. Saved paths are picked in
//! both modes. The value is kept across tool switches and Reset Tool, and `ui.set` / `ui.inspect` carry it.

use egui::Modifiers;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const SAVED: &str = "Path 1";

/// Shapes A (50,50-150,150) and B (300,50-400,150), B active, and a saved path square (100,300-200,400) shown in the
/// Paths panel, with Path Selection.
fn setup(all_layers: bool) -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [50, 50, 100, 100], "fill": "#2050c0"})).unwrap();
    let a = app.session.active().unwrap().active_layer.unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [300, 50, 100, 100], "fill": "#c05020"})).unwrap();
    let b = app.session.active().unwrap().active_layer.unwrap();
    let square = json!({"subpaths": [{"closed": true, "knots": [[100, 300], [200, 300], [200, 400], [100, 400]]}]});
    app.run("path.set", json!({"name": SAVED, "path": square})).unwrap();
    app.ui.tool = Tool::PathSelection;
    app.ui.tool_options.path_select_all_layers = all_layers;
    (app, a, b)
}

/// The immediate reply to `method` with `params` over the control channel.
fn control(app: &mut PhotocraftApp, method: &str, params: serde_json::Value) -> serde_json::Value {
    let ctx = app.ctx().clone();
    let (r, _) = crate::control::ControlRequest::new(method, params);
    match crate::control::handle(app, &ctx, &r) {
        crate::control::Reply::Done(v) => v,
        _ => panic!("{method} answers at once"),
    }
}

fn click(app: &mut PhotocraftApp, at: [f64; 2]) {
    tool_event(app, ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: at[0], y: at[1] }, Modifiers::NONE);
}

fn selected(app: &PhotocraftApp) -> Vec<LayerId> {
    app.session.active().unwrap().selected_layers().to_vec()
}

#[test]
fn all_layers_picks_any_shape_and_an_empty_click_deselects_every_layer() {
    let (mut app, a, _) = setup(true);
    click(&mut app, [100.0, 100.0]);
    assert_eq!(selected(&app), [a], "a click on A picks A");
    click(&mut app, [600.0, 500.0]);
    assert!(selected(&app).is_empty(), "an empty click deselects every layer: {:?}", selected(&app));
}

/// Under Active Layers a click on one of several selected layers' shapes keeps them all selected, so the other shapes can
/// still be picked; under All Layers it selects just the clicked layer.
#[test]
fn a_click_on_one_of_several_selected_layers_keeps_the_others_under_active_layers() {
    let (mut app, a, b) = setup(false);
    app.run("layer.select", json!({"layers": [a.0, b.0]})).unwrap();
    click(&mut app, [100.0, 100.0]);
    let mut now = selected(&app);
    now.sort_by_key(|id| id.0);
    assert_eq!(now, [a, b], "a click on A keeps both selected");
    assert_eq!(app.session.active().unwrap().active_layer, Some(a), "A is the active layer");
    click(&mut app, [350.0, 100.0]);
    assert_eq!(app.session.active().unwrap().active_layer, Some(b), "B's shape is still picked");
    assert_eq!(selected(&app).len(), 2, "both stay selected");

    let (mut app, a, b) = setup(true);
    app.run("layer.select", json!({"layers": [a.0, b.0]})).unwrap();
    click(&mut app, [100.0, 100.0]);
    assert_eq!(selected(&app), [a], "All Layers: a click selects the clicked layer alone");
}

/// A Shift-click on empty canvas keeps the selection on press and on release.
#[test]
fn under_all_layers_a_shift_click_on_empty_canvas_keeps_the_selected_layers() {
    let (mut app, _, b) = setup(true);
    tool_event(&mut app, ToolEvent::Down { x: 600.0, y: 500.0, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Up { x: 600.0, y: 500.0 }, Modifiers::SHIFT);
    assert_eq!(selected(&app), [b], "a Shift-click on empty canvas keeps B selected");
}

#[test]
fn active_layers_picks_only_the_selected_layers_shapes_and_keeps_them_on_an_empty_click() {
    let (mut app, _, b) = setup(false);
    click(&mut app, [100.0, 100.0]);
    assert_eq!(selected(&app), [b], "a click on A, not selected, picks nothing");
    click(&mut app, [350.0, 100.0]);
    assert_eq!(selected(&app), [b], "B is still picked");
    click(&mut app, [600.0, 500.0]);
    assert_eq!(selected(&app), [b], "an empty click keeps the active layer");
}

#[test]
fn a_saved_path_is_picked_in_both_modes() {
    for all_layers in [true, false] {
        let (mut app, _, b) = setup(all_layers);
        app.ui.selected_path = Some(SAVED.into());
        assert!(app.ui.direct_selection.anchors.is_empty(), "all layers {all_layers}: no component is picked before the click");
        click(&mut app, [100.0, 350.0]);
        assert!(!app.ui.direct_selection.anchors.is_empty(), "all layers {all_layers}: the click on the saved path picks its component");
        assert_eq!(selected(&app), [b], "all layers {all_layers}: a click on a path component keeps the selected layers");
    }
}

#[test]
fn the_value_is_kept_across_tool_switches_and_reset_tool_and_ui_set_and_inspect_carry_it() {
    let (mut app, _, _) = setup(true);
    control(&mut app, "ui.set", json!({"pathSelectLayers": "active"}));
    assert!(!app.ui.tool_options.path_select_all_layers, "ui.set chose Active Layers");
    app.ui.tool = Tool::Move;
    app.ui.tool = Tool::PathSelection;
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "tool.reset", json!({})).unwrap();
    assert!(!app.ui.tool_options.path_select_all_layers, "kept across a tool switch and Reset Tool");
    let shown = control(&mut app, "ui.inspect", json!({}))["result"]["toolOptions"]["path_select_all_layers"].clone();
    assert_eq!(shown, json!(false), "ui.inspect shows it: {shown}");
    let reply = control(&mut app, "ui.set", json!({"pathSelectLayers": "some"}));
    assert!(reply.to_string().contains("pathSelectLayers"), "a wrong value is refused, naming the key: {reply}");
}

fn saved_knots(app: &PhotocraftApp) -> serde_json::Value {
    let st = app.session.active().unwrap();
    serde_json::to_value(&st.doc.paths.iter().find(|p| p.name == SAVED).unwrap().path).unwrap()
}

/// With Active Layers, a drag that starts on a shape of an unselected layer still untargets the saved path, so the
/// drag moves neither the saved path nor that shape.
#[test]
fn under_active_layers_a_drag_from_an_unselected_shape_leaves_the_saved_path() {
    let (mut app, _, _) = setup(false);
    app.ui.selected_path = Some(SAVED.into());
    let before = saved_knots(&app);
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Move { x: 160.0, y: 160.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 160.0, y: 160.0 }, Modifiers::NONE);
    assert_eq!(saved_knots(&app), before, "the saved path stays where it was");
}

/// Reset Tool on Path Selection, whose only option it keeps, leaves the other tools' remembered state alone.
#[test]
fn reset_tool_on_path_selection_keeps_other_tools_remembered_state() {
    let (mut app, _, _) = setup(true);
    app.ui.tool_options.adjustment_brush_followed = Some(42);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "tool.reset", json!({})).unwrap();
    assert_eq!(app.ui.tool_options.adjustment_brush_followed, Some(42), "the Adjustment Brush's followed layer stays");
}
