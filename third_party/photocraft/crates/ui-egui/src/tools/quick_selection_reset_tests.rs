//! #12929: Quick Selection starts at 30 px with its own tip, and comes back to 30 px after either
//! reset. A reset keeps hardness, spacing and angle, while its selection mode and options reset.

use serde_json::json;

use super::*;
use crate::control::{ControlRequest, handle};

/// A 200 × 200 document, synced as a frame would.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.sync_views();
    app
}

/// Run a menu command as the control channel does, then the frame's sync.
fn invoke(app: &mut PhotocraftApp, id: &str, params: serde_json::Value) {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.invoke", json!({"id": id, "params": params}));
    handle(app, &ctx, &req);
    app.sync_views();
}

/// Pick `tool`, and swap its brush in as a frame does.
fn pick(app: &mut PhotocraftApp, tool: Tool) {
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(app);
    app.sync_views();
}

/// Size and the geometry that Quick Selection keeps across a reset, as `brush.get` reports them.
fn tip(app: &mut PhotocraftApp) -> [f64; 4] {
    let b = app.run("brush.get", json!({})).unwrap();
    ["size", "hardness", "spacing", "angle"].map(|k| (b[k].as_f64().unwrap() * 1e4).round() / 1e4)
}

/// Hardness, spacing and angle a reset must keep: the measured case (0 %, 1 %, 180°) and another, so
/// a reset can't pass by giving one fixed tip.
const GEOMETRIES: [(f32, f32, f32); 2] = [(0.0, 0.01, 180.0), (0.65, 0.2, 47.0)];

/// A tip that makes a reset or a first pick observable, and non-default Quick Selection options.
fn scramble(app: &mut PhotocraftApp, (hardness, spacing, angle): (f32, f32, f32)) {
    let b = &mut app.session.tools.brush;
    (b.size, b.hardness, b.spacing, b.angle) = (57.0, hardness, spacing, angle);
    b.opacity = 0.4;
    b.flow = 0.6;
    app.ui.tool_options.quick_selection_mode = crate::state::QuickSelectionMode::Subtract;
    app.ui.tool_options.sample_all.quick_selection = true;
    app.ui.tool_options.enhance_edge = true;
}

/// The measured tip geometry survives; Opacity and Flow keep the reset defaults from main.
fn assert_reset(app: &mut PhotocraftApp, (hardness, spacing, angle): (f32, f32, f32)) {
    let kept = [30.0, f64::from(hardness), f64::from(spacing), f64::from(angle)].map(|v| (v * 1e4).round() / 1e4);
    assert_eq!(tip(app), kept, "only the size changes");
    assert_eq!(app.ui.tool_options.quick_selection_mode, crate::state::QuickSelectionMode::New, "New selection");
    assert!(!app.ui.tool_options.sample_all.quick_selection, "Sample All Layers is off");
    assert!(!app.ui.tool_options.enhance_edge, "Enhance Edge is off");
    let b = &app.session.tools.brush;
    assert_eq!((b.opacity, b.flow), (1.0, 1.0), "reset Opacity and Flow as on main");
    assert_eq!(b.size.round(), 30.0, "the options-bar brush chip's source");
}

/// Quick Selection's own tip on first use (#12928) at 30 px.
const FIRST: [f64; 4] = [30.0, 1.0, 0.25, 0.0];

#[test]
fn first_pick_starts_at_30_px_with_its_own_tip() {
    let mut app = app();
    pick(&mut app, Tool::Pencil);
    scramble(&mut app, GEOMETRIES[0]);
    pick(&mut app, Tool::QuickSelection);
    assert_eq!(tip(&mut app), FIRST, "not the outgoing tool's tip");
    // It is a starting size, not an override on every subsequent switch to the tool.
    app.session.tools.brush.size = 42.0;
    pick(&mut app, Tool::Pencil);
    pick(&mut app, Tool::QuickSelection);
    assert_eq!(tip(&mut app)[0], 42.0);
}

#[test]
fn reset_all_before_quick_selection_was_used_gives_it_its_first_use_tip() {
    let mut app = app();
    pick(&mut app, Tool::Pencil);
    scramble(&mut app, GEOMETRIES[0]);
    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));
    pick(&mut app, Tool::QuickSelection);
    assert_eq!(tip(&mut app), FIRST, "not the Pencil's tip");
}

#[test]
fn reset_tool_and_reset_all_keep_the_active_quick_selection_geometry() {
    let mut app = app();
    pick(&mut app, Tool::QuickSelection);
    for geometry in GEOMETRIES {
        for command in ["tool.reset", "tool.resetAll"] {
            scramble(&mut app, geometry);
            invoke(&mut app, command, json!({"confirmed": true}));
            assert_reset(&mut app, geometry);
        }
    }
}

#[test]
fn reset_all_then_a_later_pick_keeps_the_reset_quick_selection_geometry() {
    for geometry in GEOMETRIES {
        let mut app = app();
        pick(&mut app, Tool::QuickSelection);
        scramble(&mut app, geometry);
        pick(&mut app, Tool::Pencil);
        invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));
        pick(&mut app, Tool::QuickSelection);
        assert_reset(&mut app, geometry);
    }
}

#[test]
fn reset_all_with_another_tool_active_keeps_the_remembered_quick_selection_geometry() {
    for geometry in GEOMETRIES {
        let mut app = app();
        pick(&mut app, Tool::QuickSelection);
        scramble(&mut app, geometry);
        pick(&mut app, Tool::Pencil);
        let b = &mut app.session.tools.brush;
        (b.size, b.hardness, b.spacing, b.angle) = (17.0, 0.7, 0.8, 35.0);
        invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));
        pick(&mut app, Tool::QuickSelection);
        assert_reset(&mut app, geometry);
    }
}

#[test]
fn reset_all_keeps_other_tools_session_fields_from_the_live_brush() {
    let mut app = app();
    pick(&mut app, Tool::Brush);
    let remembered = &mut app.session.tools.brush;
    remembered.color = [0.9, 0.1, 0.2, 1.0];
    remembered.background = [0.1, 0.8, 0.2, 1.0];
    remembered.erase = true;
    remembered.seed = 11;
    pick(&mut app, Tool::QuickSelection);
    let live = &mut app.session.tools.brush;
    live.color = [0.2, 0.3, 0.9, 1.0];
    live.background = [0.8, 0.7, 0.1, 1.0];
    live.erase = false;
    live.seed = 22;
    let expected = (live.color, live.background, live.seed);

    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));
    let b = app.ui.tool_brushes.iter().find(|(tool, _)| *tool == Tool::Brush).map(|(_, brush)| brush).unwrap();
    assert_eq!((b.color, b.background, b.seed), expected);
    assert!(!b.erase);
}
