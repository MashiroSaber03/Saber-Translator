//! #18173: with snapping on, a Single Row / Single Column Marquee click acts on the line under the
//! pointer. The selection's edges are no snap target for these tools, so a click on the last
//! selected line no longer lands on the line beside it; the other marquees still snap to them.

use egui::Modifiers;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const W: u32 = 800;
const H: u32 = 600;

fn line(tool: Tool, at: u32, mode: &str) -> serde_json::Value {
    match tool {
        Tool::SingleRowMarquee => json!({"x": 0, "y": at, "width": W, "height": 1, "line": "row", "mode": mode, "antiAlias": false}),
        Tool::SingleColumnMarquee => json!({"x": at, "y": 0, "width": 1, "height": H, "line": "column", "mode": mode, "antiAlias": false}),
        _ => panic!("line tool required"),
    }
}

/// Lines 149 and 449 selected with `tool`, snapping on (View › Snap's default).
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": W, "height": H})).unwrap();
    app.run("select.rect", line(tool, 149, "replace")).unwrap();
    app.run("select.rect", line(tool, 449, "add")).unwrap();
    app.ui.tool = tool;
    app.ui.tool_options.set_selection_mode(tool, 0);
    app.ui.extras.snap = true;
    app
}

/// The click point on line `at + 0.5` of `tool`, away from the other axis' edges.
fn point(tool: Tool, at: f64) -> [f64; 2] {
    if tool == Tool::SingleRowMarquee { [300.0, at] } else { [at, 300.0] }
}

fn click(app: &mut PhotocraftApp, p: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: p[0], y: p[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: p[0], y: p[1] }, mods);
}

/// Whether line `at` of `tool` is selected (sampled in its middle).
fn has(app: &PhotocraftApp, tool: Tool, at: i32) -> bool {
    let (x, y) = if tool == Tool::SingleRowMarquee { (300, at) } else { (at, 300) };
    app.session.active().unwrap().doc.selection.as_ref().is_some_and(|s| s.sample_channel(x, y, 0) > 0.5)
}

/// The selected lines among those a wrong snap could touch.
fn lines(app: &PhotocraftApp, tool: Tool) -> Vec<i32> {
    [147, 148, 149, 150, 151, 447, 448, 449, 450, 451].into_iter().filter(|&at| has(app, tool, at)).collect()
}

const TOOLS: [Tool; 2] = [Tool::SingleColumnMarquee, Tool::SingleRowMarquee];

#[test]
fn bar_mode_clicks_on_the_last_selected_line_act_on_that_line() {
    for tool in TOOLS {
        for (bar, expected) in [(3, vec![449]), (1, vec![149, 449]), (2, vec![149])] {
            let mut app = app(tool);
            app.ui.tool_options.set_selection_mode(tool, bar);
            click(&mut app, point(tool, 449.5), Modifiers::NONE);
            assert_eq!(lines(&app, tool), expected, "{tool:?}, bar mode {bar}: the line under the pointer, not line 450");
        }
    }
}

#[test]
fn modifier_clicks_on_the_last_selected_line_act_on_that_line() {
    let shift_alt = Modifiers { shift: true, alt: true, ..Modifiers::NONE };
    for tool in TOOLS {
        for (mods, expected) in [(shift_alt, vec![449]), (Modifiers::SHIFT, vec![149, 449]), (Modifiers::ALT, vec![149])] {
            let mut app = app(tool);
            click(&mut app, point(tool, 449.5), mods);
            assert_eq!(lines(&app, tool), expected, "{tool:?}, {mods:?}: the line under the pointer, not line 450");
        }
    }
}

#[test]
fn clicks_beside_a_selected_line_select_the_line_under_the_pointer() {
    for tool in TOOLS {
        // An Add click on line 148 next to the selection's first edge: not pulled onto line 149.
        let mut app = app(tool);
        click(&mut app, point(tool, 148.5), Modifiers::SHIFT);
        assert_eq!(lines(&app, tool), vec![148, 149, 449], "{tool:?}: Shift-click adds line 148");

        // A New click on unselected line 448 replaces the selection with it, not with line 449 or 450.
        let mut app = self::app(tool);
        click(&mut app, point(tool, 448.5), Modifiers::NONE);
        assert_eq!(lines(&app, tool), vec![448], "{tool:?}: a click on line 448 selects it");
    }
}

#[test]
fn the_rectangular_marquee_still_snaps_to_the_selection_edge() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": W, "height": H})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    app.ui.extras.snap = true;
    app.ui.tool = Tool::RectMarquee;
    let m = Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 201.5, y: 150.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 240.0, y: 170.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 280.0, y: 190.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: 280.0, y: 190.0 }, m);
    let got = app.session.active().unwrap().doc.selection.as_ref().unwrap().content_bounds();
    assert_eq!(got.x0, 200, "the press snapped onto the old selection's right edge: {got:?}");
    assert!(got.x1 > got.x0 && got != Rect::new(100, 100, 200, 200), "a new rectangle: {got:?}");
}

/// With Command held the line marquees hand the press to the Move stand-in. With two layers selected it moves them
/// whole, so the selection's edges are a target again, as they are for the Move tool.
#[test]
fn the_command_move_stand_in_still_snaps_to_the_selection() {
    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::NONE };
    for tool in TOOLS {
        let mut app = app(tool);
        let background = app.session.active().unwrap().active_layer.unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        app.run("layer.select", json!({"layer": background.0, "mode": "add"})).unwrap();
        let mut h = crate::input::shortcut_dispatch::tests::app_harness(app);
        h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
        h.run_steps(2);
        assert!(!super::options(h.state(), None).selection, "{tool:?}: the line marquee itself does not snap to the selection");
        h.event(egui::Event::ModifiersChanged(command));
        h.run_steps(2);
        assert!(super::options(h.state(), None).selection, "{tool:?}: the Command layer move snaps to the selection");
    }
}

/// Command pressed during a line drag leaves the gesture with the marquee, so the selection stays out of the targets
/// until the release: the press, not the live modifiers, decides.
#[test]
fn command_pressed_during_a_line_drag_keeps_the_selection_out() {
    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::NONE };
    for tool in TOOLS {
        let mut app = app(tool);
        let [x, y] = point(tool, 300.5);
        let [to_x, to_y] = point(tool, 320.5);
        tool_event(&mut app, ToolEvent::Down { x, y, pressure: 1.0 }, Modifiers::NONE);
        tool_event(&mut app, ToolEvent::Move { x: to_x, y: to_y, pressure: 1.0 }, Modifiers::NONE);
        tool_event(&mut app, ToolEvent::Move { x: to_x, y: to_y, pressure: 1.0 }, command);
        assert!(!super::options(&app, None).selection, "{tool:?}: the marquee's drag still leaves the selection out");
        tool_event(&mut app, ToolEvent::Up { x: to_x, y: to_y }, command);
    }
}

/// A Command drag pressed outside the selection goes to the Move stand-in, which drags the selected pixels. Its own
/// selection stays out of the targets after Command is let go before the release: the stand-in's press, not the live
/// modifiers, decides what the drag moves.
#[test]
fn a_command_pixel_drag_keeps_its_selection_out_after_command_is_released() {
    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::NONE };
    for tool in TOOLS {
        let mut app = app(tool);
        app.run("layer.new.layer", json!({})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": "#b01020"})).unwrap();
        let [x, y] = point(tool, 300.5);
        let [to_x, to_y] = if tool == Tool::SingleRowMarquee { [x, y + 20.0] } else { [x + 20.0, y] };
        tool_event(&mut app, ToolEvent::Down { x, y, pressure: 1.0 }, command);
        tool_event(&mut app, ToolEvent::Move { x: to_x, y: to_y, pressure: 1.0 }, command);
        assert_eq!(app.canvas_tools.mover.drag_moves_selection(), Some(true), "{tool:?}: the stand-in drags the selected pixels");
        assert!(!super::options(&app, None).selection, "{tool:?}: with Command held the drag leaves its selection out");
        tool_event(&mut app, ToolEvent::Move { x: to_x, y: to_y, pressure: 1.0 }, Modifiers::NONE);
        assert!(!super::options(&app, None).selection, "{tool:?}: Command let go, the drag still leaves its selection out");
        tool_event(&mut app, ToolEvent::Up { x: to_x, y: to_y }, Modifiers::NONE);
    }
}
