//! Move tool › Show Previous / Next Layer Boundary (#18432): `]` and `[` step the rollover outline
//! through the visible layers under the pointer, the active layer ends the cycle, and a plain
//! Auto-Select click or drag then takes the layer the outline shows.

use egui::{Key, Modifiers, PointerButton};
use egui_kittest::Harness;
use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::shortcut_dispatch::tests::tap;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

struct Stack {
    background: LayerId,
    red: LayerId,
    blue: LayerId,
    green: LayerId,
}

fn paint(app: &mut PhotocraftApp, name: &str, bounds: Rect) -> LayerId {
    let layer = LayerId(app.run("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap());
    app.session
        .edit("Paint fixture", |doc, _| {
            doc.layer_mut(layer).unwrap().surface_mut().unwrap().fill_rect(bounds, &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    layer
}

/// From the bottom up: Background, Red, Blue, Green (top). At (130, 130) all three have pixels, at
/// (100, 100) Blue and Red, at (70, 70) only Red. The guide the harness adds is at x = 200, away
/// from every point used. The Background is active.
fn stack() -> (H, Stack) {
    let mut h = harness(Tool::Move);
    let app = h.state_mut();
    let background = app.session.active().unwrap().doc.layers[0].id;
    let red = paint(app, "Red", Rect::new(60, 60, 140, 140));
    let blue = paint(app, "Blue", Rect::new(90, 90, 170, 170));
    let green = paint(app, "Green", Rect::new(120, 120, 190, 190));
    app.ui.tool_options.move_auto_select = true;
    app.run("layer.select", json!({"layer": background.0})).unwrap();
    h.run_steps(2);
    (h, Stack { background, red, blue, green })
}

fn shown(h: &H) -> Option<LayerId> {
    h.state().canvas_hover_layer
}

/// `]` (Show Previous Layer Boundary) or `[` (Show Next Layer Boundary), then the outline.
fn key(h: &mut H, previous: bool) -> Option<LayerId> {
    tap(h, if previous { Key::CloseBracket } else { Key::OpenBracket }, Modifiers::NONE);
    h.run_steps(1);
    shown(h)
}

fn history(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn active(h: &H) -> Option<LayerId> {
    h.state().session.active().unwrap().active_layer
}

#[test]
fn the_two_commands_are_listed_under_tools_and_run_without_the_shell() {
    let (h, _) = stack();
    let rows = crate::shortcut_dispatch::command_rows(h.state());
    for (id, label) in [("move.showPreviousLayerBoundary", "Show Previous Layer Boundary"), ("move.showNextLayerBoundary", "Show Next Layer Boundary")] {
        let row = rows.iter().find(|r| r.command.id == id).unwrap_or_else(|| panic!("{id} has no Keyboard Shortcuts row"));
        assert_eq!(row.paths, [vec!["Tools".to_string(), label.to_string()]], "{id} is filed under Tools");
    }

    // Headless: the engine answers for a pointer position and changes nothing.
    let mut session = photocraft_engine::Session::new();
    let none = session.execute("move.showNextLayerBoundary", json!({"x": 130, "y": 130}));
    assert!(none.is_err(), "no document: refused, not a crash");
    session.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    let mut ids = Vec::new();
    for (name, at) in [("Red", 60), ("Blue", 90), ("Green", 120)] {
        ids.push(session.execute("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap());
        session.execute("select.rect", json!({"x": at, "y": at, "width": 80, "height": 80})).unwrap();
        session.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    session.execute("select.deselect", json!({})).unwrap();
    let (red, blue, green) = (ids[0], ids[1], ids[2]);
    let background = session.active().unwrap().doc.layers[0].id;
    session.execute("layer.select", json!({"layer": background.0})).unwrap();
    let before = (session.active().unwrap().revision, session.active().unwrap().active_layer);
    let r = session.execute("move.showPreviousLayerBoundary", json!({"x": 130, "y": 130})).unwrap();
    assert_eq!(r["layers"], json!([green, blue, red]), "the candidates, topmost first, without the Background");
    assert_eq!(r["layer"], json!(red), "one layer up from the topmost wraps to the bottom");
    let r = session.execute("move.showNextLayerBoundary", json!({"x": 130, "y": 130, "from": red})).unwrap();
    assert_eq!(r["layer"], json!(green), "one layer down from the bottom wraps to the top");
    assert_eq!((session.active().unwrap().revision, session.active().unwrap().active_layer), before, "nothing changed");
    session.execute("layer.select", json!({"layer": green})).unwrap();
    let r = session.execute("move.showPreviousLayerBoundary", json!({"x": 130, "y": 130, "from": blue})).unwrap();
    assert_eq!(r["layer"], json!(null), "Green is active: the cycle ends there");
    assert!(session.execute("move.showNextLayerBoundary", json!({"y": 130})).is_err(), "missing x");
    assert!(session.execute("move.showNextLayerBoundary", json!({"x": 1, "y": 1, "from": "Red"})).is_err(), "a bad from");
}

/// Show Previous / Next Layer Boundary run through the shell with these parameters; the layer it
/// gives.
fn run(h: &mut H, previous: bool, params: serde_json::Value) -> Option<LayerId> {
    let ctx = h.ctx.clone();
    let id = if previous { "move.showPreviousLayerBoundary" } else { "move.showNextLayerBoundary" };
    let out = crate::menus::invoke(h.state_mut(), &ctx, id, params).unwrap();
    h.run_steps(1);
    out["layer"].as_u64().map(LayerId)
}

#[test]
fn a_given_from_steps_from_that_layer_and_replaces_the_stored_cycle() {
    let (mut h, s) = stack();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(key(&mut h, true), Some(s.red), "the stored cycle shows Red");
    // One layer up from Blue is Green; from the stored Red it would be Blue.
    assert_eq!(run(&mut h, true, json!({"x": 130, "y": 130, "from": s.blue.0})), Some(s.green), "the step starts at the given layer");
    assert_eq!(shown(&h), Some(s.green), "the result is the cycle now");
    assert_eq!(key(&mut h, false), Some(s.blue), "the next key steps from the result, not from the old cycle");
    // Without `from` the stored cycle stays the start: one layer up from Blue.
    assert_eq!(run(&mut h, true, json!({"x": 130, "y": 130})), Some(s.green));
    assert_eq!(run(&mut h, true, json!({"x": 130, "y": 130, "from": null})), Some(s.red), "a null `from` is no `from`");

    // A given layer restarts a cycle the active layer ended.
    let (mut h, s) = stack();
    h.state_mut().run("layer.select", json!({"layer": s.blue.0})).unwrap();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!([key(&mut h, true), key(&mut h, true)], [Some(s.red), None], "Blue is active: the cycle ended");
    assert_eq!(run(&mut h, true, json!({"x": 130, "y": 130})), None, "without `from` the ended cycle stays ended");
    assert_eq!(run(&mut h, true, json!({"x": 130, "y": 130, "from": s.green.0})), Some(s.red), "one layer up from Green wraps to Red");
    assert_eq!(shown(&h), Some(s.red));
    let ctx = h.ctx.clone();
    let bad = crate::menus::invoke(h.state_mut(), &ctx, "move.showNextLayerBoundary", json!({"x": 130, "y": 130, "from": "Red"}));
    assert!(bad.is_err(), "a `from` that is no layer id is refused");
}

#[test]
fn brackets_cycle_the_outline_through_the_layers_under_the_pointer() {
    let (mut h, s) = stack();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(shown(&h), Some(s.green), "the outline starts on the topmost layer");
    let h0 = history(&h);
    let brush = h.state().session.tools.brush.size;
    assert_eq!([key(&mut h, true), key(&mut h, true), key(&mut h, true), key(&mut h, true)], [Some(s.red), Some(s.blue), Some(s.green), Some(s.red)]);
    hover(&mut h, 136.0, 130.0, Modifiers::NONE);
    assert_eq!(shown(&h), Some(s.green), "a pointer move puts the outline back on the topmost layer");
    assert_eq!([key(&mut h, false), key(&mut h, false), key(&mut h, false)], [Some(s.blue), Some(s.red), Some(s.green)]);
    assert_eq!(history(&h), h0, "the keys add no history state");
    assert_eq!(active(&h), Some(s.background), "the keys change no layer");
    assert_eq!(h.state().session.tools.brush.size, brush, "with the Move tool the keys leave the brush size");

    // Two layers alternate; with one the outline stays, and the Background is never added.
    hover(&mut h, 100.0, 100.0, Modifiers::NONE);
    assert_eq!([shown(&h), key(&mut h, true), key(&mut h, true), key(&mut h, false)], [Some(s.blue), Some(s.red), Some(s.blue), Some(s.red)]);
    hover(&mut h, 70.0, 70.0, Modifiers::NONE);
    assert_eq!([shown(&h), key(&mut h, true), key(&mut h, false)], [Some(s.red); 3]);
}

#[test]
fn hidden_layers_are_skipped() {
    let (mut h, s) = stack();
    h.state_mut().run("layer.setProps", json!({"layer": s.blue.0, "visible": false})).unwrap();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!([shown(&h), key(&mut h, true), key(&mut h, true)], [Some(s.green), Some(s.red), Some(s.green)]);
}

#[test]
fn the_active_layer_ends_the_cycle_until_the_pointer_moves() {
    let (mut h, s) = stack();
    h.state_mut().run("layer.select", json!({"layer": s.blue.0})).unwrap();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!([shown(&h), key(&mut h, true), key(&mut h, true), key(&mut h, true), key(&mut h, false)], [Some(s.green), Some(s.red), None, None, None]);
    hover(&mut h, 131.0, 130.0, Modifiers::NONE);
    assert_eq!(shown(&h), None, "a 1 px move keeps the ended cycle");
    hover(&mut h, 134.0, 130.0, Modifiers::NONE);
    assert_eq!(shown(&h), Some(s.green), "a 4 px move brings the outline back on the topmost layer");
    assert_eq!(key(&mut h, false), None, "from the topmost, the next layer down is the active one");
}

#[test]
fn a_click_or_drag_after_cycling_takes_the_layer_the_outline_shows() {
    let (mut h, s) = stack();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(key(&mut h, true), Some(s.red));
    let h0 = history(&h);
    let p = screen(&h, 130.0, 130.0);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!(active(&h), Some(s.red), "the click picks the outlined layer, not the topmost Green");
    assert_eq!(history(&h), h0, "a click adds no history state");

    // A drag after cycling moves the outlined layer.
    let (mut h, s) = stack();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(key(&mut h, true), Some(s.red));
    let h0 = history(&h);
    let from = screen(&h, 130.0, 130.0);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    for x in [140.0, 160.0, 170.0] {
        h.event(egui::Event::PointerMoved(screen(&h, x, 130.0)));
        h.run_steps(1);
    }
    let to = screen(&h, 170.0, 130.0);
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let st = h.state().session.active().unwrap();
    let bounds = |id: LayerId| photocraft_compose::bounds::content_bounds(st.doc.layer(id).unwrap().surface().unwrap());
    assert!(bounds(s.red).x0 > 60, "Red moved right: {:?}", bounds(s.red));
    assert_eq!(bounds(s.green).x0, 120, "Green stayed");
    assert_eq!(st.active_layer, Some(s.red));
    assert_eq!(st.history.past_len(), h0 + 1);
    assert_eq!(st.history.entries().pop().as_deref(), Some("Move"));
}

#[test]
fn a_pointer_leaving_the_cycle_ends_it_while_the_outline_is_off() {
    // A button down, then another tool current: the pointer leaves and comes back to the same pixel.
    for case in ["pressed", "other tool"] {
        let (mut h, s) = stack();
        hover(&mut h, 130.5, 130.5, Modifiers::NONE);
        assert_eq!(key(&mut h, true), Some(s.red));
        let app = h.state_mut();
        if case == "pressed" {
            assert_eq!(crate::move_hover::target(app, Some([136.5, 130.5]), false, true), None);
        } else {
            app.ui.tool = Tool::Brush;
            assert_eq!(crate::move_hover::target(app, Some([136.5, 130.5]), false, false), None);
            app.ui.tool = Tool::Move;
        }
        assert!(crate::move_hover::target(app, Some([130.5, 130.5]), false, false).is_some());
        assert_eq!(app.canvas_hover_layer, Some(s.green), "{case}: back on the pixel, the outline starts on the topmost layer");
    }
}

#[test]
fn a_tool_switch_ends_the_cycle() {
    let (mut h, s) = stack();
    hover(&mut h, 130.5, 130.5, Modifiers::NONE);
    assert_eq!(key(&mut h, true), Some(s.red));
    let app = h.state_mut();
    crate::tool_memory::select(app, Tool::Brush);
    crate::tool_memory::select(app, Tool::Move);
    assert!(crate::move_hover::target(app, Some([130.5, 130.5]), false, false).is_some());
    assert_eq!(app.canvas_hover_layer, Some(s.green), "the pointer never moved, yet the outline starts on the topmost layer");
}

#[test]
fn a_cycled_layer_with_no_pixels_under_the_pointer_gives_way_to_the_topmost() {
    let (mut h, s) = stack();
    // Red ends at x = 140: at (139, 139) it has pixels, at (140, 140), one pixel on, it has none.
    hover(&mut h, 139.5, 139.5, Modifiers::NONE);
    assert_eq!(key(&mut h, true), Some(s.red));
    hover(&mut h, 140.5, 140.5, Modifiers::NONE);
    assert_eq!(shown(&h), Some(s.green), "the outline shows the layer a click there picks");
    hover(&mut h, 139.5, 139.5, Modifiers::NONE);
    assert_eq!(shown(&h), Some(s.green), "the dropped cycle doesn't come back");
}

#[test]
fn other_tools_keep_the_brush_size_keys() {
    let (mut h, s) = stack();
    h.state_mut().ui.tool = Tool::Brush;
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    let size = h.state().session.tools.brush.size;
    tap(&mut h, Key::CloseBracket, Modifiers::NONE);
    assert!(h.state().session.tools.brush.size > size, "] grows the brush");
    tap(&mut h, Key::OpenBracket, Modifiers::NONE);
    tap(&mut h, Key::OpenBracket, Modifiers::NONE);
    assert!(h.state().session.tools.brush.size < size, "[ shrinks it");
    assert_eq!(active(&h), Some(s.background));
}
