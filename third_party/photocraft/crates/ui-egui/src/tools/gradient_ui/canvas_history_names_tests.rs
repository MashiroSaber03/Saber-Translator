//! #17495: each on-canvas edit of a live gradient records one History state under the reference application's name.
//! `gradient.fill.set` and `gradient.fill.stop` without a `gesture`, which is how the Properties panel and the control
//! channel run them, keep "Edit Gradient Fill".

use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::testing::{double_click, frame, key, move_to, press, release};
use crate::state::Tool;
use photocraft_doc::LayerId;
use photocraft_engine::gradient_fill_cmds as cmds;

/// A document of `size` with a Gradient Fill layer drawn from `from` to `to`.
fn app_with_fill_layer(size: (i32, i32), from: [f64; 2], to: [f64; 2]) -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": size.0, "height": size.1})).unwrap();
    app.ui.tool = Tool::Gradient;
    press(&mut app, from, Modifiers::NONE);
    release(&mut app, to, Modifiers::NONE);
    let layer = app.session.active().unwrap().active_layer.expect("the fill layer is active");
    (app, layer)
}

/// A 200×120 document with a Gradient Fill layer drawn from (20, 60) to (180, 60).
fn small_document() -> (Box<PhotocraftApp>, LayerId) {
    app_with_fill_layer((200, 120), [20.0, 60.0], [180.0, 60.0])
}

fn get(app: &mut PhotocraftApp) -> Value {
    app.run(cmds::GET, json!({})).unwrap()
}

/// The document point `t` of the way along the gradient's line.
fn along(app: &mut PhotocraftApp, t: f64) -> [f64; 2] {
    let g = get(app);
    let coordinate = |key: &str, i: usize| g[key][i].as_f64().unwrap();
    [coordinate("from", 0) + t * (coordinate("to", 0) - coordinate("from", 0)), coordinate("from", 1) + t * (coordinate("to", 1) - coordinate("from", 1))]
}

fn stops(app: &mut PhotocraftApp) -> usize {
    get(app)["stops"].as_array().unwrap().len()
}

fn states(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn label(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.undo_label().map(str::to_string)
}

/// Runs `gesture`: the History gains exactly one state, named `name`, whose undo gives the gradient before it back and
/// whose redo the one after.
fn records(app: &mut PhotocraftApp, name: &str, gesture: impl FnOnce(&mut PhotocraftApp)) {
    let (before, count) = (get(app), states(app));
    gesture(app);
    let after = get(app);
    assert_eq!(states(app), count + 1, "{name}: exactly one History state");
    assert_eq!(label(app).as_deref(), Some(name));
    app.run("history.undo", json!({})).unwrap();
    assert_eq!(get(app), before, "{name}: undo restores the gradient");
    app.run("history.redo", json!({})).unwrap();
    assert_eq!(get(app), after, "{name}: redo restores the gradient");
}

/// Runs frames past the double-click time, so the next press is a fresh click.
fn past_double_click(app: &mut PhotocraftApp) {
    for _ in 0..60 {
        frame(app);
    }
}

/// Drags the part under `from` to `to`.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    press(app, from, Modifiers::NONE);
    move_to(app, to, Modifiers::NONE);
    release(app, to, Modifiers::NONE);
}

#[test]
fn each_canvas_gesture_records_one_state_under_its_own_name() {
    let (mut app, _) = small_document();
    // The end handle.
    records(&mut app, "Move endpoint", |app| drag(app, [180.0, 60.0], [150.0, 100.0]));
    // The line, a quarter of the way along: away from its handles and its midpoint.
    records(&mut app, "Move gradient", |app| {
        let from = along(app, 0.25);
        drag(app, from, from.map(|v| v + 10.0))
    });
    // A click on the line a third of the way along adds a stop.
    records(&mut app, "New color stop", |app| {
        let at = along(app, 1.0 / 3.0);
        press(app, at, Modifiers::NONE);
        release(app, at, Modifiers::NONE);
    });
    assert_eq!(stops(&mut app), 3);
    // That stop dragged along the line.
    past_double_click(&mut app);
    records(&mut app, "Move color stop", |app| {
        let (from, to) = (along(app, 1.0 / 3.0), along(app, 0.2));
        drag(app, from, to)
    });
    assert_eq!(stops(&mut app), 3);
    // The same stop dragged off the line and removed: still a move.
    past_double_click(&mut app);
    records(&mut app, "Move color stop", |app| {
        let from = along(app, 0.2);
        drag(app, from, [from[0] + 10.0, from[1] - 65.0])
    });
    assert_eq!(stops(&mut app), 2, "the stop dragged off the line is removed");
    // The midpoint, dragged along the line.
    records(&mut app, "Change gradient color spread", |app| {
        let (from, to) = (along(app, 0.5), along(app, 0.4));
        drag(app, from, to)
    });
}

#[test]
fn a_midpoint_drag_that_leaves_the_gradient_as_it_was_records_its_state() {
    // The reference's document: 800 × 600, the line from (100, 300) to (700, 300), so a midpoint at the end of its
    // range sits well away from the end handle.
    let (mut app, _) = app_with_fill_layer((800, 600), [100.0, 300.0], [700.0, 300.0]);
    // Dragged toward the end: a midpoint stops at 95 % of its segment.
    let (from, to) = (along(&mut app, 0.5), along(&mut app, 0.99));
    drag(&mut app, from, to);
    let before = get(&mut app);
    past_double_click(&mut app);
    // Dragged on toward the end: the value cannot go further, so the gradient is as it was.
    records(&mut app, "Change gradient color spread", |app| {
        let (from, to) = (along(app, 0.95), along(app, 0.99));
        drag(app, from, to)
    });
    assert_eq!(get(&mut app), before, "the drag leaves the gradient as it was");
}

#[test]
fn delete_on_a_selected_stop_and_the_canvas_color_picker_record_their_states() {
    let (mut app, _) = small_document();
    let at = along(&mut app, 1.0 / 3.0);
    press(&mut app, at, Modifiers::NONE);
    release(&mut app, at, Modifiers::NONE);
    assert_eq!(stops(&mut app), 3);
    records(&mut app, "Delete color stop", |app| key(app, egui::Key::Delete, Modifiers::NONE));
    assert_eq!(stops(&mut app), 2);

    // The Color Picker of the stop at the start, from a double click on the canvas.
    past_double_click(&mut app);
    records(&mut app, "Change color stop color", |app| {
        double_click(app, [20.0, 60.0], Modifiers::NONE);
        let dialog = crate::color_picker_ui::top(app).expect("the double click opens the Color Picker");
        let ctx = app.ctx().clone();
        app.framework.dialogs.set_json_field(&ctx, dialog, "color", json!("#ff0000")).unwrap();
        crate::dialogs::testing::confirm(app, dialog).unwrap();
    });
}

/// Insert and the arrows were not measured: their `Set` events keep the name they had.
#[test]
fn insert_and_the_arrow_keys_keep_edit_gradient_fill() {
    let (mut app, _) = small_document();
    let at = along(&mut app, 1.0 / 3.0);
    press(&mut app, at, Modifiers::NONE);
    release(&mut app, at, Modifiers::NONE);
    assert_eq!(stops(&mut app), 3);
    records(&mut app, "Edit Gradient Fill", |app| key(app, egui::Key::ArrowRight, Modifiers::NONE));
    records(&mut app, "Edit Gradient Fill", |app| key(app, egui::Key::Insert, Modifiers::NONE));
    assert_eq!(stops(&mut app), 4, "Insert added a stop");
}

#[test]
fn without_a_gesture_the_state_keeps_edit_gradient_fill() {
    let (mut app, layer) = small_document();
    // As the control channel runs them.
    app.run(cmds::SET, json!({"layer": layer.0, "from": [20, 60], "to": [170, 70]})).unwrap();
    assert_eq!(label(&app).as_deref(), Some("Edit Gradient Fill"), "gradient.fill.set");
    app.run(cmds::STOP, json!({"layer": layer.0, "action": "color", "index": 0, "color": "#ff0000"})).unwrap();
    assert_eq!(label(&app).as_deref(), Some("Edit Gradient Fill"), "gradient.fill.stop");
    // As the Properties panel runs the stop's Color Picker.
    crate::gradient_ui::edit_stop_color(&mut app, layer, 1);
    let dialog = crate::color_picker_ui::top(&app).expect("the Properties panel's stop opens the Color Picker");
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, dialog, "color", json!("#00ff00")).unwrap();
    crate::dialogs::testing::confirm(&mut app, dialog).unwrap();
    assert_eq!(label(&app).as_deref(), Some("Edit Gradient Fill"), "the Properties panel's Color Picker");
}

#[test]
fn an_unknown_gesture_is_refused_and_a_named_one_that_changes_nothing_still_records() {
    let (mut app, layer) = small_document();
    let error = app.run(cmds::SET, json!({"layer": layer.0, "gesture": "fly"})).unwrap_err();
    assert!(error.contains("gesture"), "{error}");
    assert_eq!(label(&app).as_deref(), Some("New Gradient Fill Layer"), "the refused call records nothing");

    let (before, count) = (get(&mut app), states(&app));
    app.run(cmds::SET, json!({"layer": layer.0, "gesture": "changeColorSpread"})).unwrap();
    assert_eq!(get(&mut app), before, "the gradient is as it was");
    assert_eq!(states(&app), count + 1, "the state is recorded all the same");
    assert_eq!(label(&app).as_deref(), Some("Change gradient color spread"));
}
