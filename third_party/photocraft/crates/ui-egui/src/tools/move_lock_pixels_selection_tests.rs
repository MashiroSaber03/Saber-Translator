//! #18131: with a selection, a Move-tool drag on a layer with Lock image pixels is refused with the "layer is locked"
//! alert and changes nothing. Without a selection that layer still moves as a whole; Lock transparent pixels with a
//! selection and the arrow-key nudge of the selected pixels are not measured and keep moving the pixels.

use egui::Modifiers;
use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use super::MESSAGE;
use super::move_lock_test_util::{alerts, move_app, set_locks};
use crate::PhotocraftApp;

/// An 80×60 transparent document with one layer painted over (10..30)², (10..30)² selected, the Move tool picked
/// with Auto-Select and snapping off.
fn painted() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = move_app(json!({"width": 80, "height": 60, "background": "transparent"}));
    let id = app.session.active().unwrap().active_layer.unwrap();
    app.session
        .edit("paint", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 10, 30, 30), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    (app, id)
}

/// A Move-tool press inside the selection, a release at `to`, and the alerts it opens.
fn drag_to(app: &mut PhotocraftApp, to: [f64; 2]) -> Vec<String> {
    use crate::canvas::{ToolEvent, tool_event};
    tool_event(app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, Modifiers::NONE);
    alerts(app)
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn bounds(app: &PhotocraftApp, id: LayerId) -> Option<[f64; 4]> {
    crate::snap_ui::tree_rect(&app.session.active().unwrap().doc, id)
}

fn alpha(app: &PhotocraftApp, id: LayerId, x: i32, y: i32) -> f32 {
    app.session.active().unwrap().doc.layer(id).unwrap().surface().unwrap().rgba(x, y)[3]
}

fn floating_offset(app: &PhotocraftApp) -> Option<(i32, i32)> {
    photocraft_engine::float_cmds::floating(app.session.active().unwrap()).map(|f| f.offset)
}

#[test]
fn a_drag_of_the_selection_on_a_pixel_locked_layer_is_refused_with_the_alert() {
    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.pixels = true);
    let (before, rect) = (steps(&app), bounds(&app, id));
    assert_eq!(drag_to(&mut app, [40.0, 30.0]), [MESSAGE]);
    assert_eq!(floating_offset(&app), None, "nothing was cut");
    assert_eq!(steps(&app), before, "no history step");
    assert_eq!(bounds(&app, id), rect, "the layer's bounds stay");
    assert!(alpha(&app, id, 12, 12) > 0.0 && alpha(&app, id, 35, 25) == 0.0, "the pixels stay where they were");
}

#[test]
fn a_plain_click_on_a_pixel_locked_layer_says_nothing() {
    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.pixels = true);
    assert!(drag_to(&mut app, [20.0, 20.0]).is_empty());
}

#[test]
fn a_pixel_locked_layer_without_a_selection_still_moves_as_a_whole() {
    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.pixels = true);
    app.run("select.deselect", json!({})).unwrap();
    let (before, rect) = (steps(&app), bounds(&app, id).unwrap());
    assert!(drag_to(&mut app, [40.0, 30.0]).is_empty());
    assert!(steps(&app) > before);
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Move"));
    let moved = bounds(&app, id).unwrap();
    assert!(moved[0] > rect[0] && moved[1] > rect[1], "moved right and down: {rect:?} -> {moved:?}");
}

/// Sets `id`'s locks without a history step: a piece floating over the document stays valid.
fn lock_under_float(app: &mut PhotocraftApp, id: LayerId, f: impl Fn(&mut photocraft_doc::Locks)) {
    let st = app.session.active_mut().unwrap();
    f(&mut std::sync::Arc::make_mut(st.doc_mut()).layer_mut(id).unwrap().locks);
    assert!(floating_offset(app).is_some(), "the piece still floats");
}

#[test]
fn a_drag_of_a_floating_piece_on_a_pixel_locked_layer_is_refused_with_the_alert() {
    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.pixels = true);
    // The arrow-key nudge floats the selected pixels whatever the lock says.
    let mods = craft::keymap::Mods::from_egui(&Modifiers::NONE, craft::keymap::Platform::current());
    assert!(crate::move_mods::arrow_key(&mut app, egui::vec2(1.0, 0.0), mods, 0.0, false));
    let floated = floating_offset(&app);
    assert!(floated.is_some());
    assert_eq!(drag_to(&mut app, [40.0, 30.0]), [MESSAGE]);
    assert_eq!(floating_offset(&app), floated, "the piece stays where the nudge left it");
}

#[test]
fn a_floating_piece_with_only_lock_position_or_lock_all_still_drags() {
    for lock in ["position", "all"] {
        let (mut app, id) = painted();
        assert!(drag_to(&mut app, [25.0, 20.0]).is_empty());
        let floated = floating_offset(&app).unwrap();
        lock_under_float(&mut app, id, |l| if lock == "position" { l.position = true } else { l.all = true });
        assert!(drag_to(&mut app, [30.0, 20.0]).is_empty(), "{lock}: no alert");
        assert!(floating_offset(&app).is_some_and(|o| o.0 > floated.0), "{lock}: the piece moves on");
    }
}

/// Not measured, so they keep today's behaviour: the selected pixels float and move.
#[test]
fn transparency_lock_with_a_selection_and_the_arrow_nudge_keep_moving_the_pixels() {
    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.transparency = true);
    assert!(drag_to(&mut app, [40.0, 30.0]).is_empty());
    assert!(floating_offset(&app).is_some_and(|o| o.0 > 0 && o.1 > 0), "the selected pixels move");

    let (mut app, id) = painted();
    set_locks(&mut app, id, |l| l.pixels = true);
    let mods = craft::keymap::Mods::from_egui(&Modifiers::NONE, craft::keymap::Platform::current());
    assert!(crate::move_mods::arrow_key(&mut app, egui::vec2(1.0, 0.0), mods, 0.0, false));
    assert!(alerts(&mut app).is_empty());
    assert!(floating_offset(&app).is_some_and(|o| o.0 > 0), "the nudge floats the selected pixels as before");
}
