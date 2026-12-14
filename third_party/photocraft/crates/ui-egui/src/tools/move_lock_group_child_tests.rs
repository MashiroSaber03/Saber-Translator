//! #18138: a Move of a group that holds a layer with Lock position or Lock all is refused, by a drag and by an arrow
//! nudge, with an alert of its own that says the group contains a locked layer. A group that is all-locked itself, or
//! the Background in the selection, keeps the "layer is locked" alert.

use egui::Modifiers;
use photocraft_doc::{Group, Layer, LayerContent, LayerId};
use serde_json::json;

use super::move_lock_test_util::{alerts, move_app, set_locks};
use super::{GROUP_MESSAGE, MESSAGE};
use crate::PhotocraftApp;

/// A document with a Background and a group G of two layers, G1 and G2, the Move tool picked and G selected.
fn group_of_two() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = move_app(json!({"width": 80, "height": 60}));
    let new_layer = |app: &mut PhotocraftApp| {
        app.run("layer.new.layer", json!({})).unwrap();
        app.session.active().unwrap().active_layer.unwrap()
    };
    let (g1, g2) = (new_layer(&mut app), new_layer(&mut app));
    app.session
        .edit("group", |doc, _| {
            let children = vec![doc.remove(g1).unwrap(), doc.remove(g2).unwrap()];
            doc.layers.push(Layer::new("G", LayerContent::Group(Group { children, expanded: true, artboard: None, frame_stroke: None })));
            Ok(())
        })
        .unwrap();
    let group = app.session.active().unwrap().doc.layers.last().unwrap().id;
    app.run("layer.select", json!({"layer": group})).unwrap();
    (app, group, g2)
}

/// A Move-tool drag across the canvas and the alerts it opens.
fn drag_alerts(app: &mut PhotocraftApp) -> Vec<String> {
    use crate::canvas::{ToolEvent, tool_event};
    tool_event(app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 40.0, y: 30.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 40.0, y: 30.0 }, Modifiers::NONE);
    alerts(app)
}

/// A → press with the Move tool and the alerts it opens.
fn nudge_alerts(app: &mut PhotocraftApp) -> Vec<String> {
    let mods = craft::keymap::Mods::from_egui(&Modifiers::NONE, craft::keymap::Platform::current());
    assert!(crate::move_mods::arrow_key(app, egui::vec2(1.0, 0.0), mods, 0.0, false));
    alerts(app)
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn a_group_with_a_locked_layer_inside_refuses_a_drag_and_a_nudge_with_its_own_alert() {
    for gesture in [drag_alerts as fn(&mut PhotocraftApp) -> Vec<String>, nudge_alerts] {
        let (mut app, _, g2) = group_of_two();
        let before = steps(&app);
        assert!(gesture(&mut app).is_empty(), "with nothing locked the group moves");
        assert!(steps(&app) > before, "the unlocked group moved");
        for all in [false, true] {
            set_locks(&mut app, g2, |l| (l.position, l.all) = (!all, all));
            let before = steps(&app);
            assert_eq!(gesture(&mut app), [GROUP_MESSAGE], "Lock all: {all}");
            assert_eq!(steps(&app), before, "nothing moved, Lock all: {all}");
        }
    }
    assert_ne!(GROUP_MESSAGE, MESSAGE, "a text of its own");
}

#[test]
fn an_all_locked_group_or_the_background_keeps_the_layer_is_locked_alert() {
    let (mut app, group, g2) = group_of_two();
    set_locks(&mut app, g2, |l| l.position = true);
    set_locks(&mut app, group, |l| l.all = true);
    assert_eq!(drag_alerts(&mut app), [MESSAGE]);

    let (mut app, _, g2) = group_of_two();
    set_locks(&mut app, g2, |l| l.position = true);
    let background = app.session.active().unwrap().doc.background().unwrap().id;
    app.run("layer.select", json!({"layer": background, "mode": "add"})).unwrap();
    assert_eq!(drag_alerts(&mut app), [MESSAGE]);
}

/// An artboard is a group, but it moves with all its contents: a locked layer on the board does not refuse a drag or a
/// nudge of the board.
#[test]
fn an_artboard_holding_a_locked_layer_still_moves_by_a_drag_and_a_nudge() {
    for gesture in [drag_alerts as fn(&mut PhotocraftApp) -> Vec<String>, nudge_alerts] {
        let (mut app, board, child) = group_of_two();
        app.session
            .edit("board", |doc, _| {
                let LayerContent::Group(g) = &mut doc.layer_mut(board).unwrap().content else { panic!("the board is a group") };
                g.artboard = Some(photocraft_doc::Artboard::new(photocraft_doc::Rect::new(0, 0, 80, 60)));
                Ok(())
            })
            .unwrap();
        for all in [false, true] {
            set_locks(&mut app, child, |l| (l.position, l.all) = (!all, all));
            let before = steps(&app);
            assert!(gesture(&mut app).is_empty(), "no alert, Lock all: {all}");
            assert!(steps(&app) > before, "the board moved, Lock all: {all}");
        }
    }
}

/// Not measured, so they keep moving along as before: a child with only a pixel lock, and a locked layer two groups deep.
#[test]
fn unmeasured_locks_inside_the_group_keep_moving() {
    let (mut app, _, g2) = group_of_two();
    set_locks(&mut app, g2, |l| l.pixels = true);
    let before = steps(&app);
    assert!(drag_alerts(&mut app).is_empty());
    assert!(steps(&app) > before);

    let (mut app, group, g2) = group_of_two();
    app.session
        .edit("nest", |doc, _| {
            let mut inner = doc.remove(g2).unwrap();
            inner.locks.position = true;
            let LayerContent::Group(g) = &mut doc.layer_mut(group).unwrap().content else { panic!("G is a group") };
            g.children.push(Layer::new("inner", LayerContent::Group(Group { children: vec![inner], expanded: true, artboard: None, frame_stroke: None })));
            Ok(())
        })
        .unwrap();
    let before = steps(&app);
    assert!(drag_alerts(&mut app).is_empty());
    assert!(steps(&app) > before);
}
