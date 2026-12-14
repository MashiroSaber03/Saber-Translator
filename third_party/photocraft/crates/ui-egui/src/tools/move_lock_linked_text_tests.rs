//! #18139: a Move-tool drag refused only because a layer linked to the selection is locked says that linked layers
//! are locked, in an alert of its own. A locked layer of the selection, the Background in it, and a linked partner
//! with only Lock position keep the "layer is locked" alert.

use egui::Modifiers;
use photocraft_doc::{Group, Layer, LayerContent, LayerId};
use serde_json::json;

use super::{LINKED_MESSAGE, MESSAGE};
use crate::PhotocraftApp;
use crate::state::Tool;

/// A document with a Background and two linked layers above it, the Move tool picked: the upper layer, which is
/// the selection, and its linked partner.
fn linked_pair() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = false;
    let new_layer = |app: &mut PhotocraftApp| {
        app.run("layer.new.layer", json!({})).unwrap();
        app.session.active().unwrap().active_layer.unwrap()
    };
    let (partner, selected) = (new_layer(&mut app), new_layer(&mut app));
    app.session
        .edit("link", |doc, _| {
            for id in [selected, partner] {
                doc.layer_mut(id).unwrap().link_group = Some(1);
            }
            Ok(())
        })
        .unwrap();
    (app, selected, partner)
}

/// Lock all on `id`, or with `position_only` just Lock position.
fn lock(app: &mut PhotocraftApp, id: LayerId, position_only: bool) {
    app.session
        .edit("lock", |doc, _| {
            let locks = &mut doc.layer_mut(id).unwrap().locks;
            (locks.position, locks.all) = (true, !position_only);
            Ok(())
        })
        .unwrap();
}

/// A Move-tool drag across the canvas: the messages of the alerts it leaves open, which are then closed.
fn drag_alerts(app: &mut PhotocraftApp) -> Vec<String> {
    use craft::ui::dialog::StackDialog;

    use crate::canvas::{ToolEvent, tool_event};
    tool_event(app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 40.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 40.0, y: 20.0 }, Modifiers::NONE);
    let ctx = app.ctx().clone();
    let dialogs = &mut app.framework.dialogs;
    let ids: Vec<_> = dialogs.stack().ids().collect();
    let alert = |id| dialogs.get_by_id::<craft::ui::dialog::HostedAlert>(id)?.json_fields()?.get("message")?.as_str().map(String::from);
    let messages = ids.iter().copied().filter_map(alert).collect();
    for id in ids {
        dialogs.cancel_by_id(&ctx, id);
    }
    messages
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn a_move_refused_by_a_locked_linked_partner_says_that_linked_layers_are_locked() {
    let (mut app, _, partner) = linked_pair();
    assert!(drag_alerts(&mut app).is_empty(), "with nothing locked the pair moves");
    lock(&mut app, partner, false);
    let before = steps(&app);
    assert_eq!(drag_alerts(&mut app), [LINKED_MESSAGE]);
    assert_eq!(steps(&app), before, "nothing moved");
    assert_ne!(LINKED_MESSAGE, MESSAGE, "a text of its own");
}

#[test]
fn a_locked_layer_of_the_selection_keeps_the_layer_is_locked_alert() {
    // The selected layer is locked itself, whatever its partner is.
    for position_only in [false, true] {
        let (mut app, selected, partner) = linked_pair();
        lock(&mut app, partner, false);
        lock(&mut app, selected, position_only);
        assert_eq!(drag_alerts(&mut app), [MESSAGE], "position only: {position_only}");
    }
    // The Background is in the selection.
    let (mut app, _, partner) = linked_pair();
    lock(&mut app, partner, false);
    let background = app.session.active().unwrap().doc.background().unwrap().id;
    app.run("layer.select", json!({"layer": background, "mode": "add"})).unwrap();
    assert_eq!(drag_alerts(&mut app), [MESSAGE]);
}

/// The move takes the group and not the layer inside it, but the layer is still a locked layer of the selection.
#[test]
fn a_locked_layer_selected_together_with_its_group_keeps_the_layer_is_locked_alert() {
    let (mut app, selected, partner) = linked_pair();
    app.session
        .edit("group", |doc, _| {
            let mut inside = doc.remove(selected).unwrap();
            inside.link_group = None;
            let mut group = Layer::new("group", LayerContent::Group(Group { children: vec![inside], expanded: true, artboard: None, frame_stroke: None }));
            group.link_group = Some(1);
            doc.layers.push(group);
            Ok(())
        })
        .unwrap();
    let group = app.session.active().unwrap().doc.layers.last().unwrap().id;
    lock(&mut app, partner, false);
    lock(&mut app, selected, true);
    app.run("layer.select", json!({"layer": group})).unwrap();
    app.run("layer.select", json!({"layer": selected, "mode": "add"})).unwrap();
    assert_eq!(drag_alerts(&mut app), [MESSAGE]);
}

/// Not measured, so it keeps the alert it had.
#[test]
fn a_linked_partner_with_only_lock_position_keeps_the_layer_is_locked_alert() {
    let (mut app, _, partner) = linked_pair();
    lock(&mut app, partner, true);
    assert_eq!(drag_alerts(&mut app), [MESSAGE]);
}
