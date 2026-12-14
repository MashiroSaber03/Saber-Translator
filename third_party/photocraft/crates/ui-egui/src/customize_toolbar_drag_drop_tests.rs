//! #14618: drag and drop in the Customize Toolbar dialog. A tool row dropped on the line between two rows of a group
//! joins that group there; dropped on any other line it becomes a one-tool group there; within a list, across to the
//! other list and into an empty Extra Tools list. The room under a group's last row drags the whole group, which lands
//! only between groups; a move never leaves an empty group. While dragging, a see-through copy of the dragged rows
//! follows the pointer and the lists stay as they were until the drop. A moved tool keeps its letter; Done stores the
//! new layout, Cancel drops it. The `move` field makes the same moves over the control channel.

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use egui_kittest::kittest::Queryable;
use egui_kittest::{Harness, Node};
use photocraft_engine::prefs::ToolbarLayout;
use serde_json::{Value, json};

use super::*;
use crate::control::{ControlRequest, Reply, handle};
use crate::dialogs::testing::{cancel, confirm};

type H = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> H {
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let h = Harness::builder()
        .with_size(egui::vec2(1200.0, 1400.0))
        .with_max_steps(64)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h
}

/// Edit › Toolbar… as the menu runs it, drawn; the dialog's id.
fn open(h: &mut H) -> DialogId {
    let app = h.state_mut();
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, "edit.toolbar", json!({})).expect("Edit › Toolbar… opens a dialog");
    h.run_steps(4);
    lists_of(h.state()).1
}

fn lists_of(app: &PhotocraftApp) -> (ToolLists, DialogId) {
    let dialog = app.framework.dialogs.get::<CustomizeToolbarDialog>().expect("Customize Toolbar is open");
    (dialog.lists.clone(), dialog.id())
}

fn lists(h: &H) -> ToolLists {
    lists_of(h.state()).0
}

fn stored(h: &H) -> ToolbarLayout {
    h.state().session.prefs().toolbar.layout()
}

fn group(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_string()).collect()
}

/// The list row showing `tool` (its name as the dialog lists it).
fn row<'h>(h: &'h H, tool: &str) -> Node<'h> {
    let shown = name(Tool::from_name(tool).expect("a tool"));
    let mut rows: Vec<Node<'h>> = h.query_all_by(move |node| node.label().is_some_and(|label| label == shown)).collect();
    assert_eq!(rows.len(), 1, "one row shows {shown}");
    rows.remove(0)
}

fn rect(h: &H, tool: &str) -> Rect {
    row(h, tool).rect()
}

/// A point near the top of the Extra Tools list, under its title.
fn extras_top(h: &H) -> Pos2 {
    // The title is the topmost node of that name; the list under it has the same name.
    let title = h.query_all_by_label("Extra Tools").map(|node| node.rect()).min_by(|a, b| a.top().total_cmp(&b.top())).expect("the Extra Tools title");
    Pos2::new(title.center().x, title.bottom() + 16.0)
}

fn pointer(h: &mut H, event: Event) {
    h.input_mut().events.push(event);
    h.run_steps(2);
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
}

/// Presses at `from` and moves to `to` in steps, holding the button.
fn hold_drag(h: &mut H, from: Pos2, to: Pos2) {
    pointer(h, Event::PointerMoved(from));
    pointer(h, button(from, true));
    for step in 1..=6 {
        pointer(h, Event::PointerMoved(from + (to - from) * (step as f32 / 6.0)));
    }
}

/// Moves on to `to` in steps with the button still held.
fn hold_drag_on(h: &mut H, from: Pos2, to: Pos2) {
    for step in 1..=6 {
        pointer(h, Event::PointerMoved(from + (to - from) * (step as f32 / 6.0)));
    }
}

fn drop_at(h: &mut H, to: Pos2) {
    pointer(h, button(to, false));
    h.run_steps(3);
}

fn drag(h: &mut H, from: Pos2, to: Pos2) {
    hold_drag(h, from, to);
    drop_at(h, to);
}

/// The line under the row of `tool`, inside the row so the list puts the drop after it.
fn below(h: &H, tool: &str) -> Pos2 {
    let rect = rect(h, tool);
    Pos2::new(rect.center().x, rect.bottom() - rect.height() * 0.2)
}

/// The room just under the last row of a group, ending in `tool`: the rule before the next group.
fn foot(h: &H, last_tool: &str) -> Pos2 {
    let rect = rect(h, last_tool);
    Pos2::new(rect.center().x, rect.bottom() + 2.0)
}

#[test]
fn a_tool_dropped_inside_a_group_joins_it_and_between_groups_becomes_its_own_group() {
    let mut h = harness();
    open(&mut h);
    // Single Column Marquee onto the line between Lasso and Polygonal Lasso: it joins the Lasso group there.
    let (from, to) = (rect(&h, "SingleColumnMarquee").center(), below(&h, "Lasso"));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert!(after.toolbar.contains(&group(&["SelectionBrush", "Lasso", "SingleColumnMarquee", "PolygonLasso", "MagneticLasso"])), "{:?}", after.toolbar);
    assert!(after.toolbar.contains(&group(&["RectMarquee", "EllipseMarquee", "SingleRowMarquee"])), "it left its own group");
    // Single Row Marquee onto the rule under the Lasso group: a group of its own between Lasso and Object Selection.
    let groups = after.toolbar.len();
    let (from, to) = (rect(&h, "SingleRowMarquee").center(), foot(&h, "MagneticLasso"));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.toolbar.len(), groups + 1, "a new group");
    let lasso = after.toolbar.iter().position(|tools| tools.contains(&"Lasso".to_string())).unwrap();
    assert_eq!(after.toolbar[lasso + 1], group(&["SingleRowMarquee"]), "right under the Lasso group: {:?}", after.toolbar);
    assert!(after.toolbar[lasso + 2].contains(&"ObjectSelection".to_string()));
}

/// The framework takes a drop on the line just beside the dragged row for no move; at its group's edge that line still
/// makes the tool a group of its own (CodeRabbit on #20046).
#[test]
fn a_tool_dropped_just_beside_itself_at_its_groups_edge_leaves_the_group() {
    let mut h = harness();
    open(&mut h);
    // Single Column Marquee, the last of the marquee group, out and back onto the line under itself.
    let (from, away, to) = (rect(&h, "SingleColumnMarquee").center(), rect(&h, "Lasso").center(), below(&h, "SingleColumnMarquee"));
    hold_drag(&mut h, from, away);
    hold_drag_on(&mut h, away, to);
    drop_at(&mut h, to);
    let after = lists(&h);
    let marquee = after.toolbar.iter().position(|tools| tools.contains(&"RectMarquee".to_string())).unwrap();
    assert_eq!(after.toolbar[marquee], group(&["RectMarquee", "EllipseMarquee", "SingleRowMarquee"]), "{:?}", after.toolbar);
    assert_eq!(after.toolbar[marquee + 1], group(&["SingleColumnMarquee"]), "a group of its own right under: {:?}", after.toolbar);
    // Rectangular Marquee, the first of its group, onto the line over itself: a group of its own right above.
    let top = rect(&h, "RectMarquee");
    let (from, away, to) = (top.center(), rect(&h, "Lasso").center(), egui::pos2(top.center().x, top.top() + top.height() * 0.2));
    hold_drag(&mut h, from, away);
    hold_drag_on(&mut h, away, to);
    drop_at(&mut h, to);
    let after = lists(&h);
    assert_eq!(after.toolbar[marquee], group(&["RectMarquee"]), "{:?}", after.toolbar);
    assert_eq!(after.toolbar[marquee + 1], group(&["EllipseMarquee", "SingleRowMarquee"]));
    // Out and back onto its own line again changes nothing: the only tool of its group stays where it is.
    let before = lists(&h);
    let (from, away, to) = (rect(&h, "RectMarquee").center(), rect(&h, "Lasso").center(), below(&h, "RectMarquee"));
    hold_drag(&mut h, from, away);
    hold_drag_on(&mut h, away, to);
    drop_at(&mut h, to);
    assert_eq!(lists(&h), before);
}

/// The lists set over the control channel may hold a tool twice; a drag moves the row it took, not the first of that
/// name (CodeRabbit on #20046).
#[test]
fn a_drag_moves_the_row_it_took_when_a_tool_is_listed_twice() {
    let mut h = harness();
    let id = open(&mut h);
    let target = json!(id.value().to_string());
    let reply = call(&mut h, "ui.dialog.set", json!({"dialog": target, "field": "toolbar", "value": [["Lasso"], ["Lasso", "Brush"]]}));
    assert!(reply.get("error").is_none() && reply["ok"] != false, "{reply}");
    h.run_steps(4);
    let shown = name(Tool::Lasso);
    let mut rows: Vec<Rect> = h.query_all_by(move |node| node.label().is_some_and(|label| label == shown)).map(|node| node.rect()).collect();
    rows.sort_by(|a, b| a.top().total_cmp(&b.top()));
    assert_eq!(rows.len(), 2, "both Lasso rows are shown");
    // The second Lasso, out of the group it shares with Brush, into the empty Extra Tools list.
    let (from, to) = (rows[1].center(), extras_top(&h));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.toolbar, [group(&["Lasso"]), group(&["Brush"])], "the second Lasso left, the first stayed");
    assert_eq!(after.extras, [group(&["Lasso"])]);
}

/// A control-channel edit during a drag that puts another tool in the dragged row does not make the drop move that tool
/// (CodeRabbit on #20046): the move names the tool the drag took, which is no longer where it was, so nothing moves.
#[test]
fn a_list_edited_during_a_drag_does_not_move_another_tool() {
    let mut h = harness();
    let id = open(&mut h);
    let target = json!(id.value().to_string());
    let set = |h: &mut H, value: Value| {
        let reply = call(h, "ui.dialog.set", json!({"dialog": target, "field": "toolbar", "value": value}));
        assert!(reply.get("error").is_none() && reply["ok"] != false, "{reply}");
    };
    set(&mut h, json!([["Lasso", "Brush"]]));
    h.run_steps(4);
    // Lasso is picked up and held over the line under Brush, the group's foot.
    let (from, to) = (rect(&h, "Lasso").center(), foot(&h, "Brush"));
    hold_drag(&mut h, from, to);
    // Meanwhile the list changes under it: Brush now sits where Lasso was.
    set(&mut h, json!([["Brush", "Lasso"]]));
    h.run_steps(2);
    hold_drag_on(&mut h, to, to + egui::vec2(0.0, 1.0));
    drop_at(&mut h, to + egui::vec2(0.0, 1.0));
    assert_eq!(lists(&h).toolbar, [group(&["Brush", "Lasso"])], "Brush did not move in Lasso's place");
}

#[test]
fn tools_cross_between_the_lists_into_an_empty_extra_tools_list_and_back() {
    let mut h = harness();
    open(&mut h);
    assert!(lists(&h).extras.is_empty());
    // Single Column Marquee becomes a group of its own under Move/Artboard, then, as the only tool of its group, goes
    // to the empty Extra Tools list: its group moves, none is left empty.
    let (from, to) = (rect(&h, "SingleColumnMarquee").center(), foot(&h, "Artboard"));
    drag(&mut h, from, to);
    assert_eq!(lists(&h).toolbar[1], group(&["SingleColumnMarquee"]));
    let groups = lists(&h).toolbar.len();
    let (from, to) = (rect(&h, "SingleColumnMarquee").center(), extras_top(&h));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.extras, [group(&["SingleColumnMarquee"])]);
    assert_eq!(after.toolbar.len(), groups - 1, "its group went with it");
    assert!(after.toolbar.iter().all(|tools| !tools.is_empty()), "no empty group left: {:?}", after.toolbar);
    // Single Row Marquee under it in Extra Tools: a group of its own there.
    let (from, to) = (rect(&h, "SingleRowMarquee").center(), foot(&h, "SingleColumnMarquee"));
    drag(&mut h, from, to);
    assert_eq!(lists(&h).extras, [group(&["SingleColumnMarquee"]), group(&["SingleRowMarquee"])]);
    // And back from Extra Tools into the Toolbar's Lasso group.
    let (from, to) = (rect(&h, "SingleRowMarquee").center(), below(&h, "PolygonLasso"));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.extras, [group(&["SingleColumnMarquee"])]);
    assert!(after.toolbar.contains(&group(&["SelectionBrush", "Lasso", "PolygonLasso", "SingleRowMarquee", "MagneticLasso"])), "{:?}", after.toolbar);
}

#[test]
fn a_group_dragged_by_the_room_under_its_last_row_moves_whole_and_only_between_groups() {
    let mut h = harness();
    open(&mut h);
    let before = lists(&h);
    // Move/Artboard by its foot onto the rule under the Lasso group.
    let (from, to) = (foot(&h, "Artboard"), foot(&h, "MagneticLasso"));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.toolbar.len(), before.toolbar.len(), "the group moved, none was split or added");
    let lasso = after.toolbar.iter().position(|tools| tools.contains(&"Lasso".to_string())).unwrap();
    assert_eq!(after.toolbar[lasso + 1], group(&["Move", "Artboard"]), "{:?}", after.toolbar);
    // Dropped on the line between two rows of another group it is refused: nothing changes.
    let (from, to) = (foot(&h, "Artboard"), below(&h, "QuickSelection"));
    drag(&mut h, from, to);
    assert_eq!(lists(&h), after, "a group does not land inside a group");
    // Across to the empty Extra Tools list, whole.
    let (from, to) = (foot(&h, "Artboard"), extras_top(&h));
    drag(&mut h, from, to);
    let after = lists(&h);
    assert_eq!(after.extras, [group(&["Move", "Artboard"])]);
    assert!(!after.toolbar.iter().flatten().any(|tool| tool == "Move" || tool == "Artboard"));
}

#[test]
fn while_dragging_a_see_through_copy_follows_the_pointer_and_the_lists_stay_until_the_drop() {
    let mut h = harness();
    open(&mut h);
    let before = lists(&h);
    let shown = name(Tool::Lasso);
    let (from, to) = (rect(&h, "Lasso").center(), extras_top(&h));
    hold_drag(&mut h, from, to);
    assert_eq!(lists(&h), before, "nothing moves before the drop");
    let copies: Vec<Rect> = h.query_all_by(move |node| node.label().is_some_and(|label| label == shown)).map(|node| node.rect()).collect();
    assert_eq!(copies.len(), 2, "the row stays in place and a copy is drawn");
    assert!(copies.iter().any(|copy| copy.contains(to) || copy.distance_to_pos(to) < copy.height()), "the copy is at the pointer: {copies:?}");
    drop_at(&mut h, to);
    assert_eq!(lists(&h).extras, [group(&["Lasso"])]);
    let copies = h.query_all_by(move |node| node.label().is_some_and(|label| label == shown)).count();
    assert_eq!(copies, 1, "the copy goes with the drop");
}

#[test]
fn a_moved_tool_keeps_its_letter_done_stores_the_layout_and_cancel_drops_it() {
    let mut h = harness();
    let id = open(&mut h);
    let letter = |h: &H| h.state().framework.dialogs.get::<CustomizeToolbarDialog>().unwrap().letters.get(&Tool::EllipseMarquee).cloned();
    let before = letter(&h).expect("Elliptical Marquee has a letter");
    let (from, to) = (rect(&h, "EllipseMarquee").center(), below(&h, "Lasso"));
    drag(&mut h, from, to);
    assert_eq!(letter(&h).as_deref(), Some(before.as_str()), "it keeps its own letter inside the Lasso group");
    let moved = lists(&h);
    // Cancel drops the move.
    cancel(h.state_mut(), id).unwrap();
    h.run_steps(3);
    assert_eq!(stored(&h).toolbar, ToolbarCustomization::default().layout().toolbar, "Cancel stored nothing");
    // Done stores it.
    let id = open(&mut h);
    let (from, to) = (rect(&h, "EllipseMarquee").center(), below(&h, "Lasso"));
    drag(&mut h, from, to);
    assert_eq!(lists(&h), moved);
    confirm(h.state_mut(), id).unwrap();
    assert_eq!(stored(&h).toolbar, moved.toolbar, "Done stored the new layout");
}

fn call(h: &mut H, method: &str, params: Value) -> Value {
    let app = h.state_mut();
    let ctx = app.ctx().clone();
    let (request, _rx) = ControlRequest::new(method, params);
    match handle(app, &ctx, &request) {
        Reply::Done(value) => value,
        _ => panic!("{method} replies at once"),
    }
}

#[test]
fn the_move_field_makes_the_same_moves_over_the_control_channel() {
    let mut h = harness();
    let id = open(&mut h);
    let target = json!(id.value().to_string());
    let set = |h: &mut H, value: Value| call(h, "ui.dialog.set", json!({"dialog": target, "field": "move", "value": value}));
    let refused = |reply: &Value| reply.get("error").is_some() || reply["ok"] == false;
    let before = lists(&h);
    // Each is refused and changes nothing: a group into a group, an unknown tool, a place past the list, no place.
    for bad in [
        json!({"group": "Move", "to": "toolbar", "into": [2, 1]}),
        json!({"tool": "NoSuchTool", "to": "extras", "before": 0}),
        json!({"tool": "Lasso", "to": "extras", "before": 1}),
        json!({"tool": "Lasso", "to": "toolbar", "into": [0, 9]}),
        json!({"tool": "Lasso", "to": "toolbar"}),
        json!({"tool": "Lasso", "to": "nowhere", "before": 0}),
        json!({"tool": "Lasso", "group": 42, "to": "extras", "before": 0}),
    ] {
        let reply = set(&mut h, bad.clone());
        assert!(refused(&reply), "{bad} is refused: {reply}");
    }
    assert_eq!(lists(&h), before, "the refused moves changed nothing");
    // The drags' moves: a tool into a group, a tool to a group of its own in the empty Extra Tools, a whole group.
    for mv in [
        json!({"tool": "SingleColumnMarquee", "to": "toolbar", "into": [2, 2]}),
        json!({"tool": "Frame", "to": "extras", "before": 0}),
        json!({"group": "Artboard", "to": "extras", "before": 1}),
    ] {
        let reply = set(&mut h, mv.clone());
        assert!(!refused(&reply), "{mv}: {reply}");
    }
    let after = lists(&h);
    assert!(after.toolbar.contains(&group(&["SelectionBrush", "Lasso", "SingleColumnMarquee", "PolygonLasso", "MagneticLasso"])), "{:?}", after.toolbar);
    assert_eq!(after.extras, [group(&["Frame"]), group(&["Move", "Artboard"])]);
    assert!(after.toolbar.iter().all(|tools| !tools.is_empty()), "no empty group left");
    let reply = call(&mut h, "ui.dialog.confirm", json!({"dialog": target}));
    assert!(!refused(&reply), "{reply}");
    assert_eq!(stored(&h).extras[..2], after.extras[..]);
}
