//! #19855: a Move-tool drag of a layer with Lock position or Lock all leaves the layer where it is but shows the
//! smart guides and the offset readout of its box as if it moved (snapped), and says "locked" only on release, with
//! the guides kept until the alert closes. The Background of a document with other layers draws no guides and also
//! says it on release; a click says nothing, and the linked-layers alert keeps its text. A layer with a mask or effects
//! and zooms other than 100 % were not measured and keep the message at the first move.

use craft::behavior::Axis;
use craft::behavior::geometry::SnapLine;
use craft::ui::canvas::ToolHostResponse;
use craft::ui::dialog::{HostedAlert, StackDialog};
use egui::Modifiers;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::canvas::{ToolEvent, testing, tool_event, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// The epic's test document: 1000 x 800, white Background, A red (100,100)-(300,260), C green (400,100)-(500,200)
/// and B blue (600,400)-(750,520) on top and active; the Move tool without Auto-Select, Snap and Smart Guides on.
fn test_document() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, rect, color) in [("A", [100, 100, 200, 160], "#ff0000"), ("C", [400, 100, 100, 100], "#00ff00"), ("B", [600, 400, 150, 120], "#0000ff")] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        app.run("edit.fill", json!({"color": color})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    // The canvas fits the new document on screen and centres it in its first passes; 100 % comes after, in a window
    // that shows every point the tests press at.
    testing::window(&mut app, egui::vec2(1600.0, 1200.0));
    testing::shown(&mut app);
    set_zoom(&mut app, 1.0);
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    let b = app.session.active().unwrap().active_layer.unwrap();
    (app, b)
}

/// The active view's zoom, `1.0` being 100%, which the canvas keeps.
fn set_zoom(app: &mut PhotocraftApp, zoom: f32) {
    let i = app.session.active_index().unwrap();
    let view = &mut app.ui.views[i];
    view.zoom = zoom;
    view.clear_pending();
}

fn lock(app: &mut PhotocraftApp, id: LayerId, all: bool) {
    app.session
        .edit("lock", |doc, _| {
            let locks = &mut doc.layer_mut(id).unwrap().locks;
            (locks.position, locks.all) = (!all, all);
            Ok(())
        })
        .unwrap();
}

fn left(app: &PhotocraftApp, id: LayerId) -> i32 {
    app.session.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds().x0
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// The messages of the alerts open now.
fn alerts(app: &PhotocraftApp) -> Vec<String> {
    let dialogs = &app.framework.dialogs;
    let alert = |id| dialogs.get_by_id::<HostedAlert>(id)?.json_fields()?.get("message")?.as_str().map(String::from);
    dialogs.stack().ids().filter_map(alert).collect()
}

fn close_alerts(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    let ids: Vec<_> = app.framework.dialogs.stack().ids().collect();
    for id in ids {
        app.framework.dialogs.cancel_by_id(&ctx, id);
    }
}

/// Presses at `from`, moves halfway and then by `dx` and returns the last move's response with the alerts open
/// before the release; the release is left to the test.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], dx: f64) -> (ToolHostResponse, Vec<String>) {
    let m = Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: from[0] + dx / 2.0, y: from[1], pressure: 1.0 }, m);
    let response = tool_event_response(app, ToolEvent::Move { x: from[0] + dx, y: from[1], pressure: 1.0 }, m);
    (response, alerts(app))
}

fn vertical_at(lines: &[SnapLine], x: f64) -> bool {
    lines.iter().any(|l| l.along == Axis::Y && l.position == x)
}

/// What the canvas shows in a pass with no pointer event.
fn idle_lines(app: &mut PhotocraftApp) -> Vec<SnapLine> {
    testing::frame(app);
    app.canvas_tools.last_response.take().unwrap_or_default().snapped
}

#[test]
fn a_locked_layer_drag_snaps_its_guides_and_readout_but_the_layer_stays() {
    for all in [false, true] {
        let (mut app, b) = test_document();
        lock(&mut app, b, all);
        let steps = history(&app);
        let (response, open) = drag(&mut app, [675.0, 460.0], -496.0);
        assert!(vertical_at(&response.snapped, 100.0), "the box snaps onto A's left edge (all: {all}): {:?}", response.snapped);
        let readout: Vec<String> = response.readout.expect("the offset readout shows").rows.into_iter().map(|(_, v)| v).collect();
        assert_eq!(readout.first().map(String::as_str), Some("500 px"), "the snapped offset, not the pointer's 496 px");
        assert!(open.is_empty(), "no alert while dragging: {open:?}");
        assert_eq!(left(&app, b), 600, "the layer does not follow the pointer");
        tool_event(&mut app, ToolEvent::Up { x: 179.0, y: 460.0 }, Modifiers::NONE);
        assert_eq!(left(&app, b), 600, "the release moves nothing");
        assert_eq!(history(&app), steps, "no history step");
    }
}

#[test]
fn the_alert_opens_on_release_and_the_guides_stay_until_it_closes() {
    let (mut app, b) = test_document();
    lock(&mut app, b, false);
    let _ = drag(&mut app, [675.0, 460.0], -496.0);
    tool_event(&mut app, ToolEvent::Up { x: 179.0, y: 460.0 }, Modifiers::NONE);
    assert_eq!(alerts(&app), [crate::move_lock::MESSAGE]);
    let held = idle_lines(&mut app);
    assert!(vertical_at(&held, 100.0), "the guide stays while the alert is open: {held:?}");
    close_alerts(&mut app);
    let after = idle_lines(&mut app);
    assert!(!vertical_at(&after, 100.0), "closing the alert takes the guide away: {after:?}");
}

#[test]
fn the_kept_guides_include_the_drag_start_box() {
    let (mut app, b) = test_document();
    lock(&mut app, b, false);
    let m = Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 675.0, y: 460.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 675.0, y: 470.0, pressure: 1.0 }, m);
    let response = tool_event_response(&mut app, ToolEvent::Move { x: 675.0, y: 480.0, pressure: 1.0 }, m);
    assert!(vertical_at(&response.snapped, 600.0), "a straight-down drag lines up with its start box: {:?}", response.snapped);
    tool_event(&mut app, ToolEvent::Up { x: 675.0, y: 480.0 }, m);
    let held = idle_lines(&mut app);
    assert!(vertical_at(&held, 600.0), "the start box's guide stays with the alert: {held:?}");
}

#[test]
fn a_locked_group_keeps_no_start_box_guide_the_drag_did_not_show() {
    let (mut app, _) = test_document();
    let group = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.groupLayers", json!({})).unwrap();
    let group = app.session.active().unwrap().active_layer.filter(|g| *g != group).expect("the new group is active");
    lock(&mut app, group, false);
    let m = Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 675.0, y: 460.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 675.0, y: 470.0, pressure: 1.0 }, m);
    let response = tool_event_response(&mut app, ToolEvent::Move { x: 675.0, y: 480.0, pressure: 1.0 }, m);
    assert!(!vertical_at(&response.snapped, 600.0), "a group's start box is no target of the drag: {:?}", response.snapped);
    tool_event(&mut app, ToolEvent::Up { x: 675.0, y: 480.0 }, m);
    let held = idle_lines(&mut app);
    assert!(!vertical_at(&held, 600.0), "the alert keeps only lines the drag showed: {held:?}");
}

#[test]
fn other_zooms_keep_the_alert_at_the_first_move() {
    let (mut app, b) = test_document();
    lock(&mut app, b, false);
    set_zoom(&mut app, 2.0);
    let (_, open) = drag(&mut app, [675.0, 460.0], -100.0);
    assert_eq!(open, [crate::move_lock::MESSAGE], "measured at 100 % only: elsewhere the message at the first move");
}

#[test]
fn a_locked_layer_with_a_mask_keeps_the_alert_at_the_first_move() {
    let (mut app, b) = test_document();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    lock(&mut app, b, false);
    let (response, open) = drag(&mut app, [675.0, 460.0], -496.0);
    assert_eq!(open, [crate::move_lock::MESSAGE], "not measured with a mask: the message at the first move");
    assert!(response.snapped.is_empty(), "no guides on the refused drag: {:?}", response.snapped);
}

#[test]
fn the_background_drag_draws_no_guides_and_alerts_on_release() {
    let (mut app, _) = test_document();
    let background = app.session.active().unwrap().doc.background().unwrap().id;
    app.run("layer.select", json!({"layer": background.0, "mode": "replace"})).unwrap();
    let steps = history(&app);
    let (response, open) = drag(&mut app, [850.0, 700.0], -746.0);
    assert!(response.snapped.is_empty(), "no lines for the Background: {:?}", response.snapped);
    assert!(open.is_empty(), "no alert while dragging: {open:?}");
    tool_event(&mut app, ToolEvent::Up { x: 104.0, y: 700.0 }, Modifiers::NONE);
    assert_eq!(alerts(&app), [crate::move_lock::MESSAGE]);
    assert_eq!(history(&app), steps, "no history step");
}

#[test]
fn a_click_on_a_locked_layer_says_nothing() {
    let (mut app, b) = test_document();
    lock(&mut app, b, false);
    tool_event(&mut app, ToolEvent::Down { x: 675.0, y: 460.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 675.0, y: 460.0 }, Modifiers::NONE);
    assert!(alerts(&app).is_empty(), "{:?}", alerts(&app));
    assert!(idle_lines(&mut app).is_empty());
}

#[test]
fn a_linked_layer_lock_keeps_its_own_alert() {
    let (mut app, b) = test_document();
    let doc = &app.session.active().unwrap().doc;
    let partner = doc.walk().into_iter().find(|(_, _, l)| l.name == "A").unwrap().2.id;
    app.session
        .edit("link", |doc, _| {
            for id in [b, partner] {
                doc.layer_mut(id).unwrap().link_group = Some(1);
            }
            Ok(())
        })
        .unwrap();
    lock(&mut app, partner, true);
    let _ = drag(&mut app, [675.0, 460.0], -100.0);
    tool_event(&mut app, ToolEvent::Up { x: 575.0, y: 460.0 }, Modifiers::NONE);
    assert_eq!(alerts(&app), [crate::move_lock::LINKED_MESSAGE]);
}
