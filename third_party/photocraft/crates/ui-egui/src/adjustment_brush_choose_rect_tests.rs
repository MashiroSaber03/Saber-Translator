//! #17620: the Adjustment Brush's "Choose an object" drag in the shell. With the button on a drag
//! shows a dashed rectangle and a W/H readout instead of the brush trail; on release the object
//! inside the rectangle gets the adjustment and the button turns off, or, with no object in it, the
//! reference application's alert with OK and "Don't show again" opens, one history state is
//! recorded and the button stays on. Driven through `tool_event`, as the tool's other tests do.

use craft::ui::dialog::DialogId;
use egui::Modifiers;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;

const NOT_FOUND: &str = "Couldn't find an object to select. There might not be enough edge contrast, or the object might be too small.";
/// Around the disc (55..145 x 35..125), with room on every side.
const AROUND: [[f64; 2]; 2] = [[40.0, 15.0], [160.0, 145.0]];
/// In the flat blue top-left corner, clear of the disc: no edge in it.
const FLAT: [[f64; 2]; 2] = [[4.0, 4.0], [34.0, 28.0]];

/// A 200 x 160 document: a red disc (centre 100, 80, radius 45) on blue on a "Scene" layer, the
/// Adjustment Brush picked with "Choose an object" on. Our own fixture, drawn in code.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 160, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Scene"})).unwrap();
    app.session
        .edit("paint", |d, a| {
            let s = d.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
            s.fill_rect(photocraft_geom::Rect::new(0, 0, 200, 160), &[0.2, 0.4, 0.8, 1.0]);
            for y in 0..160 {
                for x in 0..200 {
                    let (dx, dy) = (x as f32 + 0.5 - 100.0, y as f32 + 0.5 - 80.0);
                    if dx * dx + dy * dy <= 45.0 * 45.0 {
                        s.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &[0.9, 0.2, 0.1, 1.0]);
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    app.ui.tool = Tool::AdjustmentBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.ui.tool_options.adjustment_brush_choose_object = true;
    app.sync_views();
    app
}

fn active(app: &PhotocraftApp) -> &photocraft_doc::Layer {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap()
}

fn mask_at(app: &PhotocraftApp, x: i32, y: i32) -> Option<f32> {
    active(app).mask.as_ref().map(|m| m.surface.sample_channel(x, y, 0) * 255.0)
}

fn layers(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().doc.walk().len()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn last_step(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.undo_label().map(str::to_owned)
}

fn alerts(app: &PhotocraftApp) -> Vec<DialogId> {
    crate::dialogs::alerts::alerts(app)
}

/// A press at `from`, a move to `to` and the release there.
fn drag(app: &mut PhotocraftApp, [from, to]: [[f64; 2]; 2]) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, Modifiers::NONE);
    app.sync_views();
}

/// The readout rows a move to `to` shows, `None` without one.
fn readout(app: &mut PhotocraftApp, to: [f64; 2]) -> Option<Vec<(String, String)>> {
    let r = tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
    Some(r.readout?.rows.into_iter().map(|(label, value)| (label.as_str().to_owned(), value)).collect())
}

/// The number in a readout value such as "120 px".
fn number(value: &str) -> f64 {
    value.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(f64::NAN)
}

#[test]
fn a_drag_shows_the_rectangle_and_its_width_and_height_instead_of_a_trail() {
    let mut app = app();
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    let rows = readout(&mut app, [80.0, 50.0]).expect("a W/H readout while dragging");
    let labels: Vec<&str> = rows.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(labels, ["W:", "H:"], "{rows:?}");
    let (w, h) = (number(&rows[0].1), number(&rows[1].1));
    assert!(rows.iter().all(|(_, v)| v.contains("px")), "in pixels: {rows:?}");
    assert_eq!((w, h), (60.0, 30.0), "the drag's own width and height: {rows:?}");
    let wider = readout(&mut app, [140.0, 50.0]).expect("still shown");
    assert!(number(&wider[0].1) > w, "a longer drag reads wider: {wider:?}");
    let stroke = crate::canvas::paint_tool::stroking(&app).expect("the drag is under way");
    let r = crate::adjustment_brush::choose_rect(&stroke.points).expect("a rectangle, not a click");
    assert!(r.x0 <= 20.0 && r.x1 >= 140.0 && r.y0 <= 20.0 && r.y1 >= 50.0, "the dashed rectangle spans the drag: {r:?}");
    assert!(app.trail.is_none(), "no brush trail while choosing");
    tool_event(&mut app, ToolEvent::Up { x: 140.0, y: 50.0 }, Modifiers::NONE);
}

#[test]
fn a_drag_with_the_button_off_shows_no_readout() {
    let mut app = app();
    app.ui.tool_options.adjustment_brush_choose_object = false;
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, Modifiers::NONE);
    assert!(readout(&mut app, [80.0, 50.0]).is_none(), "a brush stroke has no W/H readout");
    tool_event(&mut app, ToolEvent::Up { x: 80.0, y: 50.0 }, Modifiers::NONE);
}

#[test]
fn a_drag_around_the_disc_applies_the_adjustment_to_it_and_turns_the_button_off() {
    let mut app = app();
    let (n, before) = (layers(&app), steps(&app));
    drag(&mut app, AROUND);
    assert_eq!(layers(&app), n + 1, "a new adjustment layer");
    assert_eq!(steps(&app), before + 1, "one history state");
    assert_eq!(mask_at(&app, 100, 80), Some(255.0), "the disc is in the mask");
    assert_eq!(mask_at(&app, 50, 20), Some(0.0), "the blue around it is not");
    assert!(!app.ui.tool_options.adjustment_brush_choose_object, "the button is a one-shot");
    assert!(alerts(&app).is_empty(), "no alert");
}

#[test]
fn a_drag_with_no_object_alerts_records_one_state_and_keeps_the_button_on() {
    let mut app = app();
    let (n, before) = (layers(&app), steps(&app));
    drag(&mut app, FLAT);
    assert_eq!(alerts(&app).len(), 1, "the alert");
    assert_eq!(layers(&app), n, "no layer");
    assert_eq!(steps(&app), before + 1, "one history state");
    assert_eq!(last_step(&app).as_deref(), Some("Adjustment Brush"));
    assert!(app.ui.tool_options.adjustment_brush_choose_object, "the button stays on");
}

#[test]
fn the_alert_shows_ok_and_dont_show_again_and_once_ticked_stops() {
    let app = app();
    let ctx = app.ctx().clone();
    let mut h = egui_kittest::Harness::builder()
        .with_size(egui::vec2(800.0, 600.0))
        .with_context(ctx.clone())
        .build_ui_state(|ui, app| crate::dialogs::run(app, ui), app);
    drag(h.state_mut(), FLAT);
    h.run_steps(5);
    assert!(h.query_by_label(NOT_FOUND).is_some(), "the alert's text");
    assert!(h.query_by_label("OK").is_some() && h.query_by_label("Don't show again").is_some(), "OK and Don't show again");
    let id = alerts(h.state())[0];
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "skip", json!(true)).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
    assert!(alerts(h.state()).is_empty(), "OK closes it");
    let before = steps(h.state());
    drag(h.state_mut(), FLAT);
    assert!(alerts(h.state()).is_empty(), "once ticked it no longer shows");
    assert_eq!(steps(h.state()), before + 1, "the drag still records its state");
}

#[test]
fn a_shift_click_while_choosing_takes_no_anchor_from_the_last_stroke() {
    let mut app = app();
    // A brush dab first, so a ⇧-click has a last stroke end to connect to.
    app.ui.tool_options.adjustment_brush_choose_object = false;
    drag(&mut app, [[20.0, 20.0], [20.0, 20.0]]);
    assert!(app.last_stroke_end.is_some(), "the dab left an end to connect to");
    app.ui.tool_options.adjustment_brush_choose_object = true;
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 80.0, pressure: 1.0 }, Modifiers::SHIFT);
    let first = crate::canvas::paint_tool::stroking(&app).and_then(|s| s.points.first().copied()).expect("the press");
    assert_eq!([first[0], first[1]], [100.0, 80.0], "the press starts at the click, not at the dab");
    tool_event(&mut app, ToolEvent::Up { x: 100.0, y: 80.0 }, Modifiers::SHIFT);
    app.sync_views();
    assert!(!app.ui.tool_options.adjustment_brush_choose_object, "the click applied the disc");
    assert_eq!(mask_at(&app, 100, 80), Some(255.0));
}

#[test]
fn reset_warning_dialogs_brings_the_alert_back() {
    let mut app = app();
    app.session.edit_prefs(|prefs| {
        prefs.dialogs.insert(crate::adjustment_brush::NO_OBJECT_PREF.into(), json!({"skip": true}));
    });
    drag(&mut app, FLAT);
    assert!(alerts(&app).is_empty(), "dismissed");
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    drag(&mut app, FLAT);
    assert_eq!(alerts(&app).len(), 1, "shown again after the reset");
}

#[test]
fn the_dashed_rectangle_is_on_the_canvas_while_dragging() {
    use egui::{Event, PointerButton};
    const NAME: &str = "Choose an object rectangle";
    let mut h = crate::guide_cursor_tests::harness(Tool::AdjustmentBrush);
    h.state_mut().ui.tool_options.adjustment_brush_choose_object = true;
    let (from, to) = (crate::guide_cursor_tests::screen(&h, 40.0, 40.0), crate::guide_cursor_tests::screen(&h, 160.0, 120.0));
    h.event(Event::PointerMoved(from));
    h.run_steps(1);
    assert!(h.query_by_label(NAME).is_none(), "no rectangle before the press");
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerMoved(to));
    h.run_steps(2);
    assert!(h.query_by_label(NAME).is_some(), "the dashed rectangle while dragging");
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert!(h.query_by_label(NAME).is_none(), "gone after the release");
}
