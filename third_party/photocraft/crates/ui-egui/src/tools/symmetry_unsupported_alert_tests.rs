//! #17385: with a painting symmetry active, the first Mixer Brush stroke of the session shows the reference
//! application's alert "Symmetry and Pattern Preview are not supported with this tool. ..." with OK and "Don't show
//! again". Later strokes paint without symmetry and without the alert; a ticked box keeps it away for good. No alert
//! without a symmetry, nor for the Brush, the Pencil or the Eraser.

use craft::ui::dialog::DialogId;
use egui::Modifiers;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use crate::symmetry_ui::{UNSUPPORTED_TOOL_ALERT, UNSUPPORTED_TOOL_PREF};

/// A stroke on the left half; a vertical symmetry would mirror it onto the right half.
const LEFT: &[[f64; 2]] = &[[40.0, 50.0], [60.0, 50.0], [80.0, 50.0]];

/// A 200 x 100 white document with an empty layer "Paint" above the Background, black foreground, `tool` and, when
/// `symmetry`, a vertical painting symmetry about x 100.
fn app(tool: Tool, symmetry: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#000000", "background": "#ffffff"})).unwrap();
    if symmetry {
        app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    }
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app
}

fn drag_with(app: &mut PhotocraftApp, points: &[[f64; 2]], mods: Modifiers) {
    let [x, y] = points[0];
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    for &[x, y] in &points[1..] {
        tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods);
    }
    let [x, y] = points[points.len() - 1];
    tool_event(app, ToolEvent::Up { x, y }, mods);
}

fn stroke(app: &mut PhotocraftApp) {
    drag_with(app, LEFT, Modifiers::NONE);
}

fn alerts(app: &PhotocraftApp) -> Vec<DialogId> {
    crate::dialogs::alerts::alerts(app)
}

/// The open "Don't show again" alerts: a Mixer stroke opens no other, and the harness test reads the text.
fn symmetry_alerts(app: &PhotocraftApp) -> usize {
    crate::dialogs::alerts::prompt_tagged::<crate::dialogs::alerts::AlertOnce>(app).into_iter().count()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn confirm(app: &mut PhotocraftApp, id: DialogId) {
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

/// The alpha of the Paint layer at `x`, `y` (0 where the layer has no pixels).
fn alpha(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[3]
}

#[test]
fn the_first_mixer_stroke_under_a_symmetry_alerts_once_and_paints_nothing() {
    let mut app = app(Tool::MixerBrush, true);
    let before = steps(&app);
    stroke(&mut app);
    assert_eq!(alerts(&app).len(), 1, "one alert");
    assert_eq!(symmetry_alerts(&app), 1, "the one with Don't show again");
    assert_eq!(steps(&app), before, "no History state");
    assert_eq!(alpha(&app, 60, 50), 0.0, "the refused press paints nothing");
    let id = alerts(&app)[0];
    confirm(&mut app, id);
    assert!(alerts(&app).is_empty(), "OK closes it");
    assert_eq!(app.session.prefs().dialogs.get(UNSUPPORTED_TOOL_PREF), None, "an unticked box remembers nothing");
}

#[test]
fn later_mixer_strokes_paint_without_symmetry_and_without_the_alert() {
    let mut app = app(Tool::MixerBrush, true);
    stroke(&mut app);
    let id = alerts(&app)[0];
    confirm(&mut app, id);
    for n in 0..2 {
        let before = steps(&app);
        stroke(&mut app);
        assert!(alerts(&app).is_empty(), "stroke {n}: no alert");
        assert_eq!(steps(&app), before + 1, "stroke {n}: one History state");
        assert!(alpha(&app, 60, 50) > 0.5, "stroke {n}: paints where dragged");
        assert_eq!(alpha(&app, 140, 50), 0.0, "stroke {n}: no mirrored stroke");
    }
}

#[test]
fn no_alert_without_a_symmetry_nor_for_the_brush_pencil_and_eraser() {
    let cases =
        [("Mixer Brush, no symmetry", Tool::MixerBrush, false), ("Brush", Tool::Brush, true), ("Pencil", Tool::Pencil, true), ("Eraser", Tool::Eraser, true)];
    for (name, tool, symmetry) in cases {
        let mut app = app(tool, symmetry);
        let before = steps(&app);
        stroke(&mut app);
        assert!(alerts(&app).is_empty(), "{name}: no alert");
        assert_eq!(steps(&app), before + 1, "{name}: the stroke runs");
        assert!(!app.ui.symmetry_unsupported_warned, "{name}: the once-per-session alert is still to come");
    }
}

#[test]
fn an_alt_click_that_loads_the_mixer_is_not_a_stroke() {
    let mut app = app(Tool::MixerBrush, true);
    tool_event(&mut app, ToolEvent::Down { x: 60.0, y: 50.0, pressure: 1.0 }, Modifiers::ALT);
    tool_event(&mut app, ToolEvent::Up { x: 60.0, y: 50.0 }, Modifiers::ALT);
    assert!(alerts(&app).is_empty(), "no alert on the load click");
    stroke(&mut app);
    assert_eq!(symmetry_alerts(&app), 1, "the first stroke still alerts");
}

#[test]
fn turning_symmetry_on_later_still_alerts_on_the_next_mixer_stroke() {
    let mut app = app(Tool::MixerBrush, false);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    app.run("paint.setSymmetry", json!({"mode": "horizontal"})).unwrap();
    stroke(&mut app);
    assert_eq!(symmetry_alerts(&app), 1);
}

#[test]
fn the_alert_shows_ok_and_dont_show_again_and_a_ticked_box_persists_until_reset() {
    let first = app(Tool::MixerBrush, true);
    let ctx = first.ctx().clone();
    let mut h = egui_kittest::Harness::builder()
        .with_size(egui::vec2(900.0, 600.0))
        .with_context(ctx.clone())
        .build_ui_state(|ui, app| crate::dialogs::run(app, ui), first);
    stroke(h.state_mut());
    h.run_steps(5);
    assert!(h.query_by_label(UNSUPPORTED_TOOL_ALERT).is_some(), "the alert's text");
    assert!(h.query_by_label("OK").is_some() && h.query_by_label("Don't show again").is_some(), "OK and Don't show again");
    let id = alerts(h.state())[0];
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "skip", json!(true)).unwrap();
    confirm(h.state_mut(), id);
    h.run_steps(3);
    assert!(alerts(h.state()).is_empty(), "OK closed it");
    let kept = h.state().session.prefs().dialogs.get(UNSUPPORTED_TOOL_PREF).cloned();
    assert_eq!(kept, Some(json!({"skip": true})));

    // A new session with the same preferences: the box stays ticked, also after the start-up move of the dialogs'
    // memories, so no alert.
    let mut next = app(Tool::MixerBrush, true);
    next.session.edit_prefs(|p| {
        p.dialogs.insert(UNSUPPORTED_TOOL_PREF.into(), json!({"skip": true}));
    });
    next.framework.move_memories(&mut next.session);
    assert_eq!(next.session.prefs().dialogs.get(UNSUPPORTED_TOOL_PREF), Some(&json!({"skip": true})), "kept where the alert reads it");
    let before = steps(&next);
    stroke(&mut next);
    assert!(alerts(&next).is_empty(), "a ticked box: no alert");
    assert_eq!(steps(&next), before + 1, "and the stroke paints");

    // Preferences > General > Reset All Warning Dialogs brings it back in a new session.
    let mut reset = app(Tool::MixerBrush, true);
    reset.session.edit_prefs(|p| {
        p.dialogs.insert(UNSUPPORTED_TOOL_PREF.into(), json!({"skip": true}));
    });
    reset.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    stroke(&mut reset);
    assert_eq!(symmetry_alerts(&reset), 1, "back after the reset");
}

#[test]
fn reset_all_warning_dialogs_brings_the_alert_back_in_the_same_session() {
    let mut app = app(Tool::MixerBrush, true);
    stroke(&mut app);
    let id = alerts(&app)[0];
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "skip", json!(true)).unwrap();
    confirm(&mut app, id);
    stroke(&mut app);
    assert!(alerts(&app).is_empty(), "a ticked box: no alert");

    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    stroke(&mut app);
    assert_eq!(symmetry_alerts(&app), 1, "back after the reset, without a restart");
    // The frame's restore step ticks the box once and drops the reset's mark; unticked, it is shown once more only.
    crate::dialogs::alerts::feed_restored_warning(&mut app, &ctx);
    let id = alerts(&app)[0];
    app.framework.dialogs.set_json_field(&ctx, id, "skip", json!(false)).unwrap();
    confirm(&mut app, id);
    stroke(&mut app);
    assert!(alerts(&app).is_empty(), "shown once again, then quiet for the rest of the session");
}
