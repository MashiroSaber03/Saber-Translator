//! #18703: a right press while a Gradient drag runs ends the drag there, as in the reference application. The gradient
//! (classic pixels, or a new Gradient Fill layer) is made at once from the press to the right press, as one History
//! step and with no menu; moving on and releasing the left button afterwards changes nothing. A drag still too short
//! makes nothing, and with a modifier held (not measured) the right press keeps today's behaviour.

use craft::host::target::Os;
use craft::keymap::{Key, Mods};
use craft::ui::canvas::ContextSource;
use craft::ui::runtime::windows::WindowHost;
use egui::{Modifiers, ViewportId};
use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, Layer, LayerId, Size};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{frame, move_to, press, release, secondary_click};
use crate::state::Tool;

const A: [f64; 2] = [40.0, 60.0];
const B: [f64; 2] = [160.0, 100.0];
/// Where the left button goes after the right press, away from B.
const C: [f64; 2] = [180.0, 30.0];

/// A 200×150 document with the Gradient tool in classic or Gradient (fill layer) mode.
fn app(classic: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = classic;
    app.ui.extras.snap = false;
    app
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn newest(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.entries().pop()
}

/// The document's layers, top to bottom, with their ids left out: ids are numbered across the process, so two
/// documents made the same way get different ones.
fn layers(app: &PhotocraftApp) -> Vec<Layer> {
    let mut layers: Vec<Layer> = app.session.active().unwrap().doc.layers.iter().cloned().collect();
    for layer in &mut layers {
        layer.id = LayerId(0);
    }
    layers
}

/// The left button down at A and dragged to B, still held.
fn drag_to_b(app: &mut PhotocraftApp) {
    press(app, A, Modifiers::NONE);
    move_to(app, [100.0, 80.0], Modifiers::NONE);
    move_to(app, B, Modifiers::NONE);
}

/// The layers and newest step of a plain drag from A through B, released at `end`.
fn released_at(classic: bool, end: [f64; 2]) -> (Vec<Layer>, Option<String>) {
    let mut app = app(classic);
    drag_to_b(&mut app);
    release(&mut app, end, Modifiers::NONE);
    (layers(&app), newest(&app))
}

#[test]
fn a_right_press_mid_drag_makes_the_gradient_there_and_the_release_adds_nothing() {
    for classic in [true, false] {
        let mut app = app(classic);
        let before = steps(&app);
        drag_to_b(&mut app);
        secondary_click(&mut app, B, Modifiers::NONE);
        assert_eq!(steps(&app), before + 1, "the right press makes the gradient as one step (classic: {classic})");
        assert!(app.ui.canvas_tool_menu.is_none(), "no menu opens (classic: {classic})");
        let made = layers(&app);
        let (reference, step) = released_at(classic, B);
        assert_eq!(newest(&app), step, "the step a release at B makes (classic: {classic})");
        assert!(made == reference, "the gradient a release at B makes (classic: {classic})");

        move_to(&mut app, C, Modifiers::NONE);
        release(&mut app, C, Modifiers::NONE);
        assert_eq!(steps(&app), before + 1, "the left release adds no step (classic: {classic})");
        assert!(layers(&app) == made, "nor moves the end point (classic: {classic})");
    }
}

/// Make a document in a refused mode. For the redraw case, retain a fill like one already stored
/// before the creation guard was introduced.
fn unsupported_app(mode: ColorMode, redraw: bool, stored_classic: bool) -> Box<PhotocraftApp> {
    let mut app = app(stored_classic);
    let mut doc = Document::with_background("Unsupported mode", Size::new(200, 150), mode, SampleType::U8, Color::WHITE);
    let old_fill = redraw.then(|| {
        let made = app.session.execute("gradient.fill.create", json!({"from": [140, 32], "to": [170, 32]})).unwrap();
        let id = LayerId(made["layer"].as_u64().unwrap());
        doc.layers.push(app.session.active().unwrap().doc.layer(id).unwrap().clone());
        id
    });
    app.session.add_document(doc, None);
    if let Some(id) = old_fill {
        app.session.select_layer(id).unwrap();
    }
    app.sync_views();
    app
}

#[test]
fn either_drag_ending_refuses_new_and_existing_fills_in_unsupported_modes() {
    for mode in [ColorMode::Indexed, ColorMode::Bitmap, ColorMode::Multichannel] {
        let message = super::cmds::create_mode_refusal(mode).unwrap();
        // A selected Gradient Fill forces live editing even when Classic was selected earlier.
        for (redraw, stored_classic) in [(false, false), (true, false), (true, true)] {
            for (right_press, dismiss) in [(false, false), (true, false), (true, true)] {
                let case = format!("{mode:?}, redraw={redraw}, stored Classic={stored_classic}, right press={right_press}, dismiss={dismiss}");
                let mut app = unsupported_app(mode, redraw, stored_classic);
                assert_eq!(crate::canvas::paint_target(&app), json!("pixels"));
                assert_eq!(super::active_gradient(&app).is_some(), redraw);
                assert!(super::live_mode(&app), "{case}: edits a Gradient Fill");
                let (history, before) = (steps(&app), layers(&app));
                let alert = |app: &PhotocraftApp| {
                    let dialogs = app.framework.dialogs.open_dialogs();
                    assert_eq!(dialogs.len(), 1, "{case}: one alert");
                    let dialog = &dialogs[0];
                    let text = dialog.fields.as_ref().and_then(|fields| fields.get("message")).and_then(|value| value.as_str());
                    assert_eq!(text, Some(message), "{case}: the mode alert");
                    dialog.id
                };
                let unchanged = |app: &PhotocraftApp| {
                    assert!(app.ui.canvas_tool_menu.is_none(), "{case}: no context menu");
                    assert_eq!(steps(app), history, "{case}: no History entry");
                    assert!(layers(app) == before, "{case}: layers and fill geometry unchanged");
                };
                drag_to_b(&mut app);
                assert!(app.canvas_tools.gradient.from.is_some(), "{case}: the press reaches the live Gradient tool");
                assert_eq!(app.canvas_tools.gradient.redraw.is_some(), redraw, "{case}: the drag keeps its captured fill target");
                if right_press {
                    secondary_click(&mut app, B, Modifiers::NONE);
                    let id = alert(&app);
                    unchanged(&app);
                    assert!(app.canvas_tools.gradient.from.is_none(), "{case}: the right press ends the drag before left release");
                    if dismiss {
                        crate::dialogs::testing::confirm(&mut app, id).unwrap();
                        assert!(app.framework.dialogs.open_dialogs().is_empty(), "{case}: OK closes the alert before left release");
                    }
                    release(&mut app, C, Modifiers::NONE);
                    if dismiss {
                        assert!(app.framework.dialogs.open_dialogs().is_empty(), "{case}: left release opens no new alert");
                    } else {
                        assert_eq!(alert(&app), id, "{case}: the original alert stays open after left release");
                    }
                } else {
                    release(&mut app, B, Modifiers::NONE);
                    let _ = alert(&app);
                }
                unchanged(&app);
            }
        }
    }
}

#[test]
fn the_menu_key_during_a_drag_leaves_the_gradient_for_the_left_release() {
    for classic in [true, false] {
        let mut app = app(classic);
        craft::ui::testing::windows::set_os(app.ctx(), Os::Windows);
        let (before, original) = (steps(&app), layers(&app));
        drag_to_b(&mut app);

        WindowHost::of(app.ctx()).inject_key(ViewportId::ROOT, Key::Menu, Mods::NONE, false);
        frame(&mut app);
        let request = app.canvas_tools.last_response.as_ref().and_then(|response| response.context).expect("a canvas context request");
        assert_eq!(request.source, ContextSource::Key);
        assert!(request.mods.is_none() && request.momentary.is_none());
        assert_eq!(steps(&app), before, "the Menu key adds no history step (classic: {classic})");
        assert!(layers(&app) == original, "the Menu key changes no layers (classic: {classic})");

        release(&mut app, C, Modifiers::NONE);
        assert_eq!(steps(&app), before + 1, "the left release adds one step (classic: {classic})");
        let (reference, step) = released_at(classic, C);
        assert_eq!(newest(&app), step, "the step a plain release at C makes (classic: {classic})");
        assert!(layers(&app) == reference, "the gradient a plain release at C makes (classic: {classic})");
    }
}

#[test]
fn a_right_press_before_the_drag_is_long_enough_makes_nothing() {
    let mut app = app(true);
    let (before, shown) = (steps(&app), layers(&app));
    press(&mut app, A, Modifiers::NONE);
    secondary_click(&mut app, A, Modifiers::NONE);
    move_to(&mut app, B, Modifiers::NONE);
    release(&mut app, B, Modifiers::NONE);
    assert_eq!(steps(&app), before, "no step");
    assert!(layers(&app) == shown, "the document is unchanged");
    assert!(app.ui.canvas_tool_menu.is_none(), "no menu opens");
}

/// Not measured with a modifier held: the drag goes on and its release makes the gradient, as before.
#[test]
fn with_a_modifier_held_the_right_press_leaves_the_drag_going() {
    let mut app = app(true);
    let before = steps(&app);
    drag_to_b(&mut app);
    secondary_click(&mut app, B, Modifiers::SHIFT);
    assert_eq!(steps(&app), before, "the right press makes nothing yet");
    release(&mut app, B, Modifiers::NONE);
    assert_eq!(steps(&app), before + 1, "the release makes the gradient");
}
