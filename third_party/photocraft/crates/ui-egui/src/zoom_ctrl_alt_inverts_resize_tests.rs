//! #18196: Ctrl+Alt++ / Ctrl+Alt+- step zoom like Zoom In / Zoom Out but invert Resize Windows to
//! Fit for that one zoom. The preference itself does not change.

use craft::keymap::CommandRef;
use craft::ui::canvas::ViewCommands;
use egui::{Event, InputState, Key, Modifiers};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::document_windows::invert_resize_for_ctrl_alt_zoom;
use crate::input::shortcut_dispatch::{command_rows, overrides};

fn key(key: Key, modifiers: Modifiers) -> Event {
    Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers }
}

fn input_with(events: Vec<Event>) -> InputState {
    let mut input = InputState::default();
    input.events = events;
    input
}

#[test]
fn only_ctrl_alt_with_the_zoom_keys_asks_to_invert() {
    let cmd_alt = Modifiers { command: true, alt: true, ..Modifiers::NONE };
    for key_code in [Key::Equals, Key::Plus, Key::Minus] {
        assert!(invert_resize_for_ctrl_alt_zoom(&input_with(vec![key(key_code, cmd_alt)])), "{key_code:?}");
    }
    // Plain Zoom In / Zoom Out, Alt alone, and a non-zoom Ctrl+Alt key leave the preference alone.
    assert!(!invert_resize_for_ctrl_alt_zoom(&input_with(vec![key(Key::Equals, Modifiers::COMMAND)])));
    assert!(!invert_resize_for_ctrl_alt_zoom(&input_with(vec![key(Key::Minus, Modifiers::COMMAND)])));
    assert!(!invert_resize_for_ctrl_alt_zoom(&input_with(vec![key(Key::Equals, Modifiers::ALT)])));
    assert!(!invert_resize_for_ctrl_alt_zoom(&input_with(vec![key(Key::A, cmd_alt)])));
    // A wheel zoom with Ctrl+Alt held is not these keys.
    assert!(!invert_resize_for_ctrl_alt_zoom(&input_with(vec![Event::MouseWheel {
        source: egui::MouseWheelSource::Unknown,
        unit: egui::MouseWheelUnit::Line,
        delta: egui::vec2(0.0, 1.0),
        phase: egui::TouchPhase::Move,
        modifiers: cmd_alt,
    }])));
}

#[test]
fn ctrl_alt_zoom_bindings_reach_zoom_in_and_zoom_out() {
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let rows = command_rows(&app);
    let bound = overrides(&app, &rows);
    let zoom_in = bound.get(&CommandRef::from(ViewCommands::ZoomIn).key()).expect("Zoom In overrides");
    let zoom_out = bound.get(&CommandRef::from(ViewCommands::ZoomOut).key()).expect("Zoom Out overrides");
    for key in ["Cmd+Alt+=", "Cmd+Alt++"] {
        assert!(zoom_in.iter().any(|bound| bound == key), "Zoom In missing {key}: {zoom_in:?}");
    }
    assert!(zoom_out.iter().any(|bound| bound == "Cmd+Alt+-"), "Zoom Out missing Cmd+Alt+-: {zoom_out:?}");
}

/// Presses `modifiers` + `=` in an app with a floating 400x300 document and Resize Windows to Fit set to
/// `preference`; returns the stored preference and the zoom afterwards. The harness has no OS window, so the
/// window's wrap itself cannot be observed here; the key route and the preference can.
fn press_zoom_in(preference: bool, modifiers: Modifiers) -> (bool, f32) {
    let mut harness = egui_kittest::Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.session.prefs.edit(|p| p.general.zoom_resizes_windows = preference);
        app.run("file.new", json!({"width": 400, "height": 300, "name": "floating"})).unwrap();
        app.sync_views();
        app
    });
    harness.run_steps(6);
    let ctx = harness.ctx.clone();
    let document = serde_json::to_value(harness.state().session.documents()[0].doc.id).unwrap();
    crate::menus::invoke(harness.state_mut(), &ctx, "window.arrange.floatInWindow", json!({"document": document})).unwrap();
    harness.run_steps(6);
    harness.key_press_modifiers(modifiers, Key::Equals);
    harness.run_steps(10);
    (harness.state().session.prefs().general.zoom_resizes_windows, harness.state().ui.views[0].zoom)
}

#[test]
fn ctrl_alt_zoom_in_on_a_floating_window_zooms_and_leaves_the_preference() {
    let ctrl_alt = Modifiers { command: true, alt: true, ..Modifiers::NONE };
    for preference in [true, false] {
        let (stored, zoom) = press_zoom_in(preference, ctrl_alt);
        assert!(zoom > 1.0, "Ctrl+Alt+= zooms in with the preference {preference}");
        assert_eq!(stored, preference, "Ctrl+Alt+= must not write the stored preference");
    }
}

/// A user who clears Zoom In or Zoom Out has no zoom key left: the Ctrl+Alt variant goes with it.
#[test]
fn clearing_zoom_in_or_out_removes_its_ctrl_alt_variant() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.session.prefs.edit(|p| {
        p.shortcuts.insert("view.zoomIn".into(), String::new());
        p.shortcuts.insert("view.zoomOut".into(), String::new());
    });
    let rows = command_rows(&app);
    let bound = overrides(&app, &rows);
    for (command, variants) in [(ViewCommands::ZoomIn, ["Cmd+Alt+=", "Cmd+Alt++"].as_slice()), (ViewCommands::ZoomOut, ["Cmd+Alt+-"].as_slice())] {
        let keys = bound.get(&CommandRef::from(command).key()).expect("overrides");
        for variant in variants {
            assert!(!keys.iter().any(|bound| bound == variant), "{variant} survived a cleared command: {keys:?}");
        }
    }
}

/// The zoom eases in over several passes and the window fits the zoom it lands on, so the inverted
/// preference must outlive the pass of the press until that landing, and no longer.
#[test]
fn the_inverted_preference_lasts_until_the_zoom_lands() {
    use crate::canvas::document_windows::InvertedZoom;
    let pressed = InvertedZoom { from: 1.0, frame: 10 };
    // The press's own pass and the next may not have run the key yet: the old zoom keeps it.
    assert!(!pressed.ends(10, 1.0));
    assert!(!pressed.ends(11, 1.0));
    // The pass that lands the new zoom ends it.
    assert!(pressed.ends(30, 2.0));
    // A key at the zoom limit changes nothing: a later pass still at the old zoom ends it, so the next
    // plain zoom follows the preference again.
    assert!(pressed.ends(12, 1.0));
}
