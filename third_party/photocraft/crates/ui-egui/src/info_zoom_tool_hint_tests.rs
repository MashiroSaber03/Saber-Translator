//! The Info panel's Zoom guidance follows real canvas input (#17963).

use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::to_screen;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

pub(super) type AppHarness = Harness<'static, Box<PhotocraftApp>>;

pub(super) const ZOOM_IN: &str = if cfg!(target_os = "macos") {
    "Click to zoom in, or drag a marquee to zoom to that area.  Option and Command give more options."
} else {
    "Click to zoom in, or drag a marquee to zoom to that area.  Alt and Ctrl give more options."
};
pub(super) const ZOOM_OUT: &str =
    if cfg!(target_os = "macos") { "Click to zoom out. Option and Command give more options." } else { "Click to zoom out. Alt and Ctrl give more options." };
pub(super) const OUTSIDE: &str = "Click or drag over the image to enlarge it. The options bar sets the zoom direction.";

pub(super) fn harness() -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    crate::tool_memory::select(&mut app, Tool::Zoom);
    app.sync_views();
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    let mut h = app_harness(app);
    let view = &mut h.state_mut().ui.views[0];
    view.zoom = 1.0;
    view.center = [200.0, 150.0];
    view.clear_pending();
    h.run_steps(4);
    h
}

pub(super) fn shown(h: &AppHarness, text: &str) -> bool {
    h.query_by_role_and_label(Role::Label, text).is_some()
}

pub(super) fn move_pointer(h: &mut AppHarness, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    h.run_steps(4);
}

pub(super) fn modifiers(h: &mut AppHarness, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.run_steps(4);
}

pub(super) fn space(h: &mut AppHarness, pressed: bool, mods: Modifiers) {
    h.event(Event::Key { key: Key::Space, physical_key: Some(Key::Space), pressed, repeat: false, modifiers: mods });
    h.run_steps(4);
}

#[test]
fn info_zoom_hint_follows_direction_location_and_key_changes() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let inside = to_screen(h.state(), [200.0, 150.0]);
    let pasteboard = to_screen(h.state(), [-20.0, 150.0]);

    move_pointer(&mut h, inside);
    assert!(shown(&h, ZOOM_IN));
    modifiers(&mut h, Modifiers::SHIFT);
    assert!(shown(&h, ZOOM_IN));

    modifiers(&mut h, Modifiers::SHIFT | Modifiers::ALT);
    assert!(shown(&h, "Zoom out"));
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, "Zoom out"));
    space(&mut h, true, Modifiers::ALT);
    assert!(shown(&h, "Zoom out"));
    space(&mut h, false, Modifiers::ALT);
    modifiers(&mut h, Modifiers::NONE);
    assert!(shown(&h, ZOOM_IN), "the hint updates without moving the pointer");

    let cmd = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::default() };
    modifiers(&mut h, cmd);
    assert!(!shown(&h, ZOOM_IN), "temporary Move is separate");
    space(&mut h, true, cmd);
    assert!(shown(&h, ZOOM_IN));
    space(&mut h, false, cmd);
    modifiers(&mut h, Modifiers::NONE);

    move_pointer(&mut h, pasteboard);
    assert!(shown(&h, ZOOM_IN), "the pasteboard is inside the canvas body");
    h.state_mut().ui.tool_options.zoom_in = false;
    h.run_steps(4);
    assert!(shown(&h, ZOOM_OUT));
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, "Zoom in"));
    modifiers(&mut h, Modifiers::NONE);

    move_pointer(&mut h, pos2(5.0, 5.0));
    assert!(shown(&h, OUTSIDE));
    h.state_mut().ui.tool_options.zoom_in = true;
    h.run_steps(4);
    assert!(shown(&h, OUTSIDE));
}

#[test]
fn info_zoom_hint_stays_at_the_press_state_during_both_drags() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    for scrubby in [true, false] {
        h.state_mut().ui.tool_options.zoom_scrubby = scrubby;
        let start = to_screen(h.state(), [200.0, 150.0]);
        let end = start + egui::vec2(28.0, 18.0);
        move_pointer(&mut h, start);
        assert!(shown(&h, ZOOM_IN));

        h.event(Event::PointerButton { pos: start, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.run_steps(2);
        move_pointer(&mut h, end);
        modifiers(&mut h, Modifiers::ALT);
        assert!(shown(&h, ZOOM_IN));
        assert!(!shown(&h, "Zoom out"));

        h.event(Event::PointerButton { pos: end, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::ALT });
        h.run_steps(4);
        assert!(shown(&h, "Zoom out"));
        modifiers(&mut h, Modifiers::NONE);
        assert!(shown(&h, ZOOM_IN));
    }
}

/// Alt that arrives in the press's own frame sets the hint the drag keeps, not the hint of the frame before.
#[test]
fn info_zoom_hint_reads_the_keys_the_press_brings() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let start = to_screen(h.state(), [200.0, 150.0]);
    move_pointer(&mut h, start);
    assert!(shown(&h, ZOOM_IN));

    // `Harness::event` gives each event a frame of its own; in the app Alt can come in the same frame as the press.
    let events = &mut h.input_mut().events;
    events.push(Event::ModifiersChanged(Modifiers::ALT));
    events.push(Event::PointerButton { pos: start, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::ALT });
    h.run_steps(2);
    move_pointer(&mut h, start + egui::vec2(28.0, 18.0));
    assert!(shown(&h, "Zoom out"), "the press with Alt zooms out");
    assert!(!shown(&h, ZOOM_IN));
}
