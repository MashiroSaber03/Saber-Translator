//! The Info panel's hint line for the Magnetic Lasso (#19899).

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

const PLAIN: &str = if cfg!(target_os = "macos") {
    "Click to set the first fastening point; Shift, Option and Command add options."
} else {
    "Click to set the first fastening point; Shift, Alt and Ctrl add options."
};
const SHIFT: &str = "Shift adds to the selection; with the button up it constrains a straight segment.";
const MOVE: &str = "Drag to move the layer or selection.";

fn info_harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160})).unwrap();
    crate::tool_memory::select(&mut app, Tool::MagneticLasso);
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    app_harness(app)
}

/// Which of the three hints the panel shows after `mods` go down.
fn hint_with(h: &mut Harness<'_, Box<PhotocraftApp>>, mods: Modifiers) -> [bool; 3] {
    h.event(Event::ModifiersChanged(mods));
    h.run_steps(4);
    [PLAIN, SHIFT, MOVE].map(|hint| h.query_by_role_and_label(Role::Label, hint).is_some())
}

#[test]
fn info_magnetic_lasso_hint_follows_shift_and_ctrl() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness();
    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::default() };

    assert_eq!(hint_with(&mut h, Modifiers::NONE), [true, false, false], "no key: the click hint");
    assert_eq!(hint_with(&mut h, Modifiers::SHIFT), [false, true, false], "Shift: the add / constrain hint");
    assert_eq!(hint_with(&mut h, command), [false, false, true], "Ctrl: the temporary Move tool's hint");
    // Not measured in the reference application: Alt and Shift+Alt keep the plain hint.
    assert_eq!(hint_with(&mut h, Modifiers::ALT), [true, false, false], "Alt keeps the plain hint");
    assert_eq!(hint_with(&mut h, Modifiers::SHIFT | Modifiers::ALT), [true, false, false], "Shift+Alt keeps the plain hint");
    assert_eq!(hint_with(&mut h, Modifiers::NONE), [true, false, false]);

    crate::tool_memory::select(h.state_mut(), Tool::Lasso);
    assert_eq!(hint_with(&mut h, Modifiers::NONE), [false, false, false], "the other lassos do not show it");
}

#[test]
fn info_has_no_magnetic_lasso_hint_without_a_document() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness();
    h.state_mut().run("file.close", json!({"save": false})).unwrap();
    assert_eq!(hint_with(&mut h, Modifiers::NONE), [false, false, false]);
}

#[test]
fn info_magnetic_lasso_keeps_its_hint_for_ctrl_while_an_outline_is_open() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness();
    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::default() };
    let at = h.state().last_canvas_rect.center();
    let button = |pressed| Event::PointerButton { pos: at, pressed, button: PointerButton::Primary, modifiers: Modifiers::NONE };
    h.input_mut().events.extend([Event::PointerMoved(at), button(true)]);
    h.run_steps(1);
    h.input_mut().events.push(button(false));
    h.run_steps(2);
    assert!(h.state().canvas_tools.selection.magnetic.outline().is_some(), "the click opened an outline");

    // The tool keeps a Ctrl press while an outline is open (it continues or closes it), so no Move guidance.
    assert_eq!(hint_with(&mut h, command), [true, false, false]);
}
