//! Ctrl over the Eyedropper (the temporary Move tool) shows the Move tool's hints in the Info panel (#17729).

use egui::accesskit::Role;
use egui::{Event, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

const MOVE: &str = "Drag to move the layer or selection.";
#[cfg(not(target_os = "macos"))]
const MOVE_OPTIONS: &str = "Shift and Alt change the move options.";
#[cfg(target_os = "macos")]
const MOVE_OPTIONS: &str = "Shift and Option change the move options.";
const MOVE_COPY: &str = "Drag to move the layer or a copy of the selection.";
const MOVE_COPY_OPTIONS: &str = "Shift constrains it to 45 degree steps.";
const MOVE_STEPS: &str = "Drag to move the layer or selection in 45 degree steps.";
const ALL: [&str; 5] = [MOVE, MOVE_OPTIONS, MOVE_COPY, MOVE_COPY_OPTIONS, MOVE_STEPS];

fn command(extra: Modifiers) -> Modifiers {
    Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..extra }
}

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160})).unwrap();
    app.ui.tool = Tool::Eyedropper;
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    let mut h = app_harness(app);
    super::info_tool_hint_tests::grow_info_group(&mut h);
    h
}

fn hold(h: &mut Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) -> Vec<&'static str> {
    h.event(Event::ModifiersChanged(mods));
    h.run_steps(4);
    ALL.into_iter().filter(|text| h.query_by_role_and_label(Role::Label, text).is_some()).collect()
}

#[test]
fn info_eyedropper_ctrl_shows_the_temporary_move_hints() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    assert!(hold(&mut h, Modifiers::NONE).is_empty());

    assert_eq!(hold(&mut h, command(Modifiers::NONE)), [MOVE, MOVE_OPTIONS]);
    assert!(
        h.get_by_role_and_label(Role::Label, MOVE).rect().top() < h.get_by_role_and_label(Role::Label, MOVE_OPTIONS).rect().top(),
        "the options line comes second"
    );
    assert_eq!(hold(&mut h, command(Modifiers::ALT)), [MOVE_COPY, MOVE_COPY_OPTIONS]);
    assert_eq!(hold(&mut h, command(Modifiers::SHIFT)), [MOVE_STEPS]);

    assert!(hold(&mut h, Modifiers::NONE).is_empty(), "releasing Ctrl brings the Eyedropper's own hint back");
}

#[test]
fn info_gradient_ctrl_keeps_its_plain_move_hint() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    h.state_mut().ui.tool = Tool::Gradient;
    assert!(hold(&mut h, command(Modifiers::ALT)).starts_with(&[MOVE]), "Ctrl+Alt over the Gradient is not measured and keeps its plain Move hint");
}
