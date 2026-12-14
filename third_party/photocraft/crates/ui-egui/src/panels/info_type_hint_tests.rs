//! The Info panel's hint line for the Type tool, idle and while a type layer is edited (#17908).
//! The other Type-family tools are not measured in the reference application and keep today's
//! behaviour: no hint line at all.

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

/// What the spacebar does, said the same way in both states.
const SPACEBAR: &str = "The spacebar switches to the navigation tools.";
/// How an open text edit ends; only shown while a type layer is being edited.
#[cfg(not(target_os = "macos"))]
const EDITING: &str = "Click outside the text, or press Escape, to accept it; Ctrl and period discard the edit.";
#[cfg(target_os = "macos")]
const EDITING: &str = "Click outside the text, or press Escape, to accept it; Command and period discard the edit.";
/// Hints of neighbouring tools, pinned so this change cannot move them.
#[cfg(not(target_os = "macos"))]
const BRUSH: &str = "Drag to paint with the foreground color. Shift, Alt and Ctrl change the brush options.";
#[cfg(target_os = "macos")]
const BRUSH: &str = "Drag to paint with the foreground color. Shift, Option and Command change the brush options.";
const GRADIENT: &str = "Drag to fill with a gradient.";

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

/// A document with one horizontal type layer in it, the Info panel open, and `tool` selected.
fn info_app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("type.create", json!({"text": "Hello", "x": 50.0, "y": 80.0, "size": 24.0})).unwrap();
    crate::tool_memory::select(&mut app, tool);
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    app
}

/// The Info panel open, a document with one horizontal type layer in it, and `tool` selected.
fn info_harness(tool: Tool) -> AppHarness {
    info_harness_of(info_app(tool))
}

/// A harness for an app that is already set up (a preference the stock app does not carry).
fn info_harness_of(mut app: Box<PhotocraftApp>) -> AppHarness {
    app.sync_views();
    app_harness(app)
}

/// A second harness pass so the panel has repainted after a state change.
fn settle(h: &mut AppHarness) {
    h.run_steps(4);
}

fn shown(h: &AppHarness, text: &str) -> bool {
    h.query_by_role_and_label(Role::Label, text).is_some()
}

/// Start editing the active type layer, as its Layers thumbnail does.
fn start_editing(h: &mut AppHarness) {
    let ctx = h.ctx.clone();
    crate::type_tool::edit_active(h.state_mut(), &ctx).unwrap();
    settle(h);
}

/// Drags the splitter under the Info group down. The group opens at a height that scrolls the hint lines out of
/// view and lays them out with no height, so a test that reads the lines' positions grows it first.
fn grow_info_group(h: &mut AppHarness) {
    let info = h.get_by_role_and_label(Role::TabPanel, "Info").rect();
    let splitter = h
        .query_all_by_role_and_label(Role::Splitter, "Resize panels")
        .map(|node| node.rect())
        .find(|rect| rect.width() > rect.height() && rect.x_range().contains(info.center().x) && rect.y_range().contains(info.bottom()))
        .expect("a splitter under the Info group");
    let (from, to) = (splitter.center(), splitter.center() + vec2(0.0, 200.0));
    h.event(Event::PointerMoved(from));
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerMoved(to));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
    assert!(h.get_by_role_and_label(Role::TabPanel, "Info").rect().height() > info.height(), "the Info group grew");
}

#[test]
fn the_type_tool_shows_the_spacebar_hint_while_it_is_idle() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::Type);
    settle(&mut h);
    assert!(shown(&h, SPACEBAR), "Type tool, not editing");
    assert!(!shown(&h, EDITING), "nothing about committing while no edit is open");
}

#[test]
fn editing_a_type_layer_shows_how_the_edit_ends() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::Type);
    start_editing(&mut h);
    assert!(h.state().ui.text_edit.is_some(), "the edit session is open");
    assert!(shown(&h, EDITING), "the edit-mode hint");
    assert!(shown(&h, SPACEBAR), "the spacebar line stays while editing");
    // The Info group opens at a height that scrolls the hint lines out of view and lays them out with no
    // height, so their positions are read after the group has grown.
    grow_info_group(&mut h);
    settle(&mut h);
    let edit_line = h.get_by_role_and_label(Role::Label, EDITING).rect();
    let space_line = h.get_by_role_and_label(Role::Label, SPACEBAR).rect();
    assert!(edit_line.top() < space_line.top(), "how to end the edit reads above the spacebar line");

    crate::type_tool::cancel(h.state_mut());
    settle(&mut h);
    assert!(h.state().ui.text_edit.is_none(), "the edit ended");
    assert!(shown(&h, SPACEBAR), "back to the idle hint");
    assert!(!shown(&h, EDITING));
}

/// How an open text edit ends when Preferences > Type > "Use Escape to Commit" is off: Escape
/// throws the edit away, so it belongs with the discard keys and not with the accept gesture.
#[cfg(not(target_os = "macos"))]
const ESC_CAPS_OFF: &str = "Click outside the text to accept it; Escape, or Ctrl and period, discard the edit.";
#[cfg(target_os = "macos")]
const ESC_CAPS_OFF: &str = "Click outside the text to accept it; Escape, or Command and period, discard the edit.";

/// Preferences > Type > "Use Escape to Commit", as the options panel writes it.
fn esc_to_commit(app: &mut PhotocraftApp, on: bool) {
    app.run("prefs.set", json!({"path": "type.useEscToCommit", "value": on})).unwrap();
}

/// The hint follows the preference: Escape accepts only while "Use Escape to Commit" is on, which
/// is what the editor itself does (`type_tool::controls`, and #12070 for the layers it keeps).
#[test]
fn the_edit_hint_follows_the_use_escape_to_commit_preference() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut off = info_app(Tool::Type);
    esc_to_commit(&mut off, false);
    let mut off = info_harness_of(off);
    start_editing(&mut off);
    assert!(off.state().ui.text_edit.is_some(), "the edit session is open");
    assert!(!shown(&off, EDITING), "Escape does not accept while the preference is off");
    assert!(shown(&off, ESC_CAPS_OFF), "the hint names Escape with the discard keys");
    assert!(shown(&off, SPACEBAR), "the spacebar line stays");

    let mut on = info_app(Tool::Type);
    esc_to_commit(&mut on, true);
    let mut on = info_harness_of(on);
    start_editing(&mut on);
    assert!(on.state().ui.text_edit.is_some(), "the edit session is open");
    assert!(shown(&on, EDITING), "Escape accepts while the preference is on");
    assert!(!shown(&on, ESC_CAPS_OFF));
}

/// Every hint line in this panel names its modifier keys for the platform the binary runs on: the
/// app has no signal for the operating system a browser page sits in. Pin that the Type edit line
/// and the Brush line agree on it, so one build never calls the same key two different names.
#[test]
fn the_edit_hint_names_the_discard_key_for_the_platform_this_build_runs_on() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::Type);
    start_editing(&mut h);
    assert!(shown(&h, EDITING), "the edit line names this build's discard key");
    crate::tool_memory::select(h.state_mut(), Tool::Brush);
    settle(&mut h);
    assert!(shown(&h, BRUSH), "the Brush line of the same build");
    assert_eq!(EDITING.contains("Command"), BRUSH.contains("Command"), "one build, one name for the command key");
    assert_eq!(EDITING.contains("Command"), cfg!(target_os = "macos"), "and it follows the platform this build runs on");
}

/// Not measured in the reference application: the Vertical Type tool, idle and editing, keeps
/// today's behaviour of no hint line.
#[test]
fn the_vertical_type_tool_still_shows_no_hint() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::VerticalType);
    settle(&mut h);
    assert!(!shown(&h, SPACEBAR), "Vertical Type, not editing");
    assert!(!shown(&h, EDITING));

    let made = h.state_mut().run("type.create", json!({"text": "Hello", "x": 50.0, "y": 80.0, "size": 24.0, "orientation": "vertical"})).unwrap();
    let id = made["layer"].as_u64().unwrap();
    h.state_mut().run("layer.select", json!({"layer": id})).unwrap();
    let ctx = h.ctx.clone();
    crate::type_tool::edit_active(h.state_mut(), &ctx).unwrap();
    settle(&mut h);
    assert_eq!(h.state().ui.tool, Tool::VerticalType, "editing vertical text keeps the Vertical Type tool");
    assert!(h.state().ui.text_edit.is_some(), "the edit session is open");
    assert!(!shown(&h, SPACEBAR), "Vertical Type, editing");
    assert!(!shown(&h, EDITING));
}

/// Neighbour: another tool's hint line stays exactly as it is, and switching to it drops the
/// Type tool's lines.
#[test]
fn other_tools_keep_their_own_hint_lines() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::Type);
    settle(&mut h);
    assert!(shown(&h, SPACEBAR));

    crate::tool_memory::select(h.state_mut(), Tool::Brush);
    settle(&mut h);
    assert!(shown(&h, BRUSH), "the Brush hint is unchanged");
    assert!(!shown(&h, SPACEBAR));
    assert!(!shown(&h, EDITING));

    crate::tool_memory::select(h.state_mut(), Tool::Gradient);
    settle(&mut h);
    assert!(shown(&h, GRADIENT), "the Gradient hint is unchanged");
    assert!(!shown(&h, SPACEBAR));

    crate::tool_memory::select(h.state_mut(), Tool::Type);
    settle(&mut h);
    assert!(shown(&h, SPACEBAR), "the Type hint comes back");
    assert!(!shown(&h, BRUSH));
}

/// The hint needs an open document, like every other tool's hint line.
#[test]
fn the_type_hint_is_there_only_with_an_open_document() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::Type);
    settle(&mut h);
    assert!(shown(&h, SPACEBAR));
    h.state_mut().run("file.close", json!({"save": false})).unwrap();
    settle(&mut h);
    assert!(h.state().session.active().is_none());
    assert!(!shown(&h, SPACEBAR), "no document, no hint line");
    assert!(!shown(&h, EDITING));
}

/// Start a Type Mask session the way the canvas does: a click with the mask tool on the empty
/// part of the document, away from the type layer. The click runs the app's own frames, so it
/// happens before the panel harness takes the app.
fn mask_session_harness(tool: Tool) -> AppHarness {
    let mut app = info_app(tool);
    let at = [200.0, 200.0];
    crate::canvas::testing::tool_event(&mut app, crate::canvas::testing::ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, egui::Modifiers::NONE);
    crate::canvas::testing::tool_event(&mut app, crate::canvas::testing::ToolEvent::Up { x: at[0], y: at[1] }, egui::Modifiers::NONE);
    app.sync_views();
    app_harness(app)
}

/// Not measured in the reference application: `tool` (a Type Mask tool) keeps today's behaviour of
/// no hint line, idle and with a mask session open on the canvas.
fn mask_tool_shows_no_hint(tool: Tool) {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut idle = info_harness(tool);
    settle(&mut idle);
    assert_eq!(idle.state().ui.tool, tool, "the mask tool is in hand");
    assert!(!shown(&idle, SPACEBAR), "{tool:?}, no session yet");
    assert!(!shown(&idle, EDITING));

    let mut h = mask_session_harness(tool);
    settle(&mut h);
    assert_eq!(h.state().ui.tool, tool, "the mask tool stays in hand while the mask is open");
    assert!(h.state().ui.text_edit.as_ref().is_some_and(|ed| ed.mask), "the mask session is open");
    assert!(!shown(&h, SPACEBAR), "{tool:?}, mask session open");
    assert!(!shown(&h, EDITING));
}

#[test]
fn the_horizontal_type_mask_tool_shows_no_hint_even_with_a_mask_open() {
    mask_tool_shows_no_hint(Tool::HorizontalTypeMask);
}

#[test]
fn the_vertical_type_mask_tool_shows_no_hint_even_with_a_mask_open() {
    mask_tool_shows_no_hint(Tool::VerticalTypeMask);
}
