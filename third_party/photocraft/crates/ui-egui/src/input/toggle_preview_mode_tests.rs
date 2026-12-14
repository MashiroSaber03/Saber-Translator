//! #18431: Keyboard Shortcuts › Tools lists Toggle Preview Mode on N. With the Object Selection tool
//! and a document, key down turns Show all objects on (the bar's button reads pressed) and key up
//! turns it off, also when it was on before; a tap leaves it off and no history state; repeats of the
//! held key change nothing; other tools, no document and a focused text field keep today's behaviour.
//! A rebound key acts the same and a cleared one does nothing. Keys go in as window events, so they
//! reach the runtime and come back as fired commands.

use egui::accesskit::{Role, Toggled};
use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;
use crate::tool_shortcuts::PREVIEW_MODE;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The whole app with `tool` selected, a 300 x 200 document open when `doc`.
fn harness(tool: Tool, doc: bool) -> H {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        if doc {
            app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
        }
        app.ui.tool = tool;
        app
    });
    h.run_steps(8);
    h
}

/// `k` going down or up (`repeat`: an auto-repeat of a key already down). The runtime takes the key
/// in the first frame and the app runs the command it fired in the next.
fn key(h: &mut H, k: Key, pressed: bool, repeat: bool) {
    h.event(Event::Key { key: k, physical_key: None, pressed, repeat, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

/// A press and release in one frame.
fn tap(h: &mut H, k: Key) {
    h.input_mut().events.extend([
        Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE },
        Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE },
    ]);
    h.run_steps(3);
}

fn show_all(h: &H) -> bool {
    h.state().ui.tool_options.object_show_all_objects
}

/// Whether the bar's Show all objects button reads pressed.
fn button_pressed(h: &H) -> bool {
    let button = h.query_all_by_label("Show all objects").find(|n| n.accesskit_node().role() == Role::Button).expect("the Show all objects button");
    button.accesskit_node().toggled() == Some(Toggled::True)
}

fn history_len(h: &H) -> usize {
    h.state().session.active().map_or(0, |st| st.history.past_len())
}

#[test]
fn keyboard_shortcuts_lists_toggle_preview_mode_on_n_in_the_tools_set() {
    let h = harness(Tool::ObjectSelection, true);
    let rows = crate::shortcut_dispatch::command_rows(h.state());
    let row = rows.iter().find(|r| r.command.id == PREVIEW_MODE).expect("a Toggle Preview Mode row");
    assert_eq!(row.label, "Toggle Preview Mode");
    assert_eq!(row.paths.first().and_then(|p| p.first()).map(String::as_str), Some("Tools"), "in the Tools set");
    assert!(row.defaults.iter().any(|b| b.to_string() == "N"), "N by default: {:?}", row.defaults);
}

#[test]
fn n_held_shows_all_objects_and_its_release_turns_them_off() {
    let mut h = harness(Tool::ObjectSelection, true);
    let before = history_len(&h);
    assert!(!show_all(&h) && !button_pressed(&h), "off to start with");
    key(&mut h, Key::N, true, false);
    assert!(show_all(&h), "key down: Show all objects on");
    assert!(button_pressed(&h), "and the button reads pressed");
    key(&mut h, Key::N, false, false);
    assert!(!show_all(&h) && !button_pressed(&h), "key up: off again");
    // Already on: holding keeps it on and the release turns it off.
    h.state_mut().ui.tool_options.object_show_all_objects = true;
    h.run_steps(2);
    key(&mut h, Key::N, true, false);
    assert!(show_all(&h) && button_pressed(&h), "held over an on toggle: still on");
    key(&mut h, Key::N, false, false);
    assert!(!show_all(&h), "release turns it off whatever it was before");
    assert_eq!(history_len(&h), before, "the preview adds no history state");
}

#[test]
fn a_tap_leaves_the_toggle_off_and_no_history_state() {
    let mut h = harness(Tool::ObjectSelection, true);
    let before = history_len(&h);
    tap(&mut h, Key::N);
    assert!(!show_all(&h), "a tap leaves nothing behind");
    assert!(!button_pressed(&h), "the button reads off");
    assert_eq!(history_len(&h), before, "no history state");
}

#[test]
fn repeats_of_the_held_key_keep_the_preview_on() {
    let mut h = harness(Tool::ObjectSelection, true);
    key(&mut h, Key::N, true, false);
    for _ in 0..4 {
        key(&mut h, Key::N, true, true);
        assert!(show_all(&h), "a repeat keeps the preview on");
    }
    key(&mut h, Key::N, false, false);
    assert!(!show_all(&h), "the one release ends it");
}

#[test]
fn n_does_nothing_with_other_tools_or_without_a_document() {
    for tool in [Tool::QuickSelection, Tool::Brush, Tool::Move, Tool::Crop] {
        let mut h = harness(tool, true);
        let before = history_len(&h);
        key(&mut h, Key::N, true, false);
        assert!(!show_all(&h), "{tool:?}: N down changes no toggle");
        key(&mut h, Key::N, false, false);
        assert_eq!(h.state().ui.tool, tool, "{tool:?}: N picks no tool");
        assert_eq!(history_len(&h), before, "{tool:?}: no history state");
    }
    let mut h = harness(Tool::ObjectSelection, false);
    key(&mut h, Key::N, true, false);
    assert!(!show_all(&h), "no document: N down changes nothing");
    key(&mut h, Key::N, false, false);
    assert_eq!(h.state().ui.tool, Tool::ObjectSelection);
}

#[test]
fn a_rebound_key_acts_the_same_and_a_cleared_one_does_nothing() {
    let mut h = harness(Tool::ObjectSelection, true);
    // As the Keyboard Shortcuts dialog commits a row's edit.
    h.state_mut().run("edit.keyboardShortcuts", json!({"set": {PREVIEW_MODE: "F7"}, "allowUnknown": true, "removeConflicts": false})).unwrap();
    h.run_steps(4);
    key(&mut h, Key::N, true, false);
    assert!(!show_all(&h), "N no longer drives the preview");
    key(&mut h, Key::N, false, false);
    key(&mut h, Key::F7, true, false);
    assert!(show_all(&h), "the new key does");
    key(&mut h, Key::F7, false, false);
    assert!(!show_all(&h), "and its release turns it off");
    h.state_mut().run("edit.keyboardShortcuts", json!({"set": {PREVIEW_MODE: ""}, "allowUnknown": true, "removeConflicts": false})).unwrap();
    h.run_steps(4);
    for k in [Key::N, Key::F7] {
        key(&mut h, k, true, false);
        assert!(!show_all(&h), "cleared: {k:?} does nothing");
        key(&mut h, k, false, false);
    }
}

#[test]
fn n_goes_to_a_focused_text_field() {
    let mut h = harness(Tool::ObjectSelection, true);
    let field = h.query_all_by_role(Role::TextInput).next().expect("a text field in the app");
    field.focus();
    h.run_steps(2);
    key(&mut h, Key::N, true, false);
    h.event(Event::Text("n".into()));
    h.run_steps(2);
    assert!(!show_all(&h), "a focused field takes N: no preview");
    key(&mut h, Key::N, false, false);
    assert!(!show_all(&h));
}
