//! #14623: in the Customize Toolbar dialog a tool's letter says "Click to change the keyboard shortcut", and a
//! double-click on it opens a one-character field, shown in uppercase. Enter and Tab commit, Escape ends the edit and a
//! second Escape cancels the dialog. A non-letter or a letter a command other than a tool holds is refused with an
//! alert titled "Customize Toolbar" and the old letter stays; a letter other tools use is taken silently, an empty field
//! removes the letter. Done stores the letters as Keyboard Shortcuts does, Cancel drops them.

use egui::accesskit::Role;
use egui::{Key, Modifiers, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use super::*;
use crate::control::{ControlRequest, Reply, handle};
use crate::dialogs::testing::{cancel, confirm};
use crate::shortcut_dispatch::tests::{app_harness, tap};

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

fn open_dialog(app: &mut PhotocraftApp) -> DialogId {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, "edit.toolbar", json!({})).expect("Edit › Toolbar… opens a dialog");
    dialog(app).id()
}

fn dialog(app: &PhotocraftApp) -> &CustomizeToolbarDialog {
    app.framework.dialogs.get::<CustomizeToolbarDialog>().expect("Customize Toolbar is open")
}

fn dialog_mut(app: &mut PhotocraftApp) -> &mut CustomizeToolbarDialog {
    app.framework.dialogs.get_mut::<CustomizeToolbarDialog>().expect("Customize Toolbar is open")
}

/// The letter the stored preferences give `tool`: the one its key selects.
fn stored(app: &PhotocraftApp, tool: Tool) -> Option<String> {
    crate::tool_shortcuts::shortcut(app, tool).filter(|letter| !letter.is_empty())
}

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _rx) = ControlRequest::new(method, params);
    match handle(app, &ctx, &request) {
        Reply::Done(value) => value,
        _ => panic!("{method} replies at once"),
    }
}

type H = Harness<'static, Box<PhotocraftApp>>;

fn harness(app: Box<PhotocraftApp>) -> H {
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 900.0))
        .with_max_steps(64)
        .with_step_dt(1.0 / 60.0)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    open_dialog(h.state_mut());
    h.run_steps(4);
    h
}

/// The name a row shows for `tool` ("Move", "Rectangular Marquee").
fn name(tool: Tool) -> &'static str {
    tool.label().trim_end_matches(" Tool")
}

/// The rect of `tool`'s name in its row.
fn row_rect(h: &H, tool: Tool) -> egui::Rect {
    h.query_all_by_label(name(tool)).map(|n| n.rect()).next().expect("the tool's name")
}

/// The rect of `tool`'s letter (its node is named "Keyboard Shortcut: <tool> <letter>").
fn letter_rect(h: &H, tool: Tool) -> egui::Rect {
    let prefix = format!("Keyboard Shortcut: {} ", name(tool));
    h.query_all_by_label_contains(&prefix).map(|n| n.rect()).next().expect("the tool's letter")
}

/// A point on `tool`'s letter.
fn letter_point(h: &H, tool: Tool) -> Pos2 {
    letter_rect(h, tool).center()
}

fn double_click(h: &mut H, at: Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    for _ in 0..2 {
        for pressed in [true, false] {
            h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
            h.run_steps(1);
        }
    }
    h.run_steps(3);
}

/// The open letter field and its text.
fn field(h: &H) -> Option<String> {
    h.query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Keyboard Shortcut")))
        .map(|n| n.accesskit_node().value().unwrap_or_default().to_string())
}

fn editing(h: &H) -> Option<Tool> {
    dialog(h.state()).editor.as_ref().map(|editor| editor.tool)
}

fn type_text(h: &mut H, text: &str) {
    for c in text.chars() {
        h.event(egui::Event::Text(c.to_string()));
        h.run_steps(1);
    }
    h.run_steps(2);
}

fn press(h: &mut H, key: Key) {
    h.key_press(key);
    h.run_steps(4);
}

/// The open alert's title (its window's name) and message, if any.
fn alert(h: &H) -> Option<(String, String)> {
    let dialogs = h.state().framework.dialogs.open_dialogs();
    let open = dialogs.into_iter().find(|d| d.key.as_deref() == Some("alert"))?;
    let message = open.fields?.get("message").and_then(Value::as_str).unwrap_or_default().to_string();
    let title = h.query_all_by_role(Role::AlertDialog).find_map(|n| n.accesskit_node().label()).unwrap_or_default();
    Some((title, message))
}

fn dismiss_alert(h: &mut H) {
    h.get_by_role(Role::AlertDialog).get_by_label("OK").click();
    h.run_steps(4);
}

/// Opens the editor on `tool`'s letter with a double-click, types `text` and ends with `key`.
fn edit_letter(h: &mut H, tool: Tool, text: &str, key: Key) {
    let at = letter_point(h, tool);
    double_click(h, at);
    assert_eq!(editing(h), Some(tool), "the double-click opened the editor on {tool:?}");
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    h.run_steps(1);
    if text.is_empty() {
        press(h, Key::Backspace);
    } else {
        type_text(h, text);
    }
    press(h, key);
}

#[test]
fn the_letter_has_the_tooltip_and_a_double_click_on_it_opens_the_editor() {
    let mut h = harness(app());
    // A double-click on the tool's name opens no editor; one on its letter does, holding the letter.
    let name_at = row_rect(&h, Tool::Move).center();
    double_click(&mut h, name_at);
    assert_eq!(editing(&h), None, "a double-click on the name leaves the letter alone");
    // Past the double-click time, so the next clicks count on their own: one click on the letter opens nothing.
    h.run_steps(60);
    let at = letter_point(&h, Tool::Move);
    h.hover_at(at);
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    h.run_steps(3);
    assert_eq!(editing(&h), None, "a single click leaves the letter alone");
    h.run_steps(60);
    double_click(&mut h, at);
    assert_eq!(editing(&h), Some(Tool::Move));
    assert_eq!(field(&h).as_deref(), Some("V"), "the field holds the tool's letter");
    // The letter's tooltip.
    press(&mut h, Key::Escape);
    let at = letter_point(&h, Tool::Crop);
    h.hover_at(at);
    h.run_steps(60);
    assert!(h.query_all_by_label_contains(LETTER_TIP).next().is_some(), "hovering the letter shows its tooltip");
}

#[test]
fn the_field_holds_one_character_in_uppercase_and_enter_or_tab_commits_it() {
    let mut h = harness(app());
    let at = letter_point(&h, Tool::Move);
    double_click(&mut h, at);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    type_text(&mut h, "yk");
    assert_eq!(field(&h).as_deref(), Some("Y"), "one character, shown in uppercase");
    press(&mut h, Key::Enter);
    assert_eq!(editing(&h), None, "Enter ended the edit");
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("Y"));
    assert!(h.state().framework.dialogs.get::<CustomizeToolbarDialog>().is_some(), "Enter in the field is not Done");
    assert!(h.query_all_by_label("Keyboard Shortcut: Move Y").next().is_some(), "the row shows the new letter");
    edit_letter(&mut h, Tool::Crop, "k", Key::Tab);
    assert_eq!(editing(&h), None, "Tab ended the edit");
    assert_eq!(dialog(h.state()).letters.get(&Tool::Crop).map(String::as_str), Some("K"), "Tab committed it");
    assert_eq!(alert(&h), None, "no message for letters no command holds");
}

#[test]
fn escape_ends_the_edit_without_committing_and_a_second_escape_cancels_the_dialog() {
    let mut h = harness(app());
    let at = letter_point(&h, Tool::Move);
    double_click(&mut h, at);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    type_text(&mut h, "y");
    press(&mut h, Key::Escape);
    assert_eq!(editing(&h), None, "Escape ended the edit");
    assert!(h.state().framework.dialogs.get::<CustomizeToolbarDialog>().is_some(), "and left the dialog open");
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("V"), "the letter stays");
    press(&mut h, Key::Escape);
    assert!(h.state().framework.dialogs.get::<CustomizeToolbarDialog>().is_none(), "the second Escape cancelled the dialog");
    assert_eq!(stored(h.state(), Tool::Move).as_deref(), Some("V"));
}

#[test]
fn a_character_that_is_no_letter_is_refused_with_its_message_and_the_old_letter_stays() {
    let mut h = harness(app());
    edit_letter(&mut h, Tool::Move, "5", Key::Enter);
    let (title, message) = alert(&h).expect("an alert");
    assert_eq!(title, "Customize Toolbar");
    assert_eq!(message, "5 is an invalid shortcut.  You can only use A-Z for tool shortcuts.");
    dismiss_alert(&mut h);
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("V"), "the old letter came back");
    assert!(h.state().framework.dialogs.get::<CustomizeToolbarDialog>().is_some(), "OK leaves the dialog open");
}

#[test]
fn a_letter_a_command_holds_is_refused_with_the_command_named() {
    let mut h = harness(app());
    let quick_mask = dialog(h.state()).taken.get(&'Q').cloned().expect("Q is a command's key");
    edit_letter(&mut h, Tool::Move, "q", Key::Enter);
    let (title, message) = alert(&h).expect("an alert");
    assert_eq!(title, "Customize Toolbar");
    assert_eq!(message, format!("The shortcut 'Q' is already in use by {quick_mask}."));
    dismiss_alert(&mut h);
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("V"), "Q was not taken");
    // X and D are commands' keys too; a tool's own letter is not.
    let taken = &dialog(h.state()).taken;
    assert!(taken.contains_key(&'X') && taken.contains_key(&'D'));
    assert!(!taken.contains_key(&'B') && !taken.contains_key(&'V'), "tool letters are no command's");
}

#[test]
fn a_letter_other_tools_use_is_taken_silently_and_an_empty_field_removes_the_letter() {
    let mut h = harness(app());
    edit_letter(&mut h, Tool::Move, "b", Key::Enter);
    assert_eq!(alert(&h), None, "no message for a letter other tools use");
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("B"));
    edit_letter(&mut h, Tool::Crop, "", Key::Enter);
    assert_eq!(alert(&h), None);
    assert_eq!(dialog(h.state()).letters.get(&Tool::Crop), None, "the empty field took the letter away");
    h.get_by_label("Done").click();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.get::<CustomizeToolbarDialog>().is_none(), "Done closed it");
    assert_eq!(stored(h.state(), Tool::Move).as_deref(), Some("B"));
    assert_eq!(stored(h.state(), Tool::Crop), None);
}

#[test]
fn the_letter_column_shows_the_assigned_letter() {
    let mut app = app();
    app.run("edit.keyboardShortcuts", json!({"set": {crate::tool_shortcuts::id(Tool::Move): "J"}})).unwrap();
    let h = harness(app);
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("J"));
    assert!(h.query_all_by_label("Keyboard Shortcut: Move J").next().is_some(), "the Move row shows J, not its default V");
}

#[test]
fn done_stores_the_letters_so_the_new_one_selects_the_tool_and_cancel_drops_them() {
    let mut app = app();
    // Cancel drops an edit.
    let id = open_dialog(&mut app);
    dialog_mut(&mut app).set_letter(Tool::Move, "y").unwrap();
    cancel(&mut app, id).unwrap();
    assert_eq!(stored(&app, Tool::Move).as_deref(), Some("V"), "Cancel stored nothing");
    // Done stores it; giving a tool back its default drops the override.
    let id = open_dialog(&mut app);
    dialog_mut(&mut app).set_letter(Tool::Move, "y").unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(stored(&app, Tool::Move).as_deref(), Some("Y"));
    let id = open_dialog(&mut app);
    assert_eq!(dialog(&app).letters.get(&Tool::Move).map(String::as_str), Some("Y"), "it reopens with the stored letter");
    dialog_mut(&mut app).set_letter(Tool::Crop, "").unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(stored(&app, Tool::Crop), None);
    // The new letter selects the tool and the old one no longer does.
    app.run("file.new", json!({"width": 20, "height": 10})).unwrap();
    let mut h = app_harness(app);
    h.state_mut().ui.tool = Tool::Brush;
    tap(&mut h, Key::Y, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::Move, "Y selects Move");
    h.state_mut().ui.tool = Tool::Brush;
    tap(&mut h, Key::V, Modifiers::NONE);
    assert_ne!(h.state().ui.tool, Tool::Move, "V no longer does");
    // Back at the default, the override is gone.
    let mut app = h.into_state();
    let id = open_dialog(&mut app);
    dialog_mut(&mut app).set_letter(Tool::Move, "V").unwrap();
    confirm(&mut app, id).unwrap();
    assert!(crate::tool_shortcuts::uses_default(&app, Tool::Move), "the default letter keeps the tool in its group");
}

#[test]
fn the_letters_are_read_and_set_over_the_control_channel_and_bad_values_never_panic() {
    let mut app = app();
    let id = open_dialog(&mut app);
    let target = json!(id.value().to_string());
    let dialogs = call(&mut app, "ui.inspect", json!({}))["result"]["dialogs"].as_array().cloned().unwrap_or_default();
    let listed = dialogs.into_iter().find(|d| d["fields"]["__command"] == "edit.toolbar").expect("ui.inspect lists the dialog");
    assert_eq!(listed["fields"]["letters"]["Move"], "V");
    let refused = [
        json!("V"),
        json!(["Move"]),
        json!({"Move": 5}),
        json!({"NoSuchTool": "Y"}),
        json!({"Move": "Y", "Crop": "5"}),
        json!({"Move": "q"}),
        json!({"Move": "YY"}),
        json!({"Move": "\u{e9}"}),
        json!({"Move": "\u{1F600}"}),
        json!({"Move": "\0"}),
        json!({"Move": "x".repeat(100_000)}),
    ];
    for value in refused {
        let reply = call(&mut app, "ui.dialog.set", json!({"dialog": target, "field": "letters", "value": value}));
        assert!(reply.get("error").is_some() || reply["ok"] == false, "{value} is refused: {reply}");
    }
    assert_eq!(dialog(&app).letters.get(&Tool::Move).map(String::as_str), Some("V"), "refused values changed no letter");
    assert_eq!(dialog(&app).letters.get(&Tool::Crop).map(String::as_str), Some("C"), "not even the valid one beside a refused one");
    let reply = call(&mut app, "ui.dialog.set", json!({"dialog": target, "field": "letters", "value": {"Move": "y", "Crop": ""}}));
    assert!(reply.get("error").is_none() && reply["ok"] != false, "{reply}");
    let reply = call(&mut app, "ui.dialog.confirm", json!({"dialog": target}));
    assert!(reply.get("error").is_none() && reply["ok"] != false, "{reply}");
    assert_eq!(stored(&app, Tool::Move).as_deref(), Some("Y"));
    assert_eq!(stored(&app, Tool::Crop), None);
}

#[test]
fn a_character_whose_uppercase_is_a_letter_is_still_refused() {
    // The long s uppercases to S outside ASCII; it is no letter A-Z, so it is refused, not taken as S (CodeRabbit on #20049).
    let mut h = harness(app());
    edit_letter(&mut h, Tool::Move, "\u{17F}", Key::Enter);
    let (_, message) = alert(&h).expect("an alert");
    assert_eq!(message, "\u{17F} is an invalid shortcut.  You can only use A-Z for tool shortcuts.");
    dismiss_alert(&mut h);
    assert_eq!(dialog(h.state()).letters.get(&Tool::Move).map(String::as_str), Some("V"), "the old letter stays");
}

#[test]
fn done_refuses_a_letter_a_command_took_while_the_dialog_was_open() {
    // J was free when the dialog opened; Copy takes it before Done (CodeRabbit on #20049). Done must not take J away
    // from Copy: Move keeps its letter and the alert names Copy.
    let mut app = app();
    let id = open_dialog(&mut app);
    dialog_mut(&mut app).set_letter(Tool::Move, "j").unwrap();
    app.run("edit.keyboardShortcuts", json!({"set": {"edit.copy": "J"}})).unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(stored(&app, Tool::Move).as_deref(), Some("V"), "Move keeps V");
    let copy = crate::shortcuts::effective_shortcut(&app, "edit.copy", crate::shortcuts::default_shortcut("edit.copy").as_deref());
    assert_eq!(copy.as_deref(), Some("J"), "Copy keeps J");
    let messages: Vec<String> = app
        .framework
        .dialogs
        .open_dialogs()
        .into_iter()
        .filter(|d| d.key.as_deref() == Some("alert"))
        .filter_map(|d| d.fields?.get("message").and_then(Value::as_str).map(str::to_owned))
        .collect();
    assert!(messages.iter().any(|m| m.starts_with("The shortcut 'J' is already in use by ")), "the refusal is shown: {messages:?}");
}

#[test]
fn giving_a_tool_back_its_default_letter_keeps_its_alternate_keys() {
    // Move has the letter Y and the alternate key K; Done with V again drops only the letter's override, so K still
    // selects Move (CodeRabbit on #20049).
    let mut app = app();
    let id = crate::tool_shortcuts::id(Tool::Move);
    app.run("edit.keyboardShortcuts", json!({"set": {id.as_str(): "Y"}, "alternates": {id.as_str(): ["K"]}, "removeConflicts": false})).unwrap();
    let dialog_id = open_dialog(&mut app);
    dialog_mut(&mut app).set_letter(Tool::Move, "V").unwrap();
    confirm(&mut app, dialog_id).unwrap();
    assert!(crate::tool_shortcuts::uses_default(&app, Tool::Move), "Move is back at its default letter");
    assert_eq!(app.session.prefs().alternate_shortcuts.get(&id), Some(&vec!["K".to_string()]), "the alternate key stays");
}
