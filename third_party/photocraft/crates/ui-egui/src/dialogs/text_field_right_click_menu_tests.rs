//! #18268: the right-click menu of a text field in Find and Replace Text follows that field: Cut, Copy and Delete
//! with its selection, Paste, Select All unless all its text is selected, and Undo after an edit; the right-click
//! focuses the field, and Escape closes the menu with the window left open. The window is modeless (#14656).
use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

type H = Harness<'static, Box<PhotocraftApp>>;

const ROWS: [&str; 5] = ["Cut", "Copy", "Paste", "Delete", "Select All"];

/// The app with a type layer and Find and Replace Text open.
fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.run("type.create", json!({"text": "cat dog", "size": 8})).unwrap();
    let mut h = app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "edit.findAndReplaceText", json!({})).unwrap();
    h.run_steps(8);
    assert!(crate::dialogs::find_replace_ui::inspect(h.state()).is_some(), "Find and Replace Text is open");
    h
}

fn field_center(h: &H, label: &str) -> Pos2 {
    h.get_by_role_and_label(Role::TextInput, label).rect().center()
}

fn click(h: &mut H, at: Pos2, button: PointerButton) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
}

/// A right click in the field labelled `label`, well after any other click, so it starts no double click.
fn right_click(h: &mut H, label: &str) {
    for _ in 0..40 {
        h.step();
    }
    let at = field_center(h, label);
    click(h, at, PointerButton::Secondary);
}

fn key(h: &mut H, key: Key, modifiers: Modifiers) {
    h.event(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.event(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(4);
}

fn type_text(h: &mut H, text: &str) {
    h.event(Event::Text(text.into()));
    h.run_steps(4);
}

fn row_enabled(h: &H, row: &str) -> bool {
    let node = h.query_all_by_label(row).find(|node| node.accesskit_node().role() == Role::MenuItem).unwrap_or_else(|| panic!("the edit menu has {row}"));
    !node.accesskit_node().is_disabled()
}

fn rows(h: &H) -> Vec<(&'static str, bool)> {
    ROWS.into_iter().map(|row| (row, row_enabled(h, row))).collect()
}

fn menu_open(h: &H) -> bool {
    h.query_all_by_label("Select All").any(|node| node.accesskit_node().role() == Role::MenuItem)
}

fn field(h: &H, key: &str) -> String {
    let window = crate::dialogs::find_replace_ui::inspect(h.state()).expect("the window");
    window["fields"][key].as_str().unwrap_or_default().to_owned()
}

#[test]
fn the_menu_of_the_find_field_follows_its_selection() {
    let mut h = harness();
    let find = field_center(&h, "Find What:");
    click(&mut h, find, PointerButton::Primary);
    type_text(&mut h, "cat");
    key(&mut h, Key::A, Modifiers::COMMAND);
    right_click(&mut h, "Find What:");
    assert!(menu_open(&h), "a right click in Find opens its edit menu");
    assert_eq!(rows(&h), [("Cut", true), ("Copy", true), ("Paste", true), ("Delete", true), ("Select All", false)]);
    key(&mut h, Key::Escape, Modifiers::NONE);
    assert!(!menu_open(&h), "Escape closes the menu");
    assert!(crate::dialogs::find_replace_ui::inspect(h.state()).is_some(), "and leaves the window open");
}

#[test]
fn a_right_click_in_the_replace_field_focuses_it_and_its_menu_is_that_fields() {
    let mut h = harness();
    crate::dialogs::find_replace_ui::set_field(h.state_mut(), "replace", json!("dog")).expect("Change To takes text");
    h.run_steps(4);
    let find = field_center(&h, "Find What:");
    click(&mut h, find, PointerButton::Primary);
    type_text(&mut h, "cat");
    key(&mut h, Key::A, Modifiers::COMMAND);
    right_click(&mut h, "Change To:");
    assert!(menu_open(&h), "a right click in Replace opens its edit menu");
    assert_eq!(rows(&h), [("Cut", false), ("Copy", false), ("Paste", true), ("Delete", false), ("Select All", true)]);
    key(&mut h, Key::Escape, Modifiers::NONE);
    type_text(&mut h, "s");
    assert_eq!((field(&h, "find"), field(&h, "replace")), ("cat".to_owned(), "dogs".to_owned()), "the typing goes to Replace");
    right_click(&mut h, "Change To:");
    assert!(row_enabled(&h, "Undo"), "Undo is offered after typing in Replace");
}

/// Picks the edit menu's `row` and returns what the frames after it put on the clipboard, and whether they asked the
/// platform for the clipboard's text.
fn pick(h: &mut H, row: &str) -> (Vec<String>, bool) {
    let at = h
        .query_all_by_label(row)
        .find(|node| node.accesskit_node().role() == Role::MenuItem)
        .unwrap_or_else(|| panic!("the edit menu has {row}"))
        .rect()
        .center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    let (mut copied, mut requested) = (Vec::new(), false);
    for _ in 0..6 {
        h.step();
        let output = h.output();
        copied.extend(output.platform_output.commands.iter().filter_map(|command| match command {
            egui::OutputCommand::CopyText(text) => Some(text.clone()),
            _ => None,
        }));
        requested |= output.viewport_output.values().any(|viewport| viewport.commands.contains(&egui::ViewportCommand::RequestPaste));
    }
    (copied, requested)
}

#[test]
fn copy_and_paste_from_the_menu_move_text_between_the_fields() {
    let mut h = harness();
    let find = field_center(&h, "Find What:");
    click(&mut h, find, PointerButton::Primary);
    type_text(&mut h, "cat");
    key(&mut h, Key::A, Modifiers::COMMAND);
    right_click(&mut h, "Find What:");
    assert_eq!(pick(&mut h, "Copy").0, ["cat"], "Copy puts Find's selection on the clipboard");
    let replace = field_center(&h, "Change To:");
    click(&mut h, replace, PointerButton::Primary);
    type_text(&mut h, "dog");
    right_click(&mut h, "Change To:");
    assert!(pick(&mut h, "Paste").1, "Paste asks the platform for the clipboard's text");
    // The platform answers the paste request with the clipboard's text.
    h.event(Event::Paste("cat".into()));
    h.run_steps(4);
    assert_eq!(field(&h, "replace"), "dogcat", "Paste inserts the clipboard text at the caret");
    assert_eq!(field(&h, "find"), "cat", "and leaves Find alone");
}

/// An Undo or Redo the focused field has no step for never reaches the document under the window.
#[test]
fn undo_in_a_field_with_nothing_to_undo_leaves_the_document_alone() {
    let mut h = harness();
    let before = h.state().session.active().expect("a document").doc.clone();
    let history = h.state().session.active().expect("a document").history.entries();
    let find = field_center(&h, "Find What:");
    click(&mut h, find, PointerButton::Primary);
    key(&mut h, Key::Z, Modifiers::COMMAND);
    key(&mut h, Key::Z, Modifiers::COMMAND | Modifiers::SHIFT);
    right_click(&mut h, "Find What:");
    pick(&mut h, "Undo");
    let doc = h.state().session.active().expect("a document");
    assert!(std::sync::Arc::ptr_eq(&before, &doc.doc), "the document is unchanged");
    assert_eq!(doc.history.entries(), history, "and so is its history");
    assert!(crate::dialogs::find_replace_ui::inspect(h.state()).is_some(), "the window stays open");
}
