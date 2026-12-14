//! #17792: Select › Edit in Quick Mask Mode carries a check mark while the active document is in
//! Quick Mask, and switching documents switches the mark with the document.

use serde_json::json;

use super::items::{menu_rows, row};
use crate::PhotocraftApp;

fn new_doc(app: &mut PhotocraftApp, name: &str) {
    app.run("file.new", json!({"width": 64, "height": 64, "name": name})).unwrap();
}

/// The check mark `ui.menu.list` reports for Select › Edit in Quick Mask Mode.
fn checked(app: &PhotocraftApp) -> Option<bool> {
    let rows = menu_rows(app);
    row(&rows, "select.editInQuickMaskMode").expect("the Select menu's Quick Mask row").kind.checked()
}

#[test]
fn the_menu_item_is_checked_only_while_the_document_is_in_quick_mask() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    new_doc(&mut app, "a.png");
    assert_eq!(checked(&app), Some(false), "a plain document is not in Quick Mask");

    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_eq!(checked(&app), Some(true), "Quick Mask mode checks the item");

    app.run("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(checked(&app), Some(false), "leaving Quick Mask unchecks it");
}

#[test]
fn switching_documents_shows_the_active_documents_quick_mask() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    new_doc(&mut app, "a.png");
    new_doc(&mut app, "b.png");
    // The second document is active after opening it.
    app.run("document.activate", json!({"document": 0})).unwrap();
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_eq!(checked(&app), Some(true), "the first document is in Quick Mask");

    app.run("document.activate", json!({"document": 1})).unwrap();
    assert_eq!(checked(&app), Some(false), "the second document is not, so the item is unchecked");

    app.run("document.activate", json!({"document": 0})).unwrap();
    assert_eq!(checked(&app), Some(true), "back on the first document the item is checked again");
}
