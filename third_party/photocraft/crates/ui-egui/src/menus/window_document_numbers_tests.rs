use craft::menu::{MenuRole, Node};
use photocraft_doc::{ColorMode, DocId, Document, SampleType, Size};
use photocraft_engine::Session;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

use super::DOCUMENT_ITEM;

type Entry = (String, String, bool);

fn entry(tab: usize, label: &str, checked: bool) -> Entry {
    (format!("{DOCUMENT_ITEM}{tab}"), label.to_owned(), checked)
}

fn request(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _response) = ControlRequest::new(method, params);
    let Reply::Done(answer) = crate::control::handle(app, &ctx, &request) else { panic!("the menu request replies immediately") };
    assert_eq!(answer["ok"], true, "{answer}");
    answer["result"].clone()
}

fn listed(app: &mut PhotocraftApp) -> Vec<Entry> {
    request(app, "ui.menu.list", json!({}))
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| {
            let id = row["id"].as_str()?;
            id.starts_with(DOCUMENT_ITEM).then(|| {
                assert_eq!(row["path"], json!(["Window"]));
                (id.to_owned(), row["label"].as_str().unwrap().to_owned(), row["checked"].as_bool().unwrap())
            })
        })
        .collect()
}

fn native_mac_entries(app: &mut PhotocraftApp) -> Vec<Entry> {
    let ctx = app.ctx().clone();
    let laid = super::native_menu::laid_out(app, &ctx);
    laid.bar
        .menu(MenuRole::Window)
        .expect("the macOS layout has a Window menu")
        .children
        .iter()
        .filter_map(|child| match child {
            Node::Item(item) if item.command.id.starts_with(DOCUMENT_ITEM) => Some((item.command.id.clone(), item.label.clone(), item.kind.checked().unwrap())),
            _ => None,
        })
        .collect()
}

#[test]
fn window_document_numbers_keep_opening_order_and_current_tab_targets() {
    let mut session = Session::new();
    // Open as though from files whose persisted IDs do not sort in admission order. The titles
    // are identical, so neither a title sort nor a menu action by title can satisfy the fixture.
    for (id, title) in [(900, "Duplicate.psd"), (100, "Duplicate.psd"), (500, "Third")] {
        let mut doc = Document::new(title, Size::new(64, 48), ColorMode::Rgb, SampleType::U8);
        doc.id = DocId(id);
        session.add_document(doc, None);
    }
    let mut app = PhotocraftApp::new(session, Default::default());
    app.sync_views();
    let initial = [entry(0, "1 Duplicate.psd", false), entry(1, "2 Duplicate.psd", false), entry(2, "3 Third", true)];
    assert_eq!(listed(&mut app), initial);

    app.run("document.move", json!({"document": 2, "to": 0})).unwrap();
    let moved = [entry(1, "1 Duplicate.psd", false), entry(2, "2 Duplicate.psd", false), entry(0, "3 Third", true)];
    assert_eq!(listed(&mut app), moved);
    assert_eq!(native_mac_entries(&mut app), moved);

    let ctx = app.ctx().clone();
    super::invoke(&mut app, &ctx, "window.arrange.floatInWindow", json!({"document": 500})).unwrap();
    assert_eq!(app.ui.document_windows.floating.len(), 1);
    assert!(!app.ui.document_windows.docked.is_empty());
    assert_eq!(listed(&mut app), moved, "floating keeps a document in the same opening-order list");
    assert_eq!(native_mac_entries(&mut app), moved);

    assert_eq!(request(&mut app, "ui.menu.invoke", json!({"id": moved[1].0})), json!({"document": 2}));
    assert_eq!(app.session.active().unwrap().doc.id, DocId(100), "the second duplicate still activates its current tab");
    let checked = [entry(1, "1 Duplicate.psd", false), entry(2, "2 Duplicate.psd", true), entry(0, "3 Third", false)];
    assert_eq!(listed(&mut app), checked);
    assert_eq!(native_mac_entries(&mut app), checked);

    app.run("file.close", json!({"document": 1, "save": "discard"})).unwrap();
    let remaining = [entry(1, "1 Duplicate.psd", true), entry(0, "2 Third", false)];
    assert_eq!(listed(&mut app), remaining, "closing an earlier document compacts the ordinals");
    assert_eq!(native_mac_entries(&mut app), remaining);
}

#[test]
fn window_document_numbers_continue_past_nine() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    for n in 1..=11 {
        app.run("file.new", json!({"name": format!("Image {n}"), "width": 32, "height": 32})).unwrap();
    }
    let expected: Vec<_> = (1..=11).map(|n| entry(n - 1, &format!("{n} Image {n}"), n == 11)).collect();
    assert_eq!(listed(&mut app), expected);
    assert_eq!(native_mac_entries(&mut app), expected);
}
