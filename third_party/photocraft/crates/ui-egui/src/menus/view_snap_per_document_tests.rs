use serde_json::{Value, json};

use crate::{PhotocraftApp, Services, new_doc_remember_tests as new_doc};
use photocraft_engine::{Session, prefs::SavedPrefsExt};

fn menu(app: &mut PhotocraftApp, id: &str) -> Value {
    let ctx = app.ctx().clone();
    super::invoke(app, &ctx, id, json!({})).unwrap()
}

fn create(app: &mut PhotocraftApp, name: &str) {
    app.run("file.new", json!({"name": name, "width": 48, "height": 32, "background": "white"})).unwrap();
}

fn checked(app: &PhotocraftApp) -> bool {
    let rows = super::menu_rows(app);
    let row = super::row(&rows, "view.snap").expect("the View > Snap row");
    let craft::menu::ItemKind::Check(on) = row.kind else { panic!("Snap must be a check row") };
    on
}

fn canvas_snap(app: &PhotocraftApp, idx: usize) -> bool {
    crate::snap_ui::snap(app, idx).options().on
}

#[test]
fn view_snap_follows_document_identity_without_document_history() {
    let mut app = new_doc::app();
    create(&mut app, "A");
    create(&mut app, "B");
    let before = app.session.active().unwrap().doc.clone();
    let history = app.session.active().unwrap().history.past_len();
    let journal = app.session.journal.len();
    assert_eq!(menu(&mut app, "view.snap"), false);
    assert_eq!(app.session.active().unwrap().history.past_len(), history);
    assert_eq!(app.session.journal.len(), journal);
    assert!(std::sync::Arc::ptr_eq(&before, &app.session.active().unwrap().doc));
    assert!(!checked(&app));
    assert!(canvas_snap(&app, 0));
    assert!(!canvas_snap(&app, 1));

    // The Window menu changes the active index directly, with no frame in between.
    menu(&mut app, "window.document.0");
    assert!(checked(&app));
    create(&mut app, "C");
    assert!(checked(&app), "direct New inherits A, even though the last toggle turned B off");

    app.run("document.move", json!({"document": 1, "to": 0})).unwrap();
    assert!(!canvas_snap(&app, 0), "B keeps its value after reordering");
    assert!(canvas_snap(&app, 1), "A keeps its value after reordering");
    app.run("document.activate", json!({"document": 0})).unwrap();
    assert!(!checked(&app));
    menu(&mut app, "window.arrange.newWindowForDocument");
    let (group, _) = app.ui.document_windows.floating.last().expect("New Window opened a second view");
    assert_eq!(group.documents, [before.id]);
    assert!(app.ui.window_views.contains_key(&group.id));
    assert_eq!(menu(&mut app, "view.snap"), true);
    assert!(canvas_snap(&app, 0), "all views use the same document Snap value");
}

#[test]
fn hosted_file_new_and_inline_file_open_inherit_the_current_document() {
    let mut app = new_doc::app();
    create(&mut app, "A");
    create(&mut app, "B");
    assert_eq!(menu(&mut app, "view.snap"), false);
    menu(&mut app, "window.document.0");
    let mut h = new_doc::harness(app);
    let id = new_doc::open(&mut h);
    let mut options = new_doc::options(h.state(), id);
    options.size = craft::behavior::PixelSize::new(48, 32);
    new_doc::set_options(&mut h, id, &options);
    assert!(new_doc::press_create(&mut h, id));
    assert_eq!(h.state().session.documents().len(), 3);
    assert!(checked(h.state()), "File > New uses the active A, not the latest toggle in B");

    let app = h.state_mut();
    let png = photocraft_io::export(&app.session.active().unwrap().doc, "fixture.png", &Default::default()).unwrap().bytes;
    app.services.import = Some(Box::new(|name, bytes, options| {
        photocraft_io::import_with_options(name, bytes, options).map(|r| (r.document, r.warnings)).map_err(|e| e.to_string())
    }));
    menu(app, "window.document.1");
    app.open_file("fixture.png", &png).unwrap();
    assert_eq!(app.session.documents().len(), 4);
    assert!(!checked(app), "opening a file uses the active B");
    assert!(canvas_snap(app, 0));
    assert!(!canvas_snap(app, 3));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn background_file_open_inherits_the_active_document_when_it_attaches() {
    let mut app = new_doc::app();
    create(&mut app, "A");
    assert_eq!(menu(&mut app, "view.snap"), false);
    create(&mut app, "B");
    assert_eq!(menu(&mut app, "view.snap"), true);
    let png = photocraft_io::export(&app.session.active().unwrap().doc, "fixture.png", &Default::default()).unwrap().bytes;
    app.background_jobs = true;
    app.open_file("fixture.png", &png).unwrap();
    assert_eq!(app.jobs.opens.len(), 1);
    assert_eq!(app.session.documents().len(), 2);
    menu(&mut app, "window.document.0");

    let ctx = app.ctx().clone();
    let started = std::time::Instant::now();
    while !app.jobs.opens.is_empty() {
        assert!(started.elapsed() < std::time::Duration::from_secs(30), "the PNG open did not finish");
        crate::jobs_ui::tick(&mut app, &ctx);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(app.session.documents().len(), 3);
    assert_eq!(app.session.active().unwrap().doc.name, "fixture.png");
    assert!(!checked(&app), "the source document is A at attachment");
    assert!(canvas_snap(&app, 1), "the still-open B retains its own flag");
}

#[test]
fn without_documents_snap_uses_the_last_actual_toggle_across_restart() {
    let mut app = new_doc::app();
    create(&mut app, "A");
    create(&mut app, "B");
    assert_eq!(menu(&mut app, "view.snap"), false);
    menu(&mut app, "window.document.0");
    assert!(checked(&app));
    assert_eq!(menu(&mut app, "view.snapTo.all"), true, "Snap was already on in A");
    let ctx = app.ctx().clone();
    crate::view_cmds::persist(&mut app, &ctx);
    assert_eq!(app.session.prefs().view_extras["snap"], false, "switching to a document with Snap on is not a toggle");

    for index in [1, 0] {
        app.run("file.close", json!({"document": index, "save": "discard"})).unwrap();
    }
    assert!(app.session.documents().is_empty());
    assert!(!checked(&app));
    create(&mut app, "No documents at Create");
    assert!(!checked(&app));

    let mut session = Session::new();
    session.load_prefs_json(&app.session.prefs_to_json()).unwrap();
    let mut restarted = PhotocraftApp::new(session, Services::default());
    assert!(!checked(&restarted), "the last toggle was restored on an empty launch");
    create(&mut restarted, "After restart");
    assert!(!checked(&restarted));
}
