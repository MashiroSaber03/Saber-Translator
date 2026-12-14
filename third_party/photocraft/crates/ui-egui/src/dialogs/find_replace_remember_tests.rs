//! #18271: Find and Replace Text opens with the Find What and Change To texts and the checkboxes of its last
//! opening, also after quitting and relaunching, with the Find What text selected. Fresh settings open it empty.

use std::sync::Arc;

use craft::settings::testing::MemoryFiles;
use egui::Event;
use egui_kittest::Harness;
use photocraft_engine::Session;

use super::*;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

/// The app launched over the settings in `files`, with a document open.
fn launch(files: &Arc<MemoryFiles>) -> AppHarness {
    let files = Arc::clone(files);
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), Session::new(), crate::testing::services_over(&files));
        app.run("file.new", json!({"width": 200, "height": 100})).unwrap();
        app
    });
    h.run_steps(4);
    h
}

fn open_window(h: &mut AppHarness) -> Value {
    open(h.state_mut()).unwrap();
    h.run_steps(4);
    inspect(h.state()).unwrap()["fields"].clone()
}

/// Opens the window in a fresh app, enters Find "Cat", Change To "Dog" and two checkboxes, and closes it with Done.
fn first_launch(files: &Arc<MemoryFiles>) {
    let mut h = launch(files);
    let fields = open_window(&mut h);
    assert_eq!((&fields["find"], &fields["replace"]), (&json!(""), &json!("")), "fresh settings: both fields empty");
    for (key, value) in [("find", json!("Cat")), ("replace", json!("Dog")), ("caseSensitive", json!(true)), ("allLayers", json!(false))] {
        set_field(h.state_mut(), key, value).unwrap();
    }
    command(h.state_mut(), "done").unwrap();
    h.run_steps(4);
}

#[test]
fn texts_and_checkboxes_come_back_after_a_restart() {
    let files = Arc::new(MemoryFiles::default());
    first_launch(&files);
    let kept = open_window(&mut launch(&files));
    assert_eq!((&kept["find"], &kept["replace"]), (&json!("Cat"), &json!("Dog")));
    assert_eq!((&kept["caseSensitive"], &kept["allLayers"]), (&json!(true), &json!(false)));
}

#[test]
fn the_remembered_find_text_is_selected_so_typing_replaces_it() {
    let files = Arc::new(MemoryFiles::default());
    first_launch(&files);
    let mut h = launch(&files);
    assert_eq!(open_window(&mut h)["find"], "Cat");
    h.event(Event::Text("Owl".into()));
    h.run_steps(2);
    assert_eq!(inspect(h.state()).unwrap()["fields"]["find"], "Owl", "typing replaced the whole remembered text");
}
