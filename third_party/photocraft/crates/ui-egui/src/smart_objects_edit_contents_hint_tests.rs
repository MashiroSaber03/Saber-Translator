//! #18465: the first Edit Contents of an embedded smart object shows a hint with a ticked "Don't show
//! again" box; a kept box silences it until Reset All Warning Dialogs; automation never sees it.

use craft::ui::dialog::{DialogId, StackDialog as _, StandardPrompt};
use serde_json::json;

use crate::PhotocraftApp;
use crate::dialogs::alerts;
use crate::smart_objects_edit_contents_hint::PREF;

fn app(linked: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("setup", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(2, 2, 10, 10), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    if linked {
        let path = std::env::temp_dir().join(format!("pc-so-hint-{}.pcraft", std::process::id()));
        app.run("layer.smartObjects.convertToLinked", json!({"path": path.to_str().unwrap()})).unwrap();
    }
    app
}

fn hint(app: &PhotocraftApp) -> Option<DialogId> {
    alerts::prompt_tagged::<alerts::AlertOnce>(app)
}

/// Closes the open hint as OK, leaving its box as the prompt has it.
fn ok(app: &mut PhotocraftApp) {
    let id = hint(app).expect("the hint is open");
    let ctx = egui::Context::default();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
    assert!(hint(app).is_none());
}

/// The parent document: edit its contents again after the contents document was closed.
fn edit_again(app: &mut PhotocraftApp) {
    app.run("file.close", json!({})).unwrap();
    app.run("layer.smartObjects.editContents", json!({})).unwrap();
}

#[test]
fn the_first_edit_shows_the_hint_naming_the_parent_with_the_box_ticked() {
    let mut app = app(false);
    let parent = app.session.active().unwrap().doc.name.clone();
    app.run("layer.smartObjects.editContents", json!({})).unwrap();
    assert!(hint(&app).is_some(), "the first edit shows the hint");
    let prompt = app.framework.dialogs.get::<StandardPrompt>().unwrap();
    assert!(prompt.shown_message(app.framework.host()).contains(&parent), "it names the parent document");
    let ctx = egui::Context::default();
    crate::dialogs::alerts::feed_restored_warning(&mut app, &ctx);
    assert_eq!(app.framework.dialogs.get::<StandardPrompt>().unwrap().json_fields().unwrap()["skip"], json!(true), "the box starts ticked");
}

#[test]
fn a_kept_box_silences_later_edits_and_reset_all_warning_dialogs_brings_it_back() {
    let mut app = app(false);
    app.run("layer.smartObjects.editContents", json!({})).unwrap();
    let ctx = egui::Context::default();
    alerts::feed_restored_warning(&mut app, &ctx);
    ok(&mut app);
    assert!(alerts::dismissed(&app, PREF), "the kept box is remembered");
    edit_again(&mut app);
    assert!(hint(&app).is_none(), "no hint the second time");

    assert!(photocraft_engine::prefs::WARNING_DIALOG_KEYS.contains(&PREF));
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    edit_again(&mut app);
    assert!(hint(&app).is_some(), "Reset All Warning Dialogs shows it again");
}

#[test]
fn an_unticked_box_asks_again() {
    let mut app = app(false);
    app.run("layer.smartObjects.editContents", json!({})).unwrap();
    ok(&mut app);
    assert!(!alerts::dismissed(&app, PREF));
    edit_again(&mut app);
    assert!(hint(&app).is_some());
}

#[test]
fn automation_and_linked_smart_objects_never_show_it() {
    let mut automated = app(false);
    automated.automation_input = true;
    automated.run("layer.smartObjects.editContents", json!({})).unwrap();
    assert!(hint(&automated).is_none(), "automation opens the contents without the hint");
    assert!(!alerts::dismissed(&automated, PREF));

    let mut linked = app(true);
    linked.run("layer.smartObjects.editContents", json!({})).unwrap();
    assert!(hint(&linked).is_none(), "a linked smart object keeps today's behaviour");
}
