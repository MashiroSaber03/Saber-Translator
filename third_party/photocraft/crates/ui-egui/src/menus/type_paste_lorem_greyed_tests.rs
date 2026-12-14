use serde_json::{Value, json};

use crate::PhotocraftApp;

const PASTE: &str = "type.pasteLoremIpsum";

fn enabled(app: &PhotocraftApp) -> bool {
    let rows = crate::menus::menu_rows(app);
    let row = crate::menus::row(&rows, PASTE).expect("Paste Lorem Ipsum is in the menu");
    assert_eq!(row.path, ["Type"]);
    row.enabled
}

fn assert_no_menu_paste(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let state = |app: &PhotocraftApp| app.session.active().map(|d| (d.revision, d.history.past_len()));
    let before = state(app);
    assert_eq!(crate::menus::invoke(app, ctx, PASTE, json!({})).unwrap(), Value::Null);
    assert_eq!(state(app), before, "the disabled menu action leaves the document and history alone");
}

#[test]
fn paste_lorem_menu_requires_an_active_text_edit() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let ctx = app.ctx().clone();
    assert!(!enabled(&app), "no document");
    assert_no_menu_paste(&mut app, &ctx);

    app.run("file.new", json!({"width": 120, "height": 80, "background": "white"})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    assert!(!enabled(&app), "pixel layer selected");
    assert_no_menu_paste(&mut app, &ctx);
    app.run("select.deselectLayers", json!({})).unwrap();
    assert!(!enabled(&app), "no layer selected");
    assert_no_menu_paste(&mut app, &ctx);

    for params in [json!({"x": 4, "y": 24, "text": "Sample"}), json!({"box": [4, 8, 112, 64], "text": "Sample"})] {
        let layer = app.run("type.create", params).unwrap()["layer"].as_u64().unwrap();
        assert!(!enabled(&app), "selecting a type layer does not start editing");
        assert_no_menu_paste(&mut app, &ctx);
        assert_eq!(app.run("type.info", json!({"layer": layer})).unwrap()["text"], "Sample");
        crate::menus::invoke(&mut app, &ctx, "type.editText", json!({})).unwrap();
        let edit = app.ui.text_edit.as_mut().unwrap();
        edit.anchor = edit.caret;
        assert!(enabled(&app), "enabled while editing");
        let result = crate::menus::invoke(&mut app, &ctx, PASTE, json!({})).unwrap();
        let info = app.run("type.info", json!({"layer": layer})).unwrap();
        let text = info["text"].as_str().unwrap();
        assert!(text.starts_with("Sample") && text.len() > "Sample".len());
        assert_eq!(result["caret"].as_u64().unwrap(), text.chars().count() as u64);
        crate::type_tool::commit(&mut app);
        assert!(!enabled(&app), "disabled after committing the edit");
    }
}

#[test]
fn paste_lorem_engine_command_still_works_outside_the_editor() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 120, "height": 80, "background": "white"})).unwrap();
    let created = app.run(PASTE, json!({"new": true})).unwrap()["layer"].as_u64().unwrap();
    let info = app.run("type.info", json!({"layer": created})).unwrap();
    let original = info["text"].as_str().unwrap();
    let inserted = crate::menus::invoke(&mut app, &ctx, PASTE, json!({"layer": created, "at": 0})).unwrap();
    let updated = app.run("type.info", json!({"layer": created})).unwrap();
    assert_eq!(inserted["caret"].as_u64().unwrap(), original.chars().count() as u64);
    assert_eq!(updated["text"].as_str().unwrap(), original.repeat(2));
    app.run(PASTE, json!({})).unwrap();
    assert_eq!(app.run("type.info", json!({"layer": created})).unwrap()["text"].as_str().unwrap(), original.repeat(3));
    assert!(!enabled(&app));
}
