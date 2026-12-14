use craft::ui::dialog::{DialogId, StackDialog as _};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::{Value, json};

use crate::PhotocraftApp;

use super::tab_title_at;

const CONVERT: &str = "edit.convertToProfile";

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 40, "height": 30, "name": "oracle", "background": "white"})).unwrap();
    app.sync_views();
    app
}

fn open(app: &mut PhotocraftApp, command: &str) -> DialogId {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, command, json!({})).unwrap();
    app.framework.dialogs.get::<HostedParamDialog>().unwrap().id()
}

fn set(app: &mut PhotocraftApp, dialog: DialogId, key: &str, value: Value) {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, dialog, key, value).unwrap();
}

fn title(app: &PhotocraftApp) -> String {
    tab_title_at(app, app.session.active_index().unwrap(), 100.0)
}

#[test]
fn convert_profile_preview_suffix_follows_the_checkbox_immediately() {
    let mut app = app();
    let normal = title(&app);
    assert_eq!(normal, "oracle @ 100% (RGB/8)");
    let dialog = open(&mut app, CONVERT);
    set(&mut app, dialog, "preview", json!(true));
    assert_eq!(title(&app), "oracle @ 100% (RGB/8/Preview)");
    assert!(app.filter_preview.is_none(), "the title does not wait for the pixel preview worker");
    set(&mut app, dialog, "preview", json!(false));
    assert_eq!(title(&app), normal);
    set(&mut app, dialog, "preview", json!(true));
    assert!(title(&app).ends_with("/Preview)"));
}

#[test]
fn ok_and_cancel_each_restore_the_normal_title() {
    for confirm in [false, true] {
        let mut app = app();
        let normal = title(&app);
        let dialog = open(&mut app, CONVERT);
        set(&mut app, dialog, "profile", json!("srgb"));
        set(&mut app, dialog, "preview", json!(true));
        assert!(title(&app).ends_with("/Preview)"));
        let ctx = app.ctx().clone();
        if confirm {
            crate::dialogs::confirm(&mut app, &ctx, dialog).unwrap();
        } else {
            crate::dialogs::cancel(&mut app, &ctx, dialog).unwrap();
        }
        assert!(app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog).is_none());
        assert_eq!(title(&app), normal);
    }
}

#[test]
fn only_the_active_document_gets_the_suffix() {
    let mut app = app();
    app.run("file.new", json!({"width": 40, "height": 30, "name": "other", "background": "white"})).unwrap();
    app.sync_views();
    let dialog = open(&mut app, CONVERT);
    set(&mut app, dialog, "preview", json!(true));
    assert_eq!(tab_title_at(&app, 0, 50.0), "oracle @ 50% (RGB/8)");
    assert_eq!(tab_title_at(&app, 1, 100.0), "other @ 100% (RGB/8/Preview)");
}

#[test]
fn other_preview_dialogs_keep_their_normal_tab_title() {
    for command in ["edit.assignProfile", "filter.blur.gaussianBlur"] {
        let mut app = app();
        let normal = title(&app);
        let dialog = open(&mut app, command);
        set(&mut app, dialog, "preview", json!(true));
        assert!(app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog).unwrap().is_previewing());
        assert_eq!(title(&app), normal, "{command}");
    }
}

#[test]
fn existing_mode_depth_and_layer_labels_stay_in_front_of_the_suffix() {
    for (mode, depth) in [("rgb", 16), ("rgb", 32), ("cmyk", 8), ("grayscale", 16), ("lab", 8)] {
        let mut app = app();
        app.run("file.new", json!({"width": 40, "height": 30, "mode": mode, "depth": depth, "name": "modes", "background": "white"})).unwrap();
        app.sync_views();
        app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
        let normal = title(&app);
        let dialog = open(&mut app, CONVERT);
        set(&mut app, dialog, "preview", json!(true));
        let expected = format!("{}/Preview)", normal.strip_suffix(')').unwrap());
        assert_eq!(title(&app), expected, "{mode}/{depth}");
    }
}

#[test]
fn preview_checkbox_changes_the_cached_document_area_version() {
    let mut app = app();
    let dialog = open(&mut app, CONVERT);
    set(&mut app, dialog, "preview", json!(false));
    let before = crate::panels::region_versions::canvas(&app);
    set(&mut app, dialog, "preview", json!(true));
    assert_ne!(crate::panels::region_versions::canvas(&app), before);
    set(&mut app, dialog, "preview", json!(false));
    assert_eq!(crate::panels::region_versions::canvas(&app), before);
}
