//! #17488: in Quick Mask the Fill dialog greys what doesn't work on the channel: the fill from surroundings and History
//! in Contents, Preserve Transparency (off), and Darker Color, Lighter Color, Hue, Saturation, Color and Luminosity in
//! Mode. A remembered choice that is greyed opens on an enabled one and stays remembered; out of Quick Mask the dialog
//! is as before.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use photocraft_color::BlendMode;
use serde_json::json;

use super::*;
use crate::smart_filter_dialog::tests::{cancel, confirm, set};

/// A white 40×30 RGB document with a pixel layer "Paint" active and a selection.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("select.rect", json!({"x": 5, "y": 5, "width": 20, "height": 15})).unwrap();
    app
}

fn quick_mask_on(app: &mut PhotocraftApp, on: bool) {
    app.run("select.editInQuickMaskMode", json!({"on": on})).unwrap();
}

fn row(app: &PhotocraftApp, key: &str) -> Param {
    rows(app, None, None).into_iter().find(|r| r.key == key).unwrap_or_else(|| panic!("a {key} row"))
}

/// A field of the open dialog `id`, and whether it takes `value`.
fn field(app: &mut PhotocraftApp, id: DialogId, key: &str) -> serde_json::Value {
    let dialog = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("a hosted dialog");
    let fields = dialog.fields();
    fields.text(key).map(|t| json!(t)).or_else(|| fields.bool(key).map(|b| json!(b))).unwrap_or(serde_json::Value::Null)
}

fn takes(app: &mut PhotocraftApp, id: DialogId, key: &str, value: serde_json::Value) -> bool {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, key, value).is_ok()
}

const CHANNEL_GREYED: [BlendMode; 6] =
    [BlendMode::DarkerColor, BlendMode::LighterColor, BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity];

#[test]
fn quick_mask_greys_contents_mode_and_preserve_transparency() {
    let mut app = app();
    quick_mask_on(&mut app, true);
    let contents = row(&app, "contents");
    for (key, _) in CONTENTS {
        assert_eq!(contents.option_enabled(key), !matches!(key, "contentAware" | "history"), "Contents {key}");
    }
    let mode = row(&app, "mode");
    for m in BlendMode::LAYER_MODES {
        assert_eq!(mode.option_enabled(m.key()), !CHANNEL_GREYED.contains(&m), "Mode {}", m.label());
    }
    assert!(!mode.option_enabled("behind") && !mode.option_enabled("clear"), "Behind and Clear greyed once listed");

    let id = open(&mut app);
    assert_eq!(field(&mut app, id, "preserveTransparency"), json!(false), "Preserve Transparency unchecked");
    assert!(!takes(&mut app, id, "preserveTransparency", json!(true)), "Preserve Transparency greyed");
    assert!(!takes(&mut app, id, "mode", json!("hue")), "Hue greyed");
    assert!(!takes(&mut app, id, "contents", json!("history")), "History greyed");
    assert!(takes(&mut app, id, "mode", json!("multiply")), "Multiply enabled");
    assert!(takes(&mut app, id, "contents", json!("pattern")), "Pattern enabled");
    cancel(&mut app, id);
}

#[test]
fn greyed_remembered_choices_open_enabled_and_stay_remembered() {
    let mut app = app();
    let id = open(&mut app);
    set(&mut app, id, "mode", json!("hue"));
    set(&mut app, id, "preserveTransparency", json!(true));
    set(&mut app, id, "contents", json!("black"));
    confirm(&mut app, id);

    quick_mask_on(&mut app, true);
    let id = open(&mut app);
    assert_eq!(field(&mut app, id, "mode"), json!("normal"), "a greyed remembered Mode opens on Normal");
    assert_eq!(field(&mut app, id, "preserveTransparency"), json!(false), "and Preserve Transparency unchecked");
    set(&mut app, id, "contents", json!("white"));
    confirm(&mut app, id);
    quick_mask_on(&mut app, false);

    let id = open(&mut app);
    assert_eq!(field(&mut app, id, "mode"), json!("hue"), "the remembered Mode is kept");
    assert_eq!(field(&mut app, id, "preserveTransparency"), json!(true), "the remembered Preserve Transparency is kept");
    cancel(&mut app, id);
}

#[test]
fn a_remembered_mode_the_document_greys_in_quick_mask_stays_remembered() {
    let mut app = app();
    let id = open(&mut app);
    set(&mut app, id, "mode", json!("overlay"));
    confirm(&mut app, id);

    // RGB 32 bit greys Overlay by its depth, not by the channel.
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white", "depth": 32})).unwrap();
    app.run("select.rect", json!({"x": 5, "y": 5, "width": 20, "height": 15})).unwrap();
    quick_mask_on(&mut app, true);
    let id = open(&mut app);
    assert_eq!(field(&mut app, id, "mode"), json!("normal"), "a greyed remembered Mode opens on Normal");
    set(&mut app, id, "contents", json!("white"));
    confirm(&mut app, id);
    let ctx = app.ctx().clone();
    assert_eq!(remembered_mode(&ctx, COMMAND).as_deref(), Some("overlay"), "OK in Quick Mask keeps the remembered Mode");
}

#[test]
fn out_of_quick_mask_the_dialog_is_unchanged() {
    let app = app();
    let contents = row(&app, "contents");
    assert!(CONTENTS.iter().all(|(key, _)| contents.option_enabled(key)), "every Contents entry enabled with a selection");
    let mode = row(&app, "mode");
    assert!(BlendMode::LAYER_MODES.iter().all(|m| mode.option_enabled(m.key())), "every Mode enabled in RGB 8 bit");
    let pt = row(&app, "preserveTransparency");
    assert!(matches!(pt.kind, ParamKind::Bool { .. }));
}
