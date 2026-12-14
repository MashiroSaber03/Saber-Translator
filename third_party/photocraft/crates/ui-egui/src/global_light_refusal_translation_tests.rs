//! #14807 (§16): Global Light's Background-only reason reaches the status bar and a failed action step in the
//! interface language, while the command's own error stays the stable English text for scripts and automation.

use serde_json::json;

use super::*;

const ENGLISH: &str = "the document has only the Background layer";
const CATALOG: &str = "\tthe document has only the Background layer\tle document n'a que le calque d'arrière-plan\n";
const GLOBAL_LIGHT: &str = "layer.layerStyle.globalLight";

fn background_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
    app
}

#[test]
fn running_global_light_shows_the_translated_reason_and_returns_the_english_one() {
    let mut app = background_app();
    let result = crate::i18n::with_language(crate::i18n::fixture_lang("fr", CATALOG), || app.run(GLOBAL_LIGHT, json!({"angle": 10, "altitude": 50})));
    let error = result.unwrap_err();
    assert!(error.ends_with(ENGLISH), "the engine and automation keep the English diagnostic: {error}");
    assert_eq!(app.ui.status, "le document n'a que le calque d'arrière-plan", "the status names the reason only, not the command id");
    assert!(app.ui.status_error);
}

#[test]
fn a_missing_translation_shows_the_english_reason() {
    let mut app = background_app();
    let _ = crate::i18n::with_language(crate::i18n::fixture_lang("fr", ""), || app.run(GLOBAL_LIGHT, json!({"angle": 10, "altitude": 50})));
    assert_eq!(app.ui.status, ENGLISH);
}

#[test]
fn the_shortcut_path_translates_the_greyed_reason() {
    let mut app = background_app();
    let ctx = app.ctx().clone();
    crate::i18n::with_language(crate::i18n::fixture_lang("fr", CATALOG), || crate::shortcut_dispatch::dispatch(&mut app, &ctx, GLOBAL_LIGHT));
    assert!(app.ui.status.contains("le document n'a que le calque d'arrière-plan"), "{}", app.ui.status);
    assert!(!app.ui.status.contains("only the Background"), "{}", app.ui.status);
}

#[test]
fn a_failed_action_step_shows_the_translated_reason() {
    let mut app = background_app();
    let failed = json!({"failed": {"step": 0, "id": GLOBAL_LIGHT, "error": ENGLISH}});
    crate::i18n::with_language(crate::i18n::fixture_lang("fr", CATALOG), || crate::actions::report_play(&mut app, &failed));
    assert!(app.ui.status.contains("le document n'a que le calque d'arrière-plan"), "{}", app.ui.status);
}

/// What comes before the reason in a longer message (a nested action's step, a batch's first failure) is kept; only
/// the reason is translated.
#[test]
fn what_comes_before_the_reason_is_kept() {
    let mut app = background_app();
    let nested = format!("action `Inner` step 2 failed: {ENGLISH}");
    let failed = json!({"failed": {"step": 0, "id": "actions.play", "error": nested}});
    crate::i18n::with_language(crate::i18n::fixture_lang("fr", CATALOG), || crate::actions::report_play(&mut app, &failed));
    assert!(app.ui.status.starts_with("Step 1 (actions.play) failed: action `Inner` step 2 failed: "), "{}", app.ui.status);
    assert!(app.ui.status.ends_with("le document n'a que le calque d'arrière-plan"), "{}", app.ui.status);
    let batch = format!("Batch: 3 file(s) failed, 0 saved; first failure `a.psd`: {ENGLISH}");
    let shown = crate::i18n::with_language(crate::i18n::fixture_lang("fr", CATALOG), || crate::app::translated_refusal(&batch)).unwrap();
    assert_eq!(shown, "Batch: 3 file(s) failed, 0 saved; first failure `a.psd`: le document n'a que le calque d'arrière-plan");
    assert_eq!(crate::app::translated_refusal("Batch: 3 file(s) failed: out of memory"), None, "other errors are left alone");
}

/// A greyed Brightness/Contrast run (a hidden pixel layer) shows only the translated alert, not the engine's
/// "command `…` is not available right now: " wrapper (#14359).
#[test]
fn a_greyed_brightness_contrast_run_shows_only_the_translated_alert() {
    let mut app = background_app();
    app.run("layer.new.layer", json!({})).unwrap();
    let layer = app.session.active().and_then(|st| st.active_layer).unwrap();
    app.run("layer.setProps", json!({"layer": layer.0, "visible": false})).unwrap();
    let alert = photocraft_engine::adjust_cmds::BRIGHTNESS_CONTRAST_UNAVAILABLE;
    let catalog: &'static str = format!("\t{alert}\tCommande indisponible\n").leak();
    let result =
        crate::i18n::with_language(crate::i18n::fixture_lang("fr", catalog), || app.run("image.adjustments.brightnessContrast", json!({"brightness": 10})));
    assert!(result.unwrap_err().ends_with(alert), "the engine keeps the English alert");
    assert_eq!(app.ui.status, "Commande indisponible");
}

/// A failed action step on a greyed command shows the translated reason without the engine's "command `id` is not
/// available right now: " wrapper (the step line already names the command), while the outer text of a nested
/// action failure stays.
#[test]
fn a_failed_step_on_a_greyed_command_drops_the_engine_wrapper() {
    let mut app = background_app();
    let alert = photocraft_engine::adjust_cmds::BRIGHTNESS_CONTRAST_UNAVAILABLE;
    let catalog: &'static str = format!("\t{alert}\tCommande indisponible\n{CATALOG}").leak();
    let french = crate::i18n::fixture_lang("fr", catalog);
    let cases =
        [("image.adjustments.brightnessContrast", alert, "Commande indisponible"), (GLOBAL_LIGHT, ENGLISH, "le document n'a que le calque d'arrière-plan")];
    for (id, reason, shown) in cases {
        let error = format!("command `{id}` is not available right now: {reason}");
        let failed = json!({"failed": {"step": 0, "id": id, "error": error}});
        crate::i18n::with_language(french, || crate::actions::report_play(&mut app, &failed));
        assert_eq!(app.ui.status, format!("Step 1 ({id}) failed: {shown}"));
        assert!(!app.ui.status.contains("command `"), "{}", app.ui.status);
        let nested = json!({"failed": {"step": 0, "id": "actions.play", "error": format!("action `Inner` step 2 failed: {error}")}});
        crate::i18n::with_language(french, || crate::actions::report_play(&mut app, &nested));
        assert!(app.ui.status.ends_with(&format!("action `Inner` step 2 failed: {shown}")), "{}", app.ui.status);
        assert!(!app.ui.status.contains("is not available right now"), "{}", app.ui.status);
    }
}
