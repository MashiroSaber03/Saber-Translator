//! General's warning reset uses the real Preferences window, dialog host and saved preferences.
use std::sync::Arc;

use craft::settings::testing::MemoryFiles;
use egui::accesskit::{Role, Toggled};
use egui::{Key, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::prefs::{RESET_WARNING_DIALOGS, WARNING_DIALOG_KEYS, WARNING_DIALOG_RESTORED};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::alerts;

const LABEL: &str = "Reset All Warning Dialogs";
const WARNING: &str = crate::retouch_ui::CAM_NO_PIXELS_PREF;
const UNRELATED: &str = "file.print";
const DELETE_LAYER: &str = "layer.delete.confirmation";
const ASK: &str = "Show previously dismissed warning dialogs again?";

type H = Harness<'static, Box<PhotocraftApp>>;

fn seed(app: &mut PhotocraftApp) {
    app.session.edit_prefs(|prefs| {
        for key in WARNING_DIALOG_KEYS.iter().copied() {
            prefs.dialogs.insert(key.into(), json!({"skip": true}));
        }
        prefs.dialogs.insert(UNRELATED.into(), json!({"paper": "a4", "skip": true}));
    });
}

fn harness(files: &Arc<MemoryFiles>, page: Option<&'static str>) -> H {
    let files = Arc::clone(files);
    let mut h = Harness::builder().with_size(vec2(1280.0, 1000.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::testing::services_over(&files));
        if let Some(page) = page {
            super::open_preferences(&mut app, page);
        }
        app
    });
    h.run_steps(4);
    h
}

fn assert_restored(app: &PhotocraftApp) {
    for key in WARNING_DIALOG_KEYS {
        assert!(!alerts::dismissed(app, key), "{key} is no longer silenced");
        assert_eq!(app.session.prefs().dialogs.get(*key).and_then(|v| v.get(WARNING_DIALOG_RESTORED)), Some(&Value::Bool(true)));
    }
    assert_eq!(app.session.prefs().dialogs.get(UNRELATED), Some(&json!({"paper": "a4", "skip": true})));
}

#[test]
fn confirmation_resets_only_known_warnings_and_persists_even_if_preferences_is_cancelled() -> Result<(), String> {
    let files = Arc::new(MemoryFiles::new());
    let mut h = harness(&files, Some("general"));
    seed(h.state_mut());
    crate::prefs_ui::save_preferences(h.state_mut())?;
    let button = h.get_by_role_and_label(Role::Button, LABEL);
    let last_option = h.get_by_role_and_label(Role::CheckBox, "Automatically Check for Updates");
    assert!(button.rect().top() > last_option.rect().top());
    assert!(!button.accesskit_node().is_disabled());
    button.click();
    h.run_steps(4);
    assert!(h.query_all_by_label(ASK).next().is_some());
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(super::window_open(h.state()));
    assert!(WARNING_DIALOG_KEYS.iter().all(|key| alerts::dismissed(h.state(), key)));

    h.get_by_role_and_label(Role::Button, LABEL).click();
    h.run_steps(4);
    assert!(h.query_all_by_label(ASK).next().is_some());
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert!(super::window_open(h.state()));
    assert_restored(h.state());
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(!super::window_open(h.state()));
    assert_restored(h.state());
    drop(h);

    let mut restarted = harness(&files, None);
    assert_restored(restarted.state());
    assert!(alerts::alert_once(restarted.state_mut(), "No pixels are selected.", WARNING).is_some());
    restarted.run_steps(4);
    let check = "Don't show again";
    assert_eq!(restarted.get_by_role_and_label(Role::CheckBox, check).accesskit_node().toggled(), Some(Toggled::True));
    restarted.get_by_role_and_label(Role::CheckBox, check).click();
    restarted.run_steps(4);
    assert_eq!(restarted.get_by_role_and_label(Role::CheckBox, check).accesskit_node().toggled(), Some(Toggled::False));
    restarted.key_press(Key::Enter);
    restarted.run_steps(4);
    assert!(!alerts::dismissed(restarted.state(), WARNING));
    assert!(alerts::alerts(restarted.state()).is_empty());
    assert!(alerts::alert_once(restarted.state_mut(), "No pixels are selected.", WARNING).is_some());
    restarted.run_steps(4);
    assert_eq!(restarted.get_by_role_and_label(Role::CheckBox, check).accesskit_node().toggled(), Some(Toggled::False));
    restarted.key_press(Key::Enter);
    restarted.run_steps(4);

    restarted.state_mut().run("file.new", json!({"width": 8, "height": 8}))?;
    restarted.state_mut().run("layer.new.layer", json!({"name": "Keep this layer"}))?;
    assert_eq!(restarted.state_mut().run("layer.delete", json!({"__trash": true}))?["confirmationPending"], true);
    restarted.run_steps(4);
    assert_eq!(restarted.get_by_role_and_label(Role::CheckBox, check).accesskit_node().toggled(), Some(Toggled::True));
    restarted.key_press(Key::Escape);
    restarted.run_steps(4);
    assert!(!alerts::dismissed(restarted.state(), DELETE_LAYER));
    assert!(restarted.state().session.active().is_some_and(|st| st.doc.layers.iter().any(|layer| layer.name == "Keep this layer")));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn automation_can_reset_warnings_without_opening_a_dialog_or_recording_an_action_step() -> Result<(), String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    seed(&mut app);
    assert!(app.run(RESET_WARNING_DIALOGS, json!({"allPreferences": true})).is_err());
    assert!(WARNING_DIALOG_KEYS.iter().all(|key| alerts::dismissed(&app, key)));
    app.run("actions.record", json!({"name": "Warning reset should not record"}))?;
    let ctx = app.ctx().clone();
    let (request, _reply) = crate::control::ControlRequest::new("engine.execute", json!({"command": RESET_WARNING_DIALOGS, "params": {}}));
    let crate::control::Reply::Done(reply) = crate::control::handle(&mut app, &ctx, &request) else {
        return Err("warning reset should return an immediate reply".into());
    };
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["result"]["reset"], WARNING_DIALOG_KEYS.len());
    assert_restored(&app);
    assert!(app.framework.dialogs.open_dialogs().is_empty());
    assert_eq!(app.run("actions.stop", json!({}))?["steps"], 0);
    assert_eq!(app.run(RESET_WARNING_DIALOGS, json!({}))?["reset"], 0);
    Ok(())
}

#[test]
fn closing_preferences_does_not_consume_the_pending_reset_confirmation() {
    use super::super::custom_rows::reset_warning_dialogs_id;

    for confirm_preferences in [false, true] {
        let files = Arc::new(MemoryFiles::new());
        let mut h = harness(&files, Some("general"));
        seed(h.state_mut());
        let ctx = h.ctx.clone();
        let id = craft::ui::dialog::dialog_id("photocraft.preferences");
        // The General button has emitted its request when the host also closes Preferences.
        ctx.data_mut(|data| data.insert_temp(reset_warning_dialogs_id(), true));
        let dialogs = &mut h.state_mut().framework.dialogs;
        let closed = if confirm_preferences { dialogs.confirm_by_id(&ctx, id) } else { dialogs.cancel_by_id(&ctx, id) };
        assert!(closed);
        assert!(!super::window_open(h.state()));
        super::take(h.state_mut(), &ctx);
        h.run_steps(4);
        assert!(h.query_all_by_label(ASK).next().is_some());
        assert!(alerts::dismissed(h.state(), WARNING), "closing Preferences does not confirm the reset");
        h.key_press(Key::Enter);
        h.run_steps(4);
        assert_restored(h.state());
        assert!(h.query_all_by_label(ASK).next().is_none(), "the request is consumed once");
    }
}

#[test]
fn reset_restores_dismissals_from_object_selection_quick_mask_and_content_aware_fill() -> Result<(), String> {
    let keys = ["objectSelection.notFound", "quickMask.noPixelsSelected", "contentAwareFill.customSampling"];
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.edit_prefs(|prefs| {
        for key in keys {
            prefs.dialogs.insert(key.into(), json!({"skip": true}));
        }
    });
    assert_eq!(app.run(RESET_WARNING_DIALOGS, json!({}))?["reset"], keys.len());
    for key in keys {
        assert!(!alerts::dismissed(&app, key));
        assert_eq!(app.session.prefs().dialogs.get(key).and_then(|v| v.get(WARNING_DIALOG_RESTORED)), Some(&Value::Bool(true)));
    }
    Ok(())
}
