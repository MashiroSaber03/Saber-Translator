//! #14264: actual accepted Convert to Profile form, its question and all three answers.
use craft::ui::dialog::{DialogId, StackDialog as _, StandardPrompt};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use photocraft_doc::{Adjustment, Layer, LayerContent};
use serde_json::json;

use super::{alerts, convert_profile_adjustment_alert::ConvertProfileAdjustments};
use crate::PhotocraftApp;

fn fixture(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 8, "height": 8, "depth": depth, "background": "#c81e1e"})).unwrap();
    app.run("edit.assignProfile", json!({"profile": "srgb"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("placed pixels", |doc, active| {
            let bounds = doc.bounds();
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(bounds, &[0.2, 0.3, 0.8, 1.0]);
            Ok(())
        })
        .unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app.session
        .edit("fixture", |doc, active| {
            let hue = Layer::new("Hue/Saturation", LayerContent::Adjustment(Adjustment::default_hue_saturation()));
            *active = Some(hue.id);
            doc.layers.push(hue);
            Ok(())
        })
        .unwrap();
    app
}

fn open_profile_form(app: &mut PhotocraftApp, profile: &str) -> DialogId {
    crate::filter_dialog::open(app, "edit.convertToProfile").unwrap();
    let id = app.framework.dialogs.get::<HostedParamDialog>().unwrap().id();
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "profile", json!(profile)).unwrap();
    id
}

fn form(app: &mut PhotocraftApp, profile: &str, flatten: bool) -> DialogId {
    let id = open_profile_form(app, profile);
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "flatten", json!(flatten)).unwrap();
    id
}

fn confirm(app: &mut PhotocraftApp, id: DialogId) {
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

fn question(app: &PhotocraftApp) -> Option<DialogId> {
    alerts::prompt_tagged::<ConvertProfileAdjustments>(app)
}

fn answer(app: &mut PhotocraftApp, choice: &str) {
    let id = question(app).expect("the adjustment question");
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "choice", json!(choice)).unwrap();
    confirm(app, id);
}

fn has_hue(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.walk().iter().any(|(_, _, layer)| matches!(layer.content, LayerContent::Adjustment(Adjustment::HueSaturation { .. })))
}

#[test]
fn ok_on_the_form_waits_for_the_adjustment_answer_before_converting() {
    let mut app = fixture(8);
    let before = app.session.active().unwrap().doc.clone();
    let id = form(&mut app, "sgray", false);
    let fields = app.framework.dialogs.get::<HostedParamDialog>().unwrap().json_fields().unwrap();
    assert!(fields.get("adjustmentLayers").is_none(), "the answer is not a remembered form option");
    confirm(&mut app, id);
    assert!(question(&app).is_some());
    assert_eq!(*app.session.active().unwrap().doc, *before);
    assert!(app.framework.dialogs.get::<HostedParamDialog>().is_none());
    assert!(app.framework.dialogs.get::<StandardPrompt>().is_some());
}

#[test]
fn ok_discards_hue_retains_smart_and_is_one_undo_step() {
    let mut app = fixture(8);
    let before = app.session.active().unwrap().doc.clone();
    let steps = app.session.active().unwrap().history.past_len();
    let id = form(&mut app, "sgray", false);
    confirm(&mut app, id);
    answer(&mut app, "proceed");
    assert!(!has_hue(&app));
    assert!(app.session.active().unwrap().doc.layers.iter().any(|layer| matches!(layer.content, LayerContent::Smart(_))));
    assert_eq!(app.session.active().unwrap().doc.mode, photocraft_color::ColorMode::Grayscale);
    assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1);
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(*app.session.active().unwrap().doc, *before);
}

#[test]
fn cancel_and_escape_leave_document_history_and_preferences_untouched() {
    for escape in [false, true] {
        let mut app = fixture(8);
        let before = app.session.active().unwrap().doc.clone();
        let prefs = serde_json::to_value(app.session.prefs()).unwrap();
        let steps = app.session.active().unwrap().history.past_len();
        let id = form(&mut app, "sgray", false);
        confirm(&mut app, id);
        if escape {
            let ctx = app.ctx().clone();
            let id = question(&app).unwrap();
            crate::dialogs::cancel(&mut app, &ctx, id).unwrap();
        } else {
            answer(&mut app, "cancel");
        }
        assert!(question(&app).is_none());
        assert_eq!(*app.session.active().unwrap().doc, *before);
        assert_eq!(app.session.active().unwrap().history.past_len(), steps);
        assert_eq!(serde_json::to_value(app.session.prefs()).unwrap(), prefs);
        assert!(app.filter_preview.is_none());
    }
}

#[test]
fn flatten_answer_uses_explicit_existing_flatten_command() {
    let mut app = fixture(8);
    let before = app.session.active().unwrap().doc.clone();
    let id = form(&mut app, "sgray", false);
    confirm(&mut app, id);
    answer(&mut app, "alternate");
    assert!(question(&app).is_none());
    let doc = &app.session.active().unwrap().doc;
    assert_eq!(doc.mode, photocraft_color::ColorMode::Grayscale);
    assert_eq!(doc.layers.len(), 1);
    assert!(doc.background().is_some());
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(*app.session.active().unwrap().doc, *before);
}

#[test]
fn prechecked_flatten_and_rgb_destination_do_not_ask() {
    for (profile, flatten) in [("sgray", true), ("adobe-rgb-compat", false)] {
        let mut app = fixture(8);
        let id = form(&mut app, profile, flatten);
        confirm(&mut app, id);
        assert!(question(&app).is_none());
        assert_eq!(has_hue(&app), !flatten);
    }
}

#[test]
fn rgb16_and_rgb32_remain_on_the_existing_non_alert_path() {
    for depth in [16, 32] {
        let mut app = fixture(depth);
        let id = form(&mut app, "sgray", false);
        confirm(&mut app, id);
        assert!(question(&app).is_none());
        assert!(has_hue(&app));
    }
}

#[test]
fn an_answer_keeps_its_requesting_document_when_another_tab_is_active() {
    let mut app = fixture(8);
    let original = app.session.active().unwrap().doc.id;
    let id = form(&mut app, "sgray", false);
    confirm(&mut app, id);
    app.run("file.new", json!({"width": 4, "height": 4})).unwrap();
    let other = app.session.active().unwrap().doc.id;
    answer(&mut app, "proceed");
    assert_eq!(app.session.active().unwrap().doc.id, original);
    assert_eq!(app.session.documents().iter().find(|st| st.doc.id == other).unwrap().doc.mode, photocraft_color::ColorMode::Rgb);
    assert_eq!(app.session.documents().iter().find(|st| st.doc.id == original).unwrap().doc.mode, photocraft_color::ColorMode::Grayscale);
}

#[test]
fn the_warning_shows_three_standard_actions_with_original_wording() {
    use egui::accesskit::Role;
    use egui_kittest::{Harness, kittest::Queryable};
    let mut app = fixture(8);
    let id = form(&mut app, "sgray", false);
    confirm(&mut app, id);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 700.0))
        .with_max_steps(64)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    h.get_by_role_and_label(Role::Button, "OK");
    h.get_by_role_and_label(Role::Button, "Cancel");
    h.get_by_role_and_label(Role::Button, "Flatten");
    h.get_by_label_contains("Changing modes will discard an adjustment layer; change mode anyway?");
}

#[test]
fn cancel_abandons_a_paused_action_without_running_its_tail() {
    use craft::automation::actions::{Action, ActionStep};
    use photocraft_engine::actions_cmds::ActionsExt;
    let mut app = fixture(8);
    let mut action = Action::new(
        "Gray conversion",
        vec![
            ActionStep::from(("edit.convertToProfile".into(), json!({"profile": "sgray"}))),
            ActionStep::from(("layer.new.layer".into(), json!({"name": "Must not run"}))),
        ],
    );
    action.dialogs.insert(0);
    app.session.actions_mut().list.push(action).unwrap();
    let before = app.session.active().unwrap().doc.clone();
    let report = crate::actions::play(&mut app, &json!({"action": "Gray conversion"})).unwrap();
    assert!(report["paused"].is_object());
    let id = app.framework.dialogs.get::<HostedParamDialog>().unwrap().id();
    confirm(&mut app, id);
    assert!(crate::actions::token_of(&app, id).is_some(), "waiting at the question");
    answer(&mut app, "cancel");
    assert!(crate::actions::token_of(&app, id).is_none());
    assert_eq!(*app.session.active().unwrap().doc, *before);
}

#[test]
fn other_adjustment_kinds_keep_the_existing_non_alert_path() {
    let mut app = fixture(8);
    app.session
        .edit("other adjustment", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().content = LayerContent::Adjustment(Adjustment::identity_levels());
            Ok(())
        })
        .unwrap();
    let id = form(&mut app, "sgray", false);
    confirm(&mut app, id);
    assert!(question(&app).is_none());
    assert!(app.session.active().unwrap().doc.layers.iter().any(|layer| matches!(layer.content, LayerContent::Adjustment(Adjustment::Levels { .. }))));
}

const ADDED_GRAY_DISCARD_KINDS: [&str; 3] = ["colorBalance", "vibrance", "blackWhite"];

/// Replace Hue/Saturation with a real command-created new kind, nested beside retained Levels.
fn added_kind_fixture(kind: &str, depth: u32) -> (Box<PhotocraftApp>, photocraft_doc::LayerId) {
    let mut app = fixture(depth);
    app.session
        .edit("remove Hue fixture", |doc, active| {
            doc.remove(active.unwrap()).unwrap();
            *active = doc.layers.last().map(|layer| layer.id);
            Ok(())
        })
        .unwrap();
    app.run(&format!("layer.newAdjustmentLayer.{kind}"), json!({})).unwrap();
    let id = app.session.active().unwrap().active_layer.unwrap();
    app.session
        .edit("nest added kind", |doc, _| {
            let layer = doc.remove(id).unwrap();
            doc.layers.push(Layer::group(
                "Outer",
                vec![Layer::group("Inner", vec![Layer::new("Keep Levels", LayerContent::Adjustment(Adjustment::identity_levels())), layer])],
            ));
            Ok(())
        })
        .unwrap();
    assert!(!has_hue(&app), "Hue/Saturation must not mask the new kind's warning");
    (app, id)
}

#[test]
fn added_kinds_alone_open_the_confirmation_and_ok_discards_nested_layers_once() {
    for kind in ADDED_GRAY_DISCARD_KINDS {
        let (mut app, id) = added_kind_fixture(kind, 8);
        let before = app.session.active().unwrap().doc.clone();
        let history = app.session.active().unwrap().history.past_len();
        let dialog = form(&mut app, "gray-gamma-2.2", false);
        confirm(&mut app, dialog);
        assert!(question(&app).is_some(), "{kind}");
        assert_eq!(*app.session.active().unwrap().doc, *before, "confirmation precedes conversion");
        answer(&mut app, "proceed");
        let st = app.session.active().unwrap();
        assert_eq!(st.doc.mode, photocraft_color::ColorMode::Grayscale);
        assert!(st.doc.layer(id).is_none(), "{kind}");
        assert!(st.doc.walk().iter().any(|(_, _, layer)| layer.name == "Keep Levels"));
        assert!(st.doc.layers.iter().any(|layer| matches!(layer.content, LayerContent::Smart(_))));
        assert_eq!(st.history.past_len(), history + 1);
        assert_eq!(st.history.undo_label(), Some("Convert to Profile"));
        app.run("edit.undo", json!({})).unwrap();
        assert_eq!(*app.session.active().unwrap().doc, *before);
    }
}

#[test]
fn cancelling_an_added_kind_question_keeps_the_document_and_history() {
    for kind in ADDED_GRAY_DISCARD_KINDS {
        let (mut app, _) = added_kind_fixture(kind, 8);
        let before = app.session.active().unwrap().doc.clone();
        let history = app.session.active().unwrap().history.past_len();
        let dialog = form(&mut app, "gray-gamma-2.2", false);
        confirm(&mut app, dialog);
        assert!(question(&app).is_some(), "{kind}");
        answer(&mut app, "cancel");
        assert_eq!(*app.session.active().unwrap().doc, *before);
        assert_eq!(app.session.active().unwrap().history.past_len(), history);
    }
}

#[test]
fn added_kinds_keep_unmeasured_ui_depth_and_destination_paths() {
    for kind in ADDED_GRAY_DISCARD_KINDS {
        for (depth, destination) in [(16, "sgray"), (32, "sgray"), (8, "adobe-rgb-compat"), (8, "coated-cmyk"), (8, "lab-d50")] {
            let (mut app, id) = added_kind_fixture(kind, depth);
            let dialog = form(&mut app, destination, false);
            confirm(&mut app, dialog);
            assert!(question(&app).is_none(), "{kind} {depth} {destination}");
            assert!(app.session.active().unwrap().doc.layer(id).is_some(), "{kind} {depth} {destination}");
        }
    }
}

#[test]
fn added_kinds_with_flatten_prechecked_keep_the_existing_single_background_path() {
    for kind in ADDED_GRAY_DISCARD_KINDS {
        let (mut app, _) = added_kind_fixture(kind, 8);
        let dialog = form(&mut app, "gray-gamma-2.2", true);
        confirm(&mut app, dialog);
        assert!(question(&app).is_none(), "{kind}");
        let doc = &app.session.active().unwrap().doc;
        assert_eq!(doc.mode, photocraft_color::ColorMode::Grayscale);
        assert_eq!(doc.layers.len(), 1);
        assert!(doc.background().is_some());
    }
}

fn live_profile_preview(app: &mut PhotocraftApp) {
    app.sync_views();
    let ctx = app.ctx().clone();
    for _ in 0..3 {
        // Draw the actual host without draining results: ownership tests need the old Cancel
        // to remain queued while a newer preview opening is prepared.
        crate::testing::run_ui(&ctx, Default::default(), |ui| app.framework.dialogs.run(ui));
    }
    let index = app.session.active_index().expect("a document owns the profile form");
    assert!(crate::canvas::filter_preview::ensure_filter_preview(app, index, &ctx).is_some());
    assert!(app.filter_preview.is_some());
}

/// A real playing action paused at its form, then at the question, with its live preview.
fn paused_profile_question() -> (Box<PhotocraftApp>, DialogId, u64) {
    use craft::automation::actions::{Action, ActionStep};
    use photocraft_engine::actions_cmds::ActionsExt;
    let mut app = fixture(8);
    app.background_jobs = false;
    let mut action = Action::new(
        "Host-close conversion",
        vec![ActionStep::new("edit.convertToProfile", json!({"profile":"sgray"})), ActionStep::new("layer.new.layer", json!({"name":"Must not run"}))],
    );
    action.dialogs.insert(0);
    app.session.actions_mut().list.push(action).unwrap();
    let reply = crate::actions::play(&mut app, &json!({"action":"Host-close conversion"})).unwrap();
    assert!(reply["paused"].is_object());
    let source = app.framework.dialogs.get::<HostedParamDialog>().unwrap().id();
    let token = crate::actions::token_of(&app, source).unwrap();
    live_profile_preview(&mut app);
    assert_eq!(app.filter_preview.as_ref().unwrap().key.dialog, source);
    confirm(&mut app, source);
    assert!(question(&app).is_some());
    assert!(app.filter_preview.is_some());
    (app, source, token)
}

#[test]
fn a_host_closed_question_clears_its_preview_and_abandons_the_exact_action_without_conversion() {
    let (mut app, source, token) = paused_profile_question();
    let before = app.session.active().unwrap().doc.clone();
    let history = app.session.active().unwrap().history.past_len();
    let ctx = app.ctx().clone();
    let prompt = question(&app).unwrap();
    // Raw host cancellation has no PromptAnswer; dialogs::cancel would instead answer Cancel.
    assert!(app.framework.dialogs.cancel_by_id(&ctx, prompt));
    assert_eq!(crate::actions::token_of(&app, source), Some(token));
    assert!(app.filter_preview.is_some(), "cleanup is drained with the host result");
    crate::dialogs::take_results(&mut app, &ctx);
    assert!(crate::actions::token_of(&app, source).is_none());
    assert!(app.filter_preview.is_none());
    assert_eq!(*app.session.active().unwrap().doc, *before);
    assert_eq!(app.session.active().unwrap().history.past_len(), history);
    assert!(question(&app).is_none());
}

#[test]
fn host_close_preserves_a_new_opening_of_the_same_preview_dialog() {
    let (mut app, source, _) = paused_profile_question();
    let old_open = app.filter_preview.as_ref().unwrap().key.open;
    let ctx = app.ctx().clone();
    let prompt = question(&app).unwrap();
    assert!(app.framework.dialogs.cancel_by_id(&ctx, prompt));
    let newer = form(&mut app, "adobe-rgb-compat", false);
    assert_eq!(newer, source, "the command reuses its dialog id");
    live_profile_preview(&mut app);
    let new_open = app.filter_preview.as_ref().unwrap().key.open;
    assert_ne!(old_open, new_open, "ownership also needs the opening serial");
    crate::dialogs::take_results(&mut app, &ctx);
    assert!(crate::actions::token_of(&app, source).is_none());
    assert_eq!(app.filter_preview.as_ref().unwrap().key.open, new_open, "the newer preview survives old cleanup");
    assert!(app.framework.dialogs.get::<HostedParamDialog>().is_some());
}

#[test]
fn delayed_host_close_does_not_abandon_a_new_playback_at_the_same_dialog_id() {
    let (mut app, source, old_token) = paused_profile_question();
    let ctx = app.ctx().clone();
    let prompt = question(&app).unwrap();
    assert!(app.framework.dialogs.cancel_by_id(&ctx, prompt));
    crate::actions::abandoned(&mut app, old_token);
    let reply = crate::actions::play(&mut app, &json!({"action":"Host-close conversion"})).unwrap();
    assert!(reply["paused"].is_object());
    let new_token = crate::actions::token_of(&app, source).unwrap();
    assert_ne!(old_token, new_token);
    crate::dialogs::take_results(&mut app, &ctx);
    assert_eq!(crate::actions::token_of(&app, source), Some(new_token));
    assert!(app.framework.dialogs.get::<HostedParamDialog>().is_some());
    assert_eq!(app.session.active().unwrap().doc.mode, photocraft_color::ColorMode::Rgb);
    confirm(&mut app, source);
    answer(&mut app, "proceed");
    assert_eq!(app.session.active().unwrap().doc.mode, photocraft_color::ColorMode::Grayscale);
    assert!(app.session.active().unwrap().doc.layers.iter().any(|layer| layer.name == "Must not run"), "the new playback still resumes its own tail");
}

#[test]
fn an_adjustment_only_document_can_cancel_or_proceed_to_an_empty_gray_raster() {
    for kind in ADDED_GRAY_DISCARD_KINDS {
        for choice in ["cancel", "proceed"] {
            let (mut app, id) = added_kind_fixture(kind, 8);
            app.session
                .edit("sole adjustment fixture", |doc, active| {
                    let layer = doc.remove(id).unwrap();
                    doc.layers.clear();
                    doc.layers.push(layer);
                    *active = Some(id);
                    Ok(())
                })
                .unwrap();
            let before = app.session.active().unwrap().doc.clone();
            let history = app.session.active().unwrap().history.past_len();
            // Flatten is disabled on the adjustment-only document and stays off.
            let dialog = open_profile_form(&mut app, "gray-gamma-2.2");
            confirm(&mut app, dialog);
            assert!(question(&app).is_some(), "{kind}");
            assert_eq!(*app.session.active().unwrap().doc, *before);
            answer(&mut app, choice);
            assert!(question(&app).is_none());
            let st = app.session.active().unwrap();
            if choice == "cancel" {
                assert_eq!(*st.doc, *before);
                assert_eq!(st.history.past_len(), history);
            } else {
                assert_eq!(st.doc.mode, photocraft_color::ColorMode::Grayscale);
                assert_eq!(st.doc.layers.len(), 1);
                let layer = &st.doc.layers[0];
                assert!(matches!(layer.content, LayerContent::Raster(_)));
                assert!(!layer.has_background_traits());
                assert_eq!(layer.surface().unwrap().rgba(0, 0), [0.0; 4]);
                assert_eq!(st.active_layer, Some(layer.id));
                assert_eq!(st.history.past_len(), history + 1);
                app.run("edit.undo", json!({})).unwrap();
                assert_eq!(*app.session.active().unwrap().doc, *before);
            }
        }
    }
}

// Queue the real answer without draining it, as when another opening is installed before
// the result drain. The old tag remains alive in the queued PromptAnswer.
fn queue_answer(app: &mut PhotocraftApp, choice: &str) {
    let prompt = question(app).unwrap();
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, prompt, "choice", json!(choice)).unwrap();
    assert!(app.framework.dialogs.confirm_by_id(&ctx, prompt));
}

#[test]
fn delayed_cancel_and_confirmation_preserve_another_documents_preview() {
    for choice in ["cancel", "proceed", "alternate"] {
        let (mut app, _, _) = paused_profile_question();
        let original = app.session.active().unwrap().doc.clone();
        queue_answer(&mut app, choice);
        app.run("file.new", json!({"width": 4, "height": 4})).unwrap();
        let other = app.session.active().unwrap().doc.clone();
        let newer = open_profile_form(&mut app, "adobe-rgb-compat");
        live_profile_preview(&mut app);
        let key = app.filter_preview.as_ref().unwrap().key.clone();
        assert_eq!(key.doc, other.id, "the replacement preview belongs to the new document");
        let ctx = app.ctx().clone();
        crate::dialogs::take_results(&mut app, &ctx);
        let retained = &app.filter_preview.as_ref().expect("the unrelated preview survives").key;
        assert_eq!((retained.doc, retained.dialog, retained.open), (key.doc, key.dialog, key.open));
        assert_eq!(*app.session.active().unwrap().doc, *other);
        assert_eq!(app.session.documents().iter().find(|st| st.doc.id == original.id).unwrap().doc, original);
        assert!(app.framework.dialogs.get_dyn(newer).is_some());
        assert!(question(&app).is_none());
    }
}

#[test]
fn delayed_answers_do_not_dispatch_or_abandon_a_replacement_playback() {
    for choice in ["cancel", "proceed", "alternate"] {
        let (mut app, source, old_token) = paused_profile_question();
        queue_answer(&mut app, choice);
        crate::actions::abandoned(&mut app, old_token);
        let reply = crate::actions::play(&mut app, &json!({"action":"Host-close conversion"})).unwrap();
        assert!(reply["paused"].is_object());
        let new_token = crate::actions::token_of(&app, source).unwrap();
        assert_ne!(old_token, new_token);
        live_profile_preview(&mut app);
        let opening = app.filter_preview.as_ref().unwrap().key.open;
        let before = app.session.active().unwrap().doc.clone();
        let ctx = app.ctx().clone();
        crate::dialogs::take_results(&mut app, &ctx);
        assert_eq!(crate::actions::token_of(&app, source), Some(new_token));
        assert_eq!(app.filter_preview.as_ref().unwrap().key.open, opening);
        assert_eq!(*app.session.active().unwrap().doc, *before);
        assert!(app.framework.dialogs.get::<HostedParamDialog>().is_some());
        assert!(question(&app).is_none());
    }
}
