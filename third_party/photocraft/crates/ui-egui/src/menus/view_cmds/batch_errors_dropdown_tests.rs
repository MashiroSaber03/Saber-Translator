//! #13666: Batch's Errors choice controls its picker/policy and completed runs report log failures.
use std::sync::Arc;
use std::time::{Duration, Instant};

use craft::automation::actions::{Action, ActionStep};
use craft::automation::ui::actions::ActionSelection;
use craft::host::{FileFilter, PickKind, Picked, ScriptedFiles};
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use photocraft_engine::actions_cmds::ActionsExt;
use serde_json::{Value, json};

use crate::PhotocraftApp;

const BATCH: &str = "file.automate.batch";
type H = Harness<'static, Box<PhotocraftApp>>;

fn app(files: Option<Arc<ScriptedFiles>>) -> Box<PhotocraftApp> {
    let files = files.map(|files| -> Arc<dyn craft::host::Files> { files });
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services { files, ..Default::default() });
    app.run("file.new", json!({"width": 2, "height": 1})).unwrap();
    app.session.actions_mut().list.push(Action::new("Invert", vec![ActionStep::new("image.adjustments.invert", json!({}))])).unwrap();
    app.ui.actions.panel.selected = Some(ActionSelection::Action(0));
    app
}

fn harness(files: Option<Arc<ScriptedFiles>>) -> H {
    let app = app(files);
    let h = Harness::builder()
        .with_size(egui::vec2(1200.0, 900.0))
        .with_max_steps(64)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h
}

fn open(h: &mut H) -> DialogId {
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, BATCH, json!({})).unwrap();
    let wanted = reply["dialog"].as_str().unwrap();
    let id = h.state().framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|id| id.value().to_string() == wanted).unwrap();
    h.run_steps(4);
    id
}

fn set(h: &mut H, id: DialogId, key: &str, value: Value) {
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).unwrap();
    h.run_steps(2);
}

fn params(h: &H, id: DialogId) -> Value {
    crate::filter_dialog::command_params(BATCH, h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields())
}

fn alerts(app: &PhotocraftApp) -> Vec<Value> {
    app.framework.dialogs.open_dialogs().into_iter().filter(|d| d.key.as_deref() == Some("alert")).filter_map(|d| d.fields).collect()
}

fn source(notes: bool) -> (tempfile::TempDir, String, String) {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("in");
    std::fs::create_dir(&input).unwrap();
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 2, "height": 1})).unwrap();
    s.execute("file.saveACopy", json!({"path": input.join("a.png").to_string_lossy()})).unwrap();
    if notes {
        std::fs::write(input.join("notes.txt"), b"not an image").unwrap();
    }
    let output = temp.path().join("out").to_string_lossy().into_owned();
    (temp, input.to_string_lossy().into_owned(), output)
}

fn log_text(path: &std::path::Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.get(..2), Some(&[0xfe, 0xff][..]));
    let (words, remainder) = bytes[2..].as_chunks::<2>();
    assert!(remainder.is_empty());
    String::from_utf16(&words.iter().map(|word| u16::from_be_bytes(*word)).collect::<Vec<_>>()).unwrap()
}

fn path_is_elided(h: &H, path: &str) -> bool {
    fn find(shape: &egui::Shape, path: &str) -> bool {
        match shape {
            egui::Shape::Text(shape) => {
                let shown = shape.galley.text();
                // Middle elision paints a new shortened galley; its original text stays in the access/tooltip record.
                shown.split_once('…').is_some_and(|(head, tail)| {
                    !head.is_empty() && !tail.is_empty() && path.starts_with(head) && path.ends_with(tail) && shown.len() < path.len()
                })
            }
            egui::Shape::Vec(shapes) => shapes.iter().any(|shape| find(shape, path)),
            egui::Shape::PaintChunk(shapes) => shapes.iter().any(|shape| find(&shape.shape, path)),
            _ => false,
        }
    }
    h.output().shapes.iter().any(|shape| find(&shape.shape, path))
}

#[test]
fn errors_dropdown_defaults_to_stop_and_lists_stop_before_log_with_a_disabled_save_button() {
    let mut h = harness(None);
    let id = open(&mut h);
    assert_eq!(params(&h, id)["stopOnError"], true);
    assert_eq!(params(&h, id)["includeNonImages"], false);
    assert!(params(&h, id).get("errorLog").is_none());
    assert!(h.get_by_role_and_label(Role::Button, "Save As…").accesskit_node().is_disabled());
    h.query_all_by_role(Role::ComboBox).find(|n| n.value().as_deref() == Some("Stop for Errors")).unwrap().click();
    h.run_steps(3);
    let choices = ["Stop for Errors", "Log Errors to File"].map(|label| h.get_by_label(label).rect());
    assert!(choices[0].top() < choices[1].top());
}

#[test]
fn logging_enables_the_txt_picker_and_preserves_the_chosen_path_until_stop_is_sent() {
    let files = Arc::new(ScriptedFiles::held());
    let mut h = harness(Some(files.clone()));
    let id = open(&mut h);
    set(&mut h, id, super::BATCH_ERRORS, json!("log"));
    assert!(!h.get_by_role_and_label(Role::Button, "Save As…").accesskit_node().is_disabled());
    h.get_by_role_and_label(Role::Button, "Save As…").click();
    h.run_steps(3);
    let request = files.requests().pop().unwrap();
    assert_eq!(request.kind, PickKind::Save);
    assert_eq!(request.file_name.as_deref(), Some("Untitled.txt"));
    assert_eq!(request.filters, [FileFilter::new("Log (*.TXT)", &["txt"])]);
    assert!(request.directory.is_none(), "an empty path keeps the current picker start-folder policy");
    let chosen = std::path::PathBuf::from("very-long-folder".repeat(12)).join("batch-errors.txt");
    files.answer(Picked::Paths(vec![chosen.clone()])).unwrap();
    h.run_steps(4);
    let sent = params(&h, id);
    assert_eq!(sent["errorLog"], chosen.to_string_lossy().as_ref());
    assert!(path_is_elided(&h, chosen.to_string_lossy().as_ref()), "the displayed long path is elided without changing the chosen path");
    assert_eq!(sent["stopOnError"], false);
    assert_eq!(sent["includeNonImages"], true);
    set(&mut h, id, super::BATCH_ERRORS, json!("stop"));
    assert!(h.get_by_role_and_label(Role::Button, "Save As…").accesskit_node().is_disabled());
    assert!(params(&h, id).get("errorLog").is_none(), "a stale path cannot write a log under Stop");
    set(&mut h, id, super::BATCH_ERRORS, json!("log"));
    assert_eq!(params(&h, id)["errorLog"], chosen.to_string_lossy().as_ref(), "switching modes does not discard the chosen path");
}

#[test]
fn malformed_automation_values_are_refused_without_replacing_valid_policy_or_path() {
    let mut h = harness(None);
    let id = open(&mut h);
    let before = params(&h, id);
    let ctx = h.ctx.clone();
    for (key, value) in [(super::BATCH_ERRORS, json!("unknown")), (super::BATCH_ERRORS, json!(true)), ("errorLog", json!([]))] {
        assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).is_err());
        assert_eq!(params(&h, id), before);
    }
}

#[test]
fn picker_actions_recheck_the_live_logging_choice_and_ignore_closed_dialogs() {
    let files = Arc::new(ScriptedFiles::new());
    let mut h = harness(Some(files.clone()));
    let id = open(&mut h);
    let ctx = h.ctx.clone();
    super::batch_error_action(h.state_mut(), &ctx, id, super::BATCH_LOG_PICK);
    assert!(files.requests().is_empty(), "a queued action cannot bypass Stop's disabled button");
    set(&mut h, id, super::BATCH_ERRORS, json!("log"));
    super::batch_error_action(h.state_mut(), &ctx, id, "unrelated");
    assert!(files.requests().is_empty());
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    super::batch_error_action(h.state_mut(), &ctx, id, super::BATCH_LOG_PICK);
    assert!(files.requests().is_empty(), "closing the form retires its picker action");
}

#[test]
fn form_translation_overrides_stale_engine_flags_without_changing_script_params() {
    for (choice, stop, include) in [("stop", true, false), ("log", false, true)] {
        let mut fields = craft::ui::patterns::form_dialogs::DialogFields::new();
        fields.set(super::BATCH_ERRORS, choice);
        fields.set("stopOnError", !stop);
        fields.set("includeNonImages", !include);
        fields.set("errorLog", "selected.txt");
        let sent = crate::filter_dialog::command_params(BATCH, &fields);
        assert_eq!(sent["stopOnError"], stop);
        assert_eq!(sent["includeNonImages"], include);
        assert_eq!(sent.get("errorLog"), (choice == "log").then_some(&json!("selected.txt")));
        assert!(sent.get(super::BATCH_ERRORS).is_none());
    }
}

#[test]
fn logged_dialog_run_tries_non_images_and_ends_with_a_dismissible_summary() {
    let (temp, input, output) = source(true);
    let log = temp.path().join("errors.txt");
    let mut h = harness(None);
    let id = open(&mut h);
    for (key, value) in [("input", json!(input)), ("output", json!(output)), (super::BATCH_ERRORS, json!("log")), ("errorLog", json!(log.to_string_lossy()))] {
        set(&mut h, id, key, value);
    }
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert!(std::path::Path::new(&output).join("a.png").exists());
    assert!(log_text(&log).contains("notes.txt"));
    assert_eq!(alerts(h.state())[0]["message"], "Batch finished with errors.");
    assert!(h.state().ui.status_error);
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(3);
    assert!(alerts(h.state()).is_empty());
}

#[test]
fn stop_skips_non_images_and_never_writes_the_stale_log_path() {
    let (temp, input, output) = source(true);
    let log = temp.path().join("stale.txt");
    let mut h = harness(None);
    let id = open(&mut h);
    for (key, value) in [("input", json!(input)), ("output", json!(output)), ("errorLog", json!(log.to_string_lossy()))] {
        set(&mut h, id, key, value);
    }
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert!(std::path::Path::new(&output).join("a.png").exists());
    assert!(!log.exists());
    assert!(alerts(h.state()).is_empty());
}

#[test]
fn inline_scripts_get_the_summary_but_successful_logs_stay_quiet_and_script_defaults_are_unchanged() {
    for notes in [true, false] {
        let (temp, input, output) = source(notes);
        let log = temp.path().join("errors.txt");
        let mut app = app(None);
        let result =
            app.run(BATCH, json!({"input": input, "output": output, "action": "Invert", "errorLog": log.to_string_lossy(), "includeNonImages": true})).unwrap();
        assert_eq!(result["errors"].as_array().unwrap().len(), usize::from(notes));
        assert_eq!(alerts(&app).len(), usize::from(notes));
    }
    let (_temp, input, output) = source(true);
    let mut app = app(None);
    let result = app.run(BATCH, json!({"input": input, "output": output, "action": "Invert"})).unwrap();
    assert!(result["errors"].as_array().unwrap().is_empty(), "scripts still skip non-images unless explicitly included");
    assert!(alerts(&app).is_empty());
}

#[test]
fn an_error_log_write_failure_is_not_reported_as_an_all_good_run() {
    let (temp, input, output) = source(false);
    let mut app = app(None);
    let result = app.run(BATCH, json!({"input": input, "output": output, "action": "Invert", "errorLog": temp.path().to_string_lossy()})).unwrap();
    assert!(result["errors"].as_array().unwrap().is_empty());
    assert!(result["errorLogError"].is_string());
    assert!(app.ui.status_error);
    assert_eq!(alerts(&app)[0]["message"], "Batch finished, but the error log could not be saved.");
}

#[test]
fn a_background_logged_run_reports_the_summary_when_it_finishes() {
    let (temp, input, output) = source(true);
    let mut app = app(None);
    app.background_jobs = true;
    let started = app.run(BATCH, json!({"input": input, "output": output, "action": "Invert", "includeNonImages": true, "errorLog": temp.path().join("errors.txt").to_string_lossy()})).unwrap();
    assert_eq!(started["pending"], true);
    assert!(alerts(&app).is_empty());
    let ctx = app.ctx().clone();
    let deadline = Instant::now() + Duration::from_secs(10);
    while alerts(&app).is_empty() && Instant::now() < deadline {
        crate::jobs_ui::tick(&mut app, &ctx);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(alerts(&app)[0]["message"], "Batch finished with errors.");
    assert!(app.ui.status_error);
}

/// The actual recorded-editor seed, shared by playback step dialogs and Record Again.
fn recorded_editor(h: &mut H, values: &Value) -> DialogId {
    let id = crate::actions::open_recorded_editor(h.state_mut(), BATCH, values).unwrap();
    h.run_steps(4);
    id
}

#[test]
fn recorded_batch_logging_fields_survive_unchanged_editor_confirmation() {
    for policy in [
        json!({"stopOnError":false,"includeNonImages":true,"errorLog":"recorded.txt"}),
        json!({"stopOnError":false,"includeNonImages":false,"errorLog":"recorded.txt"}),
        json!({"stopOnError":true,"includeNonImages":true,"errorLog":"recorded.txt"}),
        json!({"stopOnError":true,"includeNonImages":false,"errorLog":"recorded.txt"}),
        json!({}),
        json!({"stopOnError":null,"includeNonImages":null,"errorLog":null}),
        json!({"stopOnError":true}),
        json!({"errorLog":""}),
    ] {
        let mut h = harness(None);
        let mut values = policy.clone();
        values["action"] = json!("Invert");
        let id = recorded_editor(&mut h, &values);
        let expected = if policy["stopOnError"] == true { "stop" } else { "log" };
        assert_eq!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().text(super::BATCH_ERRORS), Some(expected));
        let sent = params(&h, id);
        for key in ["stopOnError", "includeNonImages", "errorLog"] {
            assert_eq!(sent.get(key), policy.get(key), "unchanged {key}: {policy}");
        }
        assert!(sent.get(super::BATCH_RECORDED_ERRORS).is_none());
        let ctx = h.ctx.clone();
        crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
        let fresh = open(&mut h);
        assert_eq!(params(&h, fresh)["stopOnError"], true, "fresh interactive default stays Stop");
        assert_eq!(params(&h, fresh)["includeNonImages"], false);
        assert!(params(&h, fresh).get("errorLog").is_none());
    }
}

#[test]
fn changing_recorded_errors_selects_the_interactive_policy_and_path_edits_keep_other_flags() {
    let mut h = harness(None);
    let id = recorded_editor(&mut h, &json!({"action":"Invert","stopOnError":false,"includeNonImages":false,"errorLog":"old.txt"}));
    set(&mut h, id, "errorLog", json!("new.txt"));
    let sent = params(&h, id);
    assert_eq!(sent["stopOnError"], false);
    assert_eq!(sent["includeNonImages"], false);
    assert_eq!(sent["errorLog"], "new.txt");
    set(&mut h, id, super::BATCH_ERRORS, json!("stop"));
    let sent = params(&h, id);
    assert_eq!(sent["stopOnError"], true);
    assert_eq!(sent["includeNonImages"], false);
    assert!(sent.get("errorLog").is_none());
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    let id = recorded_editor(&mut h, &json!({"action":"Invert","stopOnError":true,"includeNonImages":false,"errorLog":"old.txt"}));
    set(&mut h, id, super::BATCH_ERRORS, json!("log"));
    let sent = params(&h, id);
    assert_eq!(sent["stopOnError"], false);
    assert_eq!(sent["includeNonImages"], true);
    assert_eq!(sent["errorLog"], "old.txt");
}

#[test]
fn record_again_of_a_logging_batch_keeps_all_three_stored_fields_without_an_errors_edit() {
    use craft::automation::ui::actions::ActionsPanelCommands;
    use craft::ui::runtime::commands::CommandRef;
    let (temp, input, output) = source(true);
    let log = temp.path().join("recorded-errors.txt");
    let stored = json!({"input":input,"output":output,"action":"Invert","format":"png","stopOnError":false,"includeNonImages":true,"errorLog":log});
    let mut h = harness(None);
    h.state_mut().background_jobs = false;
    h.state_mut().session.actions_mut().list.push(Action::new("Batch owner", vec![ActionStep::new(BATCH, stored.clone())])).unwrap();
    h.state_mut().ui.actions.panel.selected = Some(ActionSelection::Step(1, 0));
    let ctx = h.ctx.clone();
    assert!(crate::actions::menu::run_fired(h.state_mut(), &ctx, &CommandRef::from(ActionsPanelCommands::RecordAgain)));
    h.run_steps(4);
    let id = h.state().framework.dialogs.stack().top().expect("the real Record Again editor");
    assert_eq!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().text(super::BATCH_ERRORS), Some("log"));
    assert!(!h.get_by_role_and_label(Role::Button, "Save As\u{2026}").accesskit_node().is_disabled());
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    let recorded = &h.state().session.actions().list.action(1).unwrap().steps[0].params;
    for key in ["stopOnError", "includeNonImages", "errorLog"] {
        assert_eq!(recorded.get(key), stored.get(key), "stored {key}");
    }
    assert!(std::path::Path::new(&output).join("a.png").exists());
    assert!(log.exists());
    assert!(log_text(&log).contains("notes.txt"));
}

#[test]
fn a_recorded_batch_keeps_the_settings_its_form_has_no_row_for() {
    let mut h = harness(None);
    let stored = json!({
        "action": "Invert", "input": "in", "destination": "saveAndClose", "overrideOpen": true, "suppressWarnings": false,
        "suppressOpenOptions": true, "flatOutput": true, "overrideSaveAs": false,
        "namingComponents": [{"component": "serial1"}, {"text": "-x"}], "stopOnError": true, "includeNonImages": true,
    });
    let id = recorded_editor(&mut h, &stored);
    let sent = params(&h, id);
    for key in ["destination", "overrideOpen", "suppressWarnings", "suppressOpenOptions", "flatOutput", "overrideSaveAs", "namingComponents"] {
        assert_eq!(sent.get(key), stored.get(key), "recorded {key}");
    }
    assert!(sent.get("output").is_none(), "Save and Close takes no output folder");
}

#[test]
fn a_recorded_batch_opens_when_no_action_is_selected() {
    let mut h = harness(None);
    h.state_mut().session.actions_mut().list = Default::default();
    h.state_mut().ui.actions.panel.selected = None;
    let id = recorded_editor(&mut h, &json!({"action": "Gone", "input": "in", "output": "out", "overrideOpen": true}));
    let sent = params(&h, id);
    assert_eq!(sent["action"], "Gone");
    assert_eq!(sent["overrideOpen"], true);
}

#[test]
fn record_again_keeps_an_unloaded_set_instead_of_running_an_ungrouped_namesake() {
    use craft::automation::ui::actions::ActionsPanelCommands;
    use craft::ui::runtime::commands::CommandRef;
    let (_temp, input, output) = source(false);
    let stored = json!({"input":input,"output":output,"action":"Invert","set":"Unloaded","format":"png","stopOnError":true});
    let mut h = harness(None);
    h.state_mut().background_jobs = false;
    h.state_mut().session.actions_mut().list.push(Action::new("Batch owner", vec![ActionStep::new(BATCH, stored.clone())])).unwrap();
    h.state_mut().ui.actions.panel.selected = Some(ActionSelection::Step(1, 0));
    let ctx = h.ctx.clone();
    assert!(crate::actions::menu::run_fired(h.state_mut(), &ctx, &CommandRef::from(ActionsPanelCommands::RecordAgain)));
    h.run_steps(4);
    let id = h.state().framework.dialogs.stack().top().expect("the actual Record Again editor");
    assert_eq!(params(&h, id)["set"], stored["set"], "the absent Set row must carry its recorded value");
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert!(h.state().ui.status_error);
    assert!(h.state().ui.status.contains("no action named `Invert` in set `Unloaded`"), "{}", h.state().ui.status);
    assert_eq!(h.state().session.actions().list.action(1).unwrap().steps[0].params, stored);
    assert!(!std::path::Path::new(&output).join("a.png").exists(), "the ungrouped Invert must not run");
}

#[test]
fn a_present_set_row_owns_recorded_values_and_its_edited_confirmation() {
    let (_temp, input, output) = source(false);
    let mut h = harness(None);
    for (name, action) in [("Loaded", "Loaded Invert"), ("Other", "Other Invert")] {
        let mut grouped = Action::new(action, vec![ActionStep::new("image.adjustments.invert", json!({}))]);
        grouped.set = Some(name.into());
        h.state_mut().session.actions_mut().list.push(grouped).unwrap();
    }
    h.state_mut().background_jobs = false;
    let id = recorded_editor(&mut h, &json!({"input":input,"output":output,"action":"Loaded Invert","set":"Loaded","format":"png","stopOnError":true}));
    assert_eq!(params(&h, id)["set"], "Loaded");
    // The visible dropdown still validates its own choices rather than becoming a raw carried field.
    let ctx = h.ctx.clone();
    assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, "set", json!("Unloaded")).is_err());
    set(&mut h, id, "set", json!("Other"));
    set(&mut h, id, "action", json!("Other Invert"));
    assert_eq!(params(&h, id)["set"], "Other");
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert!(std::path::Path::new(&output).join("a.png").exists());
}

#[test]
fn record_again_represents_an_unloaded_set_alongside_loaded_sets_until_intentionally_changed() {
    use craft::automation::ui::actions::ActionsPanelCommands;
    use craft::ui::runtime::commands::CommandRef;
    for change in [false, true] {
        let (_temp, input, output) = source(false);
        let stored = json!({"input":input,"output":output,"action":"Invert","set":"Unloaded","format":"png","stopOnError":true});
        let mut h = harness(None);
        h.state_mut().background_jobs = false;
        let mut grouped = Action::new("Grouped Invert", vec![ActionStep::new("image.adjustments.invert", json!({}))]);
        grouped.set = Some("Loaded".into());
        h.state_mut().session.actions_mut().list.push(grouped).unwrap();
        h.state_mut().session.actions_mut().list.push(Action::new("Batch owner", vec![ActionStep::new(BATCH, stored.clone())])).unwrap();
        h.state_mut().ui.actions.panel.selected = Some(ActionSelection::Step(2, 0));
        let ctx = h.ctx.clone();
        assert!(crate::actions::menu::run_fired(h.state_mut(), &ctx, &CommandRef::from(ActionsPanelCommands::RecordAgain)));
        h.run_steps(4);
        let id = h.state().framework.dialogs.stack().top().expect("the actual Record Again editor");
        assert_eq!(params(&h, id)["set"], stored["set"], "the present row must retain the unloaded original set");
        assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, "set", json!("Injected")).is_err());
        assert_eq!(params(&h, id)["set"], stored["set"]);
        if change {
            set(&mut h, id, "set", json!("Loaded"));
            set(&mut h, id, "action", json!("Grouped Invert"));
        }
        crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
        h.run_steps(4);
        let step = &h.state().session.actions().list.action(2).unwrap().steps[0].params;
        if change {
            assert_eq!(step["set"], "Loaded");
            assert_eq!(step["action"], "Grouped Invert");
            assert!(std::path::Path::new(&output).join("a.png").exists());
        } else {
            assert!(h.state().ui.status_error);
            assert!(h.state().ui.status.contains("no action named `Invert` in set `Unloaded`"), "{}", h.state().ui.status);
            assert_eq!(step, &stored);
            assert!(!std::path::Path::new(&output).join("a.png").exists());
        }
    }
}
