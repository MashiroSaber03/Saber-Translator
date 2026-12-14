use std::sync::Arc;

use craft::host::{PickKind, Picked, ScriptedFiles};
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::json;

use super::lens_batch_layout_tests::{field, open_in, opened, set};
use crate::{PhotocraftApp, Services};

#[test]
fn match_best_profile_disables_choose_until_unticked() {
    let (mut h, id) = opened();
    assert_eq!(field(&h, id, "matchBestProfile"), json!(true));
    assert!(h.get_by_label("Choose…").accesskit_node().is_disabled());
    set(&mut h, id, "matchBestProfile", json!(false));
    assert!(!h.get_by_label("Choose…").accesskit_node().is_disabled());
    set(&mut h, id, "profilePath", json!("profiles/automation.lcp"));
    assert!(h.query_by_label("automation.lcp").is_some());
}

#[test]
fn choosing_a_profile_shows_its_name_and_cancel_keeps_it() {
    let files = Arc::new(ScriptedFiles::held());
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Services { files: Some(files.clone()), ..Default::default() });
    let (mut h, id) = open_in(app);
    set(&mut h, id, "matchBestProfile", json!(false));
    h.get_by_label("Choose…").click();
    h.run_steps(4);
    let request = files.requests().last().unwrap().clone();
    assert_eq!(request.kind, PickKind::Open);
    assert_eq!(request.title.as_deref(), Some("Please select the lens profile (LCP) to apply."));
    assert_eq!(request.filters[0].extensions, ["lcp"]);
    files.answer(Picked::Paths(vec![std::path::PathBuf::from("profiles/synthetic.lcp")])).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
    assert_eq!(field(&h, id, "profilePath"), json!("profiles/synthetic.lcp"));
    assert!(h.query_by_label("synthetic.lcp").is_some());
    h.get_by_label("Choose…").click();
    h.run_steps(4);
    files.answer(Picked::Cancelled).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
    assert_eq!(field(&h, id, "profilePath"), json!("profiles/synthetic.lcp"));
}

#[test]
fn a_late_picker_answer_cannot_change_a_reopened_dialog() {
    let files = Arc::new(ScriptedFiles::held());
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Services { files: Some(files.clone()), ..Default::default() });
    let (mut h, id) = open_in(app);
    super::choose(h.state_mut(), id);
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, super::COMMAND, json!({})).unwrap();
    files.answer(Picked::Paths(vec![std::path::PathBuf::from("late.lcp")])).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
    assert_eq!(field(&h, id, "profilePath"), json!(""));
}

#[test]
fn automation_path_changes_clear_retained_contents_only_after_validation() {
    let (mut h, id) = opened();
    set(&mut h, id, "matchBestProfile", json!(false));
    set(&mut h, id, "profilePath", json!("old.lcp"));
    set(&mut h, id, "profileXml", json!("old profile contents"));
    let ctx = h.ctx.clone();
    assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, "profilePath", json!(42)).is_err());
    assert_eq!(field(&h, id, "profileXml"), json!("old profile contents"));
    set(&mut h, id, "profilePath", json!("new.lcp"));
    assert_eq!(field(&h, id, "profileXml"), json!(null));
    assert_eq!(field(&h, id, "profilePath"), json!("new.lcp"));
    assert!(h.query_by_label("new.lcp").is_some());
}

#[test]
fn contents_picker_still_retains_xml_after_setting_its_display_path() {
    let files = Arc::new(ScriptedFiles::held());
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Services { files: Some(files.clone()), ..Default::default() });
    let (mut h, id) = open_in(app);
    set(&mut h, id, "matchBestProfile", json!(false));
    h.get_by_label("Choose…").click();
    h.run_steps(4);
    files.answer(Picked::Contents(vec![("selected.lcp".into(), b"synthetic profile contents".to_vec())])).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
    assert_eq!(field(&h, id, "profilePath"), json!("selected.lcp"));
    assert_eq!(field(&h, id, "profileXml"), json!("synthetic profile contents"));
}
