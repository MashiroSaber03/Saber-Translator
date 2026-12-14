use super::*;

#[test]
fn ordinary_lens_correction_default_fields_confirm_without_automation_profile_inputs() {
    let mut app = new_app();
    app.run("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    let command = photocraft_engine::lens_cmds::LENS;
    let id = open(&mut app, command).unwrap();
    passes(&mut app, 2);
    let values = command_params(command, &fields_of(&app, id));
    for key in ["profilePath", "profileXml", "matchBestProfile"] {
        assert!(values.get(key).is_none(), "ordinary Filter must not invent a value for {key}: {values}");
    }
    assert_eq!(values["profile"], json!("none"));
    assert_eq!(values["scale"].as_f64(), Some(100.0));
    for key in ["correctDistortion", "correctVignette", "correctCA"] {
        assert_eq!(values[key], json!(true));
    }
    let before = app.session.journal.len();
    let steps = history(&app);
    assert!(ok(&mut app, id), "default OK must close the generated form");
    assert!(app.session.journal[before..].iter().any(|(id, _)| id == command), "the real command must run: {}", app.ui.status);
    assert!(!app.file_dialog_open(), "ordinary Filter needs no profile picker");
    assert_eq!(history(&app), steps + 1);
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Lens Correction"));
}

#[test]
fn ordinary_lens_correction_manual_edits_still_apply_in_one_history_state() {
    let mut app = new_app();
    app.run("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    let before = history(&app);
    let id = open(&mut app, photocraft_engine::lens_cmds::LENS).unwrap();
    passes(&mut app, 2);
    set(&mut app, id, "distortion", json!(25));
    assert!(ok(&mut app, id), "a manual correction must still be accepted");
    assert_eq!(history(&app), before + 1);
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Lens Correction"));
}
