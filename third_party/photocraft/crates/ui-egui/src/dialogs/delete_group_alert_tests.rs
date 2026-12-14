use super::*;
use egui_kittest::kittest::Queryable;

/// A document with Background, then the group "Folder" holding Low (bottom) and High (top), the
/// group active and selected alone; also returns the ids of Background, Folder, Low and High.
fn grouped() -> (photocraft_engine::Session, [LayerId; 4]) {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width":8,"height":8})).unwrap();
    let background = s.active().unwrap().active_layer.unwrap();
    let low = LayerId(s.execute("layer.new.layer", json!({"name":"Low"})).unwrap()["layer"].as_u64().unwrap());
    let high = LayerId(s.execute("layer.new.layer", json!({"name":"High"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": low.0, "mode": "add"})).unwrap();
    let folder = LayerId(s.execute("layer.groupLayers", json!({"name":"Folder"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": folder.0})).unwrap();
    (s, [background, folder, low, high])
}

fn app_with(session: photocraft_engine::Session) -> Box<PhotocraftApp> {
    PhotocraftApp::new(session, crate::Services::default())
}

fn pending(app: &PhotocraftApp) -> craft::ui::dialog::DialogId {
    alerts::prompt_tagged::<PendingGroupDelete>(app).expect("the group question is open")
}

fn past(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn exists(app: &PhotocraftApp, id: LayerId) -> bool {
    app.session.active().unwrap().doc.layer(id).is_some()
}

#[test]
fn group_and_contents_is_the_default_and_deletes_everything_in_one_step() {
    let (s, [background, folder, low, high]) = grouped();
    let mut app = app_with(s);
    let ctx = app.ctx().clone();
    let before = past(&app);
    app.run(COMMAND, json!({})).unwrap();
    let id = pending(&app);
    assert!(exists(&app, folder), "nothing is deleted while the question is open");
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(!exists(&app, folder) && !exists(&app, low) && !exists(&app, high));
    let state = app.session.active().unwrap();
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("Delete Group"));
    assert_eq!(state.active_layer, Some(background), "the row below becomes active");
}

#[test]
fn group_only_keeps_the_layers_in_the_groups_place_with_the_top_one_active() {
    let (s, [background, folder, low, high]) = grouped();
    let mut app = app_with(s);
    let ctx = app.ctx().clone();
    let before = past(&app);
    app.run(COMMAND, json!({})).unwrap();
    let id = pending(&app);
    app.framework.dialogs.set_json_field(&ctx, id, "choice", json!("alternate")).unwrap();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    let state = app.session.active().unwrap();
    assert!(state.doc.layer(folder).is_none());
    let top_level: Vec<LayerId> = state.doc.layers.iter().map(|l| l.id).collect();
    assert_eq!(top_level, vec![background, low, high], "the layers keep their order where the group was");
    assert_eq!(state.active_layer, Some(high));
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("Delete Group"));
}

#[test]
fn cancel_deletes_nothing() {
    let (s, [_, folder, low, high]) = grouped();
    let mut app = app_with(s);
    let ctx = app.ctx().clone();
    let before = past(&app);
    app.run(COMMAND, json!({})).unwrap();
    let id = pending(&app);
    crate::dialogs::cancel(&mut app, &ctx, id).unwrap();
    assert!(exists(&app, folder) && exists(&app, low) && exists(&app, high));
    assert_eq!(past(&app), before);
    assert!(app.framework.dialogs.is_empty());
}

#[test]
fn an_empty_group_and_a_plain_layer_are_deleted_without_asking() {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width":8,"height":8})).unwrap();
    let ink = LayerId(s.execute("layer.new.layer", json!({"name":"Ink"})).unwrap()["layer"].as_u64().unwrap());
    let empty = LayerId(s.execute("layer.new.group", json!({"name":"Empty"})).unwrap()["layer"].as_u64().unwrap());
    let mut app = app_with(s);
    app.run(COMMAND, json!({"layer": empty.0})).unwrap();
    assert!(app.framework.dialogs.is_empty());
    assert!(!exists(&app, empty));
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Delete Group"));
    app.run(COMMAND, json!({"layer": ink.0})).unwrap();
    assert!(app.framework.dialogs.is_empty());
    assert!(!exists(&app, ink));
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Delete Layer"));
}

#[test]
fn scripted_deletes_never_ask_and_group_only_is_a_param() {
    let (s, [background, folder, low, high]) = grouped();
    let mut app = app_with(s);
    app.automation_input = true;
    app.run(COMMAND, json!({"layer": folder.0, "groupOnly": true})).unwrap();
    assert!(app.framework.dialogs.is_empty());
    let top_level: Vec<LayerId> = app.session.active().unwrap().doc.layers.iter().map(|l| l.id).collect();
    assert_eq!(top_level, vec![background, low, high]);
    let refused = app.run(COMMAND, json!({"layer": low.0, "groupOnly": true}));
    assert!(refused.is_err() && exists(&app, low), "Group Only on a layer that is not a group is refused, not run");

    let (s, [_, folder, low, _]) = grouped();
    let mut app = app_with(s);
    app.automation_input = true;
    app.run(COMMAND, json!({})).unwrap();
    assert!(app.framework.dialogs.is_empty());
    assert!(!exists(&app, folder) && !exists(&app, low), "without the param the group goes with its contents");
}

#[test]
fn the_panels_delete_button_asks_about_a_group() {
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), grouped().0, crate::Services::default())
    });
    h.run_steps(4);
    let folder = h.state().session.active().unwrap().active_layer.unwrap();
    h.get_by_label("Delete layer").click();
    h.run_steps(4);
    pending(h.state());
    assert!(h.state().session.active().unwrap().doc.layer(folder).is_some());
    h.get_by_label("Group Only").click();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.is_empty(), "answering closes the question");
    let state = h.state().session.active().unwrap();
    assert!(state.doc.layer(folder).is_none());
    assert_eq!(state.doc.layers.len(), 3, "the group's two layers stay beside the Background");
}

#[test]
fn a_layer_named_in_the_params_is_the_one_asked_about_or_deleted() {
    let (s, [_, folder, low, high]) = grouped();
    let mut app = app_with(s);
    app.run(COMMAND, json!({"layer": "Low"})).unwrap();
    assert!(app.framework.dialogs.is_empty(), "a named plain layer is not the selected group");
    assert!(!exists(&app, low) && exists(&app, folder) && exists(&app, high));

    let (s, [_, folder, low, _]) = grouped();
    let mut app = app_with(s);
    app.run(COMMAND, json!({"layer": low.0})).unwrap();
    app.run(COMMAND, json!({"layer": {"name": "Folder"}})).unwrap();
    let ctx = app.ctx().clone();
    let id = pending(&app);
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(!exists(&app, folder), "the question asks about the group the name resolves to");
}
