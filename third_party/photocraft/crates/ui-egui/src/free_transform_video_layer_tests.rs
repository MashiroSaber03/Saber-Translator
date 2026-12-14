//! The Video Layer conversion warning on the real Edit transform command.

use std::sync::Arc;

use craft::ui::dialog::{DialogId, StackDialog as _, StandardPrompt};
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{Layer, LayerContent, SmartSource};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::{alerts, video_transform_prompt};

fn add_video(app: &mut PhotocraftApp) {
    app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#2950b3"})).unwrap();
    assert!(active_layer(app).video.is_some());
}

fn video_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 48, "height": 32})).unwrap();
    add_video(&mut app);
    app
}

fn active_layer(app: &PhotocraftApp) -> &Layer {
    let state = app.session.active().unwrap();
    state.doc.layer(state.active_layer.unwrap()).unwrap()
}

fn invoke(app: &mut PhotocraftApp, command: &str) -> Value {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, command, json!({})).unwrap()
}

fn question(app: &PhotocraftApp) -> Option<DialogId> {
    alerts::prompt_tagged::<video_transform_prompt::VideoTransform>(app)
}

fn answer(app: &mut PhotocraftApp, choice: &str, skip: bool) {
    let ctx = app.ctx().clone();
    let id = question(app).unwrap();
    app.framework.dialogs.set_json_field(&ctx, id, "choice", json!(choice)).unwrap();
    app.framework.dialogs.set_json_field(&ctx, id, "skip", json!(skip)).unwrap();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn video_transform_prompts_with_convert_as_default_and_cancel_changes_nothing() {
    let app = video_app();
    let mut harness = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(1000.0, 700.0))
        .with_max_steps(64)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&harness.ctx, Default::default());
    let id = active_layer(harness.state()).id;
    let before = history(harness.state());

    let reply = invoke(harness.state_mut(), "edit.freeTransform");
    assert_eq!(reply["dialog"], json!(question(harness.state()).unwrap().value().to_string()));
    harness.run_steps(4);
    let title = harness.get_by_role_and_label(Role::Heading, "Free Transform").rect();
    let message = harness.get_by_label_contains("Transforming a video layer requires converting it to a smart object layer.").rect();
    assert!(message.left() > title.left() + 8.0, "the text follows the warning icon");
    let _ = harness.get_by_role_and_label(Role::Button, "Convert");
    let _ = harness.get_by_role_and_label(Role::Button, "Cancel");
    let app = harness.state_mut();
    let fields = app.framework.dialogs.get::<StandardPrompt>().and_then(|prompt| prompt.json_fields()).unwrap();
    assert_eq!(fields["choice"], json!("proceed"));
    assert_eq!(fields["skip"], json!(false));
    assert_eq!(history(app), before);
    assert!(app.ui.transform.is_none());
    answer(app, "cancel", true);
    assert_eq!(history(app), before);
    assert_eq!(active_layer(app).id, id);
    assert!(active_layer(app).video.is_some() && app.ui.transform.is_none());
    assert!(!alerts::dismissed(app, video_transform_prompt::PREF));
}

#[test]
fn canceling_the_video_transform_warning_leaves_the_moved_selection_floating() {
    let mut app = video_app();
    app.run("select.rect", json!({"x": 8, "y": 4, "width": 14, "height": 12})).unwrap();
    app.run("select.float", json!({"dx": 4, "dy": 2})).unwrap();
    let state = app.session.active().unwrap();
    let document = state.doc.clone();
    let video = state.active_layer.unwrap();
    let piece = photocraft_engine::float_cmds::floating(state).unwrap().clone();
    let before = history(&app);
    assert_eq!((piece.layer, piece.offset), (video, (4, 2)));

    let reply = invoke(&mut app, "edit.freeTransform");
    assert_eq!(reply["dialog"], json!(question(&app).unwrap().value().to_string()));
    assert!(app.ui.transform.is_none());
    answer(&mut app, "cancel", false);

    let state = app.session.active().unwrap();
    let remaining = photocraft_engine::float_cmds::floating(state).unwrap();
    assert!(Arc::ptr_eq(&state.doc, &document));
    assert!(Arc::ptr_eq(&remaining.parts, &piece.parts));
    assert_eq!((remaining.layer, remaining.offset), (video, (4, 2)));
    assert_eq!(history(&app), before);
    assert_eq!(active_layer(&app).id, video);
    assert!(active_layer(&app).video.is_some() && app.ui.transform.is_none());
}

#[test]
fn converting_a_video_starts_the_transform_and_the_warning_preference_can_be_reset() {
    let mut app = video_app();
    let before = history(&app);
    invoke(&mut app, "edit.freeTransform");
    answer(&mut app, "proceed", true);
    assert_eq!(history(&app), before + 1, "only the conversion adds a History step");
    let LayerContent::Smart(smart) = &active_layer(&app).content else { panic!("the active layer is a Smart Object") };
    let SmartSource::Embedded { file_name, bytes } = &smart.source else { panic!("the source is embedded") };
    let embedded = photocraft_engine::smart_cmds::decode_source(file_name, bytes).unwrap();
    assert!(embedded.layers.iter().any(|layer| layer.video.as_ref().is_some_and(|video| !video.is_empty())));
    assert!(app.ui.transform.is_some());

    crate::transform_tool::cancel(&mut app);
    add_video(&mut app);
    invoke(&mut app, "edit.transform.rotate");
    assert!(question(&app).is_none());
    assert!(matches!(&active_layer(&app).content, LayerContent::Smart(_)) && app.ui.transform.is_some());

    crate::transform_tool::cancel(&mut app);
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    add_video(&mut app);
    invoke(&mut app, "edit.transform.warp");
    assert!(question(&app).is_some() && app.ui.transform.is_none());
}

#[test]
fn stale_confirmation_and_headless_transform_leave_video_content_untouched() {
    let mut app = video_app();
    let video = active_layer(&app).id;
    let before = history(&app);
    assert!(app.session.execute("edit.freeTransform", json!({})).is_err());
    assert_eq!(history(&app), before);
    assert_eq!(active_layer(&app).id, video);
    assert!(active_layer(&app).video.is_some());

    invoke(&mut app, "edit.transform.scale");
    add_video(&mut app);
    let second = active_layer(&app).id;
    let before = history(&app);
    answer(&mut app, "proceed", true);
    assert_eq!(history(&app), before);
    assert!(app.session.active().unwrap().doc.layer(video).unwrap().video.is_some());
    assert_eq!(active_layer(&app).id, second);
    assert!(active_layer(&app).video.is_some() && app.ui.transform.is_none());
    assert!(!alerts::dismissed(&app, video_transform_prompt::PREF));
}

#[test]
fn pixel_layers_and_existing_smart_objects_enter_transform_without_the_video_prompt() {
    let mut app = video_app();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#bb5522"})).unwrap();
    invoke(&mut app, "edit.freeTransform");
    assert!(question(&app).is_none() && app.ui.transform.is_some());
    crate::transform_tool::cancel(&mut app);

    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let before = history(&app);
    invoke(&mut app, "edit.freeTransform");
    assert!(question(&app).is_none() && app.ui.transform.is_some());
    assert_eq!(history(&app), before);
}
