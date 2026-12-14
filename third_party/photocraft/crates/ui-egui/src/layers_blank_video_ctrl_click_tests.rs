use craft::keymap::Mods;
use craft::layers::ui::panel::LayersEvent;
use craft::layers::ui::tree::LayerPart;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use super::apply_layers_events;
use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};
use crate::dialogs::{alerts, testing};

fn with_layer(command: &str) -> (Box<PhotocraftApp>, LayerId) {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 24, "height": 16})).unwrap();
    let layer = session.execute(command, json!({})).unwrap()["layer"].as_u64().unwrap();
    let mut app = PhotocraftApp::new(session, crate::Services::default());
    app.background_jobs = false;
    app.sync_views();
    (app, LayerId(layer))
}

fn ctrl_click(app: &mut PhotocraftApp, layer: LayerId) {
    let ctx = app.ctx().clone();
    let event = LayersEvent::thumb_click(layer, LayerPart::Pixels, Mods { ctrl: true, ..Mods::default() });
    apply_layers_events(app, &ctx, vec![event]);
}

#[test]
fn blank_video_thumbnail_warns_and_keeps_load_selection_history() {
    let (mut app, layer) = with_layer("layer.videoLayers.newBlankVideoLayer");
    ctrl_click(&mut app, layer);
    let id = alerts::prompt_tagged::<alerts::AlertOnce>(&app).expect("blank video warning");
    testing::confirm(&mut app, id).unwrap();
    let state = app.session.active().unwrap();
    assert_eq!(state.history.undo_label(), Some("Load Selection"));
    assert!(state.doc.selection.is_none());

    let (request, _reply) = ControlRequest::new(
        "engine.execute",
        json!({"command": "select.loadSelection", "params": {"channel": "transparency", "layer": layer.0, "operation": "replace"}}),
    );
    let ctx = app.ctx().clone();
    let Reply::Done(response) = crate::control::handle(&mut app, &ctx, &request) else { panic!("selection must complete synchronously") };
    assert_eq!(response["ok"], true);
    assert_eq!(response["result"]["selected"], false);
}

#[test]
fn filled_video_and_empty_pixel_thumbnails_keep_their_existing_behavior() {
    let (mut video, layer) = with_layer("layer.videoLayers.newBlankVideoLayer");
    video.run("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
    ctrl_click(&mut video, layer);
    assert!(video.session.active().unwrap().doc.selection.is_some());
    assert!(alerts::prompt_tagged::<alerts::AlertOnce>(&video).is_none());

    let (mut pixel, layer) = with_layer("layer.new.layer");
    ctrl_click(&mut pixel, layer);
    assert!(pixel.session.active().unwrap().doc.selection.is_none());
    assert!(alerts::prompt_tagged::<alerts::AlertOnce>(&pixel).is_none());
}
