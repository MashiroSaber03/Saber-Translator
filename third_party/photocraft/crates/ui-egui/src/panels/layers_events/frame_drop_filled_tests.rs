//! #17321: a pixel layer row dropped onto a frame that already has content leaves the frame, its
//! content and the dragged layer as they were, with no history step; `layer.frame.setContent`
//! replaces that content only when the caller passes `replace: true`. A smart object (not measured
//! in the issue) still replaces it from the panel, as before.

use craft::behavior::{EditEvent, Mixed};
use craft::layers::ui::panel::{LayerDrop, LayerMove, LayerPosition, LayersEvent};
use photocraft_doc::{Layer, LayerId};
use photocraft_engine::Session;
use serde_json::json;

use super::apply_layers_events;
use crate::PhotocraftApp;

/// A 64×64 document with the pixel layers "Old" and "New" (both painted) and a frame holding
/// "Old": the app and the ids of the frame, Old and New.
fn filled_frame() -> (Box<PhotocraftApp>, u64, u64, u64) {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
    let painted = |s: &mut Session, name: &str, x: u32| {
        let id = s.execute("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap();
        s.execute("select.rect", json!({"x": x, "y": 0, "width": 20, "height": 20})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        id
    };
    let old = painted(&mut s, "Old", 0);
    let new = painted(&mut s, "New", 30);
    let frame = s.execute("layer.new.frame", json!({"x": 4, "y": 4, "width": 40, "height": 30})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.frame.setContent", json!({"layer": frame, "content": old})).unwrap();
    let mut app = PhotocraftApp::new(s, crate::Services::default());
    app.background_jobs = false;
    app.sync_views();
    (app, frame, old, new)
}

fn layer(app: &PhotocraftApp, id: u64) -> Option<Layer> {
    app.session.active().unwrap().doc.layer(LayerId(id)).cloned()
}

fn content_ids(app: &PhotocraftApp, frame: u64) -> Vec<LayerId> {
    layer(app, frame).and_then(|l| l.children().map(|c| c.iter().map(|c| c.id).collect())).unwrap_or_default()
}

fn history(app: &PhotocraftApp) -> Vec<String> {
    app.session.active().unwrap().history.entries()
}

/// A Layers panel drop of row `id` into the frame row `frame`.
fn drop_into(app: &mut PhotocraftApp, frame: u64, id: u64) {
    let mv = LayerMove::new(vec![LayerId(id)], LayerId(frame), LayerPosition::Into, false);
    let ctx = app.ctx().clone();
    apply_layers_events(app, &ctx, vec![LayersEvent::Drop(EditEvent::set(Mixed::Mixed, LayerDrop::Layers(mv), "test".into(), None))]);
}

#[test]
fn a_pixel_layer_dropped_onto_a_filled_frame_changes_nothing() {
    let (mut app, frame, old, new) = filled_frame();
    let (content, dragged, entries) = (content_ids(&app, frame), layer(&app, new), history(&app));
    assert_eq!(content, [LayerId(old)], "the frame holds Old");
    drop_into(&mut app, frame, new);
    assert_eq!(content_ids(&app, frame), content, "the frame keeps its content");
    assert_eq!(layer(&app, new), dragged, "the dragged layer stays as it was");
    assert_eq!(history(&app), entries, "no history step");
    assert!(!app.ui.status_error, "and no error shown: {}", app.ui.status);
}

#[test]
fn set_content_on_a_filled_frame_replaces_only_when_asked() {
    let (mut app, frame, old, new) = filled_frame();
    let (content, entries) = (content_ids(&app, frame), history(&app));
    assert!(app.session.execute("layer.frame.setContent", json!({"layer": frame, "content": new})).is_err(), "refused without replace");
    assert_eq!(content_ids(&app, frame), content, "the frame keeps its content");
    assert!(layer(&app, new).is_some(), "New stays in the document");
    assert_eq!(history(&app), entries, "no history step");
    app.session.execute("layer.frame.setContent", json!({"layer": frame, "content": new, "replace": true})).unwrap();
    assert_eq!(content_ids(&app, frame), [LayerId(new)], "replace: true swaps the content");
    assert!(layer(&app, old).is_none(), "and the old content is gone, as asked");
}

#[test]
fn a_smart_object_dropped_onto_a_filled_frame_still_replaces_its_content() {
    let (mut app, frame, old, new) = filled_frame();
    app.session.execute("layer.select", json!({"layer": new})).unwrap();
    let smart = app.session.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap();
    drop_into(&mut app, frame, smart);
    assert_eq!(content_ids(&app, frame), [LayerId(smart)], "the smart object is the content");
    assert!(layer(&app, old).is_none(), "the old content is replaced, as before #17321");
}
