use serde_json::json;

use super::*;

const UPDATE: &str = "type.updateAllTextLayers";

fn create_text(session: &mut Session, text: &str, y: i32) -> LayerId {
    LayerId(session.execute("type.create", json!({"text": text, "x": 6, "y": y})).unwrap()["layer"].as_u64().unwrap())
}

fn text(session: &Session, id: LayerId) -> &TextLayer {
    let LayerContent::Text(text) = &session.active().unwrap().doc.layer(id).unwrap().content else { panic!("expected text") };
    text
}

fn assert_clean_refresh(session: &mut Session, visited: usize) {
    session.saved_to("type-update.psd".into());
    let before = session.active().unwrap();
    let doc = before.doc.clone();
    let revision = before.revision;
    let steps = before.history.past_len();
    assert_eq!(session.execute(UPDATE, json!({})).unwrap()["updated"], json!(visited));
    let after = session.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&doc, &after.doc));
    assert_eq!(after.history.past_len(), steps);
    assert_eq!(after.revision, revision);
    assert!(!after.is_dirty());
}

#[test]
fn update_all_is_available_without_text_and_keeps_healthy_layers_clean() {
    let mut session = crate::session();
    assert!(!session.is_enabled(UPDATE));
    session.execute("file.new", json!({"width": 256, "height": 128, "background": "white"})).unwrap();
    assert!(session.is_enabled(UPDATE));
    assert_clean_refresh(&mut session, 0);

    create_text(&mut session, "First text", 24);
    create_text(&mut session, "Second text", 54);
    assert!(session.is_enabled(UPDATE));
    assert_clean_refresh(&mut session, 2);
    session.execute("select.deselectLayers", json!({})).unwrap();
    assert!(session.is_enabled(UPDATE));
    assert_clean_refresh(&mut session, 2);
}

#[test]
fn update_all_repairs_stale_text_in_one_undo_step() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 256, "height": 128, "background": "white"})).unwrap();
    let a = create_text(&mut session, "Existing text", 24);
    let b = create_text(&mut session, "Text needing layout", 54);
    let current = text(&session, b).cache.clone().unwrap();
    let missing = text(&session, b).psd_raw.clone().unwrap();
    let healthy = text(&session, a).psd_raw.clone().unwrap();
    session
        .edit("Stale text fixture", |doc, _| {
            let LayerContent::Text(text) = &mut doc.layer_mut(b).unwrap().content else { panic!("expected text") };
            text.cache = None;
            text.psd_raw = None;
            Ok(())
        })
        .unwrap();
    session.saved_to("type-update.psd".into());
    let prior_steps = session.active().unwrap().history.past_len();

    assert_eq!(session.execute(UPDATE, json!({})).unwrap()["updated"], 2);
    let updated = session.active().unwrap();
    assert!(updated.is_dirty());
    assert_eq!(updated.history.past_len(), prior_steps + 1);
    assert_eq!(updated.history.undo_label(), Some("Update All Text Layers"));
    assert_eq!(text(&session, b).cache.as_ref(), Some(&current));
    assert_eq!(text(&session, b).psd_raw.as_ref(), Some(&missing));
    assert!(std::sync::Arc::ptr_eq(&healthy, text(&session, a).psd_raw.as_ref().unwrap()));

    session.execute("edit.undo", json!({})).unwrap();
    assert!(text(&session, b).cache.is_none());
    assert!(text(&session, b).psd_raw.is_none());
    assert_eq!(session.active().unwrap().history.past_len(), prior_steps);
}
