use super::{LayerId, Session, Value, json, place_bytes};
use photocraft_codecs::{ChannelLayout, Format, Image, encode};

fn frame_session(locked: bool) -> (Session, LayerId) {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 800, "height": 600, "resolution": 72})).unwrap();
    let frame = session.execute("layer.new.frame", json!({"x": 20, "y": 40, "width": 80, "height": 60})).unwrap();
    let frame = LayerId(frame["layer"].as_u64().unwrap());
    assert_eq!(session.active().unwrap().active_layer, Some(frame));
    if locked {
        session.execute("layer.lockLayers", json!({"all": true})).unwrap();
        assert!(session.active().unwrap().doc.layer(frame).unwrap().locks.all);
    }
    (session, frame)
}

fn png() -> Vec<u8> {
    let image = Image::from_u8(10, 6, ChannelLayout::Rgb, vec![200; 10 * 6 * 3]).unwrap();
    encode(&image, Format::Png, &Default::default()).unwrap()
}

#[test]
fn implicit_embed_above_a_locked_frame_is_centred_and_undoable() {
    let (mut session, frame) = frame_session(true);
    let original = session.active().unwrap().doc.clone();
    let result = place_bytes(&mut session, "image.png", png(), None, &json!({"center": [120, 100], "centerOnSelection": true})).unwrap();
    assert_eq!(result.get("frame"), Some(&Value::Null), "the menu uses this result to start the place transform");
    let [left, top, right, bottom]: [f64; 4] = serde_json::from_value(result["bounds"].clone()).unwrap();
    assert_eq!([(left + right) / 2.0, (top + bottom) / 2.0], [400.0, 300.0]);
    let placed = LayerId(result["layer"].as_u64().unwrap());
    let state = session.active().unwrap();
    let roots: Vec<_> = state.doc.layers.iter().map(|layer| layer.id).collect();
    assert!(roots.ends_with(&[frame, placed]));
    assert_eq!(state.active_layer, Some(placed));
    assert_eq!(state.doc.layer(frame), original.layer(frame));

    // Canceling the menu's live place uses the Place history step.
    assert!(session.undo());
    assert_eq!(session.active().unwrap().doc, original);
}

#[test]
fn implicit_embed_still_fills_an_unlocked_frame() {
    let (mut session, frame) = frame_session(false);
    let result = place_bytes(&mut session, "image.png", png(), None, &json!({})).unwrap();
    let state = session.active().unwrap();
    assert_eq!(result["frame"], frame.0);
    assert_eq!(state.active_layer, result["layer"].as_u64().map(LayerId));
    let children = state.doc.layer(frame).unwrap().children().unwrap();
    assert_eq!(children.len(), 1);
    assert_eq!(result["layer"], children[0].id.0);
}

#[test]
fn explicit_locked_frame_target_still_refuses_the_import() {
    let (mut session, frame) = frame_session(true);
    let before = session.active().unwrap().doc.clone();
    let refusal = place_bytes(&mut session, "image.png", png(), None, &json!({"frame": frame.0})).unwrap_err();
    assert!(refusal.to_string().contains("the frame or its containing group is locked"));
    assert_eq!(session.active().unwrap().doc, before);
}
