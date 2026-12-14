//! #19680: importing or replacing a frame image through Place Embedded.

use photocraft_codecs::{ChannelLayout, Format, Image, encode};
use photocraft_doc::SmartSource;

use super::{LayerContent, LayerId, Session, Value, json, place_bytes};
use crate::jobs::{JobOutcome, Started};

fn png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let image = Image::from_u8(width, height, ChannelLayout::Rgb, rgb.repeat((width * height) as usize)).unwrap();
    encode(&image, Format::Png, &Default::default()).unwrap()
}

fn frame_session() -> (Session, LayerId) {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 480, "height": 340, "background": "white"})).unwrap();
    let frame = session
        .execute(
            "layer.new.frame",
            json!({"x":40,"y":50,"width":320,"height":200,"name":"Original frame","stroke":{"color":"#ff0000","width":3,"align":"outside"}}),
        )
        .unwrap();
    (session, LayerId(frame["layer"].as_u64().unwrap()))
}

fn assert_placement(placed: &Value, scale: f64, bounds: [f64; 4]) {
    assert!((placed["scale"].as_f64().unwrap() - scale).abs() < 1e-9, "{placed}");
    let actual: [f64; 4] = serde_json::from_value(placed["bounds"].clone()).unwrap();
    assert!(actual.iter().zip(bounds).all(|(got, expected)| (got - expected).abs() < 1e-9), "{actual:?} != {bounds:?}");
}

#[test]
fn embedded_import_and_replacement_keep_native_size_and_undo_each_step() {
    let dir = tempfile::tempdir().unwrap();
    let first_path = dir.path().join("first.image.png");
    let second_path = dir.path().join("replacement.png");
    std::fs::write(&first_path, png(200, 100, [0, 0, 255])).unwrap();
    std::fs::write(&second_path, png(200, 100, [0, 255, 0])).unwrap();
    let (mut session, frame) = frame_session();
    let original = session.active().unwrap().doc.clone();
    let original_layer = original.layer(frame).unwrap();
    let original_frame = original_layer.frame.as_deref().expect("the frame has native metadata");
    assert!(original_frame.stroke.is_some(), "the fixture starts with a frame stroke");
    let history = session.active().unwrap().history.past_len();

    let first = session.execute("file.placeEmbedded", json!({"path": first_path})).unwrap();
    assert_placement(&first, 100.0, [100.0, 100.0, 300.0, 200.0]);
    let first_id = LayerId(first["layer"].as_u64().unwrap());
    let st = session.active().unwrap();
    assert_eq!(st.history.past_len(), history + 1);
    assert_eq!(st.history.undo_label(), Some("Place Embedded Smart Object"));
    assert_eq!(st.active_layer, Some(first_id));
    assert_eq!(st.selected_layers(), [first_id]);
    let container = st.doc.layer(frame).unwrap();
    assert_eq!(container.name, "first.image Frame");
    assert_eq!(container.children().unwrap()[0].name, "first.image");
    assert_eq!(container.frame, original_layer.frame);
    let first_doc = st.doc.clone();

    // Import/Replace in both Frame UI surfaces selects the container before calling Place Embedded.
    session.execute("layer.select", json!({"layer": frame.0, "mode": "replace"})).unwrap();
    let second = place_bytes(&mut session, second_path.to_str().unwrap(), std::fs::read(&second_path).unwrap(), None, &json!({})).unwrap();
    assert_placement(&second, 100.0, [100.0, 100.0, 300.0, 200.0]);
    let second_id = LayerId(second["layer"].as_u64().unwrap());
    let st = session.active().unwrap();
    assert_eq!(st.history.past_len(), history + 2);
    assert_eq!(st.history.undo_label(), Some("Replace Frame Content"));
    assert_eq!(st.active_layer, Some(second_id));
    assert_eq!(st.selected_layers(), [second_id]);
    let container = st.doc.layer(frame).unwrap();
    assert_eq!(container.name, "replacement Frame");
    assert_eq!(container.children().unwrap()[0].name, "replacement");
    assert_eq!(container.children().unwrap().len(), 1);
    assert!(matches!((&original_layer.content, &container.content), (LayerContent::Group(_), LayerContent::Group(_))));
    let replaced_frame = container.frame.as_deref().expect("replacement preserves the native frame");
    assert_eq!(replaced_frame.stroke, original_frame.stroke);
    assert_eq!(replaced_frame, original_frame);
    assert_eq!(container.vector_mask, original_layer.vector_mask);
    assert_ne!(first_id, second_id);

    assert!(session.undo());
    assert_eq!(session.active().unwrap().doc, first_doc);
    assert_eq!(session.active().unwrap().active_layer, Some(frame));
    assert!(session.undo());
    assert_eq!(session.active().unwrap().doc, original);
    assert_eq!(session.active().unwrap().active_layer, Some(frame));
}

#[test]
fn larger_embedded_images_still_cover_and_are_clipped_by_the_frame() {
    let (mut session, _) = frame_session();
    let image = png(400, 300, [0, 0, 255]);
    let placed = place_bytes(&mut session, "large.png", image, None, &json!({})).unwrap();
    assert_placement(&placed, 80.0, [40.0, 30.0, 360.0, 270.0]);
    let doc = &session.active().unwrap().doc;
    let pixels = photocraft_compose::render(doc, doc.bounds());
    let inside = pixels.get(150, 55);
    let outside = pixels.get(150, 40);
    assert!(inside[0] < 0.05 && inside[2] > 0.95, "image fills the frame: {inside:?}");
    assert!(outside[..3].iter().all(|v| *v > 0.95), "the frame clips the image overhang: {outside:?}");
}

#[test]
fn mixed_dimensions_preference_overrides_and_linked_placement_keep_their_rules() {
    let (mut session, _) = frame_session();
    let large = png(400, 100, [0, 0, 255]);
    let placed = place_bytes(&mut session, "mixed.png", large.clone(), None, &json!({})).unwrap();
    assert_placement(&placed, 200.0, [-200.0, 50.0, 600.0, 250.0]);
    session.execute("prefs.set", json!({"path":"general.resizeImageDuringPlace","value":false})).unwrap();
    let placed = place_bytes(&mut session, "no-fit.png", large.clone(), None, &json!({})).unwrap();
    assert_placement(&placed, 100.0, [0.0, 100.0, 400.0, 200.0]);
    let placed = place_bytes(&mut session, "fit.png", large.clone(), None, &json!({"fit":true})).unwrap();
    assert_placement(&placed, 200.0, [-200.0, 50.0, 600.0, 250.0]);
    let placed = place_bytes(&mut session, "scale.png", large, None, &json!({"fit":true,"scale":50})).unwrap();
    assert_placement(&placed, 50.0, [100.0, 125.0, 300.0, 175.0]);

    let (mut session, frame) = frame_session();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("linked.png");
    std::fs::write(&path, png(200, 100, [0, 0, 255])).unwrap();
    let history = session.active().unwrap().history.past_len();
    let placed = session.execute("file.placeLinked", json!({"path":path})).unwrap();
    assert_placement(&placed, 200.0, [0.0, 50.0, 400.0, 250.0]);
    let st = session.active().unwrap();
    let container = st.doc.layer(frame).unwrap();
    assert_eq!(container.name, "Original frame");
    assert_eq!(st.active_layer, Some(frame));
    assert_eq!(st.history.past_len(), history + 1);
    let child = &container.children().unwrap()[0];
    assert!(matches!(&child.content, LayerContent::Smart(object) if matches!(&object.source, SmartSource::Linked { .. })));
}

#[test]
fn queued_embedded_bytes_use_the_same_frame_transaction() {
    let (mut session, frame) = frame_session();
    session.set_cooperative_jobs(true);
    let before = session.active().unwrap().doc.clone();
    let history = session.active().unwrap().history.past_len();
    let Started::Job(job) = session.start_place_bytes("queued.png", png(200, 100, [0, 0, 255]), None, json!({})).unwrap() else {
        panic!("the embedded placement must be queued");
    };
    assert_eq!(session.active().unwrap().doc, before);
    assert_eq!(session.active().unwrap().history.past_len(), history);
    let event = (0..256).find_map(|_| session.poll_jobs().into_iter().find(|event| event.id == job)).expect("the small cooperative place job completes");
    let JobOutcome::Done(placed) = event.outcome else {
        panic!("the place job failed");
    };
    assert_eq!(placed["frame"], frame.0);
    assert_placement(&placed, 100.0, [100.0, 100.0, 300.0, 200.0]);
    let st = session.active().unwrap();
    assert_eq!(st.doc.layer(frame).unwrap().name, "queued Frame");
    assert_eq!(st.active_layer, placed["layer"].as_u64().map(LayerId));
    assert_eq!(st.history.past_len(), history + 1);
    assert_eq!(st.history.undo_label(), Some("Place Embedded Smart Object"));
    assert!(session.undo());
    assert_eq!(session.active().unwrap().doc, before);
}
