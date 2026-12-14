//! The video timeline lists one track per layer, the Background left out, so Layer from Background adds a track
//! and Undo or Background from Layer removes it again (#18171). `timeline.info` reports the tracks, so these
//! checks run without the window.

use serde_json::{Value, json};

use crate::Session;

/// The issue's test document: 400 x 300 px, a white Background and a pixel layer "Top" above it.
fn test_document() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s
}

fn tracks(s: &mut Session) -> Vec<Value> {
    s.execute("timeline.info", json!({})).unwrap()["timeline"]["tracks"].as_array().cloned().unwrap_or_default()
}

fn names(s: &mut Session) -> Vec<String> {
    tracks(s).iter().map(|t| t["name"].as_str().unwrap_or_default().to_owned()).collect()
}

fn track<'a>(tracks: &'a [Value], name: &str) -> &'a Value {
    tracks.iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("no track {name}: {tracks:?}"))
}

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

fn duration(s: &mut Session) -> u64 {
    s.execute("timeline.info", json!({})).unwrap()["timeline"]["duration"].as_u64().unwrap()
}

#[test]
fn a_new_timeline_lists_the_layers_and_the_audio_track_but_not_the_background() {
    let mut s = test_document();
    s.execute("timeline.create", json!({})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some(), "creating the timeline keeps the Background");
    assert_eq!(names(&mut s), ["Top", "Audio Track"]);
    let t = tracks(&mut s);
    let top = track(&t, "Top");
    assert_eq!(top["kind"], "video");
    assert_eq!(top["layer"], json!(s.active().unwrap().doc.layers[1].id.0), "the track names its layer");
    assert_eq!(track(&t, "Audio Track")["kind"], "audio");
}

#[test]
fn layer_from_background_adds_a_full_length_track_in_the_make_layer_step_and_undo_removes_it() {
    let mut s = test_document();
    s.execute("timeline.create", json!({})).unwrap();
    let before = history(&s).len();
    let layer = s.execute("layer.new.layerFromBackground", json!({})).unwrap()["layer"].clone();
    assert_eq!(names(&mut s), ["Top", "Layer 0", "Audio Track"], "the new track sits below Top, above the audio track");
    let t = tracks(&mut s);
    let new = track(&t, "Layer 0");
    assert_eq!(new["layer"], layer);
    assert_eq!(new["clip"]["start"], 0);
    assert_eq!(new["clip"]["length"], json!(duration(&mut s)), "the clip covers the whole timeline");
    assert_eq!(new["clip"], track(&t, "Top")["clip"], "as long as Top's clip");
    let after = history(&s);
    assert_eq!((after.len(), after.last().map(String::as_str)), (before + 1, Some("Make Layer")), "one step: {after:?}");

    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(names(&mut s), ["Top", "Audio Track"], "Undo removes the track with the conversion");
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(names(&mut s), ["Top", "Layer 0", "Audio Track"]);
}

#[test]
fn background_from_layer_removes_the_layers_track_in_the_convert_to_background_step() {
    let mut s = test_document();
    s.execute("timeline.create", json!({})).unwrap();
    let layer = s.execute("layer.new.layerFromBackground", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": layer})).unwrap();
    s.execute("layer.new.backgroundFromLayer", json!({})).unwrap();
    assert_eq!(history(&s).last().map(String::as_str), Some("Convert to Background"));
    assert_eq!(names(&mut s), ["Top", "Audio Track"]);
}

#[test]
fn a_converted_background_gets_its_track_below_a_blank_video_layer() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let video = s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].clone();
    assert_eq!(tracks(&mut s).len(), 2, "the video layer's track and the audio track");
    s.execute("layer.new.layerFromBackground", json!({})).unwrap();
    let t = tracks(&mut s);
    let layers: Vec<&Value> = t.iter().map(|t| &t["layer"]).collect();
    assert_eq!(t.len(), 3, "{t:?}");
    assert_eq!(layers[0], &video, "the video layer's track stays on top");
    assert_eq!(t[1]["name"], "Layer 0", "the converted Background's track comes below it: {t:?}");
    assert_eq!(history(&s).last().map(String::as_str), Some("Make Layer"));
}
