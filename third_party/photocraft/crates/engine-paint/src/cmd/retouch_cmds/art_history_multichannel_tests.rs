//! #18510: in a Multichannel document the Art History Brush paints into one targeted channel and refuses with the
//! reference application's alert while every channel is targeted.

use photocraft_color::ColorMode;
use serde_json::{Value, json};

use super::art_history_noop_state_tests::steps;
use super::{CMD, MULTICHANNEL};
use crate::Session;

/// A 48 x 32 RGB document, left half mid grey and right half white, converted to Multichannel. Returns the session
/// and the history row of the conversion, the brush's source.
fn multichannel() -> (Session, usize) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "mode": "rgb", "background": "white"})).unwrap();
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), [0.5, 0.5, 0.5, 1.0]);
        let left = photocraft_geom::Rect::new(0, 0, 24, 32);
        let data: Vec<f32> = (0..left.width() * left.height()).flat_map(|_| px.iter().copied()).collect();
        surf.write_region(left, &data);
        Ok(())
    })
    .unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Multichannel);
    let source = s.active().unwrap().history.entries().len() - 1;
    (s, source)
}

fn channel(s: &Session, i: usize) -> Vec<f32> {
    let doc = &s.active().unwrap().doc;
    doc.channels[i].surface.read_region(doc.bounds())
}

/// Every channel filled with the white the conversion gives the right half, so a stroke from the source shows.
fn whiten(s: &mut Session) {
    let n = s.active().unwrap().doc.channels.len();
    let white = channel(s, 0)[47];
    s.edit("whiten", |doc, _| {
        let b = doc.bounds();
        for c in doc.channels.iter_mut().take(n) {
            let data = vec![white; (b.width() * b.height()) as usize];
            c.surface.write_region(b, &data);
        }
        Ok(())
    })
    .unwrap();
}

fn stroke(s: &mut Session, source: usize, extra: Value) -> crate::Result<Value> {
    let mut p = json!({"points": [[4, 16], [20, 16]], "size": 12, "hardness": 100, "area": 50, "style": "tightShort", "state": source, "tolerance": 0});
    if let Some(map) = extra.as_object() {
        for (k, v) in map {
            p[k] = v.clone();
        }
    }
    s.execute(CMD, p)
}

#[test]
fn one_targeted_channel_takes_the_stroke_alone_and_undoes() {
    let (mut s, source) = multichannel();
    whiten(&mut s);
    s.execute("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    assert!(s.is_enabled(CMD), "one ink targeted: the brush is available");
    let (cyan, others, n) = (channel(&s, 0), [channel(&s, 1), channel(&s, 2)], steps(&s));
    stroke(&mut s, source, json!({})).unwrap();
    assert_ne!(channel(&s, 0), cyan, "the targeted channel is painted from the source");
    assert_eq!([channel(&s, 1), channel(&s, 2)], others, "the other channels are untouched");
    assert_eq!(steps(&s), n + 1, "one history state");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(channel(&s, 0), cyan, "undo restores the channel");
}

#[test]
fn every_channel_targeted_gives_the_alert_and_changes_nothing() {
    let (mut s, source) = multichannel();
    whiten(&mut s);
    assert!(s.is_enabled(CMD), "every ink targeted: a stroke answers with the alert");
    let (doc, n) = (s.active().unwrap().doc.clone(), steps(&s));
    // A click on the canvas, a drag, and a click just outside it.
    for points in [json!([[12, 16]]), json!([[4, 16], [20, 16]]), json!([[-6, 16]])] {
        let e = stroke(&mut s, source, json!({"points": points})).unwrap_err();
        assert_eq!(e.to_string(), MULTICHANNEL, "{points}");
        assert_eq!(steps(&s), n, "{points}: the refusal adds no state");
        assert_eq!(s.active().unwrap().doc, doc, "{points}: nothing changes");
    }
}

/// A caller that names the pixels while the Channels panel targets one ink gets the alert too: the
/// empty Background row never takes the stroke.
#[test]
fn an_explicit_pixel_target_beside_a_targeted_channel_is_refused() {
    let (mut s, source) = multichannel();
    whiten(&mut s);
    s.execute("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    let (doc, n) = (s.active().unwrap().doc.clone(), steps(&s));
    let e = stroke(&mut s, source, json!({"target": "pixels"})).unwrap_err();
    assert_eq!(e.to_string(), MULTICHANNEL);
    assert_eq!(steps(&s), n);
    assert_eq!(s.active().unwrap().doc, doc);
}
