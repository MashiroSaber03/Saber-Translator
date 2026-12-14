//! #17783: Color Replacement recolours the full colour composite only. One colour channel
//! targeted is refused with "it only works in full color modes", some but not all with "the
//! target channels do not cover the composite": nothing painted, no History state, and the live
//! stroke previews nothing. All colour channels paint as before; other colour modes weren't
//! measured and keep painting.

use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, Size};
use photocraft_engine_core::hidden_target::{COLOR_REPLACEMENT_ALPHA, COLOR_REPLACEMENT_COMPOSITE, COLOR_REPLACEMENT_MASK};
use serde_json::json;

use super::*;

/// A red 8-bit document of `mode`, blue as the foreground.
fn session_in(mode: ColorMode) -> Session {
    let mut s = crate::session();
    s.add_document(Document::with_background("t", Size::new(64, 64), mode, SampleType::U8, Color::rgb(220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0)), None);
    s.tools.foreground = [0.0, 0.0, 1.0, 1.0];
    s
}

fn session() -> Session {
    session_in(ColorMode::Rgb)
}

fn stroke(target: Option<Value>) -> Value {
    let mut p = json!({"points": [[20, 32], [44, 32]], "size": 15, "tolerance": 100});
    if let Some(t) = target {
        p["target"] = t;
    }
    p
}

fn snapshot(s: &Session) -> (usize, Document) {
    let st = s.active().unwrap();
    (st.history.past_len(), (*st.doc).clone())
}

/// The error the stroke (and its live preview) gives; the document and History stay as they were.
fn refused(s: &mut Session, p: Value) -> String {
    let before = snapshot(s);
    assert!(live_color_replacement(s, &p).is_err(), "the live stroke previews nothing");
    let err = s.execute("paint.colorReplacement", p).unwrap_err().to_string();
    assert!(snapshot(s) == before, "nothing painted, no History state");
    err
}

fn paints(s: &mut Session, p: Value) {
    let (n, doc) = snapshot(s);
    s.execute("paint.colorReplacement", p.clone()).unwrap_or_else(|e| panic!("{p}: {e}"));
    let (m, after) = snapshot(s);
    assert_eq!(m, n + 1, "{p}: one History state");
    assert!(after != doc, "{p}: the layer changed");
}

#[test]
fn one_colour_channel_only_works_in_full_color_modes() {
    for target in [json!({"color": 0}), json!({"color": 2}), json!({"colors": [1]})] {
        assert_eq!(refused(&mut session(), stroke(Some(target.clone()))), COLOR_REPLACEMENT_MASK, "{target}");
    }
}

#[test]
fn two_colour_channels_do_not_cover_the_composite() {
    for colors in [json!([0, 1]), json!([1, 2]), json!([0, 2])] {
        assert_eq!(refused(&mut session(), stroke(Some(json!({"colors": colors})))), COLOR_REPLACEMENT_COMPOSITE, "{colors}");
    }
}

/// The canvas sends the Channels panel's selection as `target`; without one the command reads the
/// selection itself, with the same refusals.
#[test]
fn the_channels_panel_selection_is_refused_the_same() {
    for (colors, why) in [(json!([0]), COLOR_REPLACEMENT_MASK), (json!([0, 1]), COLOR_REPLACEMENT_COMPOSITE)] {
        let mut s = session();
        s.execute("channel.target", json!({"colors": colors})).unwrap();
        assert_eq!(refused(&mut s, stroke(None)), why, "{colors}");
    }
}

#[test]
fn every_colour_channel_is_the_composite_and_paints() {
    for target in [Some(json!({"colors": [0, 1, 2]})), Some(json!("pixels")), None] {
        paints(&mut session(), stroke(target));
    }
    let mut s = session();
    s.execute("channel.target", json!({"colors": [0, 1, 2]})).unwrap();
    paints(&mut s, stroke(None));
}

/// Other colour modes weren't measured: one CMYK channel keeps painting.
#[test]
fn a_cmyk_channel_keeps_painting() {
    paints(&mut session_in(ColorMode::Cmyk), stroke(Some(json!({"color": 0}))));
}

/// A refused target is refused before a floating selection drops: the piece stays floating, and
/// neither the pixels nor History change. Also for an alpha channel and the Quick Mask, which the
/// hidden-layer check skips.
#[test]
fn a_refused_target_leaves_a_floating_selection_floating() {
    for (target, why) in
        [(json!({"color": 0}), COLOR_REPLACEMENT_MASK), (json!({"channel": 0}), COLOR_REPLACEMENT_ALPHA), (json!("quickMask"), COLOR_REPLACEMENT_ALPHA)]
    {
        let mut s = session();
        s.execute("channel.new", json!({})).unwrap();
        s.execute("select.all", json!({})).unwrap();
        s.execute("select.float", json!({"dx": 8, "dy": 0, "copy": true})).unwrap();
        let before = snapshot(&s);
        let err = s.execute("paint.colorReplacement", stroke(Some(target.clone()))).unwrap_err().to_string();
        assert_eq!(err, why, "{target}");
        assert!(snapshot(&s) == before, "{target}: nothing dropped or painted, no History state");
        assert!(crate::float_cmds::floating(s.active().unwrap()).is_some(), "{target}: the piece still floats");
    }
}
