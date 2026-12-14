//! #17477: in 8-bit Duotone (Monotone) and Multichannel documents Edit › Fill greys and refuses the same blend modes
//! as in Grayscale 8-bit (Darker Color, Lighter Color, Hue, Saturation, Color, Luminosity) and takes every other.

use super::*;
use photocraft_color::{ColorMode, SampleType};
use serde_json::json;

const GREYED: [&str; 6] = ["Darker Color", "Lighter Color", "Hue", "Saturation", "Color", "Luminosity"];

/// A white 16×12 8-bit document converted to `target`: "duotone" (Monotone, from Grayscale) or "multichannel" (from
/// RGB, with its first channel targeted, since the conversion leaves no layer to fill).
fn session(target: &str) -> Session {
    let mut s = crate::session();
    let from = if target == "duotone" { "grayscale" } else { "rgb" };
    s.execute("file.new", json!({"width": 16, "height": 12, "mode": from, "depth": 8, "background": "white"})).unwrap();
    if target == "duotone" {
        s.execute("image.mode.duotone", json!({"type": "monotone"})).unwrap();
        assert_eq!(s.active().unwrap().doc.mode, ColorMode::Duotone);
    } else {
        s.execute("image.mode.multichannel", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.mode, ColorMode::Multichannel);
        s.execute("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    }
    s.execute("select.all", json!({})).unwrap();
    s
}

#[test]
fn duotone_and_multichannel_grey_the_grayscale_list() {
    for target in ["duotone", "multichannel"] {
        let s = session(target);
        let doc = &s.active().unwrap().doc;
        let greyed: Vec<_> = greyed_modes(doc.mode, doc.depth).iter().map(|m| m.label()).collect();
        assert_eq!(greyed, GREYED, "{target}");
        assert_eq!(greyed_modes(doc.mode, doc.depth), greyed_modes(ColorMode::Grayscale, doc.depth), "{target}");
    }
}

#[test]
fn fill_refuses_a_greyed_mode_and_takes_every_other() {
    for target in ["duotone", "multichannel"] {
        for blend in BlendMode::LAYER_MODES {
            let mut s = session(target);
            let before = s.active().unwrap().history.past_len();
            let res = s.execute("edit.fill", json!({"contents": "color", "color": "#336699", "mode": blend.key(), "opacity": 50}));
            if GREYED.contains(&blend.label()) {
                let e = res.expect_err(&format!("{target}: {} must be refused", blend.label()));
                assert!(matches!(&e, EngineError::BadParams { msg, .. } if msg.contains(blend.label())), "{target} {}: {e}", blend.label());
                assert_eq!(s.active().unwrap().history.past_len(), before, "{target} {}: a refusal records no step", blend.label());
            } else {
                res.unwrap_or_else(|e| panic!("{target} {}: {e}", blend.label()));
            }
        }
    }
}

/// The 16-bit Grayscale case was not measured and Duotone and Multichannel 16 aren't either: nothing greyed there.
#[test]
fn sixteen_bit_duotone_and_multichannel_keep_every_mode() {
    for mode in [ColorMode::Duotone, ColorMode::Multichannel] {
        assert!(greyed_modes(mode, SampleType::U16).is_empty(), "{mode:?}");
    }
}

/// Measured too: a Duotone with two inks greys and refuses the same modes as a Monotone one.
#[test]
fn a_duotone_with_two_inks_greys_the_same_list() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12, "mode": "grayscale", "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.duotone", json!({"type": "duotone"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Duotone);
    s.execute("select.all", json!({})).unwrap();
    assert!(s.execute("edit.fill", json!({"contents": "color", "color": "#336699", "mode": "hue"})).is_err(), "Hue");
    s.execute("edit.fill", json!({"contents": "color", "color": "#336699", "mode": "multiply"})).unwrap();
}
