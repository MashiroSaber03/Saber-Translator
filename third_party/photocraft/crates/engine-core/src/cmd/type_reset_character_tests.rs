//! #17954: Reset Character sets the selected type layers' character settings back to the
//! defaults, at the Type tool's size, as one character state plus an anti-aliasing state.

use super::*;
use photocraft_doc::text::{Caps, CharStyle, FontBaseline, Kerning};

const CMD: &str = "type.resetCharacter";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 160, "background": "white"})).unwrap();
    s
}

/// A type layer with every setting the reference test changed: faux bold and italic, small caps,
/// subscript, underline, strikethrough, 48 pt, German, tracking, scales, baseline shift, a fixed
/// leading, a colour and Crisp anti-aliasing.
fn styled(s: &mut Session, text: &str) -> LayerId {
    let id = LayerId(s.execute("type.create", json!({"x": 20, "y": 70, "text": text, "size": 36})).unwrap()["layer"].as_u64().unwrap());
    s.execute(
        "type.setStyle",
        json!({"layer": id.0, "size": 48, "fauxBold": true, "fauxItalic": true, "caps": "small", "baseline": "subscript", "underline": true,
               "strikethrough": true, "language": "de", "tracking": 120, "horizontalScale": 80, "verticalScale": 130, "baselineShift": 4,
               "leading": 60, "color": "#3366cc", "kerning": "optical"}),
    )
    .unwrap();
    s.execute("type.antiAlias.crisp", json!({"layer": id.0})).unwrap();
    id
}

fn text(s: &Session, id: LayerId) -> &TextLayer {
    match &s.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Text(t) => t,
        c => panic!("not text: {}", c.kind_name()),
    }
}

fn styles(s: &Session, id: LayerId) -> Vec<CharStyle> {
    text(s, id).char_runs().into_iter().map(|r| r.style).collect()
}

#[test]
fn resets_every_character_setting_at_the_tools_size() {
    let mut s = session();
    let id = styled(&mut s, "Reset me");
    let before = styles(&s, id);
    assert!(before.iter().all(|st| st.faux_bold && st.underline && st.caps == Caps::SmallCaps && st.size_pt == 48.0), "{before:?}");
    let history = s.active().unwrap().history.past_len();
    s.execute(CMD, json!({"size": 50})).unwrap();
    for st in styles(&s, id) {
        let want = CharStyle { size_pt: 50.0, language: Some("de".into()), ..CharStyle::default() };
        assert_eq!(st, want, "the defaults at the tool's 50 pt; the language stays");
        assert!(st.font_family.is_empty() && st.weight == 400 && !st.italic, "the default font, Regular");
        assert_eq!((st.kerning, st.kern, st.tracking), (Kerning::Metrics, 0.0, 0.0));
        assert_eq!((st.horizontal_scale, st.vertical_scale, st.baseline_shift_pt, st.baseline), (1.0, 1.0, 0.0, FontBaseline::Normal));
        assert_eq!(st.color, photocraft_doc::Color::BLACK);
        assert_eq!(st.leading_pt, None, "Auto leading");
    }
    assert_eq!(text(&s, id).antialias, AntiAlias::Sharp);
    let entries = s.active().unwrap().history.entries();
    assert_eq!(s.active().unwrap().history.past_len(), history + 2, "{entries:?}");
    let last: Vec<&str> = entries.iter().rev().take(2).map(|e| e.as_str()).collect();
    assert_eq!(last, ["Anti-Alias", "Set Type Style"]);
    // Undo steps back through both states.
    assert!(s.undo());
    assert_eq!(text(&s, id).antialias, AntiAlias::Crisp);
    assert!(s.undo());
    assert_eq!(styles(&s, id), before);
}

#[test]
fn sharp_text_adds_one_state_and_the_default_size_is_12() {
    let mut s = session();
    let id = LayerId(s.execute("type.create", json!({"x": 20, "y": 70, "text": "Plain", "size": 30})).unwrap()["layer"].as_u64().unwrap());
    s.execute("type.antiAlias.sharp", json!({"layer": id.0})).unwrap();
    let history = s.active().unwrap().history.past_len();
    s.execute(CMD, json!({})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), history + 1, "no anti-aliasing state when it is Sharp already");
    assert!(styles(&s, id).iter().all(|st| st.size_pt == 12.0));
}

#[test]
fn every_selected_type_layer_is_reset() {
    let mut s = session();
    let a = styled(&mut s, "One");
    let b = styled(&mut s, "Two");
    s.execute("layer.select", json!({"layer": a.0, "mode": "replace"})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "add"})).unwrap();
    s.execute(CMD, json!({"size": 24})).unwrap();
    for id in [a, b] {
        assert!(styles(&s, id).iter().all(|st| st.size_pt == 24.0 && !st.faux_bold), "{id:?}");
        assert_eq!(text(&s, id).antialias, AntiAlias::Sharp);
    }
}

#[test]
fn disabled_without_a_type_layer_and_bad_params_are_errors() {
    let mut s = crate::session();
    assert!(!s.is_enabled(CMD), "no document");
    assert!(s.execute(CMD, json!({})).is_err());
    let mut s = session();
    assert!(!s.is_enabled(CMD), "a pixel layer only");
    assert!(s.execute(CMD, json!({})).is_err());
    let id = styled(&mut s, "Keep");
    assert!(s.is_enabled(CMD));
    let before = s.active().unwrap().doc.clone();
    for bad in [json!({"size": 0}), json!({"size": 5000}), json!({"size": "big"}), json!({"size": f64::MAX}), json!({"layer": 999_999}), json!({"bogus": 1})] {
        assert!(s.execute(CMD, bad.clone()).is_err(), "{bad}");
        assert_eq!(*s.active().unwrap().doc, *before, "{bad}: nothing changed");
    }
    assert_eq!(text(&s, id).antialias, AntiAlias::Crisp);
}
