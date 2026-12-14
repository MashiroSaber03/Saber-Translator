//! #14670: Find and Replace Text in text-edit mode. A `caret` (and `anchor`) in the edited layer limits the search
//! to that layer, Find Next starts at the caret without wrapping, a selection does not limit Change All, and the
//! replacements join the typing session's "Edit Type Layer" state.

use super::*;
use photocraft_doc::LayerId;

const T1: &str = "cat Cat CAT cats";
/// The caret after the "C" of "Cat".
const AFTER_C: usize = 5;

/// T1 edited, with a type layer above and one below that a search of all layers would reach.
fn session() -> (Session, LayerId, [LayerId; 2]) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 64, "depth": 8})).unwrap();
    let mut layer = |text: &str| LayerId(s.execute("type.create", json!({"text": text, "x": 2, "y": 12})).unwrap()["layer"].as_u64().unwrap());
    let below = layer("cat below");
    let t1 = layer(T1);
    let above = layer("cat above");
    s.execute("layer.select", json!({"layer": t1.0})).unwrap();
    (s, t1, [below, above])
}

fn text_of(s: &Session, id: LayerId) -> String {
    match &s.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Text(t) => t.text.clone(),
        _ => String::new(),
    }
}

fn run(s: &mut Session, params: Value) -> Value {
    s.execute("edit.findAndReplaceText", params).unwrap()
}

#[test]
fn find_next_starts_at_the_caret_and_does_not_wrap() {
    let (mut s, t1, _) = session();
    // Search All Layers stays ticked in the params: the caret overrides it.
    let find = |anchor: usize, caret: usize| json!({"find": "cat", "action": "find", "allLayers": true, "layer": t1.0, "anchor": anchor, "caret": caret});
    let first = run(&mut s, find(AFTER_C, AFTER_C))["found"].clone();
    assert_eq!((first["layer"].as_u64(), first["text"].as_str()), (Some(t1.0), Some("CAT")));
    // The canvas selects the match; the next search goes on from it.
    let (start, end) = (first["start"].as_u64().unwrap() as usize, first["end"].as_u64().unwrap() as usize);
    let second = run(&mut s, find(start, end))["found"].clone();
    // The "cat" of "cats".
    assert_eq!((second["layer"].as_u64(), second["start"].as_u64()), (Some(t1.0), Some(12)));
    let (start, end) = (second["start"].as_u64().unwrap() as usize, second["end"].as_u64().unwrap() as usize);
    // Neither the matches before the caret nor the other layers are reached.
    assert!(run(&mut s, find(start, end))["found"].is_null());
}

#[test]
fn backward_find_starts_at_the_caret_too() {
    let (mut s, t1, _) = session();
    let found = run(&mut s, json!({"find": "cat", "action": "find", "forward": false, "layer": t1.0, "caret": AFTER_C}))["found"].clone();
    assert_eq!((found["start"].as_u64(), found["text"].as_str()), (Some(0), Some("cat")));
    assert!(run(&mut s, json!({"find": "cat", "action": "find", "forward": false, "layer": t1.0, "caret": 0}))["found"].is_null());
}

#[test]
fn a_selection_does_not_limit_change_all_and_only_the_edited_layer_changes() {
    let (mut s, t1, others) = session();
    let before: Vec<_> = others.iter().map(|id| text_of(&s, *id)).collect();
    // "cat Cat" selected.
    let r = run(&mut s, json!({"find": "cat", "replace": "dog", "layer": t1.0, "anchor": 0, "caret": 7}));
    assert_eq!(r["count"], 4);
    assert_eq!(text_of(&s, t1), "dog dog dog dogs");
    assert_eq!(others.iter().map(|id| text_of(&s, *id)).collect::<Vec<_>>(), before);
}

#[test]
fn replacements_join_the_type_edit_session_state() {
    let (mut s, t1, _) = session();
    let before = s.active().unwrap().history.entries().len();
    let edit = |action: &str, caret: usize| json!({"find": "cat", "replace": "dog", "action": action, "layer": t1.0, "caret": caret, "coalesce": "type:1"});
    run(&mut s, edit("find", AFTER_C));
    run(&mut s, edit("changeFind", AFTER_C));
    run(&mut s, edit("changeAll", 0));
    // Ending the typing session with the same key adds nothing either.
    s.execute("type.edit", json!({"layer": t1.0, "coalesce": "type:1"})).unwrap();
    assert_eq!(s.active().unwrap().history.entries()[before..], ["Edit Type Layer"]);
}

#[test]
fn bad_carets_are_refused() {
    let (mut s, t1, others) = session();
    let chars = T1.chars().count();
    let pixel = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    for params in [
        json!({"layer": t1.0, "caret": chars + 1}),
        json!({"layer": t1.0, "caret": -1}),
        json!({"layer": t1.0, "caret": 1.5}),
        json!({"layer": t1.0, "caret": "end"}),
        json!({"layer": t1.0, "caret": 0, "anchor": chars + 1}),
        json!({"layer": t1.0, "anchor": 0}),
        json!({"layer": pixel.0, "caret": 0}),
        json!({"layer": 999_999, "caret": 0}),
    ] {
        for action in ["find", "change", "changeFind", "changeAll"] {
            let mut p = params.clone();
            p["find"] = json!("cat");
            p["action"] = json!(action);
            assert!(s.execute("edit.findAndReplaceText", p.clone()).is_err(), "{p}");
        }
    }
    assert_eq!(text_of(&s, t1), T1);
    assert!(others.iter().all(|id| text_of(&s, *id).starts_with("cat ")));
    // The caret at the very end is in range.
    assert!(run(&mut s, json!({"find": "cat", "action": "find", "layer": t1.0, "caret": chars}))["found"].is_null());
}

/// A match remembered in one edited layer is not replaced by a Change made while editing another layer.
#[test]
fn change_in_text_edit_mode_ignores_a_match_of_another_layer() {
    let (mut s, t1, [below, _]) = session();
    let found = run(&mut s, json!({"find": "cat", "action": "find", "layer": t1.0, "caret": 0}))["found"].clone();
    assert_eq!(found["layer"].as_u64(), Some(t1.0));
    let r = run(&mut s, json!({"find": "cat", "replace": "dog", "action": "change", "layer": below.0, "caret": 0}));
    assert!(r["changed"].is_null(), "{r}");
    assert_eq!(text_of(&s, t1), T1);
    assert_eq!(text_of(&s, below), "cat below");
}
