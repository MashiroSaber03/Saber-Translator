//! Find and Replace Text remembers its match per document (#19199): two open documents that share
//! layer ids must not reuse each other's match.
use super::*;

fn text_in(s: &Session, doc: usize, id: LayerId) -> String {
    match &s.documents()[doc].doc.layer(id).unwrap().content {
        LayerContent::Text(t) => t.text.clone(),
        _ => String::new(),
    }
}

/// Document X with two type layers reading "cat", a Find Next run in X, and document Y opened as
/// a copy of X (same layer ids, same text) and made active. Returns the session, X's and Y's
/// indices, the layer X's match is on and the other type layer.
fn found_in_x_then_copy_opened() -> (Session, usize, usize, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 120, "depth": 8, "background": "white"})).unwrap();
    let id_of = |v: Value| LayerId(v["layer"].as_u64().unwrap());
    let t1 = id_of(s.execute("type.create", json!({"text": "cat", "x": 10, "y": 30, "size": 12})).unwrap());
    let t2 = id_of(s.execute("type.create", json!({"text": "cat", "x": 10, "y": 80, "size": 12})).unwrap());
    let x = s.active_index().unwrap();

    let f = s.execute("edit.findAndReplaceText", json!({"find": "cat", "action": "find"})).unwrap();
    let hit = LayerId(f["found"]["layer"].as_u64().unwrap());
    let other = if hit == t1 { t2 } else { t1 };

    // The same file opened twice: a second document with the same layer ids and text.
    let copy = (*s.active().unwrap().doc).clone();
    let y = s.add_document(copy, None);
    assert_ne!(s.documents()[x].doc.id, s.documents()[y].doc.id);
    s.select_layer(other).unwrap();
    (s, x, y, hit, other)
}

#[test]
fn change_in_another_document_does_not_reuse_the_remembered_match() {
    let (mut s, x, y, hit, other) = found_in_x_then_copy_opened();
    let steps = s.active().unwrap().history.past_len();

    let c = s.execute("edit.findAndReplaceText", json!({"find": "cat", "replace": "dog", "action": "change"})).unwrap();
    assert!(c["changed"].is_null(), "{c}");
    assert_eq!(text_in(&s, y, hit), "cat", "Change in Y edited the layer X's match is on");
    assert_eq!(text_in(&s, y, other), "cat");
    assert_eq!(s.active().unwrap().history.past_len(), steps);
    assert_eq!((text_in(&s, x, hit), text_in(&s, x, other)), ("cat".into(), "cat".into()));
}

#[test]
fn change_find_in_another_document_starts_a_fresh_search_there() {
    let (mut s, x, y, hit, other) = found_in_x_then_copy_opened();

    let cf = s.execute("edit.findAndReplaceText", json!({"find": "cat", "replace": "dog", "action": "changeFind"})).unwrap();
    assert!(cf["changed"].is_null(), "{cf}");
    // A new round in Y starts at Y's active layer.
    assert_eq!(cf["found"]["layer"].as_u64(), Some(other.0), "{cf}");
    assert_eq!(s.active_index(), Some(y));
    assert_eq!((text_in(&s, y, hit), text_in(&s, y, other)), ("cat".into(), "cat".into()));
    assert_eq!((text_in(&s, x, hit), text_in(&s, x, other)), ("cat".into(), "cat".into()));

    // The match Y now remembers is Y's own: Change replaces it there.
    let c = s.execute("edit.findAndReplaceText", json!({"find": "cat", "replace": "dog", "action": "change"})).unwrap();
    assert_eq!(c["changed"]["layer"].as_u64(), Some(other.0), "{c}");
    assert_eq!((text_in(&s, y, hit), text_in(&s, y, other)), ("cat".into(), "dog".into()));
    assert_eq!((text_in(&s, x, hit), text_in(&s, x, other)), ("cat".into(), "cat".into()));
}

/// Switching documents ends the round (#19943), so a match remembered before the switch is not
/// changed after switching back either: Change waits for a new Find.
#[test]
fn switching_away_and_back_ends_the_round_of_the_first_document() {
    let (mut s, x, y, hit, other) = found_in_x_then_copy_opened();
    assert!(s.set_active(x));

    let c = s.execute("edit.findAndReplaceText", json!({"find": "cat", "replace": "dog", "action": "change"})).unwrap();
    assert!(c["changed"].is_null(), "{c}");
    let cf = s.execute("edit.findAndReplaceText", json!({"find": "cat", "replace": "dog", "action": "changeFind"})).unwrap();
    assert!(cf["changed"].is_null() && cf["found"].is_object(), "{cf}");
    assert_eq!((text_in(&s, x, hit), text_in(&s, x, other)), ("cat".into(), "cat".into()));
    assert_eq!((text_in(&s, y, hit), text_in(&s, y, other)), ("cat".into(), "cat".into()));
}
