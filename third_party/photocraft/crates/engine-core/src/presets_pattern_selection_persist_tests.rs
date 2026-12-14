//! The pattern chosen for the Paint Bucket (the Patterns panel's selection) survives a restart (#17753).

use serde_json::{Value, json};

use crate::Session;
use crate::cmd::pattern_cmds;
use crate::prefs::SavedPrefsExt;

fn restarted(saved: &Value) -> Session {
    let mut s = crate::session();
    s.load_prefs_json(&saved.to_string()).unwrap();
    s
}

fn current(s: &mut Session) -> Value {
    s.execute("pattern.presets.list", json!({})).unwrap()["current"].clone()
}

/// The pattern a fill with no pattern named uses, as the Paint Bucket's Pattern source does.
fn filled_with(s: &Session) -> String {
    pattern_cmds::resolve(s, "").expect("a library pattern").id
}

#[test]
fn a_chosen_pattern_is_still_chosen_after_a_restart() {
    let mut s = crate::session();
    let first = filled_with(&s);
    let chosen = s.patterns.items.iter().map(|p| p.id.clone()).find(|id| *id != first).expect("a second stock pattern");
    s.execute("pattern.presets.select", json!({"pattern": chosen})).unwrap();

    let mut t = restarted(&s.prefs_value());
    assert_eq!(current(&mut t), json!(chosen));
    assert_eq!(filled_with(&t), chosen);
}

#[test]
fn a_saved_selection_that_cannot_be_used_falls_back_to_the_first_pattern() {
    let mut s = crate::session();
    let first = filled_with(&s);
    let chosen = s.patterns.items.iter().map(|p| p.id.clone()).find(|id| *id != first).expect("a second stock pattern");
    s.execute("pattern.presets.select", json!({"pattern": chosen})).unwrap();
    let saved = s.prefs_value();

    let removed = |v: &mut Value| {
        v["presets"].as_object_mut().unwrap().remove("pattern");
    };
    let deleted = |v: &mut Value| v["presets"]["pattern"] = json!("a pattern no library has");
    let malformed = |v: &mut Value| v["presets"]["pattern"] = json!(5);
    for (case, change) in [("written before the selection was saved", &removed as &dyn Fn(&mut Value)), ("deleted", &deleted), ("malformed", &malformed)] {
        let mut v = saved.clone();
        change(&mut v);
        let mut t = restarted(&v);
        assert_eq!(current(&mut t), Value::Null, "{case}");
        assert_eq!(filled_with(&t), first, "{case}");
        assert_eq!(t.patterns.items.len(), s.patterns.items.len(), "{case}: the library loads as before");
    }
}
