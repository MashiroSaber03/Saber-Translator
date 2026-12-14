//! #17305: Layer › New › Background from Layer leaves exactly one History state, named
//! "Convert to Background" as in the reference application, and its command label reads
//! "Background from Layer" like the menu row. The opposite conversion's state name ("Make
//! Layer", #16760) is untouched by this.

use photocraft_engine::Session;
use photocraft_engine::commands;
use serde_json::json;

const CMD: &str = "layer.new.backgroundFromLayer";
const OPPOSITE: &str = "layer.new.layerFromBackground";

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

fn has_background(s: &Session) -> bool {
    s.active().unwrap().doc.background().is_some()
}

/// A document whose layers can be made the Background: `file.new` starts with a white
/// Background, and the opposite conversion turns it into a normal layer ("Layer 0", with "A"
/// above it) so `backgroundFromLayer` has a Background-free document to work on.
fn document_for_conversion() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    s.execute(OPPOSITE, json!({})).unwrap();
    assert!(!has_background(&s), "the fixture has no Background to convert onto");
    s.execute("layer.new.layer", json!({"name": "A"})).unwrap();
    s
}

/// A document that still has its white Background, with "A" above it.
fn document_with_background_first() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    assert!(has_background(&s), "the fixture starts with a Background");
    s.execute("layer.new.layer", json!({"name": "A"})).unwrap();
    s
}

#[test]
fn background_from_layer_adds_one_history_state_named_convert_to_background() {
    let mut s = document_for_conversion();
    let before = history(&s);
    s.execute(CMD, json!({})).unwrap();
    let after = history(&s);
    assert_eq!(after.len(), before.len() + 1, "exactly one new state, not two: {after:?}");
    assert_eq!(after.last().map(String::as_str), Some("Convert to Background"), "{after:?}");
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Convert to Background"));
    assert!(has_background(&s), "the layer became the Background");
}

#[test]
fn undo_and_redo_step_over_the_conversion_and_keep_its_name() {
    let mut s = document_for_conversion();
    s.execute(CMD, json!({})).unwrap();
    let after = history(&s);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(!has_background(&s), "one undo makes the layer normal again");
    s.execute("edit.redo", json!({})).unwrap();
    assert!(has_background(&s), "redo converts it again");
    assert_eq!(history(&s), after, "redo keeps the state's name");
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Convert to Background"));
}

#[test]
fn the_conversion_after_layer_from_background_keeps_make_layer_and_adds_one_state() {
    let mut s = document_with_background_first();
    // The opposite conversion first (menu click, `{}`): its state stays named "Make Layer".
    s.execute(OPPOSITE, json!({})).unwrap();
    let after_opposite = history(&s);
    assert_eq!(after_opposite.last().map(String::as_str), Some("Make Layer"), "{after_opposite:?}");
    // Then convert a layer back to the Background.
    s.execute(CMD, json!({})).unwrap();
    let after = history(&s);
    assert_eq!(after.len(), after_opposite.len() + 1, "one state for the conversion: {after:?}");
    assert_eq!(after.last().map(String::as_str), Some("Convert to Background"), "{after:?}");
    assert_eq!(after[after.len() - 2], "Make Layer", "the opposite conversion's name is untouched: {after:?}");
}

#[test]
fn the_command_label_reads_background_from_layer_like_the_menu_row() {
    let spec = commands::find(CMD).expect("the command is registered");
    assert_eq!(spec.label, "Background from Layer");
}
