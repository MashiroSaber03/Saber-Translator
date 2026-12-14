//! #17633: `.` (Next Brush) on the last preset of the Brushes panel's order and `,` (Previous
//! Brush) on the first stop there: the brush and the current preset stay, with no error.

use serde_json::Value;

use crate::Session;

fn preset(name: &str, group: &str, size: f32) -> photocraft_paint::BrushPreset {
    photocraft_paint::BrushPreset {
        name: name.into(),
        brush: photocraft_paint::BrushSettings { size, ..Default::default() },
        builtin: false,
        group: group.into(),
        folder: Vec::new(),
        captures: Default::default(),
    }
}

fn session_with(presets: Vec<photocraft_paint::BrushPreset>) -> Session {
    let mut s = crate::session();
    *s.tools.presets = std::sync::Arc::new(presets);
    s.tools.current_preset = None;
    s
}

fn picked(s: &Session) -> (photocraft_paint::BrushSettings, Option<String>) {
    ((*s.tools.brush).clone(), s.tools.current_preset.clone())
}

#[test]
fn next_on_the_last_preset_and_previous_on_the_first_change_nothing() {
    let mut s = session_with(vec![preset("One", "", 11.0), preset("Two", "", 22.0), preset("Three", "", 33.0)]);
    for (jump, key) in [("tools.lastBrush", "tools.nextBrush"), ("tools.firstBrush", "tools.previousBrush")] {
        s.execute(jump, Value::Null).unwrap();
        let before = picked(&s);
        for _ in 0..2 {
            let r = s.execute(key, Value::Null).expect("no error at the end of the list");
            assert_eq!(r["unchanged"], true, "{key} after {jump}");
            assert_eq!(picked(&s), before, "{key} after {jump}: brush and current preset stay");
        }
    }
}

#[test]
fn the_end_is_the_panel_order_not_the_saved_order() {
    // The panel lists G1 (a, c) before G2 (b): c is last saved but not last listed.
    let mut s = session_with(vec![preset("a", "G1", 1.0), preset("b", "G2", 2.0), preset("c", "G1", 3.0)]);
    s.execute("tools.setBrush", serde_json::json!({"preset": "c"})).unwrap();
    let before = picked(&s);
    s.execute("tools.nextBrush", Value::Null).unwrap();
    assert_ne!(picked(&s), before, "Next from a preset inside the list still moves");
    let at_end = picked(&s);
    s.execute("tools.nextBrush", Value::Null).unwrap();
    assert_eq!(picked(&s), at_end, "Next on the last preset listed stays");
    s.execute("tools.setBrush", serde_json::json!({"preset": "a"})).unwrap();
    let at_start = picked(&s);
    s.execute("tools.previousBrush", Value::Null).unwrap();
    assert_eq!(picked(&s), at_start, "Previous on the first preset listed stays");
}
