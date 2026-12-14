//! Edit › Fill on the Quick Mask refuses what the reference application refuses there (#17489): a colour-only blend
//! mode, Preserve Transparency and History contents. The channel and the history stay as they were; pixel layers
//! keep filling with the same options, and the Preserve fill keys still fill the Quick Mask.

use crate::Session;
use serde_json::{Value, json};

const REFUSED_MODES: [&str; 6] = ["hue", "saturation", "color", "luminosity", "darkerColor", "lighterColor"];

/// An RGB 8-bit document in Quick Mask mode, the channel filled 50 % grey (one history state to fill from).
fn quick_mask() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 24, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("edit.fill", json!({"contents": "gray"})).unwrap();
    s
}

fn channel(s: &Session) -> Vec<f32> {
    let d = s.active().unwrap();
    d.doc.quick_mask.as_ref().expect("in Quick Mask mode").surface.read_region(d.doc.bounds())
}

fn history_len(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

/// Each refused option, with Black so a fill that went through would show.
fn refused_params() -> Vec<Value> {
    let mut cases: Vec<Value> = REFUSED_MODES.iter().map(|m| json!({"contents": "black", "mode": m})).collect();
    cases.push(json!({"contents": "black", "preserveTransparency": true}));
    cases.push(json!({"contents": "history"}));
    cases
}

#[test]
fn refused_options_leave_the_quick_mask_and_the_history_unchanged() {
    for params in refused_params() {
        // The Channels panel's target (filled in by the session) and an explicit one.
        for explicit in [false, true] {
            let mut s = quick_mask();
            let mut p = params.clone();
            if explicit {
                p["target"] = json!("quickMask");
            }
            let (before, steps) = (channel(&s), history_len(&s));
            assert!(s.execute("edit.fill", p.clone()).is_err(), "{p}: refused");
            assert!(channel(&s) == before, "{p}: the channel is unchanged");
            assert_eq!(history_len(&s), steps, "{p}: no history state");
        }
    }
}

#[test]
fn other_modes_still_fill_the_quick_mask() {
    for mode in ["normal", "multiply", "darken", "linearBurn"] {
        let mut s = quick_mask();
        let before = channel(&s);
        s.execute("edit.fill", json!({"contents": "black", "mode": mode})).unwrap_or_else(|e| panic!("{mode}: {e}"));
        assert!(channel(&s) != before, "{mode}: the channel changed");
    }
}

#[test]
fn pixel_layers_still_take_the_refused_options() {
    for params in refused_params() {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 24, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
        s.execute("edit.fill", json!({"contents": "gray"})).unwrap();
        let steps = history_len(&s);
        s.execute("edit.fill", params.clone()).unwrap_or_else(|e| panic!("{params}: {e}"));
        assert!(history_len(&s) > steps, "{params}: one Fill state on the layer");
    }
}

#[test]
fn the_preserve_fill_keys_still_fill_the_quick_mask() {
    for key in ["edit.fillForegroundPreserve", "edit.fillBackgroundPreserve"] {
        let mut s = quick_mask();
        s.tools.foreground = [0.0, 0.0, 0.0, 1.0];
        s.tools.background = [0.0, 0.0, 0.0, 1.0];
        let before = channel(&s);
        s.execute(key, json!({})).unwrap_or_else(|e| panic!("{key}: {e}"));
        assert!(channel(&s) != before, "{key}: the channel changed");
    }
}
