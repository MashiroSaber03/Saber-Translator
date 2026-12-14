//! #17623: a change to an adjustment layer's settings is the History state "Modify <kind> Layer",
//! with the label that names the kind's "New <kind> Layer" state, as the reference application
//! records it, instead of "Modify Adjustment" for every kind.

use serde_json::{Value, json};

use crate::Session;

/// The kinds of `layer.newAdjustmentLayer.<kind>`.
const KINDS: [&str; 16] = [
    "brightnessContrast",
    "levels",
    "curves",
    "exposure",
    "vibrance",
    "hueSaturation",
    "colorBalance",
    "blackWhite",
    "photoFilter",
    "channelMixer",
    "colorLookup",
    "invert",
    "posterize",
    "threshold",
    "gradientMap",
    "selectiveColor",
];

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    s
}

/// Runs `cmd` and returns the one History state it added.
fn step(s: &mut Session, cmd: &str, p: Value) -> String {
    let before = s.active().unwrap().history.entries().len();
    s.execute(cmd, p).unwrap_or_else(|e| panic!("{cmd}: {e}"));
    let mut added = s.active().unwrap().history.entries()[before..].to_vec();
    assert_eq!(added.len(), 1, "{cmd}: one History state, got {added:?}");
    added.remove(0)
}

#[test]
fn a_change_is_named_after_the_kind_as_its_new_layer_state_is() {
    for kind in KINDS {
        let mut s = session();
        let created = step(&mut s, &format!("layer.newAdjustmentLayer.{kind}"), json!({}));
        let label = created.strip_prefix("New ").and_then(|l| l.strip_suffix(" Layer")).unwrap_or_else(|| panic!("{kind}: created as {created:?}"));
        // No params resets the layer to its defaults: a change every kind takes.
        assert_eq!(step(&mut s, "layer.setAdjustment", json!({})), format!("Modify {label} Layer"), "{kind}");
    }
}

#[test]
fn an_eyedropper_change_takes_the_same_name() {
    let mut s = session();
    step(&mut s, "layer.newAdjustmentLayer.curves", json!({}));
    let picked = json!({"eyedropper": {"point": "white", "color": [0.8, 0.8, 0.8]}});
    assert_eq!(step(&mut s, "layer.setAdjustment", picked), "Modify Curves Layer");
}
