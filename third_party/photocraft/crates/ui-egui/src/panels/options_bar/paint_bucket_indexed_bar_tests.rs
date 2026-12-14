//! #17748: in an Indexed Color document the Paint Bucket's Mode reads "Threshold" with only Threshold and Dissolve
//! enabled, and Anti-alias keeps its checked state greyed. Opacity, Tolerance and Contiguous stay enabled; RGB, CMYK,
//! Lab and Grayscale documents keep today's bar.

use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use egui_kittest::{Harness, Node};
use photocraft_doc::BlendMode;
use serde_json::json;

use super::bucket_mode_entries;
use crate::PhotocraftApp;
use crate::options_bar_mode_wheel_tests::harness;
use crate::panels::options_bar::paint::PaintMode;
use crate::state::Tool;

const INDEXED: &str = "image.mode.indexedColor";

/// The Paint Bucket in a new RGB document; `convert` runs a mode command on it first.
fn bar(convert: Option<(&str, serde_json::Value)>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(Tool::PaintBucket);
    if let Some((id, params)) = convert {
        h.state_mut().run(id, params).unwrap();
    }
    h.run_steps(4);
    h
}

fn indexed() -> Harness<'static, Box<PhotocraftApp>> {
    bar(Some((INDEXED, json!({"palette": "exact", "forced": "none", "dither": "none"}))))
}

/// The Mode list as (label, enabled), a separator as "|".
fn rows(app: &PhotocraftApp) -> Vec<(String, bool)> {
    bucket_mode_entries(app).iter().map(|e| if e.is_separator() { ("|".into(), false) } else { (e.label().as_str().to_owned(), e.is_enabled()) }).collect()
}

/// The options bar's control named `name` ("Opacity:" in the Photoshop-look themes).
fn control<'a>(h: &'a Harness<'_, Box<PhotocraftApp>>, role: Role, name: &str) -> Node<'a> {
    h.query_all_by_role(role).find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == name)).unwrap_or_else(|| panic!("{name}"))
}

#[test]
fn indexed_mode_list_reads_threshold_with_only_threshold_and_dissolve_enabled() {
    let h = indexed();
    let rows = rows(h.state());
    let labels: Vec<&str> = rows.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(
        labels,
        [
            "Threshold",
            "Dissolve",
            "Behind",
            "Clear",
            "|",
            "Darken",
            "Multiply",
            "Color Burn",
            "Linear Burn",
            "Darker Color",
            "|",
            "Lighten",
            "Screen",
            "Color Dodge",
            "Linear Dodge (Add)",
            "Lighter Color",
            "|",
            "Overlay",
            "Soft Light",
            "Hard Light",
            "Vivid Light",
            "Linear Light",
            "Pin Light",
            "Hard Mix",
            "|",
            "Difference",
            "Exclusion",
            "Subtract",
            "Divide",
            "|",
            "Hue",
            "Saturation",
            "Color",
            "Luminosity"
        ]
    );
    let enabled: Vec<&str> = rows.iter().filter(|(_, on)| *on).map(|(l, _)| l.as_str()).collect();
    assert_eq!(enabled, ["Threshold", "Dissolve"]);
    let shown = h.query_all_by_role(Role::ComboBox).find(|n| n.value().as_deref() == Some("Threshold"));
    assert!(shown.is_some(), "the Mode dropdown reads Threshold");
    let o = &h.state().ui.tool_options;
    assert_eq!((o.bucket_blend_mode, o.bucket_behind, o.bucket_clear), (BlendMode::Normal, false, false), "the stored mode stays Normal");
    assert!(bucket_mode_entries(h.state()).iter().any(|e| e.value() == Some(&PaintMode::Blend(BlendMode::Normal))));
}

#[test]
fn indexed_greys_anti_alias_and_keeps_the_other_controls() {
    let h = indexed();
    assert!(h.state().ui.tool_options.anti_alias, "Anti-alias keeps its checked state");
    let aa = control(&h, Role::CheckBox, "Anti-alias");
    assert!(aa.accesskit_node().is_disabled(), "Anti-alias is greyed");
    assert!(!control(&h, Role::CheckBox, "Contiguous").accesskit_node().is_disabled());
    for name in ["Opacity", "Tolerance"] {
        let node = h.query_all_by_label_contains(name).next().unwrap_or_else(|| panic!("{name}"));
        assert!(!node.accesskit_node().is_disabled(), "{name} stays enabled");
    }
}

#[test]
fn other_modes_keep_the_bar() {
    let cases: [Option<(&str, serde_json::Value)>; 4] =
        [None, Some(("image.mode.cmyk", json!({}))), Some(("image.mode.lab", json!({}))), Some(("image.mode.grayscale", json!({})))];
    for convert in cases {
        let what = format!("{convert:?}");
        let h = bar(convert);
        let rows = rows(h.state());
        assert_eq!(rows.first().map(|(l, _)| l.as_str()), Some("Normal"), "{what}");
        assert!(rows.iter().filter(|(l, _)| l != "|" && l != "Behind" && l != "Clear").all(|(_, on)| *on), "{what}: every blend mode enabled");
        assert!(!control(&h, Role::CheckBox, "Anti-alias").accesskit_node().is_disabled(), "{what}: Anti-alias enabled");
    }
}
