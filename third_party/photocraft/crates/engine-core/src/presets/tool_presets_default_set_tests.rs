//! #17812: the default tool presets cover the reference application's tools, none of them the
//! Brush, Eraser or Clone Stamp, and presets a user saved stay as they were.

use serde_json::{Value, json};

use crate::Session;
use crate::presets::PresetsExt;

/// The tools the reference application's default set has presets for, in its list order.
const DEFAULT_TOOLS: &[&str] = &[
    "healing",
    "rectMarquee",
    "magneticLasso",
    "crop",
    "paintBucket",
    "pen",
    "type",
    "verticalType",
    "rectangle",
    "ellipseShape",
    "polygon",
    "line",
    "customShape",
    "gradient",
    "backgroundEraser",
];

fn listed(s: &mut Session, tool: Option<&str>) -> Vec<Value> {
    let params = tool.map_or_else(|| json!({}), |t| json!({ "tool": t }));
    let r = s.execute("tool.presets.list", params).unwrap();
    r["presets"].as_array().unwrap().clone()
}

fn assert_no_painting_presets(s: &mut Session, when: &str) {
    for tool in ["brush", "eraser", "cloneStamp"] {
        let presets = listed(s, Some(tool));
        assert!(presets.is_empty(), "{when}: the {tool} tool has no default presets, got {presets:?}");
    }
}

#[test]
fn a_fresh_session_and_reset_give_no_brush_eraser_or_clone_stamp_presets() {
    let mut s = crate::session();
    assert_no_painting_presets(&mut s, "fresh");
    s.execute("tool.presets.new", json!({"name": "Mine", "tool": "brush", "options": {}})).unwrap();
    s.execute("tool.presets.reset", json!({})).unwrap();
    assert_no_painting_presets(&mut s, "after Reset Tool Presets");
}

/// Each listed tool has a preset, no other tool has one, and the tools come in the reference's
/// order, fresh and after Reset Tool Presets alike.
#[test]
fn the_default_set_covers_the_reference_tools_in_order() {
    let mut s = crate::session();
    for when in ["fresh", "after Reset Tool Presets"] {
        if when != "fresh" {
            s.execute("tool.presets.reset", json!({})).unwrap();
        }
        let mut order: Vec<String> = Vec::new();
        for preset in listed(&mut s, None) {
            let tool = preset["tool"].as_str().unwrap().to_string();
            if order.last() != Some(&tool) {
                assert!(!order.contains(&tool), "{when}: the {tool} presets sit together: {order:?}");
                order.push(tool);
            }
        }
        assert_eq!(order, DEFAULT_TOOLS, "{when}: the tools with default presets");
    }
}

/// Saved presets replace the default set as they are: the new defaults neither drop nor join them.
#[test]
fn presets_a_user_saved_are_kept() {
    let mut s = crate::session();
    let saved = json!([
        {"name": "My Soft Round", "tool": "brush", "options": {"brush": {"size": 80.0, "hardness": 0.0}}},
        {"name": "My Marquee", "tool": "rectMarquee", "options": {"toolOptions": {"feather": 3.0}}},
    ]);
    s.load_presets_json(json!({ "tool_presets": saved }));
    let names: Vec<&str> = s.presets().tool_presets.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["My Soft Round", "My Marquee"], "the saved presets load unchanged");
    assert_eq!(listed(&mut s, Some("brush")).len(), 1, "the saved Brush preset is kept");
}
