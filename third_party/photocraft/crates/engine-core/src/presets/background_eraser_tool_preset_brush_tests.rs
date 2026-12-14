//! #18061: a Background Eraser tool preset keeps the brush tip along with the tool's own options,
//! and a preset saved before the fix (no tip) leaves the size alone.

use serde_json::json;

use crate::Session;
use crate::presets::PresetsExt;
use crate::presets::tools::ToolPreset;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s
}

/// The session brush, as the options bar and the Brush settings leave it (`tools.setBrush` sets
/// these fields too, but that command lives in the paint crate, which these tests do not load).
fn set_tip(s: &mut Session, size: f32, hardness: f32, spacing: f32, angle: f32, roundness: f32) {
    let brush = &mut s.tools.brush;
    brush.size = size;
    brush.hardness = hardness;
    brush.spacing = spacing;
    brush.angle = angle;
    brush.roundness = roundness;
}

fn new_preset(s: &mut Session) -> String {
    let r = s
        .execute(
            "tool.presets.new",
            json!({
                "tool": "backgroundEraser",
                "options": {"toolOptions": {"bg_sampling": "once", "bg_limits": "findEdges", "bg_tolerance": 77.0, "bg_protect_fg": false}}
            }),
        )
        .unwrap();
    r["name"].as_str().unwrap().to_string()
}

fn stored(s: &Session, name: &str) -> ToolPreset {
    s.presets().tool_presets.iter().find(|p| p.name == name).expect("the preset just saved").clone()
}

/// The tip is what `tool.presets.select` applies through `tools.setBrush` (in the paint crate), so
/// here it only has to be stored: size, hardness, spacing, angle and roundness, the fields the
/// issue names.
#[test]
fn a_background_eraser_preset_stores_the_brush_tip() {
    let mut s = session();
    set_tip(&mut s, 13.0, 0.8, 0.25, 30.0, 0.6);
    let name = new_preset(&mut s);
    let options = stored(&s, &name).options;
    let tip = &options["brush"];
    assert_eq!(tip["size"], json!(13.0), "the tip's size is stored: {options}");
    assert_eq!(tip["hardness"].as_f64().unwrap() as f32, 0.8, "the tip's hardness is stored: {options}");
    assert_eq!(tip["spacing"], json!(0.25), "the tip's spacing is stored: {options}");
    assert_eq!(tip["angle"], json!(30.0), "the tip's angle is stored: {options}");
    assert_eq!(tip["roundness"].as_f64().unwrap() as f32, 0.6, "the tip's roundness is stored: {options}");
    assert_eq!(options["toolOptions"]["bg_tolerance"], json!(77.0), "the tool's own options are stored too: {options}");
}

/// A preset saved before the fix has no `brush` at all; choosing it must not touch the size.
#[test]
fn a_background_eraser_preset_saved_without_a_tip_leaves_the_size_alone() {
    let mut s = session();
    s.presets_mut().tool_presets.push(ToolPreset {
        name: "Before".into(),
        tool: "backgroundEraser".into(),
        options: json!({"toolOptions": {"bg_tolerance": 30.0}}),
    });
    s.tools.brush.size = 40.0;
    let r = s.execute("tool.presets.select", json!({"preset": "Before"})).unwrap();
    assert_eq!(s.tools.brush.size, 40.0, "a preset without a tip leaves the size as it is");
    assert_eq!(r["options"]["toolOptions"]["bg_tolerance"], json!(30.0), "its options still apply: {r}");
}

/// The tip is stored for this tool only; a tool without one stores its own options alone.
#[test]
fn a_tool_without_a_tip_still_stores_only_its_own_options() {
    let mut s = session();
    let r = s.execute("tool.presets.new", json!({"tool": "crop"})).unwrap();
    let options = stored(&s, r["name"].as_str().unwrap()).options;
    assert!(options.get("brush").is_none(), "a crop preset carries no brush: {options}");
}
