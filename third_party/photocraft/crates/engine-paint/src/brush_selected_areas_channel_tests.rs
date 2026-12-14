//! #17641: a saved alpha channel stores the gray it shows. Selected Areas reads its black as
//! selected, so every tool and blend mode paints it as it does a Masked Areas channel.

use crate::Session;
use serde_json::{Value, json};

fn session(indicates: &str) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 32, "background": "white"})).unwrap();
    s.execute("channel.new", json!({"name": "Alpha 1"})).unwrap();
    s.execute("channel.options", json!({"channel": "Alpha 1", "indicates": indicates})).unwrap();
    s
}

fn plane(s: &Session) -> Vec<f32> {
    let doc = &s.active().unwrap().doc;
    doc.channels[0].surface.read_region(doc.bounds())
}

fn loaded(s: &mut Session) -> Vec<f32> {
    s.execute("select.loadSelection", json!({"channel": "Alpha 1"})).unwrap();
    let doc = &s.active().unwrap().doc;
    doc.selection.as_ref().map_or_else(|| vec![0.0; plane(s).len()], |m| m.read_region(doc.bounds()))
}

fn dab(x: f64, color: &str, extra: &Value) -> Value {
    let mut p = json!({"points": [[x, 12.5]], "size": 7, "hardness": 1, "opacity": 1, "flow": 1, "color": color});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    p
}

#[test]
fn switching_color_indicates_inverts_the_plane_and_keeps_its_selection() {
    let mut s = session("masked");
    s.execute("paint.stroke", dab(12.5, "#767676", &json!({}))).unwrap();
    let masked = plane(&s);
    let selection = loaded(&mut s);
    s.execute("channel.options", json!({"channel": "Alpha 1", "indicates": "selected"})).unwrap();
    let selected = plane(&s);
    assert!(masked.iter().zip(&selected).all(|(m, v)| (m + v - 1.0).abs() <= 0.5 / 255.0), "the shown gray inverts: 118 reads 137, 0 reads 255");
    assert_eq!(loaded(&mut s), selection, "the channel loads the same selection");
    s.execute("channel.options", json!({"channel": "Alpha 1", "indicates": "selected"})).unwrap();
    assert_eq!(plane(&s), selected, "choosing the same option changes nothing");
    s.execute("channel.options", json!({"channel": "Alpha 1", "indicates": "masked"})).unwrap();
    assert_eq!(plane(&s), masked, "switching back restores the plane");
}

#[test]
fn brush_black_selects_on_selected_areas_and_white_on_masked_areas() {
    for (indicates, black, white) in [("selected", 1.0, 0.0), ("masked", 0.0, 1.0)] {
        let mut s = session(indicates);
        for (color, x) in [("#000000", 12.5), ("#ffffff", 32.5)] {
            let p = dab(x, color, &json!({}));
            let live = crate::brush_cmds::LiveStroke::begin(&s, &p).unwrap();
            s.execute("paint.stroke", p).unwrap();
            assert_eq!(live.doc.channels[0].surface.read_region(s.active().unwrap().doc.bounds()), plane(&s), "live preview matches the stroke");
        }
        let sel = loaded(&mut s);
        let at = |x: usize| sel[12 * 64 + x];
        assert_eq!((at(12), at(32), at(52)), (black, white, 0.0), "{indicates}: black, white, untouched");
    }
}

/// Every writer paints the shown gray: on either option the same strokes leave the same plane
/// (from the same shown gray), and the loaded selections are each other's inverse.
#[test]
fn every_tool_and_blend_mode_paints_the_shown_gray_on_either_option() {
    let strokes = [
        ("paint.stroke", dab(8.5, "#000000", &json!({}))),
        ("paint.stroke", dab(20.5, "#666666", &json!({"mode": "multiply"}))),
        ("paint.stroke", dab(32.5, "#333333", &json!({"mode": "screen"}))),
        ("paint.stroke", dab(44.5, "#000000", &json!({"mode": "lighten"}))),
        ("paint.pencil", json!({"points": [[56.5, 12.5]], "size": 5, "color": "#000000"})),
        ("paint.stroke", dab(20.5, "#000000", &json!({"erase": true}))),
        ("paint.stroke", dab(32.5, "#000000", &json!({"mode": "clear"}))),
    ];
    let mut planes = Vec::new();
    let mut selections = Vec::new();
    for indicates in ["masked", "selected"] {
        let mut s = session(indicates);
        // The same shown start, 50 % gray, under both options.
        s.execute("edit.fill", json!({"color": "#808080", "target": {"channel": 0}})).unwrap();
        s.tools.foreground = [0.0, 0.0, 0.0, 1.0];
        s.tools.background = [0.0, 0.0, 0.0, 1.0];
        for (id, p) in &strokes {
            s.execute(id, p.clone()).unwrap();
        }
        planes.push(plane(&s));
        selections.push(loaded(&mut s));
    }
    assert_eq!(planes[0], planes[1], "the stored gray does not depend on Color Indicates");
    assert!(planes[0].iter().any(|v| *v < 0.25) && planes[0].iter().any(|v| *v > 0.5), "the strokes changed the plane");
    assert!(selections[0].iter().zip(&selections[1]).all(|(m, v)| (m + v - 1.0).abs() <= 1.0 / 255.0), "Selected Areas loads the inverse");
}

#[test]
fn save_selection_combines_strengths_on_a_selected_areas_channel() {
    let mut s = session("selected");
    s.execute("select.rect", json!({"x": 2, "y": 2, "width": 8, "height": 8})).unwrap();
    s.execute("select.saveSelection", json!({"channel": "Alpha 1", "operation": "replace"})).unwrap();
    assert_eq!(s.active().unwrap().doc.channels[0].surface.sample_channel(4, 4, 0), 0.0, "the saved selection shows black");
    s.execute("select.rect", json!({"x": 30, "y": 2, "width": 8, "height": 8})).unwrap();
    s.execute("select.saveSelection", json!({"channel": "Alpha 1", "operation": "add"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    let sel = loaded(&mut s);
    let at = |x: usize| sel[4 * 64 + x];
    assert_eq!((at(4), at(32), at(20)), (1.0, 1.0, 0.0), "both rectangles load selected, the rest not");
}

#[test]
fn new_selected_areas_channel_starts_white_with_nothing_selected() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
    s.execute("channel.new", json!({"name": "Alpha 1", "indicates": "selected"})).unwrap();
    assert!(plane(&s).iter().all(|v| *v == 1.0), "an empty Selected Areas channel shows white");
    s.execute("select.deselect", json!({})).unwrap();
    assert!(loaded(&mut s).iter().all(|v| *v == 0.0), "and loads nothing");

    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
    s.execute("channel.new", json!({"name": "Alpha 2", "indicates": "selected", "fill": "selection"})).unwrap();
    let doc = &s.active().unwrap().doc;
    assert_eq!((doc.channels[1].surface.sample_channel(1, 1, 0), doc.channels[1].surface.sample_channel(8, 8, 0)), (0.0, 1.0), "the selection shows black");
}

#[test]
fn targeted_object_form_loads_like_the_string_form() {
    let mut s = session("selected");
    s.execute("paint.stroke", dab(12.5, "#000000", &json!({}))).unwrap();
    let mut loads = Vec::new();
    for channel in [json!("targeted"), json!({"targeted": true})] {
        s.execute("select.loadSelection", json!({"channel": channel})).unwrap();
        let doc = &s.active().unwrap().doc;
        loads.push(doc.selection.as_ref().unwrap().read_region(doc.bounds()));
    }
    assert_eq!(loads[0][12 * 64 + 12], 1.0, "the black dab loads selected");
    assert_eq!(loads[0], loads[1], "both forms load the same selection");
}
