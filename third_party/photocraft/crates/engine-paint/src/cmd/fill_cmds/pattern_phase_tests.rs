//! #17468: Edit › Fill with a pattern ignores a `phase` a script or a recorded step carries, as the
//! reference application does: the tiles always start at the canvas's top-left pixel, and a
//! malformed or out-of-range phase is no error. `scale` and `angle` still apply.

use super::*;
use serde_json::json;

/// The 20 × 20 test pattern: red, green, blue and black quadrants and one white pixel at 0,0.
/// Leaves a white 400 × 300 RGB document active and returns the pattern's id.
fn session_with_pattern() -> (Session, String) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20, "depth": 8, "mode": "rgb", "background": "white"})).unwrap();
    for (x, y, w, color) in [(0, 0, 10, "#ff0000"), (10, 0, 10, "#00ff00"), (0, 10, 10, "#0000ff"), (10, 10, 10, "#000000"), (0, 0, 1, "#ffffff")] {
        s.execute("select.rect", json!({"x": x, "y": y, "width": w, "height": w})).unwrap();
        s.execute(CMD, json!({"contents": "color", "color": color})).unwrap();
    }
    s.execute("select.deselect", json!({})).unwrap();
    let id = s.execute("edit.definePattern", json!({"name": "Phase quadrants"})).unwrap()["pattern"].as_str().unwrap().to_string();
    s.execute("file.new", json!({"width": 400, "height": 300, "depth": 8, "mode": "rgb", "background": "white"})).unwrap();
    (s, id)
}

/// Row `y`, x 0-45 of the active layer as letters: R, G, B, K (black), W (white).
fn row(s: &Session, y: i32) -> String {
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..46)
        .map(|x| match surf.rgba(x, y).map(|c| c > 0.5) {
            [true, false, false, _] => 'R',
            [false, true, false, _] => 'G',
            [false, false, true, _] => 'B',
            [false, false, false, _] => 'K',
            [true, true, true, _] => 'W',
            _ => '?',
        })
        .collect()
}

/// Every pixel of the active layer, to compare two fills.
fn pixels(s: &Session) -> Vec<f32> {
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..300).flat_map(|y| (0..400).flat_map(move |x| surf.rgba(x, y))).collect()
}

fn fill(extra: Value) -> Vec<f32> {
    let (mut s, id) = session_with_pattern();
    let mut p = json!({"contents": "pattern", "pattern": id});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    s.execute(CMD, p).unwrap();
    pixels(&s)
}

#[test]
fn a_phase_leaves_the_tiles_at_the_canvas_origin() {
    let (mut s, id) = session_with_pattern();
    s.execute(CMD, json!({"contents": "pattern", "pattern": id, "phase": [30, 20]})).unwrap();
    let want = "WRRRRRRRRRGGGGGGGGGGWRRRRRRRRRGGGGGGGGGGWRRRRR";
    assert_eq!(row(&s, 0), want);
    assert_eq!(row(&s, 20), want);
}

#[test]
fn any_phase_value_paints_what_no_phase_paints() {
    let without = fill(json!({}));
    for phase in [json!([30, 20]), json!([1e39, 0]), json!([0, -1e300]), json!([1]), json!([1, "x"]), json!("x"), json!({"x": 1}), Value::Null] {
        assert_eq!(fill(json!({"phase": phase})), without, "phase {phase}");
    }
}

#[test]
fn scale_and_angle_still_place_the_pattern() {
    let plain = fill(json!({}));
    for extra in [json!({"scale": 200}), json!({"angle": 45})] {
        let placed = fill(extra.clone());
        assert_ne!(placed, plain, "{extra} changes the fill");
        let mut with_phase = extra.clone();
        with_phase["phase"] = json!([30, 20]);
        assert_eq!(fill(with_phase), placed, "{extra} with a phase");
    }
}
