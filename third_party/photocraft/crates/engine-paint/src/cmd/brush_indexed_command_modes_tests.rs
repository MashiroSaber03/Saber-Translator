//! #17604: in Indexed Color, Multiply / Darken / Behind paint as Threshold; in Bitmap, Multiply does.

use serde_json::json;

use photocraft_color::ColorMode;

use super::*;

fn rgba(s: &Session, x: i32, y: i32) -> [f32; 4] {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
}

/// A mostly-blue Indexed document whose Exact table also holds red (and white).
fn indexed_blue_with_red() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 2, "height": 2, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": false})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
    s
}

fn bitmap_black() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "mode": "bitmap", "depth": 1, "background": "black"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Bitmap);
    s
}

fn stroke_hard(s: &mut Session, color: &str, mode: &str) {
    s.execute(
        "paint.stroke",
        json!({"points": [[4, 10], [36, 10]], "size": 8, "color": color, "mode": mode, "brush": {"hardness": 1.0, "smoothing": {"amount": 0.0}}}),
    )
    .unwrap_or_else(|e| panic!("paint.stroke mode={mode}: {e}"));
}

#[test]
fn indexed_multiply_darken_and_behind_paint_as_threshold() {
    for mode in ["multiply", "darken", "behind"] {
        let mut s = indexed_blue_with_red();
        stroke_hard(&mut s, "#ff0000", mode);
        let c = rgba(&s, 20, 10);
        assert!(c[0] > 0.9 && c[1] < 0.1 && c[2] < 0.1 && c[3] > 0.9, "{mode}: red over blue as Threshold, got {c:?}");
    }
}

#[test]
fn bitmap_multiply_paints_as_threshold() {
    let mut s = bitmap_black();
    stroke_hard(&mut s, "#ffffff", "multiply");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9 && c[1] > 0.9 && c[2] > 0.9, "white multiply over black as Threshold, got {c:?}");
}

#[test]
fn indexed_clear_still_clears() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 2, "height": 2, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": true})).unwrap();
    // Promoting the Background is refused in Indexed (and conversion flattens), so Clear gets a new
    // layer above it, filled blue, and can write transparency there.
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    let before = rgba(&s, 20, 10);
    assert!(before[2] > 0.9, "setup is blue: {before:?}");
    s.execute("paint.stroke", json!({"points": [[4, 10], [36, 10]], "size": 8, "mode": "clear", "brush": {"hardness": 1.0, "smoothing": {"amount": 0.0}}}))
        .unwrap();
    let after = rgba(&s, 20, 10);
    assert!(after[3] < 0.1, "Clear clears to transparent: {after:?}");
}

fn bitmap_white() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "mode": "bitmap", "depth": 1, "background": "white"})).unwrap();
    s
}

#[test]
fn bitmap_darken_paints_only_black() {
    let mut s = bitmap_black();
    stroke_hard(&mut s, "#ffffff", "darken");
    let c = rgba(&s, 20, 10);
    assert!(c[0] < 0.1, "white Darken leaves black unchanged, got {c:?}");

    let mut s = bitmap_white();
    stroke_hard(&mut s, "#000000", "darken");
    let c = rgba(&s, 20, 10);
    assert!(c[0] < 0.1, "black Darken paints black over white, got {c:?}");
}

#[test]
fn bitmap_lighten_paints_only_white() {
    let mut s = bitmap_white();
    stroke_hard(&mut s, "#000000", "lighten");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9, "black Lighten leaves white unchanged, got {c:?}");

    let mut s = bitmap_black();
    stroke_hard(&mut s, "#ffffff", "lighten");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9, "white Lighten paints white over black, got {c:?}");
}

#[test]
fn dissolve_is_not_remapped_in_bitmap_or_indexed() {
    // Dissolve at full opacity paints every dab pixel like Normal: it must not be taken for Threshold.
    let mut s = bitmap_black();
    stroke_hard(&mut s, "#ffffff", "dissolve");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9, "Bitmap Dissolve paints white over black, got {c:?}");

    let mut s = indexed_blue_with_red();
    stroke_hard(&mut s, "#ff0000", "dissolve");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9 && c[2] < 0.1, "Indexed Dissolve paints red over blue, got {c:?}");
}

/// Indexed, blue with a red and a black corner tile: Multiply red on blue gives black, which the
/// table holds, so a stroke that keeps Multiply is told apart from one that paints as Threshold.
fn indexed_blue_red_black() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    for (x, color) in [(0, "#ff0000"), (2, "#000000")] {
        s.execute("select.rect", json!({"x": x, "y": 0, "width": 2, "height": 2, "antiAlias": false})).unwrap();
        s.execute("edit.fill", json!({"color": color})).unwrap();
    }
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": false})).unwrap();
    s
}

#[test]
fn the_remap_is_the_brushs_only() {
    // Brush Multiply paints as Threshold: red.
    let mut s = indexed_blue_red_black();
    stroke_hard(&mut s, "#ff0000", "multiply");
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9 && c[2] < 0.1, "Brush Multiply paints red, got {c:?}");

    // The Pencil is not part of #17604 and keeps Multiply: red on blue darkens to black.
    let mut s = indexed_blue_red_black();
    s.execute("paint.pencil", json!({"points": [[4, 10], [36, 10]], "size": 8, "color": "#ff0000", "mode": "multiply"})).unwrap();
    let c = rgba(&s, 20, 10);
    assert!(c[0] < 0.1 && c[2] < 0.1, "Pencil Multiply keeps its mode, got {c:?}");
}

/// The remap reads the resolved brush, so a mode given in `brush` or stored with `tools.setBrush`
/// paints as Threshold too, not only the top-level `mode`.
#[test]
fn a_nested_or_stored_brush_mode_paints_as_threshold() {
    let mut s = indexed_blue_red_black();
    s.execute(
        "paint.stroke",
        json!({"points": [[4, 10], [36, 10]], "size": 8, "color": "#ff0000", "brush": {"mode": "Multiply", "hardness": 1.0, "smoothing": {"amount": 0.0}}}),
    )
    .unwrap();
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9 && c[2] < 0.1, "brush.mode Multiply paints red, got {c:?}");

    let mut s = indexed_blue_red_black();
    s.execute("tools.setBrush", json!({"brush": {"mode": "Darken"}})).unwrap();
    s.execute("paint.stroke", json!({"points": [[4, 10], [36, 10]], "size": 8, "color": "#ff0000", "brush": {"hardness": 1.0, "smoothing": {"amount": 0.0}}}))
        .unwrap();
    let c = rgba(&s, 20, 10);
    assert!(c[0] > 0.9 && c[2] < 0.1, "a stored Darken paints red, got {c:?}");
}

/// Dissolve with `behind` set (the options bar sets both) is not taken for Behind: it keeps
/// painting by opacity instead of the 50 % switch, so 40 % still paints (no transparent index, so
/// partial paint is kept).
#[test]
fn dissolve_with_behind_keeps_its_opacity() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 2, "height": 2, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": false})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute(
        "paint.stroke",
        json!({"points": [[4, 10], [36, 10]], "size": 8, "color": "#ff0000", "opacity": 0.4, "brush": {"mode": "Dissolve", "behind": true, "hardness": 1.0, "smoothing": {"amount": 0.0}}}),
    )
    .unwrap();
    let painted = (4..36).filter(|&x| rgba(&s, x, 10)[3] > 0.0).count();
    assert!(painted > 0, "Dissolve behind at 40 % still paints some pixels");
}
