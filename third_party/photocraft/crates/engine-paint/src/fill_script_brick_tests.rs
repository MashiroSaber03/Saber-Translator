//! #17428: Edit › Fill › Pattern with Script on lays the pattern out tile by tile. `edit.fill` takes `script` and the
//! script's values; Brick Fill paints rows of whole tiles from the canvas origin with every second row shifted left by
//! the row offset (50 % of the tile width by default). An unknown script is an error, not a plain fill.

use serde_json::{Value, json};

use crate::Session;

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const GREEN: [u8; 3] = [0, 255, 0];

/// The probe tile: 40 x 30, left half red, right half blue, the bottom-right 20 x 15 quarter green, so a shift, a turn
/// and a mirror all show. Defined as "probe" from a `mode` / `depth` document.
fn define_probe(s: &mut Session, mode: &str, depth: u32) {
    s.execute("file.new", json!({"width": 40, "height": 30, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    for (rect, color) in [([0, 0, 20, 30], "#ff0000"), ([20, 0, 20, 15], "#0000ff"), ([20, 15, 20, 15], "#00ff00")] {
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"contents": "color", "color": color})).unwrap();
    }
    s.execute("edit.definePattern", json!({"name": "probe", "rect": [0, 0, 40, 30]})).unwrap();
}

/// A 600 x 400 white document of `mode` / `depth` with an empty pixel layer on top (active), the probe defined.
fn session_in(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    define_probe(&mut s, mode, depth);
    s.execute("file.new", json!({"width": 600, "height": 400, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

fn session() -> Session {
    session_in("rgb", 8)
}

/// Brick Fill with both randomness values at 0 and `extra` values on top.
fn brick(extra: Value) -> Value {
    let mut p = json!({"contents": "pattern", "pattern": "probe", "script": "brickFill", "colorRandomness": 0, "brightnessRandomness": 0});
    for (k, v) in extra.as_object().into_iter().flatten() {
        p[k] = v.clone();
    }
    p
}

fn pixel(s: &Session, x: i32, y: i32) -> [f32; 4] {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
}

fn rgb8(px: [f32; 4]) -> [u8; 3] {
    [0, 1, 2].map(|c| (px[c] * 255.0).round() as u8)
}

/// The colour runs along row `y` from x 0 to 79 (two tile widths).
fn runs(s: &Session, y: i32) -> Vec<(i32, [u8; 3])> {
    let mut out: Vec<(i32, [u8; 3])> = Vec::new();
    for x in 0..80 {
        let c = rgb8(pixel(s, x, y));
        if out.last().is_none_or(|(_, last)| *last != c) {
            out.push((x, c));
        }
    }
    out
}

fn undo_label(s: &Session) -> Option<String> {
    s.active().unwrap().history.undo_label().map(str::to_string)
}

#[test]
fn brick_fill_shifts_every_second_row_by_half_a_tile() {
    let mut s = session();
    let r = s.execute("edit.fill", brick(json!({}))).unwrap();
    assert_eq!(r["script"], "brickFill");
    // Row 0 starts with the tile's left edge at x 0; row 1 (y 30-59) starts 20 px further left.
    assert_eq!(runs(&s, 3), vec![(0, RED), (20, BLUE), (40, RED), (60, BLUE)]);
    assert_eq!(runs(&s, 33), vec![(0, BLUE), (20, RED), (40, BLUE), (60, RED)]);
    // The bottom quarter shows the shift too, and row 2 lines up with row 0 again.
    assert_eq!(rgb8(pixel(&s, 5, 50)), GREEN);
    assert_eq!(runs(&s, 63), runs(&s, 3));
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
}

#[test]
fn brick_fill_differs_from_the_plain_pattern_fill() {
    let mut plain = session();
    plain.execute("edit.fill", json!({"contents": "pattern", "pattern": "probe"})).unwrap();
    let mut scripted = session();
    scripted.execute("edit.fill", brick(json!({}))).unwrap();
    assert_eq!(runs(&plain, 3), runs(&scripted, 3), "row 0 is the plain repeat");
    assert_ne!(runs(&plain, 33), runs(&scripted, 33), "row 1 is shifted only with the script");
}

#[test]
fn row_offset_spacing_and_scale_move_the_tiles() {
    // No offset: every row lines up like the plain repeat.
    let mut s = session();
    s.execute("edit.fill", brick(json!({"offsetBetweenRows": 0}))).unwrap();
    assert_eq!(runs(&s, 33), runs(&s, 3));
    // Spacing leaves transparent gaps between tiles, across and down.
    let mut s = session();
    s.execute("edit.fill", brick(json!({"spacing": 10, "offsetBetweenRows": 0}))).unwrap();
    assert_eq!(pixel(&s, 45, 3)[3], 0.0, "gap after the first tile");
    assert!(pixel(&s, 55, 3)[3] > 0.99, "the second tile starts after the gap");
    assert_eq!(pixel(&s, 5, 35)[3], 0.0, "gap under the first row");
    // Half the scale halves the tile.
    let mut s = session();
    s.execute("edit.fill", brick(json!({"patternScale": 0.5, "offsetBetweenRows": 0}))).unwrap();
    assert_eq!(rgb8(pixel(&s, 25, 3)), RED, "the second, half-size tile starts at x 20");
}

#[test]
fn a_turned_tile_is_no_longer_upright() {
    let mut s = session();
    s.execute("edit.fill", brick(json!({"patternRotateAngle": 180}))).unwrap();
    // Turned half way, the tile's blue half comes first.
    assert_eq!(rgb8(pixel(&s, 5, 20)), BLUE);
}

#[test]
fn randomness_varies_tiles_only_above_zero() {
    let mut exact = session();
    exact.execute("edit.fill", brick(json!({}))).unwrap();
    let mut drift = session();
    drift.execute("edit.fill", brick(json!({"colorRandomness": 0.5, "brightnessRandomness": 0.5}))).unwrap();
    // At 0 every tile keeps the pattern's colours.
    for x in (5..600).step_by(40) {
        assert_eq!(rgb8(pixel(&exact, x, 3)), RED, "x {x}");
    }
    // Above 0 the tiles drift, each its own way, while one tile stays one colour.
    let tiles: Vec<[u8; 3]> = (5..600).step_by(40).map(|x| rgb8(pixel(&drift, x, 3))).collect();
    assert!(tiles.iter().any(|c| *c != RED), "{tiles:?}");
    assert!(tiles.windows(2).any(|w| w[0] != w[1]), "tiles differ from each other: {tiles:?}");
    assert_eq!(rgb8(pixel(&drift, 5, 3)), rgb8(pixel(&drift, 15, 10)), "one tile drifts as a whole");
    // The factory values drift a little.
    let mut default = session();
    let mut p = brick(json!({}));
    p.as_object_mut().unwrap().retain(|k, _| !k.ends_with("Randomness"));
    default.execute("edit.fill", p).unwrap();
    let tiles: Vec<[u8; 3]> = (5..600).step_by(40).map(|x| rgb8(pixel(&default, x, 3))).collect();
    assert!(tiles.iter().any(|c| *c != RED), "{tiles:?}");
}

#[test]
fn the_fill_stays_in_the_selection_with_mode_and_opacity() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 50})).unwrap();
    s.execute("edit.fill", brick(json!({"opacity": 50}))).unwrap();
    let inside = pixel(&s, 5, 3);
    assert!((inside[3] - 0.5).abs() < 0.01, "half opacity: {inside:?}");
    assert_eq!(pixel(&s, 150, 3)[3], 0.0, "outside the selection");
    assert_eq!(pixel(&s, 5, 80)[3], 0.0, "below the selection");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(pixel(&s, 5, 3)[3], 0.0, "one history state");
}

#[test]
fn an_unknown_script_is_an_error_and_fills_nothing() {
    let mut s = session();
    let before = undo_label(&s);
    let err = s.execute("edit.fill", brick(json!({"script": "noSuchScript"}))).unwrap_err().to_string();
    assert!(err.contains("unknown script"), "{err}");
    assert_eq!(undo_label(&s), before, "nothing was filled");
    assert_eq!(pixel(&s, 5, 3)[3], 0.0);
}

#[test]
fn bad_values_are_errors_and_out_of_range_ones_are_clamped() {
    let mut s = session();
    for bad in [json!({"script": 3}), json!({"patternScale": "big"}), json!({"spacing": [1]}), json!({"seed": -1}), json!({"offsetBetweenRows": true})] {
        assert!(s.execute("edit.fill", brick(bad.clone())).is_err(), "{bad}");
    }
    // A huge scale paints at the 1.25 limit; a huge negative spacing at the overlap limit, without hanging.
    let mut huge = session();
    huge.execute("edit.fill", brick(json!({"patternScale": 1e9, "offsetBetweenRows": 0}))).unwrap();
    let mut limit = session();
    limit.execute("edit.fill", brick(json!({"patternScale": 1.25, "offsetBetweenRows": 0}))).unwrap();
    assert_eq!(runs(&huge, 3), runs(&limit, 3));
    let mut s = session();
    s.execute("edit.fill", brick(json!({"spacing": -1e12, "patternRotateAngle": 45}))).unwrap();
}

#[test]
fn brick_fill_runs_in_every_mode_and_depth() {
    for (mode, depth) in [("rgb", 8), ("rgb", 16), ("rgb", 32), ("cmyk", 8), ("lab", 8), ("gray", 8), ("gray", 16)] {
        let mut s = session_in(mode, depth);
        s.execute("edit.fill", brick(json!({}))).unwrap_or_else(|e| panic!("{mode}/{depth}: {e}"));
        // Row 1's first pixel shows the tile's right half, row 0's its left half.
        let (row0, row1) = (pixel(&s, 5, 3), pixel(&s, 5, 33));
        assert!(row0[3] > 0.99 && row1[3] > 0.99, "{mode}/{depth}: painted");
        assert_ne!(rgb8(row0), rgb8(row1), "{mode}/{depth}: row 1 is shifted");
        assert_eq!(undo_label(&s).as_deref(), Some("Fill"), "{mode}/{depth}");
    }
}

#[test]
fn a_long_turned_tile_still_covers_pixels_far_from_its_centre() {
    // A 4000 x 4 tile overlapping its neighbours by the most (2 px between rows) and turned 45°: about 2000 rows of
    // tiles lie near each pixel, and the one that covers (1000, 200) has its centre 1000 px above it.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4000, "height": 4, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.definePattern", json!({"name": "bar", "rect": [0, 0, 4000, 4]})).unwrap();
    s.execute("file.new", json!({"width": 1200, "height": 400, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 995, "y": 195, "width": 10, "height": 10})).unwrap();
    let p = json!({"pattern": "bar", "spacing": -2, "offsetBetweenRows": 0, "patternRotateAngle": 45});
    s.execute("edit.fill", brick(p)).unwrap();
    let px = pixel(&s, 1000, 200);
    assert!(px[3] > 0.99 && rgb8(px) == RED, "{px:?}");
}

#[test]
fn a_pixel_on_the_edge_of_a_scaled_tile_is_painted() {
    // At scale 1.01249999 the tile is 40.5 px wide (at the placement's f32 precision a hair wider), so the centre of
    // pixel 40 lies inside the first tile and must be painted, not left in the 1 px gap.
    let mut s = session();
    s.execute("edit.fill", brick(json!({"patternScale": 1.012_499_99, "spacing": 1, "offsetBetweenRows": 0}))).unwrap();
    assert!(pixel(&s, 40, 5)[3] > 0.0, "{:?}", pixel(&s, 40, 5));
}
