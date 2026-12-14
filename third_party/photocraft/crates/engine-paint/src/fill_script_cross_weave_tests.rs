//! #17429: the Cross Weave script of Edit › Fill › Pattern weaves the pattern tile in a basket weave. With a 40 x 30
//! tile the cells are 35 px: flat and upright tiles alternate like a checkerboard (the origin cell upright) and leave a
//! transparent 5 x 5 hole at every grid point (x, y = 0, 35, 70, ...). Each tile is turned half way or not at random.

use serde_json::{Value, json};

use crate::Session;

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const GREEN: [u8; 3] = [0, 255, 0];

/// The probe tile: 40 x 30, left half red, right half blue, the bottom-right 20 x 15 quarter green.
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

/// Cross Weave with both randomness values at 0 and `extra` values on top.
fn weave(extra: Value) -> Value {
    let mut p = json!({"contents": "pattern", "pattern": "probe", "script": "crossWeave", "colorRandomness": 0, "brightnessRandomness": 0});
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

fn undo_label(s: &Session) -> Option<String> {
    s.active().unwrap().history.undo_label().map(str::to_string)
}

/// Whether the tile in the `w` x `h` box at (`x0`, `y0`) is red over half of its long side, split across the long side:
/// a flat tile is red in its left or right half, an upright one in its top or bottom half.
fn red_half(s: &Session, x0: i32, y0: i32, w: i32, h: i32) -> Option<&'static str> {
    let red = |x: i32, y: i32| rgb8(pixel(s, x, y)) == RED;
    let all = |xs: std::ops::Range<i32>, ys: std::ops::Range<i32>| xs.clone().all(|x| ys.clone().all(|y| red(x, y)));
    let none = |xs: std::ops::Range<i32>, ys: std::ops::Range<i32>| xs.clone().all(|x| ys.clone().all(|y| !red(x, y)));
    let (a, b) =
        if w > h { ((x0..x0 + w / 2, y0..y0 + h), (x0 + w / 2..x0 + w, y0..y0 + h)) } else { ((x0..x0 + w, y0..y0 + h / 2), (x0..x0 + w, y0 + h / 2..y0 + h)) };
    if all(a.0.clone(), a.1.clone()) && none(b.0.clone(), b.1.clone()) {
        Some("first")
    } else if none(a.0, a.1) && all(b.0, b.1) {
        Some("second")
    } else {
        None
    }
}

#[test]
fn cross_weave_leaves_a_transparent_hole_at_every_grid_point() {
    let mut s = session();
    let r = s.execute("edit.fill", weave(json!({}))).unwrap();
    assert_eq!(r["script"], "crossWeave");
    for gy in (0..400).step_by(35) {
        for gx in (0..600).step_by(35) {
            // The 5 x 5 hole itself, and painted pixels right after it on both sides.
            for (dx, dy) in [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)] {
                if gx + dx < 600 && gy + dy < 400 {
                    assert_eq!(pixel(&s, gx + dx, gy + dy)[3], 0.0, "hole at ({}, {})", gx + dx, gy + dy);
                }
            }
            for (x, y) in [(gx + 5, gy + 2), (gx + 2, gy + 5)] {
                if x < 600 && y < 400 {
                    assert!(pixel(&s, x, y)[3] > 0.99, "painted beside the hole at ({x}, {y})");
                }
            }
        }
    }
    assert_eq!(pixel(&s, 37, 37)[3], 0.0, "the measured hole sample");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
}

#[test]
fn flat_and_upright_tiles_alternate_like_a_checkerboard() {
    let mut s = session();
    s.execute("edit.fill", weave(json!({}))).unwrap();
    let (mut turned, mut upright_turned) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for row in 0..10 {
        for col in 0..16 {
            let (x, y) = (35 * col, 35 * row);
            let (upright, side) = if (row + col) % 2 == 0 {
                // Upright, 30 x 40: from 5 px right of the cell corner, down into the next cell.
                (true, red_half(&s, x + 5, y, 30, 40))
            } else {
                // Flat, 40 x 30: from the cell corner, 5 px below it, into the next cell.
                (false, red_half(&s, x, y + 5, 40, 30))
            };
            let side = side.unwrap_or_else(|| panic!("cell ({row}, {col}) holds a whole {} tile", if upright { "upright" } else { "flat" }));
            if upright { &mut upright_turned } else { &mut turned }.insert(side);
        }
    }
    // Both ways round occur among flat and among upright tiles (the half turn is random per tile).
    assert_eq!(turned.len(), 2, "flat tiles at 0° and 180°");
    assert_eq!(upright_turned.len(), 2, "upright tiles at 90° both ways");
    // The other colours sit in the tile's other half: blue and green in the origin cell's upright tile.
    let other: Vec<[u8; 3]> = [(10, 2), (30, 2), (10, 37), (30, 37)].iter().map(|&(x, y)| rgb8(pixel(&s, x, y))).collect();
    assert!(other.contains(&BLUE) && other.contains(&GREEN), "{other:?}");
}

#[test]
fn the_weave_differs_from_the_plain_and_the_brick_fill() {
    let mut plain = session();
    plain.execute("edit.fill", json!({"contents": "pattern", "pattern": "probe"})).unwrap();
    let mut brick = session();
    brick.execute("edit.fill", weave(json!({"script": "brickFill"}))).unwrap();
    let mut woven = session();
    woven.execute("edit.fill", weave(json!({}))).unwrap();
    for other in [&plain, &brick] {
        assert!(pixel(other, 2, 2)[3] > 0.99, "the other fills cover the origin");
    }
    assert_eq!(pixel(&woven, 2, 2)[3], 0.0, "the weave leaves its hole there");
}

#[test]
fn the_same_seed_weaves_the_same_tiles() {
    let mut a = session();
    a.execute("edit.fill", weave(json!({"seed": 7}))).unwrap();
    let mut b = session();
    b.execute("edit.fill", weave(json!({"seed": 7}))).unwrap();
    let mut c = session();
    c.execute("edit.fill", weave(json!({"seed": 8}))).unwrap();
    let samples = |s: &Session| (0..10).flat_map(|r| (0..16).map(move |c| (35 * c + 15, 35 * r + 20))).map(|(x, y)| rgb8(pixel(s, x, y))).collect::<Vec<_>>();
    assert_eq!(samples(&a), samples(&b));
    assert_ne!(samples(&a), samples(&c), "another seed turns other tiles");
}

#[test]
fn spacing_and_scale_move_the_tiles() {
    // Spacing 10 leaves a 10 px gap between the origin cell's upright tile (x 5-34) and the flat one beside it.
    let mut s = session();
    s.execute("edit.fill", weave(json!({"spacing": 10}))).unwrap();
    assert!(pixel(&s, 34, 20)[3] > 0.99, "the upright tile");
    assert_eq!(pixel(&s, 40, 20)[3], 0.0, "the gap");
    assert!(pixel(&s, 45, 20)[3] > 0.99, "the flat tile after the gap");
    // Half the scale halves the tile and the cell: 2.5 px holes on a 17.5 px grid, so (35, 35) is still a hole.
    let mut s = session();
    s.execute("edit.fill", weave(json!({"patternScale": 0.5}))).unwrap();
    assert_eq!(pixel(&s, 35, 35)[3], 0.0);
    assert!(pixel(&s, 38, 3)[3] > 0.99, "a full-size weave has a hole here, the half-size one a tile");
    // Overlapping tiles close the holes.
    let mut s = session();
    s.execute("edit.fill", weave(json!({"spacing": -10}))).unwrap();
    for (x, y) in [(2, 2), (37, 37), (72, 37)] {
        assert!(pixel(&s, x, y)[3] > 0.99, "no hole at ({x}, {y})");
    }
}

#[test]
fn randomness_varies_tiles_only_above_zero() {
    let mut drift = session();
    drift.execute("edit.fill", weave(json!({"colorRandomness": 0.5, "brightnessRandomness": 0.5}))).unwrap();
    let mut exact = session();
    exact.execute("edit.fill", weave(json!({}))).unwrap();
    let colours =
        |s: &Session| (0..400).step_by(7).flat_map(|y| (0..600).step_by(7).map(move |x| (x, y))).map(|(x, y)| rgb8(pixel(s, x, y))).collect::<Vec<_>>();
    let pure = [RED, BLUE, GREEN, [0, 0, 0]];
    assert!(colours(&exact).iter().all(|c| pure.contains(c)), "at 0 every tile keeps the pattern's colours");
    assert!(colours(&drift).iter().any(|c| !pure.contains(c)), "above 0 the tiles drift");
}

#[test]
fn the_fill_stays_in_the_selection_with_mode_and_opacity() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 50})).unwrap();
    s.execute("edit.fill", weave(json!({"opacity": 50}))).unwrap();
    let inside = pixel(&s, 10, 10);
    assert!((inside[3] - 0.5).abs() < 0.01, "half opacity: {inside:?}");
    assert_eq!(pixel(&s, 150, 10)[3], 0.0, "outside the selection");
    assert_eq!(pixel(&s, 10, 80)[3], 0.0, "below the selection");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(pixel(&s, 10, 10)[3], 0.0, "one history state");
    // Multiply over red paint keeps red only where the weave is red or transparent.
    let mut s = session();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.fill", weave(json!({"mode": "multiply"}))).unwrap();
    assert_eq!(rgb8(pixel(&s, 2, 2)), RED, "the hole leaves the red paint");
    let blue_or_green = (0..600).step_by(5).any(|x| rgb8(pixel(&s, x, 10)) == [0, 0, 0]);
    assert!(blue_or_green, "multiplying red by blue or green gives black");
}

#[test]
fn bad_values_are_errors_and_extreme_ones_never_hang_or_panic() {
    let mut s = session();
    for bad in [json!({"patternScale": "big"}), json!({"spacing": [1]}), json!({"seed": -1}), json!({"colorRandomness": true})] {
        assert!(s.execute("edit.fill", weave(bad.clone())).is_err(), "{bad}");
    }
    assert_eq!(pixel(&s, 10, 10)[3], 0.0, "nothing filled");
    for extreme in [
        json!({"patternScale": 1e9}),
        json!({"patternScale": -5}),
        json!({"spacing": -1e12}),
        json!({"spacing": 1e12}),
        json!({"colorRandomness": 1e9, "brightnessRandomness": -1e9}),
        json!({"seed": u64::MAX}),
        // Offset and angle belong to Brick Fill; Cross Weave ignores them.
        json!({"offsetBetweenRows": 75, "patternRotateAngle": 45}),
    ] {
        let mut s = session();
        s.execute("edit.fill", weave(extreme.clone())).unwrap_or_else(|e| panic!("{extreme}: {e}"));
    }
}

#[test]
fn a_long_thin_tile_reaches_far_from_its_centre() {
    // A 4000 x 4 tile at the largest overlap: 2000 px cells, each tile reaching 2000 px from its centre. The flat tile
    // of cell (-1, 0) lies along the top edge, the upright one of cell (-1, -1) along the left edge.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4000, "height": 4, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.definePattern", json!({"name": "bar", "rect": [0, 0, 4000, 4]})).unwrap();
    s.execute("file.new", json!({"width": 300, "height": 200, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("edit.fill", weave(json!({"pattern": "bar", "spacing": -2}))).unwrap();
    for (x, y) in [(150, 1), (299, 0), (1, 100), (0, 199)] {
        let px = pixel(&s, x, y);
        assert!(px[3] > 0.99 && rgb8(px) == RED, "({x}, {y}): {px:?}");
    }
    assert_eq!(pixel(&s, 150, 100)[3], 0.0, "between the tiles");
}

#[test]
fn cross_weave_runs_in_every_mode_and_depth() {
    for (mode, depth) in [("rgb", 8), ("rgb", 16), ("rgb", 32), ("cmyk", 8), ("lab", 8), ("gray", 8), ("gray", 16)] {
        let mut s = session_in(mode, depth);
        s.execute("edit.fill", weave(json!({}))).unwrap_or_else(|e| panic!("{mode}/{depth}: {e}"));
        assert_eq!(pixel(&s, 37, 37)[3], 0.0, "{mode}/{depth}: hole");
        assert!(pixel(&s, 20, 20)[3] > 0.99, "{mode}/{depth}: painted");
        assert_eq!(undo_label(&s).as_deref(), Some("Fill"), "{mode}/{depth}");
    }
}

#[test]
fn tiles_clear_at_a_pixel_do_not_hide_the_ones_that_show_there() {
    // A clear 100 x 100 tile with an opaque 10 x 10 middle, at the largest overlap (2 px between tiles): about 1100
    // tiles in front are clear at (0, 0) before the ones whose middle covers it.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 100, "background": "transparent"})).unwrap();
    s.execute("select.rect", json!({"x": 45, "y": 45, "width": 10, "height": 10})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.definePattern", json!({"name": "dot", "rect": [0, 0, 100, 100]})).unwrap();
    s.execute("file.new", json!({"width": 40, "height": 40, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    // Brick Fill lays its tiles out the same way and must find them too.
    for script in ["crossWeave", "brickFill"] {
        s.execute("edit.fill", weave(json!({"script": script, "pattern": "dot", "spacing": -98}))).unwrap();
        let px = pixel(&s, 0, 0);
        assert!(px[3] > 0.99 && rgb8(px) == RED, "{script}: {px:?}");
        s.execute("edit.undo", json!({})).unwrap();
    }
}
