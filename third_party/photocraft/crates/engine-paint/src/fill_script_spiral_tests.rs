//! #17432: the Spiral scripted pattern lays the pattern tile along a spiral around the canvas centre. Its values are
//! Pattern Scale, Ring spacing, Pattern spacing, Keep pattern upright and the shared randomness; the tiles turn with the
//! curve unless kept upright (the reference application painted nothing then; PhotoCraft paints what its preview shows).

use serde_json::{Value, json};

use crate::Session;

/// The probe tile: 40 x 30, left half red, right half blue, the bottom-right 20 x 15 quarter green. Defined as "probe"
/// from a `mode` / `depth` document.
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

/// Spiral with both randomness values at 0 and `extra` values on top.
fn spiral(extra: Value) -> Value {
    let mut p = json!({"contents": "pattern", "pattern": "probe", "script": "spiral", "colorRandomness": 0, "brightnessRandomness": 0});
    for (k, v) in extra.as_object().into_iter().flatten() {
        p[k] = v.clone();
    }
    p
}

/// Tiles far enough apart that none touches another: rings 90 px apart, tiles 140 px apart along the curve.
fn apart(extra: Value) -> Value {
    let mut p = spiral(json!({"ringSpacing": 60, "patternSpacing": 100}));
    for (k, v) in extra.as_object().into_iter().flatten() {
        p[k] = v.clone();
    }
    p
}

fn pixel(s: &Session, x: i32, y: i32) -> [f32; 4] {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
}

fn undo_label(s: &Session) -> Option<String> {
    s.active().unwrap().history.undo_label().map(str::to_string)
}

/// The painted area of the active layer: (x0, y0, x1, y1).
fn painted_bounds(s: &Session) -> Option<(i32, i32, i32, i32)> {
    let mut b: Option<(i32, i32, i32, i32)> = None;
    for y in 0..400 {
        for x in 0..600 {
            if pixel(s, x, y)[3] > 0.0 {
                b = Some(b.map_or((x, y, x + 1, y + 1), |(x0, y0, x1, y1)| (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1))));
            }
        }
    }
    b
}

/// The bounding boxes (x0, y0, x1, y1) of the separate painted blobs that do not touch the canvas edge.
fn blobs(s: &Session) -> Vec<(i32, i32, i32, i32)> {
    let (w, h) = (600, 400);
    let mut seen = vec![false; (w * h) as usize];
    let mut out = Vec::new();
    for y0 in 0..h {
        for x0 in 0..w {
            if seen[(y0 * w + x0) as usize] || pixel(s, x0, y0)[3] <= 0.0 {
                continue;
            }
            let mut b = (x0, y0, x0 + 1, y0 + 1);
            let mut stack = vec![(x0, y0)];
            seen[(y0 * w + x0) as usize] = true;
            while let Some((x, y)) = stack.pop() {
                b = (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1));
                for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                    if (0..w).contains(&nx) && (0..h).contains(&ny) && !seen[(ny * w + nx) as usize] && pixel(s, nx, ny)[3] > 0.0 {
                        seen[(ny * w + nx) as usize] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            if b.0 > 0 && b.1 > 0 && b.2 < w && b.3 < h {
                out.push(b);
            }
        }
    }
    out
}

/// Whether a blob is no wider than `w` and no taller than `h` (plus a pixel of edge smoothing on each side).
fn fits(b: &(i32, i32, i32, i32), w: i32, h: i32) -> bool {
    b.2 - b.0 <= w + 2 && b.3 - b.1 <= h + 2
}

#[test]
fn kept_upright_the_tiles_cover_the_whole_canvas() {
    let mut s = session();
    let r = s.execute("edit.fill", spiral(json!({"keepUpright": true}))).unwrap();
    assert_eq!(r["script"], "spiral");
    assert_eq!(painted_bounds(&s), Some((0, 0, 600, 400)));
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
}

#[test]
fn turned_with_the_curve_by_default_and_not_a_no_op() {
    // The factory values leave Keep pattern upright off.
    let mut s = session();
    let mut p = spiral(json!({}));
    p.as_object_mut().unwrap().remove("keepUpright");
    let before = s.active().unwrap().history.past_len();
    s.execute("edit.fill", p).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), before + 1, "one history state");
    assert_eq!(painted_bounds(&s), Some((0, 0, 600, 400)), "the spiral fills the canvas");
}

#[test]
fn upright_tiles_keep_the_tile_shape_and_turned_ones_lean() {
    let mut upright = session();
    upright.execute("edit.fill", apart(json!({"keepUpright": true}))).unwrap();
    let tiles = blobs(&upright);
    assert!(tiles.len() >= 5, "{tiles:?}");
    assert!(tiles.iter().all(|b| fits(b, 40, 30)), "upright tiles stay 40 x 30: {tiles:?}");
    let mut turned = session();
    turned.execute("edit.fill", apart(json!({"keepUpright": false}))).unwrap();
    let tiles = blobs(&turned);
    assert!(tiles.len() >= 5, "{tiles:?}");
    let leaning = tiles.iter().filter(|b| !fits(b, 40, 30) && !fits(b, 30, 40)).count();
    assert!(leaning * 2 > tiles.len(), "most tiles turn with the curve: {tiles:?}");
}

#[test]
fn the_spiral_starts_at_the_canvas_centre_and_winds_outwards() {
    let mut s = session();
    s.execute("edit.fill", apart(json!({"keepUpright": true}))).unwrap();
    let tiles = blobs(&s);
    // The first tile sits on the centre.
    let first = tiles.iter().find(|b| (b.0..b.2).contains(&300) && (b.1..b.3).contains(&200)).copied();
    let (x0, y0, x1, y1) = first.unwrap_or_else(|| panic!("no tile on the centre: {tiles:?}"));
    assert!(((x0 + x1) - 600).abs() <= 2 && ((y0 + y1) - 400).abs() <= 2, "centred: {first:?}");
    // The others lie at different distances from it, out to the canvas edge.
    let mut dist: Vec<i32> = tiles.iter().map(|b| (((b.0 + b.2) / 2 - 300) as f64).hypot(((b.1 + b.3) / 2 - 200) as f64) as i32).collect();
    dist.sort_unstable();
    dist.dedup_by(|a, b| (*a - *b).abs() < 5);
    assert!(dist.len() >= 4, "tiles at several distances: {dist:?}");
}

#[test]
fn spacing_and_scale_change_the_layout() {
    // Without spacing the tiles touch; with it they stand apart.
    let mut tight = session();
    tight.execute("edit.fill", spiral(json!({"keepUpright": true}))).unwrap();
    let mut loose = session();
    loose.execute("edit.fill", apart(json!({"keepUpright": true}))).unwrap();
    let gaps = |s: &Session| (0..600).step_by(7).flat_map(|x| (0..400).step_by(7).map(move |y| (x, y))).filter(|&(x, y)| pixel(s, x, y)[3] == 0.0).count();
    assert!(gaps(&loose) > gaps(&tight) * 2, "spacing leaves more of the canvas empty");
    // Half the scale halves the tiles.
    let mut small = session();
    small.execute("edit.fill", apart(json!({"keepUpright": true, "patternScale": 0.5}))).unwrap();
    let tiles = blobs(&small);
    assert!(tiles.len() >= 5 && tiles.iter().all(|b| fits(b, 20, 15)), "{tiles:?}");
}

#[test]
fn randomness_varies_tiles_only_above_zero() {
    let probe = |s: &Session| -> Vec<[u8; 3]> {
        blobs(s).iter().map(|b| pixel(s, b.0 + 3, (b.1 + b.3) / 2)).filter(|p| p[3] > 0.99).map(|p| [0, 1, 2].map(|c| (p[c] * 255.0).round() as u8)).collect()
    };
    let mut exact = session();
    exact.execute("edit.fill", apart(json!({"keepUpright": true}))).unwrap();
    assert!(probe(&exact).iter().all(|c| *c == [255, 0, 0]), "{:?}", probe(&exact));
    let mut drift = session();
    drift.execute("edit.fill", apart(json!({"keepUpright": true, "colorRandomness": 0.5, "brightnessRandomness": 0.5}))).unwrap();
    let tiles = probe(&drift);
    assert!(tiles.windows(2).any(|w| w[0] != w[1]), "tiles differ from each other: {tiles:?}");
}

#[test]
fn the_fill_stays_in_the_selection_with_mode_and_opacity() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 250, "y": 150, "width": 100, "height": 100})).unwrap();
    s.execute("edit.fill", spiral(json!({"keepUpright": true, "opacity": 50}))).unwrap();
    let inside = pixel(&s, 300, 200);
    assert!((inside[3] - 0.5).abs() < 0.01, "half opacity: {inside:?}");
    assert_eq!(painted_bounds(&s), Some((250, 150, 350, 250)), "clipped to the selection");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(painted_bounds(&s), None, "one history state");
}

#[test]
fn bad_values_are_errors_and_extreme_ones_paint() {
    let mut s = session();
    for bad in [json!({"keepUpright": 1}), json!({"keepUpright": "yes"}), json!({"ringSpacing": "wide"}), json!({"patternSpacing": [1]})] {
        assert!(s.execute("edit.fill", spiral(bad.clone())).is_err(), "{bad}");
    }
    assert_eq!(painted_bounds(&s), None, "a refused fill paints nothing");
    // The tightest packing at the smallest scale, and values far past the limits, clamp and paint.
    for extreme in [
        json!({"patternScale": 0.1, "ringSpacing": -28, "patternSpacing": -28}),
        json!({"patternScale": 0.1, "ringSpacing": -1e12, "patternSpacing": -1e12, "keepUpright": true}),
        json!({"patternScale": 1e9, "ringSpacing": 1e9, "patternSpacing": 1e9}),
    ] {
        let mut s = session();
        s.execute("edit.fill", spiral(extreme.clone())).unwrap_or_else(|e| panic!("{extreme}: {e}"));
        assert!(pixel(&s, 300, 200)[3] > 0.0, "{extreme}: the centre tile is painted");
    }
}

#[test]
fn a_long_tile_packed_tightly_still_ends() {
    // A 4000 x 4 tile with the rings 2 px apart: thousands of turns lie within reach of every pixel.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4000, "height": 4, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.definePattern", json!({"name": "bar", "rect": [0, 0, 4000, 4]})).unwrap();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 280, "y": 180, "width": 40, "height": 40})).unwrap();
    s.execute("edit.fill", spiral(json!({"pattern": "bar", "ringSpacing": -2, "patternSpacing": -2}))).unwrap();
    assert!(pixel(&s, 300, 200)[3] > 0.99);
}

#[test]
fn spiral_runs_in_every_mode_and_depth() {
    for (mode, depth) in [("rgb", 16), ("rgb", 32), ("cmyk", 8), ("lab", 8), ("gray", 8), ("gray", 16)] {
        let mut s = session_in(mode, depth);
        s.execute("edit.fill", spiral(json!({"keepUpright": true}))).unwrap_or_else(|e| panic!("{mode}/{depth}: {e}"));
        assert!(pixel(&s, 300, 200)[3] > 0.99, "{mode}/{depth}: painted");
        assert_eq!(undo_label(&s).as_deref(), Some("Fill"), "{mode}/{depth}");
    }
}

#[test]
fn a_tile_larger_than_the_canvas_packed_tightest_still_covers_every_pixel() {
    // A 1024 x 1024 opaque tile at the most overlap (-1022 px on both spacings): rings and tiles 2 px apart, so most
    // tiles near a pixel's turns do not reach it. The first tile alone covers the whole 600 x 400 canvas, so no pixel
    // may stay transparent, also at the canvas edge far from the centre.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1024, "height": 1024, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("edit.definePattern", json!({"name": "big", "rect": [0, 0, 1024, 1024]})).unwrap();
    for upright in [true, false] {
        s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        s.execute("select.rect", json!({"x": 596, "y": 196, "width": 4, "height": 8})).unwrap();
        let p = json!({"pattern": "big", "ringSpacing": -1022, "patternSpacing": -1022, "keepUpright": upright});
        s.execute("edit.fill", spiral(p)).unwrap();
        for (x, y) in (596..600).flat_map(|x| (196..204).map(move |y| (x, y))) {
            assert!(pixel(&s, x, y)[3] > 0.99, "upright {upright}: ({x}, {y}) {:?}", pixel(&s, x, y));
        }
    }
}
