//! #17472: Edit › Fill in an Indexed Color document stays inside the colour table. A colour fill
//! writes the nearest table entry, uniform over the selection, and opacity is a threshold at 50 %
//! (Dissolve keeps its odds). Fills in the other colour modes are unchanged.

use super::*;
use serde_json::json;

const BLACK: [u8; 3] = [0, 0, 0];
const WHITE: [u8; 3] = [255, 255, 255];
const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
/// The issue's selection, 50,25-150,75.
const SEL: Rect = Rect { x0: 50, y0: 25, x1: 150, y1: 75 };

/// A 200 × 100 blue Indexed document whose Exact table is black, white, red and blue (a patch of each
/// in the corners), with the issue's selection and foreground (200,30,30) / background (30,30,200).
fn indexed() -> Session {
    indexed_with(&[])
}

/// [`indexed`] with a 10 × 10 patch of each of `extra` (along the bottom edge) in the table too.
fn indexed_with(extra: &[&str]) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    for (x, c) in [(0, "#000000"), (190, "#ff0000")] {
        s.execute("select.rect", json!({"x": x, "y": 0, "width": 10, "height": 10, "antiAlias": false})).unwrap();
        s.execute("edit.fill", json!({"color": c})).unwrap();
    }
    s.execute("select.rect", json!({"x": 0, "y": 90, "width": 10, "height": 10, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
    for (i, c) in (1..).zip(extra) {
        s.execute("select.rect", json!({"x": 20 * i, "y": 90, "width": 10, "height": 10, "antiAlias": false})).unwrap();
        s.execute("edit.fill", json!({"color": c})).unwrap();
    }
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": false})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
    select(&mut s);
    s.execute("tools.setColors", json!({"foreground": "#c81e1e", "background": "#1e1ec8"})).unwrap();
    s
}

fn select(s: &mut Session) {
    s.execute("select.rect", json!({"x": SEL.x0, "y": SEL.y0, "width": SEL.width(), "height": SEL.height(), "antiAlias": false})).unwrap();
}

fn table(s: &Session) -> Vec<[u8; 3]> {
    let mut t = s.active().unwrap().doc.color_table.as_ref().expect("an Indexed document has a table").colors.clone();
    t.sort_unstable();
    t
}

/// Every pixel of the active layer as 8-bit RGB, with its position.
fn pixels(s: &Session) -> Vec<((i32, i32), [u8; 3])> {
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    let b = st.doc.bounds();
    (b.y0..b.y1)
        .flat_map(|y| (b.x0..b.x1).map(move |x| (x, y)))
        .map(|(x, y)| {
            let c = surf.rgba(x, y);
            ((x, y), [0, 1, 2].map(|i| (c[i] * 255.0).round() as u8))
        })
        .collect()
}

/// The distinct colours inside the selection, and whether everything outside it kept `before`.
fn fill_result(s: &Session, before: &[((i32, i32), [u8; 3])]) -> (Vec<[u8; 3]>, bool) {
    let after = pixels(s);
    let mut inside: Vec<[u8; 3]> = after.iter().filter(|((x, y), _)| SEL.contains(*x, *y)).map(|(_, c)| *c).collect();
    inside.sort_unstable();
    inside.dedup();
    let outside_kept = after.iter().zip(before).filter(|(((x, y), _), _)| !SEL.contains(*x, *y)).all(|((_, a), (_, b))| a == b);
    (inside, outside_kept)
}

#[test]
fn each_colour_fill_writes_the_nearest_table_entry_over_the_selection() {
    let cases: [(Value, &[[u8; 3]]); 8] = [
        (json!({"contents": "foreground"}), &[RED]),
        (json!({"contents": "background"}), &[BLUE]),
        (json!({"contents": "color", "color": "#33cc66"}), &[BLACK]),
        (json!({"contents": "color", "color": "#8c8c8c"}), &[WHITE]),
        // Equally near red and blue: either is a nearest entry (the tie-break was not measured).
        (json!({"contents": "color", "color": "#800080"}), &[RED, BLUE]),
        (json!({"contents": "black"}), &[BLACK]),
        (json!({"contents": "gray"}), &[WHITE]),
        (json!({"contents": "white"}), &[WHITE]),
    ];
    for (params, want) in cases {
        let mut s = indexed();
        let (table_before, before, steps) = (table(&s), pixels(&s), s.active().unwrap().history.past_len());
        s.execute(CMD, params.clone()).unwrap_or_else(|e| panic!("{params}: {e}"));
        let (inside, outside_kept) = fill_result(&s, &before);
        assert!(inside.len() == 1 && want.contains(&inside[0]), "{params}: the selection holds {inside:?}, wanted one of {want:?}");
        assert!(outside_kept, "{params}: nothing outside the selection changes");
        assert_eq!(table(&s), table_before, "{params}: the colour table is unchanged");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{params}: one history state");
    }
}

#[test]
fn opacity_is_a_threshold_at_one_half() {
    for (opacity, want) in [(1.0, BLUE), (25.0, BLUE), (49.0, BLUE), (50.0, WHITE), (51.0, WHITE), (75.0, WHITE), (100.0, WHITE)] {
        let mut s = indexed();
        let before = pixels(&s);
        s.execute(CMD, json!({"contents": "white", "opacity": opacity})).unwrap();
        let (inside, outside_kept) = fill_result(&s, &before);
        assert_eq!(inside, vec![want], "White over blue at {opacity} %");
        assert!(outside_kept, "{opacity} %: nothing outside the selection changes");
    }
}

#[test]
fn a_feathered_selection_edge_is_filled_or_left_never_blended() {
    // With grey in the table, a faint white over blue would snap to grey if it were blended.
    let mut s = indexed_with(&["#808080"]);
    s.execute("select.modify.feather", json!({"radius": 8})).unwrap();
    let sel = s.active().unwrap().doc.selection.clone().expect("a feathered selection");
    s.execute(CMD, json!({"contents": "white"})).unwrap();
    let px = pixels(&s);
    let (mut faint, mut strong) = (0, 0);
    for ((x, y), c) in px.into_iter().filter(|((x, y), _)| SEL.contains(*x, *y)) {
        let k = sel.rgba(x, y)[0];
        if k > 0.0 && k < 0.5 {
            faint += 1;
            assert_eq!(c, BLUE, "({x}, {y}) is selected at {k}: left as it was");
        } else if k >= 0.5 {
            strong += 1;
            assert_eq!(c, WHITE, "({x}, {y}) is selected at {k}: fully filled");
        }
    }
    assert!(faint > 0 && strong > 0, "the feather has both kinds of edge pixel ({faint}, {strong})");
}

#[test]
fn dissolve_paints_a_share_of_pixels_in_the_full_table_colour() {
    let mut s = indexed();
    s.execute(CMD, json!({"contents": "foreground", "mode": "dissolve", "opacity": 50})).unwrap();
    let inside: Vec<[u8; 3]> = pixels(&s).into_iter().filter(|((x, y), _)| SEL.contains(*x, *y)).map(|(_, c)| c).collect();
    let red = inside.iter().filter(|c| **c == RED).count();
    assert!(inside.iter().all(|c| *c == RED || *c == BLUE), "every pixel is the snapped fill or untouched");
    let share = red as f64 / inside.len() as f64;
    assert!((0.3..0.7).contains(&share), "about half the pixels take the fill, got {share}");
}

#[test]
fn other_contents_and_blend_modes_stay_inside_the_table() {
    // The blend modes and contents that would mix towards colours outside the table are refused in Indexed Color
    // (#17476), so they leave the pixels as they were.
    for params in [
        // Red screened over blue is magenta, which the table lacks.
        json!({"contents": "foreground", "mode": "screen"}),
        json!({"contents": "color", "color": "#c81e1e", "mode": "multiply"}),
        json!({"contents": "color", "color": "#33cc66", "mode": "difference", "opacity": 80}),
        json!({"contents": "contentAware", "seed": 3}),
    ] {
        let mut s = indexed();
        let palette = table(&s);
        let before = pixels(&s);
        assert!(s.execute(CMD, params.clone()).is_err(), "{params}: refused in Indexed Color");
        let after = pixels(&s);
        assert!(after.iter().all(|(_, c)| palette.contains(c)), "{params}: every pixel stays in the table");
        assert_eq!(after, before, "{params}: nothing changed");
    }
}

#[test]
fn other_colour_modes_still_blend_and_keep_the_colour() {
    for mode in ["rgb", "cmyk", "lab", "grayscale"] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 64, "height": 64, "mode": mode, "background": "white"})).unwrap();
        s.execute(CMD, json!({"contents": "black", "opacity": 25})).unwrap();
        let st = s.active().unwrap();
        let v = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(10, 10)[0];
        assert!(v > 0.05 && v < 0.95, "{mode}: 25 % black over white is a grey, got {v}");
    }
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 64, "background": "white"})).unwrap();
    s.execute(CMD, json!({"contents": "color", "color": "#c81e1e"})).unwrap();
    let st = s.active().unwrap();
    let c = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(10, 10);
    assert_eq!([0, 1, 2].map(|i| (c[i] * 255.0).round() as u8), [200, 30, 30], "an RGB fill keeps its colour");
}

/// A blue 200 × 100 Indexed document whose table has a transparent entry (which maps a mostly
/// transparent colour to transparency) besides red and blue, with the issue's selection.
fn indexed_with_transparent_entry() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 100, "background": "transparent"})).unwrap();
    s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 10, "height": 10, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.rect", json!({"x": 190, "y": 0, "width": 10, "height": 10, "antiAlias": false})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": true})).unwrap();
    assert!(s.active().unwrap().doc.color_table.as_ref().is_some_and(|t| t.transparent.is_some()), "the table has a transparent entry");
    select(&mut s);
    s
}

#[test]
fn dissolve_takes_a_partly_transparent_colour_alpha_as_its_odds() {
    let share = |alpha: f64| {
        let mut s = indexed_with_transparent_entry();
        s.execute(CMD, json!({"contents": "color", "color": [1.0, 0.0, 0.0, alpha], "mode": "dissolve"})).unwrap();
        let inside: Vec<[u8; 3]> = pixels(&s).into_iter().filter(|((x, y), _)| SEL.contains(*x, *y)).map(|(_, c)| c).collect();
        assert!(inside.iter().all(|c| *c == RED || *c == BLUE), "alpha {alpha}: every pixel is the snapped fill or untouched");
        inside.iter().filter(|c| **c == RED).count() as f64 / inside.len() as f64
    };
    let (quarter, three_quarters) = (share(0.25), share(0.75));
    assert!(quarter > 0.1 && quarter < 0.4, "alpha 0.25 paints about a quarter, got {quarter}");
    assert!(three_quarters > 0.6 && three_quarters < 0.9, "alpha 0.75 paints about three quarters, got {three_quarters}");
}

#[test]
fn a_whole_canvas_fill_keeps_its_shared_solid_tiles() {
    // Two colours in the table, then black over the white 512 × 512 canvas: every 256 px tile is
    // the fill's one shared tile, and the table step doesn't copy it per tile.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 512, "height": 512, "background": "white"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 10, "height": 10, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#000000"})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "transparency": false})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    // The shared tile is for a layer whose transparency may change, not the Background.
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    let tiles: Vec<_> = surf.tiles().map(|(_, t)| t).collect();
    assert_eq!(tiles.len(), 4);
    assert!(tiles.iter().all(|t| std::sync::Arc::ptr_eq(t, tiles[0])), "the filled tiles share one buffer");
}

#[test]
fn preserve_transparency_keeps_a_partly_transparent_pixel_alpha() {
    let mut s = indexed_with_transparent_entry();
    // Pixels a quarter and three quarters opaque inside the selection.
    let id = s.active().unwrap().active_layer.unwrap();
    for (x, a) in [(60, 0.25), (61, 0.75)] {
        let doc = std::sync::Arc::make_mut(s.active_mut().unwrap().doc_mut());
        doc.layer_mut(id).unwrap().surface_mut().unwrap().write_region(Rect::new(x, 50, x + 1, 51), &[0.0, 0.0, 1.0, a]);
    }
    s.execute(CMD, json!({"contents": "color", "color": "#ff1010", "preserveTransparency": true})).unwrap();
    let st = s.active().unwrap();
    let surf = st.doc.layer(id).unwrap().surface().unwrap();
    for (x, a) in [(60, 0.25), (61, 0.75)] {
        let c = surf.rgba(x, 50);
        assert!((c[3] - a).abs() < 0.01, "({x}, 50) keeps its alpha {a}, got {}", c[3]);
        assert_eq!([0, 1, 2].map(|i| (c[i] * 255.0).round() as u8), RED, "({x}, 50) takes the table colour");
    }
}
