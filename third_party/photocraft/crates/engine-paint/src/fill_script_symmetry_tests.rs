//! #17433: Symmetry Fill repeats the pattern tile by one of 33 symmetry types about the canvas centre (the selection's
//! centre with one). `1: line reflection` puts the tile and its mirror image either side of the vertical centre line,
//! `33: wallpaperP6M` (the default) fills the area with 6-fold turned and mirrored copies; every type stays inside the
//! selection and fills as one history state "Fill".

use serde_json::{Value, json};

use crate::Session;

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const GREEN: [u8; 3] = [0, 255, 0];

/// The probe tile: 40 x 30, left half red, right half blue, the bottom-right 20 x 15 quarter green.
fn define_probe(s: &mut Session) {
    s.execute("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    for (rect, color) in [([0, 0, 20, 30], "#ff0000"), ([20, 0, 20, 15], "#0000ff"), ([20, 15, 20, 15], "#00ff00")] {
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"contents": "color", "color": color})).unwrap();
    }
    s.execute("edit.definePattern", json!({"name": "probe", "rect": [0, 0, 40, 30]})).unwrap();
}

/// A 600 x 400 white RGB/8 document with an empty pixel layer on top (active), the probe defined.
fn session() -> Session {
    let mut s = crate::session();
    define_probe(&mut s);
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

/// Symmetry Fill with both randomness values at 0 and `extra` values on top.
fn symmetry(extra: Value) -> Value {
    let mut p = json!({"contents": "pattern", "pattern": "probe", "script": "symmetryFill", "colorRandomness": 0, "brightnessRandomness": 0});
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

/// The painted pixels' bounds: (x0, y0, x1, y1), exclusive ends.
fn painted_bounds(s: &Session, w: i32, h: i32) -> Option<(i32, i32, i32, i32)> {
    let mut b: Option<(i32, i32, i32, i32)> = None;
    for y in 0..h {
        for x in 0..w {
            if pixel(s, x, y)[3] > 0.0 {
                b = Some(b.map_or((x, y, x + 1, y + 1), |(x0, y0, x1, y1)| (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1))));
            }
        }
    }
    b
}

fn undo_label(s: &Session) -> Option<String> {
    s.active().unwrap().history.undo_label().map(str::to_string)
}

#[test]
fn line_reflection_puts_the_tile_and_its_mirror_image_either_side_of_the_centre() {
    let mut s = session();
    let r = s.execute("edit.fill", symmetry(json!({"symmetryType": 1}))).unwrap();
    assert_eq!(r["script"], "symmetryFill");
    assert_eq!(painted_bounds(&s, 600, 400), Some((250, 207, 350, 237)), "two tiles, measured bounds");
    // Right of x 300 the tile as it is (red on the left), left of it the mirror image (red on the right).
    assert_eq!([rgb8(pixel(&s, 315, 210)), rgb8(pixel(&s, 345, 210)), rgb8(pixel(&s, 345, 230))], [RED, BLUE, GREEN]);
    assert_eq!([rgb8(pixel(&s, 285, 210)), rgb8(pixel(&s, 255, 210)), rgb8(pixel(&s, 255, 230))], [RED, BLUE, GREEN]);
    assert_eq!(pixel(&s, 300, 220)[3], 0.0, "a gap between the two");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
}

#[test]
fn the_default_p6m_fills_the_area_with_six_fold_turned_and_mirrored_copies() {
    let mut s = session();
    s.execute("edit.fill", symmetry(json!({}))).unwrap();
    let c = (300.0f64, 200.0f64);
    let painted = |x: f64, y: f64| pixel(&s, x.floor() as i32, y.floor() as i32)[3] > 0.0;
    let points: Vec<(f64, f64)> = (60..340).step_by(3).flat_map(|y| (160..440).step_by(3).map(move |x| (f64::from(x) + 0.5, f64::from(y) + 0.5))).collect();
    let covered = points.iter().filter(|p| painted(p.0, p.1)).count();
    assert!(covered > 3 * (points.len() - covered), "mostly covered: {covered} of {}", points.len());
    assert!(covered < points.len(), "small gaps stay transparent");
    // Overlapping copies hide each other, so the symmetry shows in what is painted: the same after a 60° turn about
    // the centre and after a mirror across the vertical through it, and clearly less so after a 45° turn.
    let same_after = |map: &dyn Fn(f64, f64) -> (f64, f64)| {
        points
            .iter()
            .filter(|p| {
                let q = map(p.0 - c.0, p.1 - c.1);
                painted(p.0, p.1) == painted(c.0 + q.0, c.1 + q.1)
            })
            .count()
    };
    let turn = |deg: f64| {
        let (sn, cs) = deg.to_radians().sin_cos();
        move |x: f64, y: f64| (x * cs - y * sn, x * sn + y * cs)
    };
    let (sixty, mirrored, odd) = (same_after(&turn(60.0)), same_after(&|x, y| (-x, y)), same_after(&turn(45.0)));
    let n = points.len();
    assert!(sixty * 100 > n * 95, "6-fold turn: {sixty} of {n}");
    assert!(mirrored * 100 > n * 95, "mirror: {mirrored} of {n}");
    assert!(odd < sixty && n - odd > 3 * (n - sixty), "a 45° turn is no symmetry: {odd} vs {sixty} of {n}");
}

#[test]
fn every_type_paints_its_own_layout_inside_the_selection_as_one_fill() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 200, "height": 150})).unwrap();
    let mut layouts: Vec<Vec<bool>> = Vec::new();
    for kind in 1..=33 {
        s.execute("edit.fill", symmetry(json!({"symmetryType": kind}))).unwrap();
        assert_eq!(undo_label(&s).as_deref(), Some("Fill"), "type {kind}");
        let b = painted_bounds(&s, 600, 400).unwrap_or_else(|| panic!("type {kind} painted nothing"));
        assert!(b.2 <= 200 && b.3 <= 150, "type {kind} painted outside the selection: {b:?}");
        layouts.push((0..150).step_by(2).flat_map(|y| (0..200).step_by(2).map(move |x| (x, y))).map(|(x, y)| pixel(&s, x, y)[3] > 0.0).collect());
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(painted_bounds(&s, 600, 400), None, "type {kind}: one history state");
    }
    for (i, a) in layouts.iter().enumerate() {
        for (j, b) in layouts.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "types {} and {} paint the same", i + 1, j + 1);
        }
    }
}

#[test]
fn a_selection_moves_the_centre_to_its_own() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 200, "height": 150})).unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1}))).unwrap();
    // Mirrored about x 100, the selection's centre line, and shifted down from its middle (y 75).
    assert_eq!(painted_bounds(&s, 600, 400), Some((50, 82, 150, 112)));
    assert_eq!(rgb8(pixel(&s, 115, 90)), RED);
    assert_eq!(rgb8(pixel(&s, 85, 90)), RED);
}

#[test]
fn a_selection_past_the_canvas_edge_keeps_its_own_centre() {
    let mut s = session();
    // A selection from x -100 to 200 (left of the canvas too): its centre is x 50, not the 100 of its visible part.
    s.edit("selection", |doc, _| {
        let mut sel = photocraft_raster::Surface::new(photocraft_color::PixelFormat::GRAY8);
        sel.fill_rect(photocraft_geom::Rect::new(-100, 0, 200, 150), &[1.0]);
        doc.selection = Some(sel);
        Ok(())
    })
    .unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1}))).unwrap();
    assert_eq!(painted_bounds(&s, 600, 400), Some((0, 82, 100, 112)), "mirrored about x 50");
}

#[test]
fn fill_mode_and_opacity_apply_to_the_copies() {
    let mut s = session();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "opacity": 50}))).unwrap();
    let px = pixel(&s, 315, 210);
    assert!((px[3] - 0.5).abs() < 0.01, "half opacity: {px:?}");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "mode": "dissolve", "opacity": 50}))).unwrap();
    let opaque = (310..350).filter(|x| pixel(&s, *x, 210)[3] > 0.99).count();
    assert!(opaque > 0 && opaque < 40, "dissolve keeps some pixels whole: {opaque}");
}

#[test]
fn values_are_clamped_to_symmetry_fills_own_ranges() {
    let mut s = session();
    // Scale stops at 0.25 (not Brick Fill's 0.1) and the type at 1..33.
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "patternScale": 0.1}))).unwrap();
    let small = painted_bounds(&s, 600, 400);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "patternScale": 0.25}))).unwrap();
    assert_eq!(painted_bounds(&s, 600, 400), small);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": -4}))).unwrap();
    assert_eq!(painted_bounds(&s, 600, 400), Some((250, 207, 350, 237)), "below the range takes type 1");
    s.execute("edit.undo", json!({})).unwrap();
    let before = undo_label(&s);
    let err = s.execute("edit.fill", symmetry(json!({"symmetryType": "p6m"}))).unwrap_err().to_string();
    assert!(err.contains("symmetryType"), "{err}");
    assert_eq!(undo_label(&s), before, "nothing was filled");
}

#[test]
fn translation_moves_the_tile_away_from_the_centre() {
    let mut s = session();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "translationAlongWidth": 0, "translationAlongHeight": 0}))).unwrap();
    // Centred on the mirror line the tile and its mirror image overlap into one 40 px wide block.
    let (x0, _, x1, _) = painted_bounds(&s, 600, 400).unwrap();
    assert!(x0 >= 270 && x1 <= 330 && x1 - x0 == 40, "{x0}..{x1}");
}

#[test]
fn colour_randomness_varies_the_copies_only_above_zero() {
    let mut s = session();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1}))).unwrap();
    assert_eq!(rgb8(pixel(&s, 315, 210)), rgb8(pixel(&s, 285, 210)), "both copies exact at 0");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.fill", symmetry(json!({"symmetryType": 1, "colorRandomness": 1, "seed": 3}))).unwrap();
    assert_ne!(rgb8(pixel(&s, 315, 210)), rgb8(pixel(&s, 285, 210)), "each copy drifts on its own");
}

#[test]
fn a_small_selection_keeps_the_dilations_that_cover_it() {
    // A faint 10 % tile on the centre: every enlarged copy covers the centre and shows through the ones above it, so the
    // centre pixel is the same whether the whole canvas or only a small square around it is filled.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "background": "transparent"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000", "opacity": 10})).unwrap();
    s.execute("edit.definePattern", json!({"name": "probe", "rect": [0, 0, 40, 30]})).unwrap();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let p = symmetry(json!({"symmetryType": 6, "translationAlongWidth": 0, "translationAlongHeight": 0}));
    s.execute("edit.fill", p.clone()).unwrap();
    let whole = pixel(&s, 300, 200);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 290, "y": 190, "width": 20, "height": 20})).unwrap();
    s.execute("edit.fill", p).unwrap();
    let small = pixel(&s, 300, 200);
    assert!(whole[3] > 0.1, "several copies over the centre: {whole:?}");
    assert!((small[3] - whole[3]).abs() < 0.01, "{small:?} as {whole:?}");
}

#[test]
fn a_dilated_copy_keeps_its_colour_drift_on_a_larger_canvas() {
    // The copies of 6: dilatation symmetry drift by their own step, not by how many larger copies the canvas needs: the
    // same fill about the same centre on a larger canvas gives the copies near the centre the same colours.
    let p = symmetry(json!({"symmetryType": 6, "colorRandomness": 1, "seed": 5, "translationAlongWidth": 0, "translationAlongHeight": 0}));
    let mut s = session();
    s.execute("edit.fill", p.clone()).unwrap();
    let small: Vec<[u8; 3]> = (290..310).map(|x| rgb8(pixel(&s, x, 205))).collect();
    s.execute("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 200, "y": 200, "width": 600, "height": 400})).unwrap();
    s.execute("edit.fill", p).unwrap();
    let large: Vec<[u8; 3]> = (490..510).map(|x| rgb8(pixel(&s, x, 405))).collect();
    assert!(small.iter().any(|c| *c != [0, 0, 0]), "{small:?}");
    assert_eq!(large, small);
}
