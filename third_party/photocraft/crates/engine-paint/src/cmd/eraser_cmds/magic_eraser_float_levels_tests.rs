//! #18065: in 32-bit RGB documents the Magic Eraser compares 2.2-gamma levels
//! (`⌊255·v^(1/2.2) + 0.5⌋`) and does not clamp values above 1.0. 8-bit and 16-bit documents keep
//! their existing stored levels.

use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

/// A `w × 8` 32-bit RGB document whose active layer holds one 4 px strip per linear grey value in
/// `greys` (column `i` covers `x = 4*i..4*(i+1)`).
fn float_strips(greys: &[f32]) -> Session {
    let w = (greys.len() as i32 * 4).max(4);
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": 8, "mode": "rgb", "depth": 32})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("Fill 32-bit strips", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        for (i, &v) in greys.iter().enumerate() {
            let x0 = i as i32 * 4;
            surf.fill_rect(Rect::new(x0, 0, x0 + 4, 8), &[v, v, v, 1.0]);
        }
        Ok(Rect::new(0, 0, w, 8))
    })
    .unwrap();
    s
}

fn erased(s: &Session, strip: usize) -> bool {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(strip as i32 * 4 + 2, 4)[3] == 0.0
}

fn erase(s: &mut Session, strip: usize, tolerance: u32, sample_all: bool) {
    s.execute(
        "paint.magicEraser",
        json!({"x": strip as i32 * 4 + 2, "y": 4, "tolerance": tolerance, "contiguous": false, "antiAlias": false, "sampleAllLayers": sample_all}),
    )
    .unwrap();
}

fn assert_erased_range(s: &Session, greys: &[f32], range: std::ops::RangeInclusive<usize>, label: &str) {
    for (i, &g) in greys.iter().enumerate() {
        if range.contains(&i) {
            assert!(erased(s, i), "{label} erases {g}");
        }
    }
}

#[test]
fn grey_seed_0_2_matches_measured_thresholds() {
    let greys = [0.2, 0.102, 0.104, 0.164, 0.166, 0.198, 0.202, 0.204, 0.240, 0.242, 0.336, 0.338];
    // T 0: erases 0.202, keeps 0.198 and 0.204.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 0, false);
    assert!(erased(&s, 6), "T 0 erases 0.202");
    assert!(!erased(&s, 5), "T 0 keeps 0.198");
    assert!(!erased(&s, 7), "T 0 keeps 0.204");

    // T 10: erases 0.166..0.240, keeps 0.164 and 0.242.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 10, false);
    assert!(!erased(&s, 3), "T 10 keeps 0.164");
    assert_erased_range(&s, &greys, 4..=8, "T 10");
    assert!(!erased(&s, 9), "T 10 keeps 0.242");

    // T 32: erases 0.104..0.336, keeps 0.102 and 0.338.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 32, false);
    assert!(!erased(&s, 1), "T 32 keeps 0.102");
    assert_erased_range(&s, &greys, 2..=10, "T 32");
    assert!(!erased(&s, 11), "T 32 keeps 0.338");
}

#[test]
fn grey_seed_0_01_matches_measured_thresholds() {
    let greys = [0.01, 0.0, 0.0038, 0.004, 0.0092, 0.0094, 0.0102, 0.0184, 0.0186, 0.0468, 0.047];
    // T 0: erases 0.0094, keeps 0.0092 and 0.0102.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 0, false);
    assert!(erased(&s, 5), "T 0 erases 0.0094");
    assert!(!erased(&s, 4), "T 0 keeps 0.0092");
    assert!(!erased(&s, 6), "T 0 keeps 0.0102");

    // T 10: erases 0.004..0.0184, keeps 0.0038 and 0.0186.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 10, false);
    assert!(!erased(&s, 2), "T 10 keeps 0.0038");
    assert_erased_range(&s, &greys, 3..=7, "T 10");
    assert!(!erased(&s, 8), "T 10 keeps 0.0186");

    // T 32: erases 0..0.0468, keeps 0.047.
    let mut s = float_strips(&greys);
    erase(&mut s, 0, 32, false);
    assert_erased_range(&s, &greys, 1..=9, "T 32");
    assert!(!erased(&s, 10), "T 32 keeps 0.047");
}

#[test]
fn hdr_values_above_one_are_not_clamped() {
    // Seed 1.5 at T 0: erases 1.5, keeps 1.48, 1.51 and brighter values.
    let mut s = float_strips(&[1.5, 1.0, 1.48, 1.51, 3.0]);
    erase(&mut s, 0, 0, false);
    assert!(erased(&s, 0), "seed 1.5 erased");
    assert!(!erased(&s, 1), "1.0 kept");
    assert!(!erased(&s, 2), "1.48 kept");
    assert!(!erased(&s, 3), "1.51 kept");
    assert!(!erased(&s, 4), "3.0 kept");

    // Seed 1.0 at T 4: erases 0.9625 (and 1.0366), keeps 0.96 and 1.0407.
    let mut s = float_strips(&[1.0, 0.96, 0.9625, 1.0366, 1.0407]);
    erase(&mut s, 0, 4, false);
    assert!(erased(&s, 0), "seed 1.0 erased");
    assert!(!erased(&s, 1), "T 4 keeps 0.96");
    assert!(erased(&s, 2), "T 4 erases 0.9625");
    assert!(erased(&s, 3), "T 4 erases 1.0366");
    assert!(!erased(&s, 4), "T 4 keeps 1.0407");
}

#[test]
fn sample_all_layers_in_32_bit_uses_the_same_float_levels() {
    let mut s = float_strips(&[0.2, 0.198, 0.202, 0.204, 1.5, 1.51]);
    erase(&mut s, 0, 0, true);
    assert!(erased(&s, 2), "Sample All Layers T 0 erases 0.202");
    assert!(!erased(&s, 1), "Sample All Layers T 0 keeps 0.198");
    assert!(!erased(&s, 3), "Sample All Layers T 0 keeps 0.204");

    erase(&mut s, 4, 0, true);
    assert!(erased(&s, 4), "Sample All Layers T 0 erases 1.5");
    assert!(!erased(&s, 5), "Sample All Layers T 0 keeps 1.51");
}

#[test]
fn eight_and_sixteen_bit_documents_keep_existing_levels() {
    for depth in [8, 16] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 12, "height": 8, "mode": "rgb", "depth": depth})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        let id = s.active().unwrap().active_layer.unwrap();
        // 0.200 -> 8-bit level 51, 0.204 -> 8-bit level 52 (in linear scaling they differ by 1 level).
        s.edit("Fill strips", |doc, _| {
            let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
            surf.fill_rect(Rect::new(0, 0, 4, 8), &[51.0 / 255.0, 51.0 / 255.0, 51.0 / 255.0, 1.0]);
            surf.fill_rect(Rect::new(4, 0, 8, 8), &[52.0 / 255.0, 52.0 / 255.0, 52.0 / 255.0, 1.0]);
            Ok(Rect::new(0, 0, 12, 8))
        })
        .unwrap();
        erase(&mut s, 0, 0, false);
        assert!(erased(&s, 0), "{depth}-bit seed erased");
        assert!(!erased(&s, 1), "{depth}-bit adjacent 8-bit level stays distinct at T 0");
    }
}
