//! #12939: with Protect Detail off, each Sharpen tool dab moves every pixel under the tip away
//! from the mean of its 8 neighbours, `new = old + strength × tipAlpha × ½ × (old − mean8(old))`
//! (the 3x3 kernel `[-1 -1 -1; -1 24 -1; -1 -1 -1] / 16` at 100 %), and applies in full to the
//! result of the dab before it. These tests check that rule (3x3 reach, the direction of the
//! move, how it follows Strength, flat areas) rather than reference pixel tables.

use serde_json::json;

use super::*;

/// An 800 × 600 RGB document of `depth` whose active layer is `f(x, y)` (straight RGBA, 0..1).
fn doc(depth: u64, f: impl Fn(i32, i32) -> [f32; 4]) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "depth": depth, "mode": "rgb"})).unwrap();
    s.edit("setup", |doc, active| {
        let b = doc.bounds();
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let mut data = Vec::new();
        for y in b.y0..b.y1 {
            for x in b.x0..b.x1 {
                data.extend(photocraft_raster::from_rgba(&fmt, f(x, y)));
            }
        }
        surf.write_region(b, &data);
        Ok(())
    })
    .unwrap();
    s
}

fn grey(v: f32) -> [f32; 4] {
    [v, v, v, 1.0]
}

/// Grey 96 for x < 400, grey 160 from x 400.
fn step(depth: u64) -> Session {
    doc(depth, |x, _| grey(if x < 400 { 96.0 } else { 160.0 } / 255.0))
}

/// The active layer's red as 8-bit.
fn red(s: &Session, x: i32, y: i32) -> i32 {
    let d = s.active().unwrap();
    (d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[0] * 255.0).round() as i32
}

fn reds(s: &Session, xs: std::ops::Range<i32>, y: i32) -> Vec<i32> {
    xs.map(|x| red(s, x, y)).collect()
}

fn sharpen(s: &mut Session, points: Value, strength: u32, extra: Value) {
    let mut p = json!({"points": points, "size": 40, "hardness": 100, "strength": strength, "protectDetail": false});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute("paint.sharpen", p).unwrap();
}

/// x 399 / 400 after one click on the step's centre at `strength`.
fn click_pair(strength: u32) -> (i32, i32) {
    let mut s = step(8);
    sharpen(&mut s, json!([[400, 300]]), strength, json!({}));
    (red(&s, 399, 300), red(&s, 400, 300))
}

#[test]
fn a_click_on_the_step_changes_only_the_two_edge_pixels() {
    for strength in [25, 50, 100] {
        let mut s = step(8);
        sharpen(&mut s, json!([[400, 300]]), strength, json!({}));
        // The tip covers rows 280..320; the 3x3 kernel reads one pixel, so nothing beyond
        // x 399 / 400 sees a difference, and nothing outside the tip changes.
        for y in 270..331 {
            let got = reds(&s, 370..430, y);
            for (i, &v) in got.iter().enumerate() {
                let x = 370 + i as i32;
                match x {
                    399 => assert!(v <= 96, "{strength} %, row {y}: x 399 = {v}"),
                    400 => assert!(v >= 160, "{strength} %, row {y}: x 400 = {v}"),
                    _ => assert_eq!(v, if x < 400 { 96 } else { 160 }, "{strength} %, row {y}, x {x}: {got:?}"),
                }
            }
        }
        let (lo, hi) = (red(&s, 399, 300), red(&s, 400, 300));
        assert!(lo < 96 && hi > 160, "{strength} %: the edge must move apart, got {lo} / {hi}");
    }
}

#[test]
fn a_click_follows_strength_in_full() {
    let pairs: Vec<(i32, i32)> = [1, 25, 50, 100].into_iter().map(click_pair).collect();
    // Monotone: each step of Strength moves the edge further apart.
    for w in pairs.windows(2) {
        assert!(w[1].0 < w[0].0 && w[1].1 > w[0].1, "not monotone in Strength: {pairs:?}");
    }
    // Strength is applied in full on a click, not shared over the dabs a drag would overlap: the
    // move is linear in Strength, so 50 % moves half as far as 100 % and 25 % a quarter.
    let full = (96 - pairs[3].0, pairs[3].1 - 160);
    for (i, share) in [(1, 0.25), (2, 0.5)] {
        let moved = (96 - pairs[i].0, pairs[i].1 - 160);
        let want = (full.0 as f32 * share, full.1 as f32 * share);
        assert!((moved.0 as f32 - want.0).abs() <= 1.0 && (moved.1 as f32 - want.1).abs() <= 1.0, "{pairs:?}");
    }
    // 1 % barely moves.
    assert!(96 - pairs[0].0 <= 1 && pairs[0].1 - 160 <= 1, "{pairs:?}");
}

#[test]
fn a_click_moves_each_pixel_away_from_its_8_neighbour_mean() {
    // The kernel's own rule on the step: x 399 has 3 neighbours at 160 and 5 at 96, so it moves
    // by ½ × (96 − mean8); x 400 is the mirror image.
    let mean8_lo = (5.0 * 96.0 + 3.0 * 160.0) / 8.0;
    let mean8_hi = (3.0 * 96.0 + 5.0 * 160.0) / 8.0;
    let want = ((96.0 + 0.5 * (96.0 - mean8_lo)) as f32, (160.0 + 0.5 * (160.0 - mean8_hi)) as f32);
    let (lo, hi) = click_pair(100);
    assert!((lo as f32 - want.0).abs() <= 1.0 && (hi as f32 - want.1).abs() <= 1.0, "{lo} / {hi}, want {want:?}");
}

#[test]
fn a_lone_pixel_reaches_only_its_3x3() {
    let mut s = doc(8, |x, y| grey(if (x, y) == (300, 300) { 160.0 } else { 96.0 } / 255.0));
    sharpen(&mut s, json!([[300, 300]]), 100, json!({}));
    let got: Vec<Vec<i32>> = (296..305).map(|y| reds(&s, 296..305, y)).collect();
    // Centre: 160 + ½ × (160 − 96); each neighbour: 96 + ½ × (96 − (7 × 96 + 160) / 8).
    let centre = 160.0 + 0.5 * (160.0 - 96.0);
    let ring = 96.0 + 0.5 * (96.0 - (7.0 * 96.0 + 160.0) / 8.0);
    for (j, row) in got.iter().enumerate() {
        for (i, &v) in row.iter().enumerate() {
            let (dx, dy) = (i as i32 - 4, j as i32 - 4);
            let want: f32 = match (dx.abs(), dy.abs()) {
                (0, 0) => centre,
                (0..=1, 0..=1) => ring,
                _ => 96.0,
            };
            assert!((v as f32 - want).abs() <= 1.0, "({dx}, {dy}) = {v}, want {want}: {got:?}");
        }
    }
}

#[test]
fn flat_areas_and_a_black_white_edge_stay_unchanged() {
    let mut s = doc(8, |_, _| grey(0.5));
    sharpen(&mut s, json!([[400, 300]]), 100, json!({}));
    assert!((280..321).all(|y| reds(&s, 370..430, y).iter().all(|&v| v == 128)));
    let mut s = doc(8, |x, _| grey(if x < 400 { 0.0 } else { 1.0 }));
    sharpen(&mut s, json!([[400, 300]]), 100, json!({}));
    assert!((280..321).all(|y| reds(&s, 370..430, y) == (370..430).map(|x| if x < 400 { 0 } else { 255 }).collect::<Vec<_>>()));
}

#[test]
fn a_drag_builds_on_each_dab() {
    // Each dab reads the result of the one before, so a drag at 50 % moves the edge further than
    // a click and, dab on dab, reaches one pixel further on each side.
    let mut s = step(8);
    sharpen(&mut s, json!([[400, 100], [400, 500]]), 50, json!({"spacing": 25}));
    let got = reds(&s, 396..404, 300);
    let (lo, hi) = click_pair(50);
    assert!(got[3] < lo && got[4] > hi, "drag {got:?}, click {lo} / {hi}");
    assert!(got[2] != 96 && got[5] != 160, "a drag reaches x 398 / 401: {got:?}");
    assert_eq!([got[0], got[1], got[6], got[7]], [96, 96, 160, 160], "{got:?}");
}

#[test]
fn sixteen_bit_follows_the_same_rule() {
    let mut s = step(16);
    sharpen(&mut s, json!([[400, 300]]), 100, json!({}));
    let (lo, hi) = click_pair(100);
    let got = reds(&s, 397..403, 300);
    assert!(close(&got, &[96, 96, lo, hi, 160, 160]), "16-bit {got:?}, 8-bit {lo} / {hi}");
}

fn close(got: &[i32], want: &[i32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1)
}

#[test]
fn the_kernel_is_the_8_neighbour_rule() {
    // `local_sharpen3x3` against the formula, on a pseudo-random patch, away from the edges.
    let (w, h, ch) = (9usize, 7usize, 1usize);
    let data: Vec<f32> = (0..w * h).map(|i| ((i * 37 + 11) % 23) as f32 / 23.0).collect();
    let win = (1, 1, w - 1, h - 1);
    let out = photocraft_algo::retouch::local_sharpen3x3(&data, w, h, ch, None, win, (0, 0, w, h));
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let v = data[y * w + x];
            let sum8: f32 =
                (0..3).flat_map(|dy| (0..3).map(move |dx| (dx, dy))).filter(|&p| p != (1, 1)).map(|(dx, dy)| data[(y + dy - 1) * w + x + dx - 1]).sum();
            let want = v + 0.5 * (v - sum8 / 8.0);
            let got = out[(y - 1) * (w - 2) + x - 1];
            assert!((got - want).abs() < 1e-5, "({x}, {y}): {got} vs {want}");
        }
    }
}

#[test]
fn protect_detail_on_is_unchanged() {
    // Read on main before this change: Protect Detail keeps its own path (#12938).
    let mut s = step(8);
    s.execute("paint.sharpen", json!({"points": [[400, 300]], "size": 40, "hardness": 100, "strength": 50})).unwrap();
    assert_eq!(reds(&s, 394..406, 300), PROTECT_ON);
}

const PROTECT_ON: [i32; 12] = [96, 95, 95, 94, 94, 94, 162, 162, 162, 161, 161, 160];
