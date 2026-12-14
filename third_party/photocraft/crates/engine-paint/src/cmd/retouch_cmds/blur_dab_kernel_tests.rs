//! #12640: each Blur tool dab moves the pixels under the tip by `strength × tipAlpha` towards the
//! 3x3 binomial blur (`[1 2 1] × [1 2 1] / 16`) of the target, and pixels outside the canvas
//! repeat the edge pixel. The reference values are the issue's, measured on an 800 × 600 RGB 8-bit
//! document, black for x 0..399 and white for x 400..799. Sharpen shares this dab code and keeps
//! its results.

use serde_json::json;

use super::*;

/// An 800 × 600 document of `depth` whose active layer is `f(x, y)` (straight RGBA, 0..1).
fn doc(depth: u64, transparent: bool, f: impl Fn(i32, i32) -> [f32; 4]) -> Session {
    let mut s = crate::session();
    let mut p = json!({"width": 800, "height": 600, "depth": depth, "mode": "rgb"});
    if transparent {
        p["background"] = json!("transparent");
    }
    s.execute("file.new", p).unwrap();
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

/// The reference document: black for x < 400, white from x 400.
fn edge(depth: u64) -> Session {
    doc(depth, false, |x, _| grey(if x < 400 { 0.0 } else { 1.0 }))
}

/// The active layer's pixel as 8-bit RGBA.
fn px(s: &Session, x: i32, y: i32) -> [i32; 4] {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y).map(|v| (v * 255.0).round() as i32)
}

/// Red of each pixel of row `y` over `xs`.
fn reds(s: &Session, xs: std::ops::Range<i32>, y: i32) -> Vec<i32> {
    xs.map(|x| px(s, x, y)[0]).collect()
}

fn run(s: &mut Session, cmd: &str, points: Value, extra: Value) {
    let mut p = json!({"points": points, "size": 40, "hardness": 100});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute(cmd, p).unwrap();
}

fn close(got: &[i32], want: &[i32], tol: i32) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol)
}

#[test]
fn a_click_on_the_edge_moves_the_two_edge_pixels_by_strength() {
    for (strength, want) in [(100, [64, 191]), (50, [32, 223]), (25, [16, 239])] {
        let mut s = edge(8);
        run(&mut s, "paint.blur", json!([[400, 300]]), json!({"strength": strength}));
        let mid = reds(&s, 399..401, 300);
        assert!(close(&mid, &want, 2), "{strength} %: x 399 / 400 = {mid:?}");
        // Around the dab only x 399 and 400 change: by the full step inside the tip, by less on
        // the rows its anti-aliased rim only partly covers.
        for y in 270..331 {
            let got = reds(&s, 370..430, y);
            let pair = &got[29..31];
            assert!((0..=want[0] + 2).contains(&pair[0]) && (want[1] - 2..=255).contains(&pair[1]), "{strength} %, row {y}: {pair:?}");
            let others = got.iter().enumerate().filter(|(i, _)| !(29..31).contains(i));
            assert!(others.into_iter().all(|(i, &v)| v == if i < 29 { 0 } else { 255 }), "{strength} %, row {y}: {got:?}");
        }
    }
}

#[test]
fn a_click_on_a_lone_white_pixel_spreads_it_over_3x3() {
    let mut s = doc(8, false, |x, y| grey(if (x, y) == (300, 300) { 1.0 } else { 0.0 }));
    run(&mut s, "paint.blur", json!([[300, 300]]), json!({"strength": 100}));
    let got: Vec<Vec<i32>> = (297..304).map(|y| reds(&s, 297..304, y)).collect();
    let want = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 16, 32, 16, 0, 0],
        [0, 0, 32, 64, 32, 0, 0],
        [0, 0, 16, 32, 16, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ];
    assert!(got.iter().zip(&want).all(|(g, w)| close(g, w, 2)), "{got:?}");
}

/// The issue's drag rows are one pixel to the right of its click rows (its "before" drag row
/// on main, `14 33 63 105 150 …` at x 397, is `33 63 105 150 …` at x 397 here), so the reference
/// drag values are compared one pixel to the left: x 396 to 404 at 100 %, 397 to 401 at 50 %.
#[test]
fn a_drag_along_the_edge_applies_every_dab_in_full() {
    let drag = json!([[400, 100], [400, 500]]);
    let mut s = edge(8);
    run(&mut s, "paint.blur", drag.clone(), json!({"strength": 100, "spacing": 25}));
    let got = reds(&s, 396..405, 300);
    assert!(close(&got, &[1, 10, 39, 94, 162, 217, 245, 254, 255], 3), "100 %: {got:?}");
    let mut s = edge(8);
    run(&mut s, "paint.blur", drag, json!({"strength": 50, "spacing": 25}));
    let got = reds(&s, 397..402, 300);
    assert!(close(&got, &[2, 16, 74, 180, 239], 3), "50 %: {got:?}");
}

#[test]
fn outside_the_canvas_the_edge_pixel_repeats() {
    let mut s = doc(8, false, |x, _| grey(if x == 0 { 1.0 } else { 0.0 }));
    run(&mut s, "paint.blur", json!([[0, 300]]), json!({"strength": 100}));
    let got = reds(&s, 0..4, 300);
    assert!(close(&got, &[191, 64, 0, 0], 2), "{got:?}");
}

#[test]
fn sixteen_bit_gives_the_eight_bit_values() {
    let mut s = edge(16);
    run(&mut s, "paint.blur", json!([[400, 300]]), json!({"strength": 100}));
    let got = reds(&s, 397..403, 300);
    assert!(close(&got, &[0, 0, 64, 191, 255, 255], 2), "{got:?}");
}

#[test]
fn transparent_pixels_blur_premultiplied() {
    // Red at full alpha for x < 400, transparent (stored green) from x 400. The colour stays red
    // on both sides, also for a partial step, and alpha spreads by the step's quarter.
    for (strength, size, hardness) in [(100, 40, 100), (50, 40, 100), (50, 13, 0)] {
        let mut s = doc(8, true, |x, _| if x < 400 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0, 0.0] });
        s.execute("paint.blur", json!({"points": [[400, 300]], "size": size, "hardness": hardness, "strength": strength})).unwrap();
        let (a, b) = (px(&s, 399, 300), px(&s, 400, 300));
        let at = format!("{strength} %, {size} px, hardness {hardness}");
        assert_eq!([a[0], a[1], a[2]], [255, 0, 0], "{at}: {a:?}");
        assert_eq!([b[0], b[1], b[2]], [255, 0, 0], "{at}: {b:?}");
        if (strength, hardness) == (100, 100) {
            assert!((a[3] - 191).abs() <= 2 && (b[3] - 64).abs() <= 2, "{at}: alpha {} / {}", a[3], b[3]);
        } else {
            assert!(a[3] < 255 && b[3] > 0, "{at}: alpha {} / {}", a[3], b[3]);
        }
    }
}

#[test]
fn the_default_tip_blurs_visibly() {
    // The reference: 31 / 226 with the 13 px soft tip at 50 %. Before, 5 / 250.
    let mut s = edge(8);
    s.execute("paint.blur", json!({"points": [[400, 300]], "size": 13, "hardness": 0, "strength": 50})).unwrap();
    let got = reds(&s, 399..401, 300);
    assert!(got[0] >= 25 && got[1] <= 232, "{got:?}");
}

/// Sharpen shares `DabTool::Focus`. This row was read on main before this change. Sharpen with
/// Protect Detail off has its own 3x3 dab since #12939 (`sharpen_dab_kernel_tests.rs`).
#[test]
fn sharpen_is_unchanged() {
    let cases = [(json!([[400, 300]]), json!({"strength": 50, "protectDetail": true}), [96, 94, 92, 92, 194, 194, 194, 193])];
    let got: Vec<Vec<i32>> = cases
        .iter()
        .map(|(points, extra, _)| {
            let mut s = doc(8, false, |x, y| grey(if x < 400 { 0.25 + (y % 7) as f32 * 0.02 } else { 0.75 - (y % 5) as f32 * 0.03 }));
            run(&mut s, "paint.sharpen", points.clone(), extra.clone());
            reds(&s, 396..404, 300)
        })
        .collect();
    let want: Vec<Vec<i32>> = cases.iter().map(|c| c.2.to_vec()).collect();
    assert_eq!(got, want);
}
