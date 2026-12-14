//! Sponge in a 32-bit RGB document and in a Lab document gives the reference's results
//! (#13036); 8- and 16-bit RGB keep theirs. The cases the reference wasn't measured in are in
//! `sponge_float_rgb_and_lab_keep_the_existing_transfer`.

use super::LiveDab;
use crate::Session;
use photocraft_algo::retouch::{sponge_oklab_chroma, sponge_rgb};
use photocraft_color::convert::linear_to_srgb;
use serde_json::{Value, json};

/// The reference's test colours (8-bit RGB): red, green, skin, pastel, violet and pure red.
const PATCHES: [[u8; 3]; 6] = [[200, 40, 40], [40, 160, 60], [220, 170, 140], [180, 200, 230], [128, 64, 192], [255, 0, 0]];
const SIDE: i32 = 60;

/// An 8-bit RGB document of `PATCHES` side by side, converted by the command `convert` if any.
fn patches(convert: Option<&str>) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": SIDE * PATCHES.len() as i32, "height": SIDE, "depth": 8, "mode": "rgb"})).unwrap();
    s.edit("patches", |doc, active| {
        let b = doc.bounds();
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let mut data = Vec::new();
        for _ in b.y0..b.y1 {
            for x in b.x0..b.x1 {
                let c = PATCHES[(x / SIDE) as usize].map(|v| f32::from(v) / 255.0);
                data.extend(photocraft_raster::from_rgba(&fmt, [c[0], c[1], c[2], 1.0]));
            }
        }
        surf.write_region(b, &data);
        Ok(())
    })
    .unwrap();
    if let Some(c) = convert {
        s.execute(c, json!({})).unwrap();
    }
    s
}

fn centre(i: i32) -> (i32, i32) {
    (i * SIDE + SIDE / 2, SIDE / 2)
}

fn rgb(s: &Session, x: i32, y: i32) -> [f32; 3] {
    let d = s.active().unwrap();
    let p = d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y);
    [p[0], p[1], p[2]]
}

/// The colours before and after one default click (Desaturate, Vibrance, Flow 50 %, hard 40 px)
/// on each patch's centre. A bare session's brush starts at Flow 100 %, so it is passed.
fn sponge_each(s: &mut Session) -> Vec<([f32; 3], [f32; 3])> {
    (0..PATCHES.len() as i32)
        .map(|i| {
            let (x, y) = centre(i);
            let before = rgb(s, x, y);
            s.execute("paint.sponge", json!({"points": [[x, y]], "size": 40, "hardness": 100, "flow": 50, "spacing": 25})).unwrap();
            (before, rgb(s, x, y))
        })
        .collect()
}

fn near(got: [i32; 3], want: [i32; 3], tol: i32, what: &str) {
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol), "{what}: got {got:?}, expected {want:?} (±{tol})");
}

#[test]
fn sponge_in_32_bit_rgb_matches_the_reference() {
    // Measured in the reference: one default click in a 32-bit RGB document, read as 8-bit.
    let want = [[193, 54, 50], [57, 158, 70], [216, 171, 144], [182, 200, 227], [126, 71, 184], [245, 47, 35]];
    let as_8bit = |c: [f32; 3]| c.map(|v| (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as i32);
    for ((_, after), (want, p)) in sponge_each(&mut patches(Some("image.mode.bits32"))).into_iter().zip(want.into_iter().zip(PATCHES)) {
        near(as_8bit(after), want, 2, &format!("32-bit Sponge of {p:?}"));
    }
}

#[test]
fn sponge_in_lab_matches_the_reference() {
    // Measured in the reference: one default click in a Lab document, read as 8-bit RGB.
    let want = [[192, 54, 47], [60, 158, 69], [215, 171, 145], [182, 200, 228], [127, 69, 183], [246, 46, 21]];
    for ((_, after), (want, p)) in sponge_each(&mut patches(Some("image.mode.lab"))).into_iter().zip(want.into_iter().zip(PATCHES)) {
        near(after.map(|v| (v * 255.0).round() as i32), want, 3, &format!("Lab Sponge of {p:?}"));
    }
}

#[test]
fn sponge_in_32_bit_and_lab_keeps_greys_and_pixels_outside_the_tip() {
    for convert in ["image.mode.bits32", "image.mode.lab"] {
        let mut s = patches(Some(convert));
        let far = rgb(&s, 5, 5);
        s.execute("paint.sponge", json!({"points": [[200, 30]], "size": 40, "hardness": 100, "flow": 50})).unwrap();
        assert_eq!(rgb(&s, 5, 5), far, "{convert}: outside the tip");
    }
    let mut s = patches(Some("image.mode.bits32"));
    s.edit("grey", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), [0.3, 0.3, 0.3, 1.0]);
        surf.write_region(photocraft_geom::Rect::new(0, 0, SIDE, SIDE), &px.repeat((SIDE * SIDE) as usize));
        Ok(())
    })
    .unwrap();
    s.execute("paint.sponge", json!({"points": [[30, 30]], "size": 40, "hardness": 100, "flow": 50})).unwrap();
    assert_eq!(rgb(&s, 30, 30), [0.3; 3]);
}

#[test]
fn sponge_in_32_bit_keeps_light_above_white() {
    let mut s = patches(Some("image.mode.bits32"));
    s.edit("bright", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), [4.0, 1.5, 0.2, 1.0]);
        surf.write_region(photocraft_geom::Rect::new(0, 0, SIDE, SIDE), &px.repeat((SIDE * SIDE) as usize));
        Ok(())
    })
    .unwrap();
    s.execute("paint.sponge", json!({"points": [[30, 30]], "size": 40, "hardness": 100, "flow": 50})).unwrap();
    let c = rgb(&s, 30, 30);
    assert!(c[0] > 1.0 && c[1] > 1.0, "light above white stays above white: {c:?}");
    assert!(c.iter().all(|v| v.is_finite()));
    // The pure function agrees and doesn't clip either.
    assert!(sponge_oklab_chroma([4.0, 1.5, 0.2], 0.5)[0] > 1.0);
}

#[test]
fn sponge_keeps_8_and_16_bit_rgb_results() {
    // The 8- and 16-bit RGB response is the measured one (#12972): this change only adds paths.
    for depth in ["image.mode.bits8", "image.mode.bits16"] {
        let mut s = patches(None);
        if depth != "image.mode.bits8" {
            s.execute(depth, json!({})).unwrap();
        }
        for (before, after) in sponge_each(&mut s) {
            let want = sponge_rgb(before, 0.5, 0.25, false, true);
            assert!(after.iter().zip(want).all(|(a, w)| (a - w).abs() <= 1.0 / 255.0), "{depth}: {before:?} → {after:?}, expected {want:?}");
        }
    }
}

#[test]
fn live_sponge_in_32_bit_and_lab_matches_the_commit() {
    for convert in ["image.mode.bits32", "image.mode.lab"] {
        let mut s = patches(Some(convert));
        s.tools.brush.smoothing.enabled = false;
        let (x, y) = (15, SIDE / 2);
        let all = [[x, y], [x + 10, y], [x + 20, y]];
        let opts = |p: &[[i32; 2]]| -> Value { json!({"points": p, "size": 20, "hardness": 100, "flow": 50}) };
        let mut live = LiveDab::begin(&s, "paint.sponge", &opts(&all[..1])).unwrap();
        live.push(&all[1..].iter().map(|q| photocraft_paint::StrokePoint::new(f64::from(q[0]), f64::from(q[1]), 1.0)).collect::<Vec<_>>()).unwrap();
        let id = s.active().unwrap().active_layer.unwrap();
        let shown = live.doc.layer(id).unwrap().surface().unwrap().rgba(x, y);
        let before = rgb(&s, x, y);
        s.execute("paint.sponge", opts(&all)).unwrap();
        let committed = rgb(&s, x, y);
        assert_ne!(committed, before, "{convert}: the stroke sponged the patch");
        assert_eq!([shown[0], shown[1], shown[2]], committed, "{convert}: live against commit");
    }
}

/// How far a drag over the green patch moves the colour at its middle, with dabs `spacing` percent of
/// the tip apart.
fn drag_change(convert: &str, spacing: u32) -> f32 {
    let mut s = patches(Some(convert));
    s.tools.brush.smoothing.enabled = false;
    let (x, y) = centre(1);
    let before = rgb(&s, x, y);
    s.execute("paint.sponge", json!({"points": [[x - 20, y], [x + 20, y]], "size": 20, "hardness": 100, "flow": 50, "spacing": spacing})).unwrap();
    let after = rgb(&s, x, y);
    before.iter().zip(after).map(|(b, a)| (b - a).abs()).sum()
}

#[test]
fn a_drag_changes_the_colour_alike_at_any_dab_spacing() {
    // A click is the measured result; a drag adds up to about one pass over a point, so closer dabs
    // must not make it stronger.
    for convert in ["image.mode.bits32", "image.mode.lab"] {
        let (close, wide) = (drag_change(convert, 10), drag_change(convert, 40));
        assert!(wide > 0.01 && close > 0.01, "{convert}: the drag changes the colour ({close}, {wide})");
        assert!((close - wide).abs() <= 0.35 * close.max(wide), "{convert}: spacing 10 % changed {close}, spacing 40 % changed {wide}");
    }
}

#[test]
fn sponge_saturate_in_32_bit_keeps_light_above_white() {
    let mut s = patches(Some("image.mode.bits32"));
    s.edit("bright", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), [4.0, 1.5, 0.2, 1.0]);
        surf.write_region(photocraft_geom::Rect::new(0, 0, SIDE, SIDE), &px.repeat((SIDE * SIDE) as usize));
        Ok(())
    })
    .unwrap();
    s.execute("paint.sponge", json!({"points": [[30, 30]], "size": 40, "hardness": 100, "flow": 50, "mode": "saturate"})).unwrap();
    let c = rgb(&s, 30, 30);
    assert!(c[0] > 1.0 && c[1] > 1.0, "light above white stays above white: {c:?}");
    assert!(c.iter().all(|v| v.is_finite()));
}
