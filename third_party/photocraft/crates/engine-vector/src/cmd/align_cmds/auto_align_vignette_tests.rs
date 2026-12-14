//! Auto-Align's Vignette Removal (#14197): one falloff estimated from the layers' overlaps, as Photomerge does, and
//! divided out of every aligned layer; off, and under Collage or Reposition, the layers come out as before.

use photocraft_color::convert::{lab_to_srgb, srgb_to_lab};
use photocraft_color::{ColorMode, PixelFormat};

use super::*;

const W: i32 = 400;
const H: i32 = 300;

/// A scene larger than the canvas: soft mid-tone patches on a gentle gradient, every value well inside 0..1.
fn scene() -> Vec<[f32; 3]> {
    let (sw, sh) = (W + 120, H + 100);
    let mut px: Vec<[f32; 3]> =
        (0..sw * sh).map(|i| 0.45 + 0.1 * (i % sw) as f32 / sw as f32 + 0.05 * (i / sw) as f32 / sh as f32).map(|v| [v, v, v]).collect();
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    for _ in 0..400 {
        let (x, y) = ((rnd() * (sw - 20) as f32) as i32, (rnd() * (sh - 16) as f32) as i32);
        let (rw, rh) = (4 + (rnd() * 16.0) as i32, 4 + (rnd() * 12.0) as i32);
        let c = [0.3 + 0.5 * rnd(), 0.3 + 0.5 * rnd(), 0.3 + 0.5 * rnd()];
        for yy in y..y + rh {
            for xx in x..x + rw {
                px[(yy * sw + xx) as usize] = c;
            }
        }
    }
    px
}

/// The CMYK test layers' black ink, everywhere.
const BLACK_INK: f32 = 0.1;

/// A canvas-sized layer: the scene seen from (`ox`, `oy`), darkened towards the corners by `exp(falloff · r²)`
/// (r = 1 at a corner), as a lens does. `look` is the document's mode, or `cmyk-k` for the scene in grey in K alone; in
/// `cmyk` the scene's light is printed in C, M and Y over [`BLACK_INK`].
fn photo_layer(s: &mut Session, look: &str, name: &str, ox: i32, oy: i32, falloff: f32) -> LayerId {
    let px = scene();
    s.execute("layer.new.layer", json!({"name": name})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("photo", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let n = fmt.channels();
        let mut row = vec![0.0f32; W as usize * n];
        for y in 0..H {
            for x in 0..W {
                let (dx, dy) = (x as f32 + 0.5 - W as f32 / 2.0, y as f32 + 0.5 - H as f32 / 2.0);
                let v = (falloff * (dx * dx + dy * dy) / ((W * W + H * H) as f32 / 4.0)).exp();
                let c = px[((y + oy) * (W + 120) + x + ox) as usize];
                let q = &mut row[x as usize * n..(x as usize + 1) * n];
                let c = c.map(|c| c * v);
                match look {
                    "cmyk" => q.copy_from_slice(&[1.0 - c[0], 1.0 - c[1], 1.0 - c[2], BLACK_INK, 1.0]),
                    "cmyk-k" => q.copy_from_slice(&[0.0, 0.0, 0.0, 1.0 - (c[0] + c[1] + c[2]) / 3.0, 1.0]),
                    "lab" => {
                        let [l, a, b] = srgb_to_lab(c);
                        q.copy_from_slice(&[l / 100.0, (a + 128.0) / 255.0, (b + 128.0) / 255.0, 1.0]);
                    }
                    _ => q.copy_from_slice(&[c[0], c[1], c[2], 1.0]),
                }
            }
            surf.write_region(Rect::new(0, y, W, y + 1), &row);
        }
        Ok(())
    })
    .unwrap();
    id
}

/// Two vignetted photos of one scene, `shift` apart, both selected.
fn pair(falloff: f32, shift: (i32, i32)) -> (Session, [LayerId; 2]) {
    pair_in("rgb", falloff, shift)
}

/// [`pair`] drawn as [`photo_layer`]'s `look`.
fn pair_in(look: &str, falloff: f32, shift: (i32, i32)) -> (Session, [LayerId; 2]) {
    let mut s = crate::session();
    let mode = look.split('-').next().unwrap_or(look);
    s.execute("file.new", json!({"width": W, "height": H, "mode": mode, "background": "transparent"})).unwrap();
    let a = photo_layer(&mut s, look, "A", 0, 0, falloff);
    let b = photo_layer(&mut s, look, "B", shift.0, shift.1, falloff);
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "add"})).unwrap();
    (s, [a, b])
}

fn pixels(s: &Session, id: LayerId) -> Vec<f32> {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().read_region(Rect::new(-200, -200, W + 200, H + 200))
}

/// The red, green and blue light of pixel `q` summed: what CMYK's inks let through, and Lab's colour in sRGB.
fn light(mode: ColorMode, q: &[f32]) -> f32 {
    match mode {
        ColorMode::Cmyk => q[..3].iter().map(|c| (1.0 - c) * (1.0 - q[3])).sum(),
        ColorMode::Lab => lab_to_srgb([q[0] * 100.0, q[1] * 255.0 - 128.0, q[2] * 255.0 - 128.0]).iter().sum(),
        _ => q[..3].iter().sum(),
    }
}

fn format(s: &Session) -> PixelFormat {
    s.active().unwrap().doc.pixel_format()
}

/// How far apart the two aligned layers are where both are opaque: the mean |log| of their luminance ratio. The scene is
/// the same in both, so what's left is each one's vignetting at a different place in the frame.
fn mismatch(s: &Session, [a, b]: [LayerId; 2]) -> f64 {
    let (pa, pb) = (pixels(s, a), pixels(s, b));
    let (mode, ch) = (format(s).mode, format(s).channels());
    let (mut sum, mut n) = (0.0, 0usize);
    for (qa, qb) in pa.chunks_exact(ch).zip(pb.chunks_exact(ch)) {
        if qa[ch - 1] > 0.999 && qb[ch - 1] > 0.999 {
            let (la, lb) = (light(mode, qa), light(mode, qb));
            sum += f64::from((la / lb).ln().abs());
            n += 1;
        }
    }
    assert!(n > 10_000, "the layers overlap");
    sum / n as f64
}

/// The mean luminance of layer `id` in the four corner squares of its own frame, a few pixels in from its warped edge.
fn corners(s: &Session, id: LayerId) -> f32 {
    let surf = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap();
    let b = surf.content_bounds();
    let (mode, ch) = (format(s).mode, format(s).channels());
    let mut sum = 0.0;
    for (x, y) in [(b.x0 + 4, b.y0 + 4), (b.x1 - 34, b.y0 + 4), (b.x0 + 4, b.y1 - 34), (b.x1 - 34, b.y1 - 34)] {
        sum += surf.read_region(Rect::new(x, y, x + 30, y + 30)).chunks_exact(ch).map(|q| light(mode, q)).sum::<f32>();
    }
    sum / (4.0 * 900.0 * 3.0)
}

fn align(s: &mut Session, params: Value) -> Value {
    let r = s.execute("edit.autoAlignLayers", params).unwrap();
    assert_eq!(r["failed"], json!([]), "{r}");
    r
}

#[test]
fn shifted_vignetted_layers_come_out_flatter_with_their_corners_brightened() {
    shifted_layers_come_out_flatter("rgb");
}

/// CMYK samples are ink, which grows towards darkened corners: the falloff is fitted to their light, and the light of
/// C, M and Y is brightened once, not again through K's.
#[test]
fn shifted_vignetted_cmyk_layers_come_out_flatter_with_their_corners_brightened() {
    shifted_layers_come_out_flatter("cmyk");
}

/// A grey printed in K alone can only brighten if K thins out.
#[test]
fn shifted_vignetted_cmyk_layers_in_black_ink_alone_come_out_flatter_with_their_corners_brightened() {
    shifted_layers_come_out_flatter("cmyk-k");
}

/// Lab's lightness is brightened, and its a and b only as far as a brighter light would take them: no colour cast.
#[test]
fn shifted_vignetted_lab_layers_come_out_flatter_without_a_colour_cast() {
    let ab = |s: &Session, id: LayerId| {
        let surf = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap();
        let b = surf.content_bounds();
        let px = surf.read_region(Rect::new(b.x0 + 4, b.y0 + 4, b.x0 + 34, b.y0 + 34));
        let mean = |c: usize| px.as_chunks::<4>().0.iter().map(|q| q[c] * 255.0 - 128.0).sum::<f32>() / 900.0;
        [mean(1), mean(2)]
    };
    let (mut s, ids) = pair_in("lab", -0.5, (60, 40));
    align(&mut s, json!({"projection": "auto"}));
    let before = ids.map(|id| ab(&s, id));
    let (s, ids) = shifted_layers_come_out_flatter("lab");
    for (i, id) in ids.into_iter().enumerate() {
        let after = ab(&s, id);
        assert!((0..2).all(|c| (after[c] - before[i][c]).abs() < 5.0), "layer {i}'s corner a and b stay put: {after:?} vs {:?}", before[i]);
    }
}

/// Aligns a shifted vignetted pair drawn as `look` without and with Vignette Removal, checks the second is flatter with
/// brighter corners, and returns it.
fn shifted_layers_come_out_flatter(look: &str) -> (Session, [LayerId; 2]) {
    let (mut s, ids) = pair_in(look, -0.5, (60, 40));
    let r = align(&mut s, json!({"projection": "auto"}));
    assert_eq!(r["vignette"], Value::Null, "off by default: {r}");
    let (before, plain) = (mismatch(&s, ids), ids.map(|id| pixels(&s, id)));
    let dark = ids.map(|id| corners(&s, id));
    s.undo();
    let r = align(&mut s, json!({"projection": "auto", "vignetteRemoval": false}));
    assert!(ids.map(|id| pixels(&s, id)) == plain, "false is today's result: {r}");
    s.undo();
    let r = align(&mut s, json!({"projection": "auto", "vignetteRemoval": true}));
    let v = r["vignette"].as_array().unwrap_or_else(|| panic!("{r}"));
    assert!(v[0].as_f64().unwrap() + v[1].as_f64().unwrap() < -0.1, "a darkening falloff is found: {r}");
    assert_eq!(r["warnings"], json!([]), "{r}");
    let after = mismatch(&s, ids);
    assert!(after < before * 0.6, "the overlap agrees better: {after} vs {before}");
    for (i, id) in ids.into_iter().enumerate() {
        assert!(corners(&s, id) > dark[i] * 1.1, "layer {i}'s corners are brighter, the reference's too: {r}");
    }
    (s, ids)
}

#[test]
fn collage_and_reposition_ignore_vignette_removal() {
    for projection in ["collage", "reposition"] {
        let (mut s, ids) = pair(-0.5, (60, 40));
        align(&mut s, json!({"projection": projection}));
        let plain = ids.map(|id| pixels(&s, id));
        s.undo();
        let r = align(&mut s, json!({"projection": projection, "vignetteRemoval": true}));
        assert!(ids.map(|id| pixels(&s, id)) == plain, "{projection}: {r}");
        assert_eq!(r["vignette"], Value::Null, "{projection}: {r}");
    }
}

/// Layers that coincide see every scene point at the same radius, so the overlaps can't show a falloff: the layers are
/// left as they are and the result says so, rather than claiming a correction.
#[test]
fn coinciding_layers_report_that_no_vignetting_was_found() {
    let (mut s, ids) = pair(-0.5, (0, 0));
    align(&mut s, json!({"projection": "auto", "registration": "intensity"}));
    let plain = ids.map(|id| pixels(&s, id));
    s.undo();
    let r = align(&mut s, json!({"projection": "auto", "registration": "intensity", "vignetteRemoval": true}));
    assert_eq!(r["warnings"], json!([NO_VIGNETTE]), "{r}");
    assert!(ids.map(|id| pixels(&s, id)) == plain, "{r}");
}

#[test]
fn a_wrong_typed_vignette_removal_is_an_error() {
    let (mut s, ids) = pair(-0.5, (60, 40));
    for bad in [json!("yes"), json!(1), json!(1e308), json!([true]), json!({"on": true})] {
        let e = s.execute("edit.autoAlignLayers", json!({"vignetteRemoval": bad})).unwrap_err();
        assert!(e.to_string().contains("vignetteRemoval"), "{bad}: {e}");
    }
    assert_eq!(s.active().unwrap().doc.layer(ids[1]).unwrap().surface().unwrap().content_bounds(), Rect::new(0, 0, W, H), "nothing moved");
}

/// A reference whose pixels are locked stays as it was, and the result says so; the layers aligned onto it are still
/// brightened.
#[test]
fn a_pixel_locked_reference_keeps_its_pixels() {
    let (mut s, [a, b]) = pair(-0.5, (60, 40));
    s.edit("lock", |doc, _| {
        doc.layer_mut(a).unwrap().locks.set("pixels", true);
        Ok(())
    })
    .unwrap();
    align(&mut s, json!({"projection": "auto"}));
    let dark = corners(&s, b);
    s.undo();
    let kept = pixels(&s, a);
    let r = align(&mut s, json!({"projection": "auto", "vignetteRemoval": true}));
    assert_eq!(r["reference"], a.0, "{r}");
    assert!(pixels(&s, a) == kept, "{r}");
    assert!(r["warnings"].as_array().is_some_and(|w| w.len() == 1 && w[0].as_str().is_some_and(|m| m.contains("\"A\""))), "{r}");
    assert!(corners(&s, b) > dark * 1.1, "{r}");
}
