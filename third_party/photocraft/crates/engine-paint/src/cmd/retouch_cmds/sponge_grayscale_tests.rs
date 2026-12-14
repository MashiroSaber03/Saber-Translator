//! Sponge in an 8-bit Grayscale document and on a layer mask changes contrast around mid-grey as
//! the reference does (#13034); RGB documents and the cases the reference wasn't measured in keep
//! today's results.

use super::LiveDab;
use crate::Session;
use photocraft_algo::retouch::sponge_single_channel;
use photocraft_raster::Surface;
use serde_json::{Value, json};

/// The greys the reference was measured on.
const GREYS: [u8; 10] = [32, 66, 96, 105, 128, 159, 180, 193, 197, 224];
/// Measured in the reference: one default Desaturate click on each of `GREYS`.
const DESATURATE: [f32; 10] = [42.0, 72.0, 99.0, 107.0, 128.0, 156.0, 175.0, 187.0, 190.0, 215.0];
/// Measured in the reference: one default Saturate click on each of `GREYS`.
const SATURATE: [f32; 10] = [26.0, 59.0, 91.0, 101.0, 128.0, 164.0, 186.0, 199.0, 203.0, 229.0];
const SIDE: i32 = 60;

fn bands(surf: &mut Surface, b: photocraft_geom::Rect) {
    let fmt = surf.format();
    let mut data = Vec::new();
    for _ in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            let v = f32::from(GREYS[(x / SIDE) as usize]) / 255.0;
            data.extend(photocraft_raster::from_rgba(&fmt, [v, v, v, 1.0]));
        }
    }
    surf.write_region(b, &data);
}

/// A `mode` document of `depth` bits whose layer holds the `GREYS` bands side by side.
fn doc(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": SIDE * GREYS.len() as i32, "height": SIDE, "depth": depth, "mode": mode, "background": "white"})).unwrap();
    s.edit("bands", |doc, active| {
        let b = doc.bounds();
        bands(doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap(), b);
        Ok(())
    })
    .unwrap();
    s
}

/// A `depth`-bit RGB document with a white pixel layer over a black one, whose layer mask holds the
/// `GREYS` bands.
fn masked(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute(
        "file.new",
        json!({"width": SIDE * GREYS.len() as i32, "height": SIDE, "depth": depth, "background": "backgroundColor", "backgroundColor": [0.0, 0.0, 0.0]}),
    )
    .unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.edit("bands", |doc, active| {
        let b = doc.bounds();
        let layer = doc.layer_mut(active.unwrap()).unwrap();
        let surf = layer.surface_mut().unwrap();
        let white = photocraft_raster::from_rgba(&surf.format(), [1.0; 4]);
        surf.write_region(b, &white.repeat((b.width() * b.height()) as usize));
        bands(&mut layer.mask.as_mut().unwrap().surface, b);
        Ok(())
    })
    .unwrap();
    s
}

/// One Sponge click (40 px, hardness 100, plus `extra`) on each band's centre; the stored first
/// channel there, as 0..255.
fn click_each(s: &mut Session, extra: &Value) -> Vec<f32> {
    (0..GREYS.len() as i32)
        .map(|i| {
            let (x, y) = (i * SIDE + SIDE / 2, SIDE / 2);
            // The Sponge tool's default Flow is 50 %; a bare session's brush starts at 100 %.
            let mut p = json!({"points": [[x, y]], "size": 40, "hardness": 100, "flow": 50});
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            s.execute("paint.sponge", p).unwrap();
            let d = s.active().unwrap();
            let surf = match extra.get("target") {
                Some(Value::String(t)) if t == "mask" => &d.doc.layer(d.active_layer.unwrap()).unwrap().mask.as_ref().unwrap().surface,
                Some(Value::Object(_)) => &d.doc.channels[0].surface,
                _ => d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap(),
            };
            surf.rgba(x, y)[0] * 255.0
        })
        .collect()
}

fn assert_near(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol), "{what}: got {got:?}, expected {want:?} (±{tol})");
}

fn saturate() -> Value {
    json!({"mode": "saturate"})
}

fn greys() -> Vec<f32> {
    GREYS.iter().map(|&g| f32::from(g)).collect()
}

#[test]
fn sponge_desaturate_in_8_bit_grayscale_matches_the_reference() {
    assert_near(&click_each(&mut doc("gray", 8), &json!({})), &DESATURATE, 2.0, "Desaturate, 8-bit Grayscale");
}

#[test]
fn sponge_saturate_in_8_bit_grayscale_matches_the_reference() {
    assert_near(&click_each(&mut doc("gray", 8), &saturate()), &SATURATE, 2.0, "Saturate, 8-bit Grayscale");
}

#[test]
fn sponge_on_a_layer_mask_matches_grayscale() {
    for (extra, want) in [(json!({"target": "mask"}), DESATURATE), (json!({"target": "mask", "mode": "saturate"}), SATURATE)] {
        let mut s = masked(8);
        let before = s.active().unwrap().history.past_len();
        let got = click_each(&mut s, &extra);
        assert_near(&got, &want, 2.0, &format!("Sponge {extra}, layer mask"));
        let h = &s.active().unwrap().history;
        assert_eq!((h.past_len(), h.undo_label()), (before + GREYS.len(), Some("Sponge Tool")));
    }
}

#[test]
fn sponge_lowers_an_adjustment_layers_white_mask() {
    let mut s = doc("gray", 8);
    s.execute("layer.newAdjustmentLayer.invert", json!({})).unwrap();
    let before = s.active().unwrap().history.past_len();
    s.execute("paint.sponge", json!({"points": [[30, 30]], "size": 40, "hardness": 100, "flow": 50, "target": "mask"})).unwrap();
    let d = s.active().unwrap();
    let mask = &d.doc.layer(d.active_layer.unwrap()).unwrap().mask.as_ref().unwrap().surface;
    let v = mask.rgba(30, 30)[0] * 255.0;
    assert!((v - 243.0).abs() <= 2.0, "white mask after Desaturate: {v}");
    assert_eq!((d.history.past_len(), d.history.undo_label()), (before + 1, Some("Sponge Tool")));
}

#[test]
fn sponge_keeps_rgb_greys() {
    // Pinned from main e1f9c0b02: a grey has no saturation in an RGB document, so it stays.
    for extra in [json!({}), saturate()] {
        assert_near(&click_each(&mut doc("rgb", 8), &extra), &greys(), 0.0, &format!("RGB greys {extra}"));
    }
}

#[test]
fn sponge_keeps_todays_result_where_the_reference_was_not_measured() {
    // 16- and 32-bit Grayscale and masks, Vibrance off, other flows, an alpha channel: a grey stays.
    for depth in [16, 32] {
        assert_near(&click_each(&mut doc("gray", depth), &json!({})), &greys(), 0.01, &format!("gray {depth}-bit"));
        assert_near(&click_each(&mut masked(depth), &json!({"target": "mask"})), &greys(), 0.01, &format!("mask {depth}-bit"));
    }
    for extra in [json!({"vibrance": false}), json!({"flow": 100}), json!({"flow": 10, "mode": "saturate"})] {
        assert_near(&click_each(&mut doc("gray", 8), &extra), &greys(), 0.51, &format!("gray 8-bit {extra}"));
    }
    let mut s = doc("gray", 8);
    s.execute("channel.new", json!({})).unwrap();
    s.edit("bands", |doc, _| {
        let b = doc.bounds();
        bands(&mut doc.channels[0].surface, b);
        Ok(())
    })
    .unwrap();
    assert_near(&click_each(&mut s, &json!({"target": {"channel": 0}})), &greys(), 0.51, "alpha channel");
}

#[test]
fn live_sponge_in_grayscale_matches_the_commit() {
    // A short drag across the grey 32 band; the stroke's last dab shows on release, so the start
    // is compared.
    let mut s = doc("gray", 8);
    s.tools.brush.smoothing.enabled = false;
    let (x, y) = (15, SIDE / 2);
    let all = [[x, y], [x + 10, y], [x + 20, y]];
    let opts = |p: &[[i32; 2]]| json!({"points": p, "size": 20, "hardness": 100, "flow": 50});
    let mut live = LiveDab::begin(&s, "paint.sponge", &opts(&all[..1])).unwrap();
    live.push(&all[1..].iter().map(|q| photocraft_paint::StrokePoint::new(f64::from(q[0]), f64::from(q[1]), 1.0)).collect::<Vec<_>>()).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    let shown = live.doc.layer(id).unwrap().surface().unwrap().rgba(x, y)[0] * 255.0;
    s.execute("paint.sponge", opts(&all)).unwrap();
    let d = s.active().unwrap();
    let committed = d.doc.layer(id).unwrap().surface().unwrap().rgba(x, y)[0] * 255.0;
    assert_ne!(committed, 32.0, "the stroke sponged the band");
    assert_eq!(shown, committed, "live against commit");
}

#[test]
fn single_channel_response_is_monotone_bounded_and_moves_the_right_way() {
    for saturate in [false, true] {
        let mut last = 0.0f32;
        for i in 0..=10_000 {
            let v = i as f32 / 10_000.0;
            let o = sponge_single_channel(v, 0.5, saturate);
            assert!(o.is_finite() && o >= last - 1e-6 && (0.0..=1.0).contains(&o), "saturate={saturate}: {v} → {o} after {last}");
            let (mid, away) = (128.0 / 255.0, (o - v) * (v - 128.0 / 255.0));
            // Desaturate moves toward mid-grey, Saturate away from it.
            assert!(if saturate { away >= -1e-6 } else { away <= 1e-6 }, "saturate={saturate}: {v} → {o} (mid {mid})");
            last = o;
        }
        assert_eq!(sponge_single_channel(128.0 / 255.0, 0.5, saturate), 128.0 / 255.0);
        assert_eq!(sponge_single_channel(0.3, 0.0, saturate), 0.3);
        for v in [-0.5, 1.5, f32::NAN] {
            let o = sponge_single_channel(v, 0.5, saturate);
            assert!(o == v || (v.is_nan() && o.is_nan()), "saturate={saturate}: {v} → {o}");
        }
    }
    assert_eq!(sponge_single_channel(0.0, 0.5, true), 0.0);
    assert_eq!(sponge_single_channel(1.0, 0.5, true), 1.0);
}

#[test]
fn a_grayscale_drag_changes_the_grey_alike_at_any_dab_spacing() {
    let change = |spacing: u32| -> f32 {
        let mut s = doc("gray", 8);
        s.tools.brush.smoothing.enabled = false;
        let (x, y) = (SIDE / 2, SIDE / 2);
        s.execute("paint.sponge", json!({"points": [[x - 20, y], [x + 20, y]], "size": 20, "hardness": 100, "flow": 50, "spacing": spacing})).unwrap();
        let d = s.active().unwrap();
        d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[0] * 255.0 - f32::from(GREYS[0])
    };
    let (close, wide) = (change(10), change(40));
    assert!(close > 2.0 && wide > 2.0, "the drag lightens the grey ({close}, {wide})");
    assert!((close - wide).abs() <= 0.35 * close.max(wide), "spacing 10 % moved it {close}, spacing 40 % moved it {wide}");
}

#[test]
fn sponge_on_an_explicit_colour_channel_keeps_the_grey_where_pixels_change() {
    // Same stroke, Vibrance on, Flow 50 %: the pixels target takes the single-channel response, an
    // explicit colour-channel target keeps the colour path and leaves the grey alone.
    let on_layer = |extra: Value| -> f32 {
        let mut s = doc("gray", 8);
        let mut p = json!({"points": [[SIDE / 2, SIDE / 2]], "size": 40, "hardness": 100, "flow": 50});
        p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        s.execute("paint.sponge", p).unwrap();
        let d = s.active().unwrap();
        d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(SIDE / 2, SIDE / 2)[0] * 255.0
    };
    let pixels = on_layer(json!({}));
    assert!(pixels > f32::from(GREYS[0]) + 5.0, "pixels target changed the grey: {pixels}");
    for target in [json!({"colors": [0]}), json!({"color": 0})] {
        let got = on_layer(json!({"target": target}));
        assert!((got - f32::from(GREYS[0])).abs() <= 0.51, "colour target {target} moved the grey to {got}");
    }
}

#[test]
fn live_sponge_on_the_targeted_alpha_channel_follows_the_commit_without_a_target_param() {
    // The Channels panel targets an alpha channel and the stroke names no `target`: the commit
    // keeps the colour path (the grey stays), so the live stroke must too.
    let mut s = doc("gray", 8);
    s.execute("channel.new", json!({})).unwrap();
    s.edit("bands", |doc, _| {
        let b = doc.bounds();
        bands(&mut doc.channels[0].surface, b);
        Ok(())
    })
    .unwrap();
    s.active_mut().unwrap().channel_view.target = crate::channel_cmds::ChannelTarget::Alpha(0);
    s.tools.brush.smoothing.enabled = false;
    let (x, y) = (15, SIDE / 2);
    let all = [[x, y], [x + 10, y], [x + 20, y]];
    let opts = |p: &[[i32; 2]]| json!({"points": p, "size": 20, "hardness": 100, "flow": 50});
    let mut live = LiveDab::begin(&s, "paint.sponge", &opts(&all[..1])).unwrap();
    live.push(&all[1..].iter().map(|q| photocraft_paint::StrokePoint::new(f64::from(q[0]), f64::from(q[1]), 1.0)).collect::<Vec<_>>()).unwrap();
    let shown = live.doc.channels[0].surface.rgba(x, y)[0] * 255.0;
    s.execute("paint.sponge", opts(&all)).unwrap();
    let committed = s.active().unwrap().doc.channels[0].surface.rgba(x, y)[0] * 255.0;
    assert_eq!(shown, committed, "live against commit");
}
