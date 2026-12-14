//! #17637: painting with the Brush on a layer mask, adjustment-layer mask, alpha channel (Masked
//! Areas), or Quick Mask in an 8- or 16-bit RGB document writes the foreground colour's flat
//! reference grey level (`0,200,0` -> 118, `0,0,255` -> 28, `255,0,0` -> 76, neutral greys
//! unchanged), not a dithered Rec. 601 mix of 117 and 118. Brush strokes on pixel layers are
//! unchanged.

use serde_json::{Value, json};

use crate::Session;
use crate::brush_cmds::LiveStrokeExt;

fn rgb(c: [u8; 3]) -> [f32; 4] {
    [f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0, 1.0]
}

fn brush_params(target: Value) -> Value {
    json!({"points": [[20, 20]], "size": 21, "hardness": 1.0, "opacity": 1.0, "flow": 1.0, "target": target, "seed": 5})
}

fn level8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Every pixel in the 5×5 flat centre of the 21 px disc around `(20, 20)` read as an 8-bit level.
fn centre_5x5(read: impl Fn(i32, i32) -> f32) -> [u8; 25] {
    let mut out = [0u8; 25];
    let mut i = 0;
    for y in 18..=22 {
        for x in 18..=22 {
            out[i] = level8(read(x, y));
            i += 1;
        }
    }
    out
}

fn make_doc(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40, "mode": "rgb", "depth": depth, "background": "white"})).unwrap();
    s
}

#[derive(Clone, Copy, Debug)]
enum MaskKind {
    LayerMask,
    AdjustmentMask,
    AlphaChannel,
    QuickMask,
}

impl MaskKind {
    const ALL: [Self; 4] = [Self::LayerMask, Self::AdjustmentMask, Self::AlphaChannel, Self::QuickMask];

    fn setup_and_paint(self, depth: u32, fg: [u8; 3]) -> [u8; 25] {
        let mut s = make_doc(depth);
        match self {
            Self::LayerMask => {
                s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
                s.tools.foreground = rgb([255, 0, 0]);
                s.execute("edit.fill", json!({"contents": "foreground"})).unwrap();
                s.execute("layer.layerMask.revealAll", json!({})).unwrap();
                s.tools.foreground = rgb(fg);
                s.execute("paint.stroke", brush_params(json!("mask"))).unwrap();
                let st = s.active().unwrap();
                let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
                centre_5x5(|x, y| layer.mask.as_ref().unwrap().surface.sample_channel(x, y, 0))
            }
            Self::AdjustmentMask => {
                s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
                if s.active().unwrap().doc.layer(s.active().unwrap().active_layer.unwrap()).unwrap().mask.is_none() {
                    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
                }
                s.tools.foreground = rgb(fg);
                s.execute("paint.stroke", brush_params(json!("mask"))).unwrap();
                let st = s.active().unwrap();
                let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
                centre_5x5(|x, y| layer.mask.as_ref().unwrap().surface.sample_channel(x, y, 0))
            }
            Self::AlphaChannel => {
                s.execute("channel.new", json!({"name": "Alpha 1"})).unwrap();
                s.tools.foreground = rgb(fg);
                s.execute("paint.stroke", brush_params(json!({"channel": 0}))).unwrap();
                let st = s.active().unwrap();
                centre_5x5(|x, y| st.doc.channels[0].surface.sample_channel(x, y, 0))
            }
            Self::QuickMask => {
                s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
                s.tools.foreground = rgb(fg);
                s.execute("paint.stroke", brush_params(json!("quickMask"))).unwrap();
                let st = s.active().unwrap();
                centre_5x5(|x, y| st.doc.quick_mask.as_ref().unwrap().surface.sample_channel(x, y, 0))
            }
        }
    }
}

#[test]
fn brush_writes_flat_reference_gray_on_masks_and_channels() {
    let cases =
        [([0, 200, 0], 118), ([0, 0, 255], 28), ([255, 0, 0], 76), ([128, 128, 128], 128), ([200, 200, 200], 200), ([0, 0, 0], 0), ([255, 255, 255], 255)];
    for kind in MaskKind::ALL {
        for (fg, want) in cases {
            let vals = kind.setup_and_paint(8, fg);
            assert_eq!(vals, [want; 25], "{kind:?} RGB/8 fg={fg:?}: expected flat {want}, got {vals:?}");
        }
    }
}

#[test]
fn brush_writes_reference_gray_on_sixteen_bit_masks_and_channels() {
    for kind in MaskKind::ALL {
        for (fg, want) in [([0, 200, 0], 118), ([0, 0, 255], 28), ([255, 0, 0], 76)] {
            let vals = kind.setup_and_paint(16, fg);
            assert_eq!(vals, [want; 25], "{kind:?} RGB/16 fg={fg:?}: expected flat {want}, got {vals:?}");
        }
    }
}

#[test]
fn brush_live_stroke_matches_committed_mask_level() {
    let mut s = make_doc(8);
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.tools.foreground = rgb([0, 200, 0]);
    let mut p = brush_params(json!("mask"));
    let live = crate::brush_cmds::LiveStroke::begin(&s, &p).unwrap();
    p["seed"] = json!(live.seed);
    s.offer_live_stroke(live).unwrap();
    let result = s.execute("paint.stroke", p).unwrap();
    assert_eq!(result["fromLive"], true, "the commit took the live pixels");
    let st = s.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    let vals = centre_5x5(|x, y| layer.mask.as_ref().unwrap().surface.sample_channel(x, y, 0));
    assert_eq!(vals, [118; 25], "live-committed RGB mask must be flat 118");
}

#[test]
fn brush_on_pixel_layer_is_unchanged() {
    let mut s = make_doc(8);
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.tools.foreground = rgb([0, 200, 0]);
    s.execute("paint.stroke", brush_params(json!("pixels"))).unwrap();
    let st = s.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    let px = layer.surface().unwrap().rgba(20, 20);
    assert_eq!([level8(px[0]), level8(px[1]), level8(px[2]), level8(px[3])], [0, 200, 0, 255]);
}
