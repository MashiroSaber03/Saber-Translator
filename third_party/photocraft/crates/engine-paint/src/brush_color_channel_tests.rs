//! #17643: ordinary Brush foreground grey on one native RGB8 channel.
//! The issue's engine-core test basename lives here because engine-paint installs the Brush
//! command and owns LiveStroke; core cannot depend upward on this executable paint layer.
use serde_json::{Value, json};

use crate::Session;
use crate::brush_cmds::{LiveStroke, LiveStrokeExt};
use photocraft_doc::{Document, LayerId};

fn fixture(depth: u32) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width":800,"height":600,"depth":depth,"background":"white"})).unwrap();
    s.execute("layer.new.layer", json!({"name":"Top"})).unwrap();
    s.execute("edit.fill", json!({"contents":"color","color":"#ff0000"})).unwrap();
    let top = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    s.execute("layer.hideLayers", json!({})).unwrap();
    s.execute("channel.new", json!({"name":"Alpha 1"})).unwrap();
    s.execute("layer.select", json!({"layer":top.0})).unwrap();
    (s, top)
}

fn rgba(doc: &Document, id: LayerId, x: i32, y: i32) -> [u8; 4] {
    doc.layer(id).unwrap().surface().unwrap().rgba(x, y).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

fn params() -> Value {
    json!({"points":[[500,500]],"size":21,"hardness":1.0,"opacity":1.0,"flow":1.0,"seed":5})
}

#[test]
fn single_rgb8_channels_match_mask_gray_in_live_direct_and_cached_strokes() {
    for (channel, index) in [("red", 0), ("green", 1), ("blue", 2)] {
        for (foreground, gray) in [("#00c800", 118), ("#0000ff", 28), ("#ff0000", 76), ("#808080", 128)] {
            for cached in [false, true] {
                let (mut s, top) = fixture(8);
                s.execute("channel.target", json!({"channel":channel})).unwrap();
                s.execute("tools.setColors", json!({"foreground":foreground})).unwrap();
                let before = s.active().unwrap().doc.clone();
                let steps = s.active().unwrap().history.past_len();
                let mut p = params();
                let live = LiveStroke::begin_with(&s, "paint.stroke", &p).unwrap();
                let mut expected = [255, 0, 0, 255];
                expected[index] = gray;
                for y in 498..=502 {
                    for x in 498..=502 {
                        assert_eq!(rgba(&live.doc, top, x, y), expected, "preview {channel}/{foreground}");
                    }
                }
                if cached {
                    p["seed"] = json!(live.seed);
                    s.offer_live_stroke(live).unwrap();
                }
                let result = s.execute("paint.stroke", p).unwrap();
                if cached {
                    assert_eq!(result["fromLive"], true);
                }
                let after = s.active().unwrap();
                assert_eq!(after.history.past_len(), steps + 1);
                for y in 498..=502 {
                    for x in 498..=502 {
                        assert_eq!(rgba(&after.doc, top, x, y), expected, "commit {channel}/{foreground}, cached={cached}");
                    }
                }
                for (x, y) in [(0, 0), (480, 500), (520, 500), (799, 599)] {
                    assert_eq!(rgba(&after.doc, top, x, y), rgba(&before, top, x, y));
                }
                assert_eq!(after.doc.layer(top).unwrap().mask.as_ref().unwrap().surface.pixel(500, 500), vec![1.0]);
                assert_eq!(after.doc.channels[0].surface.pixel(500, 500), vec![0.0]);
                assert!(s.undo());
                assert_eq!(rgba(&s.active().unwrap().doc, top, 500, 500), rgba(&before, top, 500, 500));
            }
        }
    }
}

#[test]
fn composite_multiple_components_and_other_depths_keep_foreground_components() {
    for (depth, target) in [(8, json!("pixels")), (8, json!({"colors":[0,1]})), (16, json!({"color":0})), (32, json!({"color":0}))] {
        let (mut s, top) = fixture(depth);
        s.execute("channel.target", json!({"channel":"red"})).unwrap();
        s.execute("tools.setColors", json!({"foreground":"#00c800"})).unwrap();
        let mut p = params();
        p["target"] = target.clone();
        let live = LiveStroke::begin_with(&s, "paint.stroke", &p).unwrap();
        let expected = if depth == 8 { [0, 200, 0, 255] } else { [0, 0, 0, 255] };
        assert_eq!(rgba(&live.doc, top, 500, 500), expected, "preview depth {depth}, {target}");
        s.execute("paint.stroke", p).unwrap();
        assert_eq!(rgba(&s.active().unwrap().doc, top, 500, 500), expected, "commit depth {depth}, {target}");
    }
}

#[test]
fn explicit_single_target_preserves_existing_layer_alpha() {
    let (mut s, top) = fixture(8);
    s.edit("Synthetic partial alpha", |doc, _| {
        doc.layer_mut(top).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(480, 480, 520, 520), &[1.0, 0.0, 0.0, 0.5]);
        Ok(())
    })
    .unwrap();
    s.execute("tools.setColors", json!({"foreground":"#00c800"})).unwrap();
    let before = rgba(&s.active().unwrap().doc, top, 500, 500);
    let mut p = params();
    p["target"] = json!({"color":0});
    let live = LiveStroke::begin_with(&s, "paint.stroke", &p).unwrap();
    assert_eq!(rgba(&live.doc, top, 500, 500), [118, 0, 0, before[3]]);
    s.execute("paint.stroke", p).unwrap();
    assert_eq!(rgba(&s.active().unwrap().doc, top, 500, 500), [118, 0, 0, before[3]]);
}

#[test]
fn scripted_polygon_fill_keeps_its_existing_component_color() {
    let (mut s, top) = fixture(8);
    s.execute("channel.target", json!({"channel":"red"})).unwrap();
    s.execute("tools.setColors", json!({"foreground":"#00c800"})).unwrap();
    let mut p = params();
    p["fill"] = json!(true);
    p["points"] = json!([[490, 490], [510, 490], [510, 510], [490, 510]]);
    s.execute("paint.stroke", p).unwrap();
    let doc = &s.active().unwrap().doc;
    assert_eq!(rgba(doc, top, 500, 500), [0, 0, 0, 255], "the polygon renderer still uses the foreground's red component");
    assert_eq!(rgba(doc, top, 480, 500), [255, 0, 0, 255]);
}
