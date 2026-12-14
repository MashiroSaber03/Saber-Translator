//! #17566: the Pencil writes the RGB8 foreground's luma into one selected color component.

use photocraft_doc::Document;
use serde_json::json;

use super::LiveStroke;
use crate::Session;

fn session(depth: u32, fill: &str, foreground: &str, channels: &[&str]) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32, "depth": depth, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": fill})).unwrap();
    s.execute("tools.setColors", json!({"foreground": foreground})).unwrap();
    for (index, channel) in channels.iter().enumerate() {
        s.execute("channel.target", json!({"channel": channel, "extend": index != 0})).unwrap();
    }
    s
}

fn center_pixel(s: &Session, doc: &Document) -> [u8; 3] {
    let layer = s.active().unwrap().active_layer.unwrap();
    let [r, g, b, _] = doc.layer(layer).unwrap().surface().unwrap().rgba(12, 12);
    [r, g, b].map(|sample| (sample * 255.0).round() as u8)
}

fn pencil(mut s: Session) -> [u8; 3] {
    let params = json!({"points": [[12, 12]], "size": 3});
    let live = LiveStroke::begin_with(&s, "paint.pencil", &params).unwrap();
    let preview = center_pixel(&s, &live.doc);
    s.execute("paint.pencil", params).unwrap();
    let committed = center_pixel(&s, &s.active().unwrap().doc);
    assert_eq!(preview, committed, "live and committed pixels");
    committed
}

#[test]
fn single_rgb8_component_gets_gray_and_keeps_the_other_components() {
    assert_eq!(pencil(session(8, "#ffffff", "#dc1e1e", &["green"])), [255, 87, 255]);
    assert_eq!(pencil(session(8, "#dc1e1e", "#000000", &["red"])), [0, 30, 30]);
    assert_eq!(pencil(session(8, "#ffffff", "#000000", &["blue"])), [255, 255, 0]);
    assert_eq!(pencil(session(8, "#000000", "#ffffff", &["green"])), [0, 255, 0]);
}

#[test]
fn multiple_components_and_the_composite_keep_the_original_foreground_components() {
    assert_eq!(pencil(session(8, "#ffffff", "#dc1e1e", &["red", "green"])), [220, 30, 255]);
    assert_eq!(pencil(session(8, "#dc1e1e", "#000000", &["red", "green"])), [0, 0, 30]);
    assert_eq!(pencil(session(8, "#ffffff", "#dc1e1e", &[])), [220, 30, 30]);
    assert_eq!(pencil(session(16, "#ffffff", "#dc1e1e", &["green"])), [255, 30, 255]);
}
