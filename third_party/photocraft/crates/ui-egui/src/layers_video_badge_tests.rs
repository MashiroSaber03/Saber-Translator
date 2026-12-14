//! A video layer's thumbnail carries the film-strip badge; a pixel layer's carries none (#20359).

use craft::layers::ui::tree::{LayerTree, ThumbBadge};
use photocraft_doc::LayerId;
use serde_json::json;

use super::PhotoLayers;
use crate::PhotocraftApp;

#[test]
fn a_video_layer_shows_the_video_badge_and_a_pixel_layer_none() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    let pixel = LayerId(app.run("layer.new.layer", json!({"name": "Plain"})).unwrap()["layer"].as_u64().unwrap());
    let video = LayerId(app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());
    let st = app.session.active().expect("open document");
    let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
    assert_eq!(tree.info(&video).thumb_badge, Some(ThumbBadge::Video));
    assert_eq!(tree.info(&pixel).thumb_badge, None);
}
