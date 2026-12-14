//! #17711: the document tab names the paint target after the layer — the targeted colour channel
//! ("(Top, Red/8)"), the targeted alpha channel by its own name ("(Top, Alpha 1/8)") and the Quick
//! Mask ("(Top, Quick Mask/8)"); the layer mask and the composite keep their titles.

use serde_json::json;

use crate::PhotocraftApp;

use super::tab_title_at;

/// The tab's title of a document named "oracle" with a pixel layer "Top" active, so a channel or
/// mask target still has a layer name to show.
fn app(depth: u8) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "name": "oracle", "depth": depth})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    app
}

/// The tab's title; the tab's modified mark is not part of the text.
fn title(app: &PhotocraftApp) -> String {
    tab_title_at(app, 0, 100.0)
}

/// A layer mask on "Top", targeted as the Layers panel's thumbnail click does.
fn mask_targeted(app: &mut PhotocraftApp) {
    let top = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.layerMask.revealAll", json!({"layer": top.0})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
}

#[test]
fn a_targeted_alpha_channel_is_named_after_the_layer() {
    let mut app = app(8);
    assert_eq!(title(&app), "oracle @ 100% (Top, RGB/8)");
    // A new channel is targeted as it is made, as in Photoshop.
    app.run("channel.new", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, Alpha 1/8)");
    app.run("channel.rename", json!({"channel": 0, "name": "Spot 1"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, Spot 1/8)", "the channel's own name, not a fixed one");
}

#[test]
fn a_targeted_colour_channel_is_named() {
    let mut app = app(8);
    for (channel, name) in [("red", "Red"), ("green", "Green"), ("blue", "Blue")] {
        app.run("channel.target", json!({"channel": channel})).unwrap();
        assert_eq!(title(&app), format!("oracle @ 100% (Top, {name}/8)"));
    }
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, RGB/8)", "the composite keeps the mode");
}

#[test]
fn quick_mask_names_the_layer_and_the_mask() {
    let mut app = app(8);
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, Quick Mask/8)");
    app.run("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, RGB/8)", "leaving Quick Mask brings back the mode");
}

#[test]
fn a_layer_mask_target_keeps_its_title() {
    let mut app = app(8);
    mask_targeted(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Top, Layer Mask/8)");
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, RGB/8)");
}

/// #17711 leaves the Background active unmeasured, so it keeps today's title: the mode's name
/// with no layer, whatever channel is targeted.
#[test]
fn the_background_keeps_the_mode_label() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "name": "oracle", "depth": 8})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (RGB/8)");
    app.run("channel.target", json!({"channel": "red"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (RGB/8)", "the Background's tab keeps the mode");
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.run("channel.new", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (RGB/8)", "nor does an alpha channel name it");
}

#[test]
fn the_bit_depth_follows_the_document() {
    let mut app = app(16);
    app.run("channel.new", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, Alpha 1/16)");
    app.run("channel.target", json!({"channel": "red"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Top, Red/16)");
}
