//! Regular alpha channels share the mask swatches while preserving their own edit target (#17565).

use photocraft_engine::{Session, ToolState};
use serde_json::json;

use crate::PhotocraftApp;

const PIXELS: [[f32; 4]; 2] = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]];
const MASK: [[f32; 4]; 2] = [[0.25, 0.25, 0.25, 1.0], [0.75, 0.75, 0.75, 1.0]];

fn pair(session: &Session) -> [[f32; 4]; 2] {
    [session.tools.foreground, session.tools.background]
}

#[test]
fn alpha_and_layer_masks_share_the_pair_but_keep_distinct_edit_targets() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app.run("tools.setColors", json!({"foreground": MASK[0], "background": MASK[1]})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.run("tools.setColors", json!({"foreground": PIXELS[0], "background": PIXELS[1]})).unwrap();
    app.run("channel.new", json!({"name": "Alpha 1"})).unwrap();
    app.run("channel.target", json!({"channel": "Alpha 1"})).unwrap();

    assert_eq!(pair(&app.session), MASK);
    assert!(!app.session.tools.mask_targeted, "Channels keeps Alpha selected rather than the layer-mask row");
    assert_eq!(app.session.active().unwrap().channel_view.target, photocraft_engine::channel_cmds::ChannelTarget::Alpha(0));
    app.run("tools.defaultColors", json!({})).unwrap();
    assert_eq!(pair(&app.session), ToolState::MASK_COLORS);
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    assert!(app.session.tools.mask_targeted);
    assert_eq!(pair(&app.session), ToolState::MASK_COLORS, "D changed the pair shared with layer masks");
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(pair(&app.session), PIXELS);
}

#[test]
fn changing_from_alpha_to_spot_or_quick_mask_keeps_the_existing_pairs() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run("tools.setColors", json!({"foreground": PIXELS[0], "background": PIXELS[1]})).unwrap();
    app.run("channel.new", json!({"name": "Alpha 1"})).unwrap();
    app.run("channel.newSpot", json!({"name": "Ink", "color": "#000000", "solidity": 0})).unwrap();
    app.run("channel.target", json!({"channel": "Alpha 1"})).unwrap();
    app.run("tools.setColors", json!({"foreground": MASK[0], "background": MASK[1]})).unwrap();
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_eq!(pair(&app.session), ToolState::MASK_COLORS, "Quick Mask opens with its own default pair");
    app.run("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(pair(&app.session), PIXELS);

    app.run("channel.target", json!({"channel": "Alpha 1"})).unwrap();
    assert_eq!(pair(&app.session), MASK);
    app.run("channel.target", json!({"channel": "Ink"})).unwrap();
    assert_eq!(pair(&app.session), PIXELS, "spot channels continue to use the pixel swatches");
    app.run("channel.target", json!({"colors": [0]})).unwrap();
    assert_eq!(pair(&app.session), PIXELS, "a color component uses the pixel swatches");
}

#[test]
fn deleting_the_targeted_alpha_channel_restores_the_pixel_pair_in_the_engine() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    session.execute("tools.setColors", json!({"foreground": PIXELS[0], "background": PIXELS[1]})).unwrap();
    session.execute("channel.new", json!({"name": "Alpha 1"})).unwrap();
    session.execute("channel.target", json!({"channel": "Alpha 1"})).unwrap();
    assert_eq!(pair(&session), ToolState::MASK_COLORS);
    session.execute("channel.delete", json!({"channel": "Alpha 1"})).unwrap();
    assert_eq!(pair(&session), PIXELS);
}
