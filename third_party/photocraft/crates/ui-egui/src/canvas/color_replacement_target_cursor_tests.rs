//! #17784: the Color Replacement tool shows the not-allowed cursor before any click over a target it
//! refuses (a pixel or adjustment layer's mask, an alpha channel, the Quick Mask, one colour channel
//! alone, a smart object). The composite and a vector-mask-only layer keep the tip, and the cases the
//! reference was not measured in keep it too. Driven through real egui input on the real canvas.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor};
use craft::ui::runtime::windows::WindowHost;
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const BLOCKED: Option<Cursor> = Some(Cursor::System(CursorIcon::NotAllowed));

/// A red pixel layer with the Color Replacement tool active.
fn pixel_layer() -> H {
    let mut h = harness(Tool::ColorReplacement);
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    h
}

fn run(h: &mut H, id: &str, params: serde_json::Value) {
    h.state_mut().run(id, params).unwrap();
    h.state_mut().sync_views();
}

fn cursor(h: &mut H) -> Option<Cursor> {
    hover(h, 100.0, 150.0, Modifiers::NONE);
    h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone())
}

fn is_tip(cursor: &Option<Cursor>) -> bool {
    matches!(cursor, Some(Cursor::Painted(PaintedCursor::Circle { .. } | PaintedCursor::Outline { .. })))
}

/// The pixel layer with a Reveal All mask, the mask targeted.
fn masked() -> H {
    let mut h = pixel_layer();
    run(&mut h, "layer.layerMask.revealAll", json!({}));
    h.state_mut().ui.mask_target = true;
    h
}

fn assert_blocked(h: &mut H, what: &str) {
    assert_eq!(cursor(h), BLOCKED, "{what}");
    assert_eq!(h.output().platform_output.cursor_icon, egui::CursorIcon::NotAllowed, "{what}");
}

#[test]
fn a_pixel_layer_mask_and_an_adjustment_layer_mask() {
    let mut h = masked();
    assert_blocked(&mut h, "pixel layer mask");
    // Back on the layer's composite the tip returns.
    h.state_mut().ui.mask_target = false;
    assert!(is_tip(&cursor(&mut h)), "composite");

    let mut h = pixel_layer();
    run(&mut h, "layer.newAdjustmentLayer.levels", json!({}));
    assert!(h.state().ui.mask_target, "a new adjustment layer targets its mask");
    assert_blocked(&mut h, "adjustment layer mask");
}

#[test]
fn an_alpha_channel_and_the_quick_mask() {
    let mut h = pixel_layer();
    run(&mut h, "channel.new", json!({"name": "Alpha", "fill": "white"}));
    run(&mut h, "channel.target", json!({"channel": {"alpha": 0}}));
    assert_blocked(&mut h, "alpha channel");

    let mut h = pixel_layer();
    run(&mut h, "select.editInQuickMaskMode", json!({}));
    assert_blocked(&mut h, "Quick Mask");
}

#[test]
fn one_colour_channel_alone_but_not_two() {
    let mut h = pixel_layer();
    run(&mut h, "channel.target", json!({"channel": "red"}));
    assert_blocked(&mut h, "Red alone");
    // Two colour channels were not measured: the tip as before.
    run(&mut h, "channel.target", json!({"channel": "green", "extend": true}));
    assert!(is_tip(&cursor(&mut h)), "Red and Green");
}

#[test]
fn a_smart_object() {
    let mut h = pixel_layer();
    run(&mut h, "layer.smartObjects.convertToSmartObject", json!({}));
    assert_blocked(&mut h, "smart object");
}

#[test]
fn the_composite_and_a_vector_mask_only_layer_keep_the_tip_and_caps_lock_the_crosshair() {
    let mut h = pixel_layer();
    let tip = cursor(&mut h);
    assert!(is_tip(&tip), "composite: the tip, got {tip:?}");
    run(&mut h, "layer.vectorMask.revealAll", json!({}));
    assert_eq!(cursor(&mut h), tip, "vector-mask-only layer");
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(cursor(&mut h), Some(Cursor::Painted(PaintedCursor::PreciseCrosshair)), "Caps Lock");
}

/// A group's mask, a disabled mask and a hidden or locked layer's mask were not measured.
#[test]
fn unmeasured_masks_keep_the_tip() {
    let mut h = pixel_layer();
    run(&mut h, "layer.new.group", json!({}));
    run(&mut h, "layer.layerMask.revealAll", json!({}));
    h.state_mut().ui.mask_target = true;
    assert!(is_tip(&cursor(&mut h)), "group mask");

    let mut h = masked();
    run(&mut h, "layer.layerMask.enabled", json!({"enabled": false}));
    h.state_mut().ui.mask_target = true;
    assert!(is_tip(&cursor(&mut h)), "disabled mask");

    let mut h = masked();
    run(&mut h, "layer.setProps", json!({"visible": false}));
    h.state_mut().ui.mask_target = true;
    assert!(is_tip(&cursor(&mut h)), "hidden layer's mask");

    let mut h = masked();
    run(&mut h, "layer.lockLayers", json!({"all": true}));
    h.state_mut().ui.mask_target = true;
    assert!(is_tip(&cursor(&mut h)), "locked layer's mask");
}
