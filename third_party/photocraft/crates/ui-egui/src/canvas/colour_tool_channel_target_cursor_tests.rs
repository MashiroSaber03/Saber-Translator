//! #19627: the Background Eraser, the Magic Eraser and the Color Replacement tool show the
//! not-allowed cursor before any click over a single-channel target, as the reference application
//! does: a pixel, adjustment or fill layer's mask, an alpha channel alone and Quick Mask. The other
//! painting tools keep their cursor there, and the Magic Eraser keeps its icon (or the crosshair
//! with Caps Lock or Precise) on a layer's pixels. Driven through real egui input on the real canvas.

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

fn run(h: &mut H, id: &str, params: serde_json::Value) {
    h.state_mut().run(id, params).unwrap();
    h.state_mut().sync_views();
}

/// A red pixel layer with `tool` active.
fn pixel_layer(tool: Tool) -> H {
    pixel_layer_in(tool, None)
}

/// A red pixel layer with `tool` active, in a document converted to `mode` first (RGB when `None`).
fn pixel_layer_in(tool: Tool, mode: Option<&str>) -> H {
    let mut h = harness(tool);
    if let Some(mode) = mode {
        run(&mut h, &format!("image.mode.{mode}"), json!({}));
    }
    run(&mut h, "layer.new.layer", json!({}));
    run(&mut h, "edit.fill", json!({"color": "#ff0000"}));
    h
}

fn cursor(h: &mut H) -> Option<Cursor> {
    hover(h, 100.0, 150.0, Modifiers::NONE);
    h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone())
}

/// The reference's measured targets, each set up on a fresh red pixel layer with `tool` active.
fn targets(tool: Tool) -> Vec<(&'static str, H)> {
    targets_in(tool, None)
}

/// The same targets in a document converted to `mode` first (RGB when `None`).
fn targets_in(tool: Tool, mode: Option<&str>) -> Vec<(&'static str, H)> {
    let pixel_layer = |tool| pixel_layer_in(tool, mode);
    let mut layer_mask = pixel_layer(tool);
    run(&mut layer_mask, "layer.layerMask.revealAll", json!({}));
    layer_mask.state_mut().ui.mask_target = true;

    let mut adjustment = pixel_layer(tool);
    run(&mut adjustment, "layer.newAdjustmentLayer.levels", json!({}));
    assert!(adjustment.state().ui.mask_target, "a new adjustment layer targets its mask");

    let mut fill = pixel_layer(tool);
    run(&mut fill, "layer.newFillLayer.solidColor", json!({"color": "#336699"}));
    run(&mut fill, "channel.target", json!({"channel": "mask"}));
    assert_eq!(crate::canvas::paint_target(fill.state()), json!("mask"), "the fill layer's mask is the target");

    let mut alpha = pixel_layer(tool);
    run(&mut alpha, "channel.new", json!({"name": "Alpha", "fill": "white"}));
    run(&mut alpha, "channel.target", json!({"channel": {"alpha": 0}}));

    let mut quick_mask = pixel_layer(tool);
    run(&mut quick_mask, "select.editInQuickMaskMode", json!({}));

    vec![
        ("a pixel layer's mask", layer_mask),
        ("an adjustment layer's mask", adjustment),
        ("a fill layer's mask", fill),
        ("an alpha channel alone", alpha),
        ("Quick Mask", quick_mask),
    ]
}

fn assert_blocked(h: &mut H, what: &str) {
    assert_eq!(cursor(h), BLOCKED, "{what}");
    assert_eq!(h.output().platform_output.cursor_icon, egui::CursorIcon::NotAllowed, "{what}");
}

/// Done when 1: the Background Eraser on every measured target. The pixel layer's mask (and the
/// 32-bit composite, `background_eraser_target_cursor_tests`) stay blocked as before.
#[test]
fn the_background_eraser_is_blocked_on_every_single_channel_target() {
    for (what, mut h) in targets(Tool::BackgroundEraser) {
        assert_blocked(&mut h, what);
    }
    let mut h = pixel_layer(Tool::BackgroundEraser);
    let tip = cursor(&mut h);
    assert!(matches!(tip, Some(Cursor::Painted(_))), "pixels: the brush cursor, got {tip:?}");
}

/// Done when 2: the Magic Eraser on every measured target; on pixels its icon, and the crosshair
/// with Precise Other Cursors or Caps Lock.
#[test]
fn the_magic_eraser_is_blocked_on_every_single_channel_target_and_keeps_its_icon_on_pixels() {
    for (what, mut h) in targets(Tool::MagicEraser) {
        assert_blocked(&mut h, what);
    }
    let mut h = pixel_layer(Tool::MagicEraser);
    assert!(matches!(cursor(&mut h), Some(Cursor::Painted(PaintedCursor::Tool { .. }))), "pixels: the icon");
    let crosshair = Some(Cursor::Painted(PaintedCursor::Crosshair));
    run(&mut h, "prefs.set", json!({"path": "cursors.other", "value": "precise"}));
    assert_eq!(cursor(&mut h), crosshair, "Precise: the crosshair");
    run(&mut h, "prefs.set", json!({"path": "cursors.other", "value": "standard"}));
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(cursor(&mut h), crosshair, "Caps Lock: the crosshair");
}

/// A group's mask was not measured for the Magic Eraser: its icon, as before.
#[test]
fn the_magic_eraser_keeps_its_icon_on_a_group_mask() {
    let mut h = pixel_layer(Tool::MagicEraser);
    run(&mut h, "layer.new.group", json!({}));
    run(&mut h, "layer.layerMask.revealAll", json!({}));
    h.state_mut().ui.mask_target = true;
    assert!(matches!(cursor(&mut h), Some(Cursor::Painted(PaintedCursor::Tool { .. }))), "group mask: the icon");
}

/// Done when 3: the Color Replacement tool on a fill layer's mask too (the other targets are
/// `color_replacement_target_cursor_tests`).
#[test]
fn color_replacement_is_blocked_on_a_fill_layer_mask() {
    for (what, mut h) in targets(Tool::ColorReplacement) {
        assert_blocked(&mut h, what);
    }
}

/// Done when 4: the other painting tools keep their cursor on the same targets.
#[test]
fn the_other_painting_tools_keep_their_cursor() {
    let tools = [
        Tool::Brush,
        Tool::Pencil,
        Tool::Eraser,
        Tool::PaintBucket,
        Tool::CloneStamp,
        Tool::Blur,
        Tool::Dodge,
        Tool::Smudge,
        Tool::SpotHealing,
        Tool::MixerBrush,
    ];
    // Hovering leaves each target in place, so every tool can use the same canvas.
    for (what, mut h) in targets(Tool::Brush) {
        for tool in tools {
            let app = h.state_mut();
            app.ui.tool = tool;
            app.canvas_tools.last_response = None;
            let got = cursor(&mut h);
            assert!(got.is_some() && got != BLOCKED, "{tool:?} on {what}: {got:?}");
        }
    }
}

/// The reference was measured in RGB documents only: in a grayscale or CMYK document the new
/// targets keep the cursor they had before #19627. The Magic Eraser keeps its icon everywhere; the
/// Background Eraser stays blocked on a pixel or fill layer's mask (#18097) and keeps the tip on an
/// adjustment layer's mask, an alpha channel alone and Quick Mask.
#[test]
fn outside_rgb_the_new_targets_keep_their_old_cursor() {
    for mode in ["grayscale", "cmyk"] {
        for (what, mut h) in targets_in(Tool::MagicEraser, Some(mode)) {
            let got = cursor(&mut h);
            assert!(matches!(got, Some(Cursor::Painted(PaintedCursor::Tool { .. }))), "{mode}, Magic Eraser on {what}: the icon, got {got:?}");

            // Hover does not edit the canvas. Clear its response so the next tool must produce its own cursor.
            let target = crate::canvas::paint_target(h.state());
            let app = h.state_mut();
            app.ui.tool = Tool::BackgroundEraser;
            app.canvas_tools.last_response = None;
            if matches!(what, "a pixel layer's mask" | "a fill layer's mask") {
                assert_blocked(&mut h, &format!("{mode}, Background Eraser on {what}"));
            } else {
                let got = cursor(&mut h);
                assert!(matches!(got, Some(Cursor::Painted(_))) && got != BLOCKED, "{mode}, Background Eraser on {what}: the tip, got {got:?}");
            }
            assert_eq!(crate::canvas::paint_target(h.state()), target, "{mode}, {what}: the target stays selected");
        }
    }
}
