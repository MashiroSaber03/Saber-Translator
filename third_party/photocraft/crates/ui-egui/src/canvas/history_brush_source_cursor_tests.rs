//! #19628: real canvas hover uses the History Brush's selected source.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor};
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

fn run(h: &mut H, id: &str, params: Value) -> Value {
    h.state_mut().run(id, params).unwrap()
}

fn source_here(h: &mut H) -> u64 {
    let result = run(h, "history.newSnapshot", json!({}));
    let id = result["snapshot"].as_u64().unwrap();
    run(h, "history.setSource", json!({"snapshot": id}));
    id
}

fn cursor(h: &mut H) -> (egui::CursorIcon, Option<Cursor>) {
    let icon = hover(h, 100.0, 150.0, Modifiers::NONE);
    let painted = h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone());
    (icon, painted)
}

fn assert_blocked(h: &mut H, target: &str) {
    assert_eq!(cursor(h), (egui::CursorIcon::NotAllowed, Some(Cursor::System(CursorIcon::NotAllowed))), "{target}");
}

fn assert_tip(h: &mut H, target: &str) {
    let (icon, painted) = cursor(h);
    assert_ne!(icon, egui::CursorIcon::NotAllowed, "{target}");
    assert!(matches!(painted, Some(Cursor::Painted(PaintedCursor::Circle { .. } | PaintedCursor::Outline { .. }))), "{target}: {painted:?}");
}

#[test]
fn history_brush_mask_cursor_follows_the_selected_source() {
    for make_layer in ["layer.new.layer", "layer.newAdjustmentLayer.levels", "layer.newFillLayer.solidColor"] {
        let mut h = harness(Tool::HistoryBrush);
        let params = if make_layer == "layer.newFillLayer.solidColor" { json!({"color": "#336699"}) } else { json!({}) };
        run(&mut h, make_layer, params);
        let before_mask = if make_layer == "layer.new.layer" {
            assert_tip(&mut h, "pixels of a layer absent from the opening source");
            run(&mut h, "edit.fill", json!({"color": "#ff0000"}));
            let snapshot = run(&mut h, "history.newSnapshot", json!({}))["snapshot"].as_u64().unwrap();
            run(&mut h, "layer.layerMask.revealAll", json!({}));
            Some(snapshot)
        } else {
            None
        };
        run(&mut h, "channel.target", json!({"channel": "mask"}));
        assert_eq!(crate::canvas::paint_target(h.state()), json!("mask"));
        assert_blocked(&mut h, make_layer);
        if let Some(snapshot) = before_mask {
            run(&mut h, "history.setSource", json!({"snapshot": snapshot}));
            assert_blocked(&mut h, "the pixel layer exists in the source, but its mask does not");
        }
        source_here(&mut h);
        assert_tip(&mut h, make_layer);
    }
}

#[test]
fn history_brush_alpha_cursor_follows_the_source_slot() {
    let mut h = harness(Tool::HistoryBrush);
    run(&mut h, "channel.new", json!({"name": "First", "fill": "white"}));
    run(&mut h, "channel.target", json!({"channel": {"alpha": 0}}));
    assert_eq!(crate::canvas::paint_target(h.state()), json!({"channel": 0}));
    assert_blocked(&mut h, "no alpha in the opening source");
    source_here(&mut h);
    assert_tip(&mut h, "source with the selected alpha");

    run(&mut h, "channel.new", json!({"name": "Later", "fill": "black"}));
    run(&mut h, "channel.move", json!({"channel": "Later", "to": 0}));
    run(&mut h, "channel.target", json!({"channel": {"alpha": 0}}));
    assert_tip(&mut h, "the reordered first slot still exists in the source");
    run(&mut h, "channel.target", json!({"channel": {"alpha": 1}}));
    assert_blocked(&mut h, "the second slot does not exist in the source, even when its channel name does");
}

#[test]
fn history_brush_quick_mask_cursor_follows_the_enter_quick_mask_source() {
    let mut h = harness(Tool::HistoryBrush);
    run(&mut h, "select.editInQuickMaskMode", json!({"on": true}));
    assert_eq!(crate::canvas::paint_target(h.state()), json!("quickMask"));
    assert_blocked(&mut h, "opening source predates Quick Mask");
    let row = h.state().session.active().unwrap().history.past_len();
    run(&mut h, "history.setSource", json!({"state": row}));
    assert_tip(&mut h, "the Enter Quick Mask state has Quick Mask");
}

#[test]
fn other_history_brush_modes_group_masks_and_other_tools_keep_the_tip() {
    let mut h = harness(Tool::HistoryBrush);
    run(&mut h, "layer.new.group", json!({}));
    run(&mut h, "layer.layerMask.revealAll", json!({}));
    run(&mut h, "channel.target", json!({"channel": "mask"}));
    assert_tip(&mut h, "a group mask");

    h.state_mut().ui.tool = Tool::Brush;
    run(&mut h, "select.editInQuickMaskMode", json!({"on": true}));
    assert_tip(&mut h, "the Brush tool on Quick Mask");

    for mode in ["cmyk", "lab", "indexedColor", "bits16", "bits32"] {
        let mut h = harness(Tool::HistoryBrush);
        run(&mut h, &format!("image.mode.{mode}"), json!({}));
        source_here(&mut h);
        run(&mut h, "select.editInQuickMaskMode", json!({"on": true}));
        assert_tip(&mut h, mode);
    }
}
