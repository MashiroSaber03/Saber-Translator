//! Quick Mask keeps its own foreground/background pair (#17490): white / black until one is
//! picked, kept across Quick Mask sessions, and leaving gives the normal pair back unchanged.

use serde_json::json;

use crate::{Session, ToolState};

const RED: [f32; 4] = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];
const BLUE: [f32; 4] = [30.0 / 255.0, 30.0 / 255.0, 200.0 / 255.0, 1.0];
const GREEN: [f32; 4] = [0.0, 200.0 / 255.0, 0.0, 1.0];

fn quick_mask(s: &mut Session, on: bool) {
    s.execute("select.editInQuickMaskMode", json!({ "on": on })).unwrap();
}

fn pair(s: &Session) -> [[f32; 4]; 2] {
    [s.tools.foreground, s.tools.background]
}

fn session_with_colors() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    s.execute("tools.setColors", json!({"foreground": RED, "background": BLUE})).unwrap();
    s
}

#[test]
fn entering_switches_to_a_white_black_pair_and_leaving_restores_the_normal_one() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    assert_eq!(pair(&s), ToolState::MASK_COLORS);
    quick_mask(&mut s, false);
    assert_eq!(pair(&s), [RED, BLUE]);
}

#[test]
fn a_colour_set_in_quick_mask_is_kept_for_the_next_quick_mask_session() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    s.execute("tools.setColors", json!({"foreground": GREEN})).unwrap();
    quick_mask(&mut s, false);
    assert_eq!(pair(&s), [RED, BLUE], "the normal pair is untouched");
    quick_mask(&mut s, true);
    assert_eq!(pair(&s), [GREEN, ToolState::MASK_COLORS[1]]);
}

#[test]
fn undoing_the_enter_step_gives_the_normal_pair_back() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active().unwrap().doc.quick_mask.is_none());
    assert_eq!(pair(&s), [RED, BLUE]);
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(pair(&s), ToolState::MASK_COLORS);
}

#[test]
fn switching_to_a_document_outside_quick_mask_shows_the_normal_pair() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    assert_eq!(pair(&s), [RED, BLUE]);
    assert!(s.set_active(0));
    assert_eq!(pair(&s), ToolState::MASK_COLORS);
}

#[test]
fn a_layer_mask_target_change_inside_quick_mask_keeps_the_pairs_apart() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    s.execute("tools.setColors", json!({"foreground": GREEN})).unwrap();
    s.tools.target_mask(true);
    assert_eq!(s.tools.foreground, GREEN, "the Quick Mask pair stays on the swatches");
    s.tools.target_mask(false);
    quick_mask(&mut s, false);
    assert_eq!(pair(&s), [RED, BLUE]);
    assert_eq!(s.tools.other_colors, ToolState::MASK_COLORS);
}

#[test]
fn default_colors_in_quick_mask_are_independent_of_the_target() {
    let mut s = session_with_colors();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("channel.new", json!({"name": "Alpha 1"})).unwrap();
    s.execute("channel.target", json!({"channel": "composite"})).unwrap();
    quick_mask(&mut s, true);
    assert_eq!(pair(&s), ToolState::MASK_COLORS, "fresh Quick Mask uses white on black");

    for channel in ["composite", "Alpha 1", "mask"] {
        s.execute("channel.target", json!({"channel": channel})).unwrap();
        assert!(s.tools.quick_mask_on);
        assert_eq!(s.tools.mask_targeted, channel == "mask");
        let outside = s.tools.outer_pair().0;
        s.execute("tools.setColors", json!({"foreground": GREEN, "background": BLUE})).unwrap();
        s.execute("tools.defaultColors", json!({})).unwrap();
        assert_eq!(pair(&s), ToolState::PIXEL_COLORS, "Quick Mask reset with {channel} targeted");
        assert_eq!(s.tools.outer_pair().0, outside, "reset leaves the saved outside pair alone");
    }
}

#[test]
fn the_stored_pair_is_the_one_outside_quick_mask() {
    let mut s = session_with_colors();
    quick_mask(&mut s, true);
    s.execute("tools.setColors", json!({"foreground": GREEN})).unwrap();
    assert_eq!(s.tools.outer_pair().0, [RED, BLUE]);
}

#[test]
fn closing_the_quick_mask_document_directly_brings_the_normal_pair_back() {
    // A close outside a command (the app closing a tab) leaves the next document's pair live, so a colour set next
    // lands in it rather than in the Quick Mask pair.
    let mut s = session_with_colors();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    quick_mask(&mut s, true);
    let active = s.active.unwrap();
    s.close(active);
    assert_eq!(pair(&s), [RED, BLUE], "the normal pair is back");
    s.execute("tools.setColors", json!({"foreground": GREEN})).unwrap();
    assert_eq!(s.tools.foreground, GREEN, "the colour set after the close is current");
}
