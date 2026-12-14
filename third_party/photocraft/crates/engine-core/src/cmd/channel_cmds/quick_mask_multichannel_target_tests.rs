//! Leaving Quick Mask in a Multichannel document targets the ink channel targeted before it
//! (#19853).

use serde_json::json;

use super::ChannelTarget;
use crate::Session;
use crate::channel_cmds::ChannelView;

fn multichannel() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    s
}

fn view(s: &Session) -> ChannelView {
    s.active().unwrap().channel_view.clone()
}

fn quick_mask_round_trip(s: &mut Session) {
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
}

#[test]
fn a_targeted_ink_is_targeted_again_after_quick_mask() {
    for ink in ["Cyan", "Magenta", "Yellow"] {
        let mut s = multichannel();
        s.execute("channel.target", json!({"channel": ink})).unwrap();
        let before = view(&s);
        assert!(matches!(before.target, ChannelTarget::Alpha(_)), "{ink} is an ink row");
        quick_mask_round_trip(&mut s);
        let after = view(&s);
        assert_eq!(after.target, before.target, "{ink}");
        assert_eq!(after.alpha_visible, before.alpha_visible, "{ink}: eyes unchanged");
    }
}

#[test]
fn an_ink_with_its_eye_off_keeps_the_others_eyes_and_the_target() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Yellow"})).unwrap();
    for (ink, on) in [("Cyan", true), ("Magenta", false), ("Yellow", true)] {
        s.execute("channel.setVisible", json!({"channel": ink, "visible": on})).unwrap();
    }
    let before = view(&s);
    quick_mask_round_trip(&mut s);
    let after = view(&s);
    assert_eq!((after.target, &after.alpha_visible), (before.target, &before.alpha_visible));
}

#[test]
fn undoing_the_exit_targets_the_quick_mask_again() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Cyan"})).unwrap();
    let ink = view(&s).target;
    quick_mask_round_trip(&mut s);
    assert!(s.undo());
    assert!(s.active().unwrap().doc.quick_mask.is_some());
    assert_eq!(view(&s).target, ChannelTarget::Composite, "painting goes to the Quick Mask");
    s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(view(&s).target, ink);
}

#[test]
fn an_rgb_document_still_targets_the_composite_after_quick_mask() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4})).unwrap();
    s.execute("channel.target", json!({"channel": "red"})).unwrap();
    assert_ne!(view(&s).target, ChannelTarget::Composite);
    quick_mask_round_trip(&mut s);
    assert_eq!(view(&s).target, ChannelTarget::Composite);
}

fn targeted_name(s: &Session) -> Option<String> {
    let st = s.active().unwrap();
    match st.channel_view.target {
        ChannelTarget::Alpha(i) => Some(st.doc.channels[i].name.clone()),
        _ => None,
    }
}

#[test]
fn deleting_or_moving_inks_in_quick_mask_keeps_the_saved_ink() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Magenta"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("channel.delete", json!({"channel": "Cyan"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(targeted_name(&s).as_deref(), Some("Magenta"), "after a delete");

    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Cyan"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("channel.move", json!({"channel": "Cyan", "to": 2})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(targeted_name(&s).as_deref(), Some("Cyan"), "after a move");
}

#[test]
fn deleting_the_saved_ink_in_quick_mask_leaves_the_composite() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Magenta"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("channel.delete", json!({"channel": "Magenta"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert_eq!(view(&s).target, ChannelTarget::Composite);
}

#[test]
fn undoing_the_enter_targets_the_ink_again() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Magenta"})).unwrap();
    let ink = view(&s).target;
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert!(s.undo());
    assert!(s.active().unwrap().doc.quick_mask.is_none());
    assert_eq!(view(&s).target, ink);
    assert_eq!(view(&s).before_quick_mask, None);
}

#[test]
fn undoing_or_redoing_a_delete_or_move_in_quick_mask_keeps_the_saved_ink() {
    for (cmd, params) in [("channel.delete", json!({"channel": "Cyan"})), ("channel.move", json!({"channel": "Magenta", "to": 2}))] {
        for redo in [false, true] {
            let mut s = multichannel();
            s.execute("channel.target", json!({"channel": "Magenta"})).unwrap();
            s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
            s.execute(cmd, params.clone()).unwrap();
            assert!(s.undo());
            if redo {
                assert!(s.redo());
            }
            s.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
            assert_eq!(targeted_name(&s).as_deref(), Some("Magenta"), "{cmd}, redo: {redo}");
        }
    }
}

#[test]
fn redoing_the_exit_targets_the_ink_again() {
    let mut s = multichannel();
    s.execute("channel.target", json!({"channel": "Cyan"})).unwrap();
    let ink = view(&s).target;
    quick_mask_round_trip(&mut s);
    assert!(s.undo());
    assert!(s.redo());
    assert!(s.active().unwrap().doc.quick_mask.is_none());
    assert_eq!(view(&s).target, ink);
}
