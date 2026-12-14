//! #19629: only idle Quick Mask without a selection replaces the Move cross with a plain arrow.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor, PointerGlyph};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

fn cursor(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f32, mods: Modifiers) -> Option<Cursor> {
    hover(h, x, 100.0, mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone())
}

fn cross() -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::pointer_tool(PointerGlyph::Arrow, crate::icons::tool_icon(Tool::Move))))
}

fn arrow() -> Option<Cursor> {
    Some(Cursor::System(CursorIcon::Default))
}

/// The drag's own cursor (#18160), which Quick Mask leaves alone: the hollow arrowhead while the press moves the
/// already active layer or the selected pixels, the plain arrow for a refused press.
fn while_dragging(h: &Harness<'static, Box<PhotocraftApp>>) -> Option<Cursor> {
    if h.state().canvas_tools.mover.layer_drag().is_some() { Some(Cursor::Painted(PaintedCursor::arrow(true))) } else { arrow() }
}

fn enter(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.state_mut().run("select.editInQuickMaskMode", json!({"on":true})).unwrap();
    h.run_steps(2);
}

#[test]
fn idle_quick_mask_without_a_selection_uses_the_arrow_and_exit_restores_the_cross() {
    let mut h = harness(Tool::Move);
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
    enter(&mut h);
    let doc = &h.state().session.active().unwrap().doc;
    assert!(doc.quick_mask.is_some() && doc.quick_mask_unselected && doc.selection.is_none());
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
    h.state_mut().run("select.editInQuickMaskMode", json!({"on":false})).unwrap();
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
}

#[test]
fn a_targeted_alpha_channel_keeps_the_move_cross() {
    let mut h = harness(Tool::Move);
    h.state_mut().run("channel.new", json!({"name":"Alpha","fill":"white"})).unwrap();
    h.state_mut().run("channel.target", json!({"channel":{"alpha":0}})).unwrap();
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
}

#[test]
fn targeting_or_creating_alpha_in_quick_mask_restores_the_cross_until_composite_is_targeted() {
    use photocraft_engine::channel_cmds::ChannelTarget;

    for create_in_quick_mask in [false, true] {
        let mut h = harness(Tool::Move);
        if !create_in_quick_mask {
            h.state_mut().run("channel.new", json!({"name":"Alpha","fill":"white"})).unwrap();
        }
        enter(&mut h);
        assert_eq!(h.state().session.active().unwrap().channel_view.target, ChannelTarget::Composite);
        assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
        if create_in_quick_mask {
            h.state_mut().run("channel.new", json!({"name":"Alpha","fill":"white"})).unwrap();
        } else {
            h.state_mut().run("channel.target", json!({"channel":{"alpha":0}})).unwrap();
        }
        let st = h.state().session.active().unwrap();
        assert_eq!(st.channel_view.target, ChannelTarget::Alpha(0));
        assert!(st.doc.quick_mask.is_some() && st.doc.quick_mask_unselected && st.doc.selection.is_none());
        let mask = st.doc.quick_mask.clone();
        let channels = st.doc.channels.clone();
        assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
        assert_eq!(cursor(&mut h, 100.0, Modifiers::ALT), Some(Cursor::System(CursorIcon::Copy)));
        assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
        assert_eq!(h.state().session.active().unwrap().doc.quick_mask, mask);
        assert_eq!(h.state().session.active().unwrap().doc.channels, channels);
        h.state_mut().run("channel.target", json!({"channel":"composite"})).unwrap();
        assert_eq!(h.state().session.active().unwrap().doc.quick_mask, mask);
        assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
    }
}

#[test]
fn alpha_target_in_quick_mask_preserves_selection_copy_and_drag_cursor_priority() {
    let mut h = harness(Tool::Move);
    enter(&mut h);
    h.state_mut().run("channel.new", json!({"name":"Alpha","fill":"white"})).unwrap();
    h.state_mut().run("select.rect", json!({"x":50,"y":50,"width":100,"height":100})).unwrap();
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
    assert_eq!(cursor(&mut h, 300.0, Modifiers::NONE), cross());
    assert_eq!(cursor(&mut h, 100.0, Modifiers::ALT), Some(Cursor::System(CursorIcon::Copy)));
    cursor(&mut h, 100.0, Modifiers::NONE);
    let from = screen(&h, 100.0, 100.0);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    let to = screen(&h, 120.0, 100.0);
    h.event(egui::Event::PointerMoved(to));
    h.run_steps(2);
    assert!(h.state().canvas_tools.mover.dragging(), "real alpha-channel Move gesture owns the pointer");
    assert_eq!(h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone()), while_dragging(&h));
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

#[test]
fn quick_mask_entered_with_a_selection_keeps_the_move_cross() {
    let mut h = harness(Tool::Move);
    h.state_mut().run("select.rect", json!({"x":50,"y":50,"width":100,"height":100})).unwrap();
    enter(&mut h);
    let doc = &h.state().session.active().unwrap().doc;
    assert!(doc.quick_mask.is_some() && !doc.quick_mask_unselected && doc.selection.is_none());
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), cross());
    assert_eq!(cursor(&mut h, 300.0, Modifiers::NONE), cross());
}

#[test]
fn a_selection_created_in_quick_mask_keeps_the_existing_inside_and_outside_cursors() {
    let mut h = harness(Tool::Move);
    enter(&mut h);
    h.state_mut().run("select.rect", json!({"x":50,"y":50,"width":100,"height":100})).unwrap();
    assert!(h.state().session.active().unwrap().doc.selection.is_some());
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
    assert_eq!(cursor(&mut h, 300.0, Modifiers::NONE), cross());
}

#[test]
fn quick_mask_alt_and_drag_cursors_keep_their_existing_precedence() {
    let mut h = harness(Tool::Move);
    enter(&mut h);
    assert_eq!(cursor(&mut h, 100.0, Modifiers::ALT), Some(Cursor::System(CursorIcon::Copy)));
    assert_eq!(cursor(&mut h, 100.0, Modifiers::NONE), arrow());
    let from = screen(&h, 100.0, 100.0);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    let to = screen(&h, 120.0, 100.0);
    h.event(egui::Event::PointerMoved(to));
    h.run_steps(2);
    assert!(h.state().canvas_tools.mover.dragging(), "real Move gesture owns the pointer");
    assert_eq!(h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone()), while_dragging(&h));
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}
