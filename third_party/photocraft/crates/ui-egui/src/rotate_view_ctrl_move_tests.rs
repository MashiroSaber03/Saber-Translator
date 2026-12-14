//! #19014 through native pointer events in the canvas harness.

use craft::behavior::PointerGlyph;

use super::*;

fn rotation(h: &Harness<'static, Box<PhotocraftApp>>) -> f64 {
    testing::view(h.state()).unwrap().rotation
}

fn cursor(h: &Harness<'static, Box<PhotocraftApp>>) -> Option<Cursor> {
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

#[test]
fn command_drag_uses_move_marquee_and_returns_to_rotate_view() {
    let mut h = harness(Tool::RotateView);
    let first = with_layer(&mut h);
    let second = with_layer(&mut h);
    h.state_mut().run("layer.translate", json!({"dx": 80, "dy": 0})).unwrap();
    let bounds_before = [bounds(&h, first), bounds(&h, second)];
    let history_before = h.state().session.active().unwrap().history.past_len();
    let angle_before = rotation(&h);
    let start = screen(&h, -15.0, 80.0);
    let end = screen(&h, 240.0, 170.0);
    h.event(Event::PointerMoved(start));
    h.run_steps(2);
    let rotate_cursor = cursor(&h);
    // Rotate View's own cursor (storytold/craft-libs#4699, #18743).
    assert_eq!(rotate_cursor, Some(Cursor::Painted(PaintedCursor::RotateView)));

    hold_mods(&mut h, Modifiers::COMMAND);
    let move_cursor = PaintedCursor::pointer_tool(PointerGlyph::Arrow, crate::icons::tool_icon(Tool::Move));
    assert_eq!(cursor(&h), Some(Cursor::Painted(move_cursor)));
    button(&mut h, start, true, Modifiers::COMMAND);
    // Releasing Command before the pointer must leave the drag with the Move tool until release.
    hold_mods(&mut h, Modifiers::NONE);
    h.event(Event::PointerMoved(end));
    h.run_steps(2);
    button(&mut h, end, false, Modifiers::NONE);
    h.run_steps(2);

    let st = h.state().session.active().unwrap();
    assert_eq!(st.selected_layers().len(), 2);
    assert!(st.selected_layers().contains(&first) && st.selected_layers().contains(&second));
    assert_eq!(st.history.past_len(), history_before);
    assert_eq!([bounds(&h, first), bounds(&h, second)], bounds_before);
    assert_eq!(rotation(&h), angle_before);
    assert_eq!(h.state().ui.tool, Tool::RotateView);
    assert_eq!(cursor(&h), rotate_cursor);
}

#[test]
fn command_click_keeps_the_selected_layer() {
    let mut h = harness(Tool::RotateView);
    let first = with_layer(&mut h);
    let second = with_layer(&mut h);
    h.state_mut().run("layer.translate", json!({"dx": 80, "dy": 0})).unwrap();
    assert_ne!(first, second);

    hold_mods(&mut h, Modifiers::COMMAND);
    click(&mut h, 130.0, 130.0, Modifiers::COMMAND);
    assert_eq!(h.state().session.active().unwrap().selected_layers(), [second]);
}

#[test]
fn plain_shift_alt_and_command_alt_drags_keep_rotating() {
    for mods in [Modifiers::NONE, Modifiers::SHIFT, Modifiers::ALT, Modifiers::COMMAND | Modifiers::ALT] {
        let mut h = harness(Tool::RotateView);
        let angle_before = rotation(&h);
        let start = screen(&h, 130.0, 120.0);
        let end = screen(&h, 250.0, 90.0);
        hold_mods(&mut h, mods);
        h.event(Event::PointerMoved(start));
        h.run_steps(1);
        button(&mut h, start, true, mods);
        h.event(Event::PointerMoved(end));
        h.run_steps(2);
        button(&mut h, end, false, mods);
        assert_ne!(rotation(&h), angle_before, "{mods:?} drag should rotate");
    }
}
