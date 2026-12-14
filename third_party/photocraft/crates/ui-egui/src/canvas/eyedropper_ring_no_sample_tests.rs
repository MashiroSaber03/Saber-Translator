//! #17715: where nothing can be sampled (a pixel that is clear on the sampled layer, the pasteboard) the sampling ring
//! stays and follows the pointer, with the previous colour, and the foreground does not change.

use super::ring_drawn_tests::{BLUE, GREEN, RED, app, ring_parts, ring_shown, ring_with};
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;
use craft::color_ui::ui::SampleSource;

const NONE: egui::Modifiers = egui::Modifiers::NONE;

#[test]
fn a_clear_pixel_of_the_current_layer_keeps_the_ring_in_the_previous_colour() {
    // The green layer is active: its left half is clear, the red under it belongs to another layer.
    let mut app = app(Tool::Eyedropper);
    app.ui.tool_options.eyedropper.source = SampleSource::Current;
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, NONE);
    let at = testing::to_screen(&app, [100.0, 100.0]);
    let parts = ring_parts(&mut app, at);
    assert!(parts.iter().any(|p| p.colors.contains(&BLUE)), "the ring stays, in the previous colour: {parts:?}");
    assert!(parts.iter().all(|p| !p.colors.contains(&RED)), "the other layer's red is not sampled: {parts:?}");
    assert_eq!(app.session.tools.foreground, [0.0, 0.0, 1.0, 1.0], "the foreground stays");

    tool_event(&mut app, ToolEvent::Move { x: 300.0, y: 100.0, pressure: 1.0 }, NONE);
    let green = testing::to_screen(&app, [300.0, 100.0]);
    assert!(ring_with(&mut app, green, GREEN), "a sampleable pixel shows its colour again");

    tool_event(&mut app, ToolEvent::Move { x: 120.0, y: 140.0, pressure: 1.0 }, NONE);
    let back = testing::to_screen(&app, [120.0, 140.0]);
    assert!(ring_shown(&mut app, back), "back over the clear pixels the ring stays and follows the pointer");
    tool_event(&mut app, ToolEvent::Up { x: 120.0, y: 140.0 }, NONE);
    assert_eq!(app.session.tools.foreground, [0.0, 1.0, 0.0, 1.0], "the green pick stays");
}

#[test]
fn the_ring_stays_over_the_pasteboard() {
    let mut app = app(Tool::Eyedropper);
    // Zoomed out, so the pasteboard surrounds the canvas.
    testing::shown(&mut app);
    app.ui.views[0].zoom *= 0.5;
    app.ui.views[0].clear_pending();
    testing::shown(&mut app);
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, NONE);
    tool_event(&mut app, ToolEvent::Move { x: -40.0, y: 150.0, pressure: 1.0 }, NONE);
    let off = testing::to_screen(&app, [-40.0, 150.0]);
    assert!(ring_shown(&mut app, off), "the ring follows the pointer onto the pasteboard");
    tool_event(&mut app, ToolEvent::Up { x: -40.0, y: 150.0 }, NONE);
    let canvas = app.ui.theme.tokens().canvas;
    let [r, g, b, _] = app.session.tools.foreground;
    assert_eq!([r, g, b].map(|v| (v * 255.0).round() as u8), [canvas.r(), canvas.g(), canvas.b()], "the pasteboard picks its colour as drawn (#11755)");
}
