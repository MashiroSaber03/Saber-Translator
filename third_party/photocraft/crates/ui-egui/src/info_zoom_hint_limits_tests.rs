//! At the greatest and the document's least zoom, the Info panel's Zoom hint for a click that cannot zoom further is
//! the general line (#17964).

use craft::behavior::{canvas::ZoomScheme, kurbo::Size};
use egui::Modifiers;

use super::info_zoom_tool_hint_tests::{AppHarness, OUTSIDE, ZOOM_IN, ZOOM_OUT, harness, modifiers, move_pointer, shown, space};
use crate::canvas::testing::to_screen;

/// The view at `zoom`, the pointer over the image's centre.
fn zoom_to(h: &mut AppHarness, zoom: f64) {
    let view = &mut h.state_mut().ui.views[0];
    view.zoom = zoom as f32;
    view.center = [200.0, 150.0];
    view.clear_pending();
    h.run_steps(4);
    let centre = to_screen(h.state(), [200.0, 150.0]);
    move_pointer(h, centre);
}

fn mode(h: &mut AppHarness, zoom_in: bool) {
    h.state_mut().ui.tool_options.zoom_in = zoom_in;
    h.run_steps(4);
}

fn command() -> Modifiers {
    Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::default() }
}

#[test]
fn at_the_greatest_zoom_the_zoom_in_lines_give_way_to_the_general_line() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    zoom_to(&mut h, ZoomScheme::PHOTOSHOP.max_device());

    assert!(shown(&h, OUTSIDE), "Zoom In mode, no key");
    space(&mut h, true, command());
    assert!(shown(&h, OUTSIDE), "Ctrl+Space zooms in");
    space(&mut h, false, command());
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, "Zoom out"), "Alt in Zoom In mode can still zoom out");
    modifiers(&mut h, Modifiers::NONE);

    mode(&mut h, false);
    assert!(shown(&h, ZOOM_OUT), "Zoom Out mode keeps its line");
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, OUTSIDE), "Alt in Zoom Out mode zooms in");
    assert!(!shown(&h, "Zoom in"));
    modifiers(&mut h, Modifiers::NONE);

    // One step below the limit the zoom-in lines are back.
    mode(&mut h, true);
    zoom_to(&mut h, 64.0);
    assert!(shown(&h, ZOOM_IN));
    // A hair below the limit a click still reaches it.
    zoom_to(&mut h, 127.995);
    assert!(shown(&h, ZOOM_IN), "a zoom just below the greatest can still step to it");
}

#[test]
fn at_the_least_zoom_the_zoom_out_lines_give_way_to_the_general_line() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    // The test document is 400 x 300.
    zoom_to(&mut h, ZoomScheme::PHOTOSHOP.min(Size::new(400.0, 300.0)));

    assert!(shown(&h, ZOOM_IN), "Zoom In mode can still zoom in");
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, OUTSIDE), "Alt in Zoom In mode zooms out");
    space(&mut h, true, Modifiers::ALT);
    assert!(shown(&h, OUTSIDE), "Alt+Space zooms out");
    space(&mut h, false, Modifiers::ALT);
    modifiers(&mut h, Modifiers::NONE);

    mode(&mut h, false);
    assert!(shown(&h, OUTSIDE), "Zoom Out mode, no key");
    assert!(!shown(&h, ZOOM_OUT));
    modifiers(&mut h, Modifiers::ALT);
    assert!(shown(&h, "Zoom in"), "Alt in Zoom Out mode can still zoom in");
    modifiers(&mut h, Modifiers::NONE);
}
