//! #17716: the sampling ring's look as measured in the reference application: a see-through centre, the colour band,
//! and outside it a flat neutral grey band of the same width, with no outline circles; a fixed screen size whatever
//! the zoom or Sample Size; centred one pixel up and left of the hotspot pixel.

use craft::color_ui::ui::SampleSize;
use egui::{Color32, Rect};

use super::ring_drawn_tests::{Part, RED, app, ring_parts};
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;

const GREY: Color32 = Color32::from_gray(127);

/// The ring parts while the button is held at document point (180, 140), with the view at `zoom` times its fitted
/// zoom, and the pointer on screen.
fn held_ring(app: &mut PhotocraftApp, zoom: f32) -> (Vec<Part>, egui::Pos2) {
    testing::shown(app);
    app.ui.views[0].zoom *= zoom;
    app.ui.views[0].clear_pending();
    testing::shown(app);
    tool_event(app, ToolEvent::Down { x: 180.0, y: 140.0, pressure: 1.0 }, egui::Modifiers::NONE);
    let at = testing::to_screen(app, [180.0, 140.0]);
    (ring_parts(app, at), at)
}

fn bounds_of(parts: &[Part], color: Color32) -> Option<Rect> {
    parts.iter().filter(|p| p.colors.contains(&color)).map(|p| p.bounds).reduce(|a, b| a.union(b))
}

#[test]
fn the_outer_band_is_flat_grey_outside_the_colour_band_with_no_outline_circles() {
    let mut app = app(Tool::Eyedropper);
    let (parts, at) = held_ring(&mut app, 1.0);
    let grey = bounds_of(&parts, GREY).unwrap_or_else(|| panic!("a flat grey 127 band: {parts:?}"));
    let band = bounds_of(&parts, RED).expect("the colour band");
    assert!(grey.width() > band.width() && grey.contains_rect(band), "the grey band lies outside the colour band");
    assert!(parts.iter().all(|p| !p.stroke), "no outline circles: {parts:?}");
    let centre = grey.center();
    assert!(centre.x < at.x && centre.y < at.y, "the centre sits up and left of the hotspot: {centre:?} vs {at:?}");
    assert!(at.x - centre.x <= 1.0 && at.y - centre.y <= 1.0, "by at most a pixel: {centre:?} vs {at:?}");
}

#[test]
fn zoom_and_sample_size_leave_the_ring_size_alone() {
    let mut fitted = app(Tool::Eyedropper);
    let (parts, _) = held_ring(&mut fitted, 1.0);
    let size = bounds_of(&parts, GREY).expect("the grey band").size();
    for (zoom, sample) in [(4.0, SampleSize::Point), (0.5, SampleSize::Point), (1.0, SampleSize::Avg101)] {
        let mut app = app(Tool::Eyedropper);
        app.ui.tool_options.eyedropper.size = sample;
        let (parts, _) = held_ring(&mut app, zoom);
        let other = bounds_of(&parts, GREY).expect("the grey band").size();
        assert!((other - size).length() < 0.5, "zoom x{zoom}, {sample:?}: {other:?} vs {size:?}");
    }
}
