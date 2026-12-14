//! #17673: Triangle and Golden Spiral share one orientation counter. Shift+O on a pending crop counts it on, O to
//! another overlay keeps it, and so do Escape, a tool switch and a restart, as in the reference application.

use craft::behavior::geometry::crop::{CropGuide, GuideShow};
use egui::{Key, Modifiers};
use photocraft_doc::{Color, ColorMode, Document, SampleType, Size};

use super::testing::{ToolEvent, frame, key, tool_event};
use crate::state::Tool;
use crate::{PhotocraftApp, crop_ui};

const NONE: Modifiers = Modifiers::NONE;

/// A 200 x 100 document with the Crop tool picked on the Triangle overlay, counter at 0.
fn app() -> Box<PhotocraftApp> {
    let doc = Document::with_background("crop", Size::new(200, 100), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    let mut s = photocraft_engine::Session::new();
    s.add_document(doc, None);
    let mut app = PhotocraftApp::new(s, crate::Services::default());
    app.sync_views();
    app.ui.tool = Tool::Crop;
    app.ui.extras.snap = false;
    app.ui.extras.rulers = false;
    app.ui.view.show.smart_guides = false;
    app.ui.tool_options.crop.guide = CropGuide::Triangle;
    app.ui.tool_options.crop.guide_show = GuideShow::Always;
    frame(&mut app);
    app
}

/// Pulls the default frame's bottom right handle in, so the crop keys belong to the crop.
fn pend_a_frame(app: &mut PhotocraftApp) {
    // The handles take presses from the pass that drew them, with the pointer over the handle first.
    frame(app);
    tool_event(app, ToolEvent::Move { x: 200.0, y: 100.0, pressure: 1.0 }, NONE);
    tool_event(app, ToolEvent::Down { x: 200.0, y: 100.0, pressure: 1.0 }, NONE);
    tool_event(app, ToolEvent::Move { x: 150.0, y: 80.0, pressure: 1.0 }, NONE);
    tool_event(app, ToolEvent::Move { x: 100.0, y: 70.0, pressure: 1.0 }, NONE);
    tool_event(app, ToolEvent::Up { x: 100.0, y: 70.0 }, NONE);
    assert!(crop_ui::pending(app), "the handle drag leaves a pending frame");
}

fn counter(app: &PhotocraftApp) -> u8 {
    app.ui.tool_options.crop.guide_orientation
}

#[test]
fn shift_o_counts_on_and_o_to_the_spiral_keeps_the_counter() {
    let mut app = app();
    pend_a_frame(&mut app);
    let mut seen = vec![counter(&app)];
    for _ in 0..4 {
        key(&mut app, Key::O, Modifiers::SHIFT);
        seen.push(counter(&app));
    }
    assert!(seen.windows(2).all(|w| w[1] == w[0] + 1), "Shift+O on the Triangle counts on, past its two forms: {seen:?}");
    let at = counter(&app);
    // O: Golden Ratio, then Golden Spiral, the counter unchanged.
    for _ in 0..2 {
        key(&mut app, Key::O, NONE);
        assert_eq!(counter(&app), at, "O to {:?} keeps the counter", app.ui.tool_options.crop.guide);
    }
    assert_eq!(app.ui.tool_options.crop.guide, CropGuide::GoldenSpiral);
    // Shift+O goes on from there on the spiral.
    key(&mut app, Key::O, Modifiers::SHIFT);
    assert_eq!(counter(&app), at + 1, "Shift+O on the spiral counts on from the shared value");
}

#[test]
fn escape_a_tool_switch_and_a_restart_keep_the_counter_and_symmetric_overlays_ignore_shift_o() {
    let mut app = app();
    pend_a_frame(&mut app);
    for _ in 0..5 {
        key(&mut app, Key::O, Modifiers::SHIFT);
    }
    let at = counter(&app);
    assert!(at >= CropGuide::Triangle.orientations(), "the counter runs past the Triangle's two: {at}");
    key(&mut app, Key::Escape, NONE);
    assert!(!crop_ui::pending(&app), "Escape cancels the crop");
    assert_eq!(counter(&app), at, "Escape keeps the counter");
    crate::tool_memory::select(&mut app, Tool::Brush);
    frame(&mut app);
    crate::tool_memory::select(&mut app, Tool::Crop);
    frame(&mut app);
    assert_eq!(counter(&app), at, "a tool switch keeps the counter");

    // The symmetric overlays leave Shift+O alone.
    pend_a_frame(&mut app);
    for guide in [CropGuide::Thirds, CropGuide::Grid, CropGuide::Diagonal, CropGuide::GoldenRatio] {
        app.ui.tool_options.crop.guide = guide;
        key(&mut app, Key::O, Modifiers::SHIFT);
        assert_eq!(counter(&app), at, "Shift+O on {guide:?} does nothing");
    }

    // A restart on the Triangle brings back a counter past the Triangle's two.
    app.ui.tool_options.crop.guide = CropGuide::Triangle;
    let ctx = app.ctx().clone();
    crate::tool_memory::persist(&mut app, &ctx);
    let mut restored = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let saved = app.session.prefs().tool_options.clone();
    restored.session.prefs.edit(|p| p.tool_options = saved);
    crate::tool_memory::restore(&mut restored);
    assert_eq!((restored.ui.tool_options.crop.guide, counter(&restored)), (CropGuide::Triangle, at), "a restart keeps the counter");
}
