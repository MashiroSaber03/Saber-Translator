//! #17672 (EPIC-CROP #10866): the Golden Spiral has eight orientations, as in the reference
//! application. `ui.set cropOverlayOrientation` takes 0 to 7, Shift+O on a pending crop steps
//! through all eight and wraps, saved settings keep them, and the Triangle reads the shared counter modulo its two.

use craft::behavior::geometry::crop::CropGuide;
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{control, key};
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A 32 × 32 document with the Crop tool picked (Classic Mode, so the view stays put).
fn crop_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.shield.classic_mode = true;
    app.ui.extras.snap = false;
    app
}

/// Draws a crop frame from (4, 4) to (28, 28): a pending crop, which Shift+O needs.
fn draw_crop(app: &mut PhotocraftApp) {
    tool_event(app, ToolEvent::Down { x: 4.0, y: 4.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 16.0, y: 16.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 28.0, y: 28.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 28.0, y: 28.0 }, Modifiers::NONE);
    assert!(crate::crop_ui::pending(app), "the drag draws a pending frame");
}

#[test]
fn ui_set_takes_each_golden_spiral_orientation() {
    let mut app = crop_app();
    for o in 0..8u64 {
        let r = control(&mut app, "ui.set", json!({"cropOverlay": "goldenSpiral", "cropOverlayOrientation": o}));
        assert_eq!(r["ok"], true, "orientation {o}: {r}");
        let seen = control(&mut app, "ui.inspect", json!({}));
        assert_eq!(seen["result"]["toolOptions"]["crop"]["guideOrientation"].as_u64(), Some(o));
    }
    // Past the last orientation is refused and changes nothing.
    let r = control(&mut app, "ui.set", json!({"cropOverlayOrientation": 8}));
    assert_eq!(r["ok"], false, "{r}");
    assert_eq!(app.ui.tool_options.crop.guide_orientation, 7);
}

#[test]
fn shift_o_steps_the_spiral_through_eight_orientations_and_the_triangle_counts_on() {
    let mut app = crop_app();
    draw_crop(&mut app);
    app.ui.tool_options.crop.guide = CropGuide::GoldenSpiral;
    app.ui.tool_options.crop.guide_orientation = 0;
    let mut seen = Vec::new();
    for _ in 0..8 {
        key(&mut app, egui::Key::O, Modifiers::SHIFT);
        seen.push(app.ui.tool_options.crop.guide_orientation);
    }
    assert_eq!(seen, [1, 2, 3, 4, 5, 6, 7, 0], "Shift+O steps 0 to 7 and wraps");

    app.ui.tool_options.crop.guide = CropGuide::Triangle;
    let mut seen = Vec::new();
    for _ in 0..2 {
        key(&mut app, egui::Key::O, Modifiers::SHIFT);
        seen.push(app.ui.tool_options.crop.guide_orientation);
    }
    // The Triangle counts the counter it shares with the spiral on (#17673) and draws it modulo its two forms.
    assert_eq!(seen, [1, 2], "the Triangle counts the shared counter on");
}

#[test]
fn saved_settings_keep_a_spiral_orientation_past_three() {
    let restored = |guide: &str, orientation: u8| {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session.prefs.edit(|p| p.tool_options = json!({"crop": {"guide": guide, "guideOrientation": orientation}}));
        crate::tool_memory::restore(&mut app);
        (app.ui.tool_options.crop.guide, app.ui.tool_options.crop.guide_orientation)
    };
    assert_eq!(restored("goldenSpiral", 6), (CropGuide::GoldenSpiral, 6));
    assert_eq!(restored("goldenSpiral", 7), (CropGuide::GoldenSpiral, 7));
    // The Triangle keeps the counter it shares with the spiral (#17673); a value past the spiral's eight starts over.
    assert_eq!(restored("triangle", 6), (CropGuide::Triangle, 6));
    assert_eq!(restored("triangle", 8), (CropGuide::Triangle, 0));
}
