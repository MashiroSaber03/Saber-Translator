//! #17651: the Brushes panel's Size slider spreads sizes as the reference application measures them: about 100 px at
//! the middle of the track and 200 px at three quarters, steep only in the last quarter.

use crate::app::framework::BuildApp;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use super::*;

/// The measured points (track fraction, pixels) the curve goes through.
const MEASURED: [(f64, f64); 6] = [(0.0, 1.0), (0.25, 51.0), (0.5, 100.0), (0.75, 197.0), (0.875, 437.0), (1.0, 5000.0)];

fn panel() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.ui.tool = crate::state::Tool::Brush;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 700.0)).with_step_dt(1.0 / 60.0).build_app(
        move |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            (crate::panels::registry::entry("brushes").expect("the Brushes panel").body)(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

#[test]
fn the_curve_goes_through_the_measured_points_and_rises_between_them() {
    let max = f64::from(MAX_BRUSH_SIZE);
    for (t, size) in MEASURED {
        let at = size_at_track(t, 1.0, max);
        let tolerance = if size < 200.0 { 2.0 } else { size * 0.01 };
        assert!((at - size).abs() <= tolerance, "{t}: {at} px, measured {size} px");
    }
    let mut last = 0.0;
    for n in 0..=1000 {
        let size = size_at_track(f64::from(n) / 1000.0, 1.0, max);
        assert!(size > last, "the curve rises at {n}");
        last = size;
    }
}

#[test]
fn a_typed_size_places_the_handle_on_the_same_curve() {
    let max = f64::from(MAX_BRUSH_SIZE);
    for size in [1.0, 13.0, 51.0, 100.0, 150.0, 197.0, 300.0, 437.0, 1200.0, 5000.0] {
        let t = size_track_position(size, 1.0, max);
        assert!((0.0..=1.0).contains(&t), "{size}: {t}");
        assert!((size_at_track(t, 1.0, max) - size).abs() < 1e-6, "{size} comes back from {t}");
    }
}

#[test]
fn a_press_at_the_middle_of_the_slider_gives_about_100_px() {
    let mut h = panel();
    let slider =
        h.get_all_by_role(egui::accesskit::Role::Slider).find(|n| n.accesskit_node().label().as_deref() == Some("Size")).expect("the Size slider").rect();
    let at = slider.center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let size = h.state().session.tools.brush.size;
    assert!((size - 100.0).abs() <= 2.0, "the middle of the track is {size} px");
}
