//! #21311: Select and Mask's view follows Preferences › General › Zoom with Scroll Wheel, as the document canvas does:
//! with it on the plain wheel zooms, with it off Alt+wheel does.
use crate::PhotocraftApp;
use egui::{Modifiers, pos2, vec2};
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use serde_json::json;

/// The whole app on a 400 × 300 document with everything selected and `zoom_with_wheel` set, then Select and Mask
/// opened on it.
fn harness(zoom_with_wheel: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("select.all", json!({})).unwrap();
    app.session.edit_prefs(|p| p.general.zoom_with_scroll_wheel = zoom_with_wheel);
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_context(ctx).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    crate::select_mask_ui::open(h.state_mut()).unwrap();
    h.run_steps(8);
    h
}

/// The zoom the workspace's title shows, "Select and Mask (Untitled-1, 262.33%)". The title is in the user's
/// language: the decimal mark is the separator followed by at most two digits, any other separator groups digits.
fn shown_zoom(h: &Harness<'static, Box<PhotocraftApp>>) -> f64 {
    let node = h.query_all_by_label_contains("Select and Mask (").next().expect("the workspace's title");
    let label = node.accesskit_node().label().unwrap_or_default();
    let percent = label.rsplit(", ").next().and_then(|s| s.strip_suffix("%)")).unwrap_or_default();
    let (int, frac) = match percent.rfind(|c: char| !c.is_ascii_digit()) {
        Some(i) if percent.len() - i - 1 <= 2 => (&percent[..i], &percent[i + 1..]),
        _ => (percent, ""),
    };
    let int: String = int.chars().filter(char::is_ascii_digit).collect();
    format!("{int}.{frac}0").parse().unwrap_or_else(|_| panic!("a zoom in the title: {label:?}"))
}

fn wheel(h: &Harness<'static, Box<PhotocraftApp>>, modifiers: Modifiers) {
    h.event_modifiers(
        egui::Event::MouseWheel {
            source: egui::MouseWheelSource::Unknown,
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            modifiers,
        },
        modifiers,
    );
}

#[test]
fn the_wheel_zooms_select_and_mask_as_the_preference_says() {
    for (zoom_with_wheel, m) in [(false, Modifiers::ALT), (true, Modifiers::NONE)] {
        let mut h = harness(zoom_with_wheel);
        // Left of the window's middle: the workspace's view, clear of its properties panel.
        h.hover_at(pos2(500.0, 450.0));
        h.run_steps(2);
        let z0 = shown_zoom(&h);
        for _ in 0..4 {
            wheel(&h, m);
            h.run_steps(3);
        }
        h.run_steps(20);
        assert!(shown_zoom(&h) > z0, "zoom_with_wheel {zoom_with_wheel}, {m:?}: the notches zoomed in: {z0} -> {}", shown_zoom(&h));
    }
}
