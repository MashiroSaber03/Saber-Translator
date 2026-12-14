//! #13875 and #13876: the Frame tool's options bar has a corner radius for Rectangle, Triangle and
//! Polygon, and for Polygon the star ratio (whole percents 1 to 100); the next frame drawn takes them.
use super::*;
use crate::canvas::{ToolEvent, tool_event};
use crate::i18n::Lang;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

fn bar() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 400})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::Frame;
    let mut h =
        Harness::builder().with_size(egui::vec2(1400.0, 180.0)).with_context_setup(|ctx| PhotocraftApp::setup_context(ctx, Default::default())).build_ui_state(
            |ui, app| {
                let _language = crate::i18n::language_scope(Lang::EN);
                ui.horizontal(|ui| super::options_bar(app, ui, Tool::Frame));
            },
            app,
        );
    h.run_steps(4);
    h
}

fn shape(h: &mut Harness<'static, Box<PhotocraftApp>>, shape: &str) {
    h.state_mut().ui.frame_tool.shape = shape.into();
    h.state_mut().ui.frame_tool.ellipse = shape == "ellipse";
    h.run_steps(4);
}

fn has_field(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> bool {
    h.query_all_by_role(Role::SpinButton).any(|n| n.accesskit_node().label().as_deref() == Some(label))
}

/// Clicks into the field named `label`, selects its text, types `text` and presses Enter.
fn enter(h: &mut Harness<'static, Box<PhotocraftApp>>, label: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some(label)).expect("the field").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
}

fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    crate::dialogs::alerts::alerts(h.state()).len()
}

/// Draws a 180 x 130 frame from `at` and returns its outline's anchor count.
fn drawn_anchors(app: &mut PhotocraftApp, at: [f64; 2]) -> usize {
    let m = egui::Modifiers::NONE;
    let [x, y] = at;
    crate::canvas::testing::frame(app);
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: x + 90.0, y: y + 65.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: x + 180.0, y: y + 130.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: x + 180.0, y: y + 130.0 }, m);
    assert!(!app.ui.status_error, "{}", app.ui.status);
    let f = selected(app).and_then(|l| l.frame.clone()).expect("the new frame");
    f.outline().subpaths.iter().map(|sp| sp.knots.len()).sum()
}

#[test]
fn the_radius_shows_for_the_shapes_with_corners_and_star_ratio_for_polygon_only() {
    let mut h = bar();
    for (s, radius, star) in
        [("rectangle", true, false), ("ellipse", false, false), ("triangle", true, false), ("polygon", true, true), ("custom", false, false)]
    {
        shape(&mut h, s);
        assert_eq!(has_field(&h, "Radius"), radius, "{s}: Radius");
        assert_eq!(has_field(&h, "Star Ratio"), star, "{s}: Star Ratio");
    }
}

#[test]
fn a_radius_rounds_the_next_rectangle() {
    let mut h = bar();
    let sharp = drawn_anchors(h.state_mut(), [20.0, 20.0]);
    enter(&mut h, "Radius", "12.5");
    assert_eq!(h.state().ui.frame_tool.radius, 12.5, "decimals kept");
    assert!(drawn_anchors(h.state_mut(), [320.0, 220.0]) > sharp, "rounded corners add anchors");
    assert_eq!(alerts(&h), 0);
}

#[test]
fn the_star_ratio_takes_whole_percents_and_clamps_past_its_range() {
    let mut h = bar();
    shape(&mut h, "polygon");
    assert_eq!(h.state().ui.frame_tool.star_ratio, 100.0, "a plain polygon to start");
    let plain = drawn_anchors(h.state_mut(), [20.0, 20.0]);
    enter(&mut h, "Star Ratio", "150");
    assert_eq!(h.state().ui.frame_tool.star_ratio, 100.0);
    assert_eq!(alerts(&h), 1, "the closest value is inserted with an alert");
    // The alert is modal: close it, as the user would, before drawing on.
    for id in crate::dialogs::alerts::alerts(h.state()) {
        crate::dialogs::testing::cancel(h.state_mut(), id).unwrap();
    }
    h.run_steps(2);
    enter(&mut h, "Star Ratio", "50");
    assert_eq!(h.state().ui.frame_tool.star_ratio, 50.0);
    assert_eq!(drawn_anchors(h.state_mut(), [320.0, 220.0]), plain * 2, "a star has an inner point between each pair of outer ones");
}

#[test]
fn smooth_star_indents_is_off_and_greyed_until_frames_round_their_indents() {
    // Until then the bar leaves the checkbox out altogether instead of showing it greyed.
    let mut h = bar();
    for s in ["rectangle", "ellipse", "triangle", "polygon", "custom"] {
        shape(&mut h, s);
        assert!(h.query_by_role_and_label(Role::CheckBox, "Smooth Star Indents").is_none(), "{s}: no frame outline rounds its indents, so nothing offers it");
    }
    // A state saved with the placeholder's field still loads.
    let saved: FrameToolUi = serde_json::from_value(serde_json::json!({"shape": "polygon", "star_ratio": 50.0, "smooth_indents": true})).unwrap();
    assert_eq!((saved.shape.as_str(), saved.star_ratio), ("polygon", 50.0));
}
