//! #19759: the Line tool's W and H take 1 to 300000 px, decimals kept. A value typed past the range
//! becomes the closest end and, once the field is left, the "Closest value inserted" alert says so.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{LayerContent, LayerId, LiveShape};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The Line tool's options bar over an 800 x 600 document with a live 200 px line from 50,300.
fn bar() -> (H, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.run("shape.create", json!({"kind": "line", "from": [50, 300], "to": [250, 300], "weight": 4})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Line;
    let id = app.session.active().unwrap().active_layer.unwrap();
    let mut h =
        Harness::builder().with_context(app.ctx().clone()).with_size(vec2(2400.0, 300.0)).build_ui_state(|ui, app| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    (h, id)
}

/// Types `text` into the field labelled `label`, then Tabs out of it.
fn type_into(h: &mut H, label: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some(label)).unwrap_or_else(|| panic!("the {label} field")).click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
}

fn alerts(h: &H) -> usize {
    crate::dialogs::alerts::alerts(h.state()).len()
}

/// The line's length and weight.
fn line(h: &H, id: LayerId) -> (f64, f64) {
    match &h.state().session.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Shape(sh) => match &sh.live {
            Some(LiveShape::Line { from, to, weight }) => ((to[0] - from[0]).hypot(to[1] - from[1]), *weight),
            Some(LiveShape::ArrowLine { from, to, weight, .. }) => ((to[0] - from[0]).hypot(to[1] - from[1]), *weight),
            other => panic!("a live line, got {other:?}"),
        },
        _ => panic!("a shape layer"),
    }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6
}

#[test]
fn w_and_h_past_the_range_take_the_closest_end_with_an_alert() {
    for (label, typed, want) in [("W:", "0", 1.0), ("W:", "400000", 300_000.0), ("H:", "0", 1.0), ("H:", "400000", 300_000.0)] {
        let (mut h, id) = bar();
        let before = line(&h, id);
        type_into(&mut h, label, typed);
        let (length, weight) = line(&h, id);
        let got = if label == "W:" { length } else { weight };
        assert!(near(got, want), "{label} {typed}: {got}, want {want}");
        let other = if label == "W:" { (weight, before.1) } else { (length, before.0) };
        assert!(near(other.0, other.1), "{label} {typed} keeps the other side");
        assert_eq!(alerts(&h), 1, "{label} {typed}: one alert");
    }
}

#[test]
fn w_and_h_in_range_keep_decimals_without_an_alert() {
    for (label, typed, want) in [("W:", "2.5", 2.5), ("W:", "300000", 300_000.0), ("H:", "1", 1.0), ("H:", "7.25", 7.25)] {
        let (mut h, id) = bar();
        type_into(&mut h, label, typed);
        let (length, weight) = line(&h, id);
        let got = if label == "W:" { length } else { weight };
        assert!(near(got, want), "{label} {typed}: {got}, want {want}");
        assert_eq!(alerts(&h), 0, "{label} {typed} is in range");
    }
}
