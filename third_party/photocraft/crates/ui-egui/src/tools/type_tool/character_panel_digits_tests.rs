//! The Character panel's Digits select (#10996): it shows the selected layer's digit style, and a pick restyles the
//! selected type layer's digits through the type command, in one history step.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::LayerId;
use photocraft_doc::text::Digits;
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp;

const SELECT: &str = "Digits";

/// One selected type layer with digits in its text.
fn one_layer() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    app.ui.tool = crate::state::Tool::Type;
    let made = app.run("type.create", json!({"text": "Room 42", "font": "Inter", "size": 24, "x": 40, "y": 80})).unwrap();
    let id = LayerId(made["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": id.0, "mode": "replace"})).unwrap();
    (app, id)
}

fn harness(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    // Wait for the font scan: while it runs the panels repaint every 100 ms and `Harness::run` gives up.
    let _ = photocraft_text::shared();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(760.0, 1200.0)).with_max_steps(16).build_app(
        move |ui, app: &mut PhotocraftApp| {
            ui.set_width(340.0);
            super::character_panel(app, ui, false);
        },
        app,
    );
    h.run_steps(4);
    h
}

fn digits(app: &PhotocraftApp, id: LayerId) -> Vec<Digits> {
    let text = super::super::text_layer(&app.session.active().unwrap().doc, id).unwrap();
    text.char_runs().into_iter().map(|r| r.style.digits).collect()
}

fn shown(h: &Harness<'static, Box<PhotocraftApp>>) -> String {
    h.get_by_role_and_label(Role::ComboBox, SELECT).value().unwrap_or_default()
}

#[test]
fn a_digits_pick_restyles_the_selected_layer_in_one_history_step() {
    let (app, id) = one_layer();
    let before = digits(&app, id);
    let steps = app.session.active().unwrap().history.entries().len();
    let mut h = harness(app);
    let was = shown(&h);
    h.get_by_role_and_label(Role::ComboBox, SELECT).click();
    h.run();
    h.get_by_role_and_label(Role::ListBoxOption, "Devanagari").click();
    h.run();
    let after = digits(h.state(), id);
    assert_ne!(after, before, "the pick changed the layer's digits");
    assert!(after.iter().all(|d| *d == Digits::Devanagari), "every run takes the picked style: {after:?}");
    assert_eq!(h.state().session.active().unwrap().history.entries().len(), steps + 1, "one history step");
    assert_ne!(shown(&h), was, "the select shows the new style");
}
