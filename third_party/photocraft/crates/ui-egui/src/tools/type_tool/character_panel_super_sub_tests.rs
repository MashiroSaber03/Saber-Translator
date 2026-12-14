//! The Character panel's Superscript and Subscript toggles (#17955): both show, each click sets the selected layer's
//! `baseline` through `type.setStyle` in one history state, the two exclude each other, and they show the selected
//! text's position.

use egui::accesskit::Toggled;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerId;
use photocraft_doc::text::FontBaseline;
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp;

const SUPER: &str = "Superscript";
const SUB: &str = "Subscript";

type H = Harness<'static, Box<PhotocraftApp>>;

/// One selected type layer.
fn one_layer() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    app.ui.tool = crate::state::Tool::Type;
    let made = app.run("type.create", json!({"text": "H2O", "font": "Inter", "size": 24, "x": 40, "y": 80})).unwrap();
    let id = LayerId(made["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": id.0, "mode": "replace"})).unwrap();
    (app, id)
}

fn harness(app: Box<PhotocraftApp>) -> H {
    // Wait for the font scan: while it runs the panels repaint every 100 ms and `Harness::run` gives up.
    let _ = photocraft_text::shared();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(760.0, 1200.0)).with_max_steps(16).build_app(
        move |ui, app: &mut PhotocraftApp| {
            ui.set_width(340.0);
            super::super::panel::character_panel(app, ui, false);
        },
        app,
    );
    h.run_steps(4);
    h
}

fn baselines(app: &PhotocraftApp, id: LayerId) -> Vec<FontBaseline> {
    let text = super::super::text_layer(&app.session.active().unwrap().doc, id).unwrap();
    text.char_runs().into_iter().map(|r| r.style.baseline).collect()
}

fn all(app: &PhotocraftApp, id: LayerId, want: FontBaseline) -> bool {
    let b = baselines(app, id);
    !b.is_empty() && b.iter().all(|x| *x == want)
}

fn pressed(h: &H, label: &str) -> bool {
    h.get_by_label(label).accesskit_node().toggled() == Some(Toggled::True)
}

fn states(h: &H) -> usize {
    h.state().session.active().unwrap().history.entries().len()
}

fn click(h: &mut H, label: &str) {
    h.get_by_label(label).click();
    h.run();
}

#[test]
fn the_toggle_row_shows_superscript_and_subscript_unpressed_on_normal_text() {
    let (app, _) = one_layer();
    let h = harness(app);
    assert!(!pressed(&h, SUPER), "Superscript is shown and off on normal text");
    assert!(!pressed(&h, SUB), "Subscript is shown and off on normal text");
}

#[test]
fn superscript_then_subscript_then_off_each_take_one_history_state() {
    let (app, id) = one_layer();
    let mut h = harness(app);

    let before = states(&h);
    click(&mut h, SUPER);
    assert!(all(h.state(), id, FontBaseline::Superscript), "Superscript raises the text: {:?}", baselines(h.state(), id));
    assert_eq!(states(&h), before + 1, "one history state");
    assert!(pressed(&h, SUPER) && !pressed(&h, SUB), "Superscript shows pressed");

    click(&mut h, SUB);
    assert!(all(h.state(), id, FontBaseline::Subscript), "Subscript replaces Superscript: {:?}", baselines(h.state(), id));
    assert_eq!(states(&h), before + 2, "one history state");
    assert!(pressed(&h, SUB) && !pressed(&h, SUPER), "Superscript turned off");

    click(&mut h, SUB);
    assert!(all(h.state(), id, FontBaseline::Normal), "the pressed toggle returns to normal: {:?}", baselines(h.state(), id));
    assert_eq!(states(&h), before + 3, "one history state");
    assert!(!pressed(&h, SUB) && !pressed(&h, SUPER), "neither is pressed");

    h.state_mut().run("edit.undo", json!({})).unwrap();
    h.run();
    assert!(all(h.state(), id, FontBaseline::Subscript), "one undo steps back one click");
}

#[test]
fn the_toggles_show_the_selected_texts_position() {
    let (mut app, id) = one_layer();
    app.run("type.setStyle", json!({"layer": id.0, "baseline": "subscript"})).unwrap();
    let h = harness(app);
    assert!(pressed(&h, SUB), "Subscript shows the layer's subscript");
    assert!(!pressed(&h, SUPER), "Superscript stays off");
}
