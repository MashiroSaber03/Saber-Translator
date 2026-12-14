use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{LayerId, text::TextAlign};
use serde_json::json;

use super::vertical_align_buttons_tests::{HORIZONTAL, align_of, bar, lit, new_app};
use crate::PhotocraftApp;
use crate::app::framework::BuildApp;
use crate::state::Tool;

fn fixture() -> (Box<PhotocraftApp>, [LayerId; 3]) {
    let mut app = new_app(Tool::Type);
    let layers = ["left", "center", "right"].map(|align| {
        let made = app.run("type.create", json!({"text": align, "align": align, "x": 300, "y": 80})).unwrap();
        LayerId(made["layer"].as_u64().unwrap())
    });
    assert_eq!(layers.map(|id| align_of(&app, id)), [TextAlign::Left, TextAlign::Center, TextAlign::Right]);
    (app, layers)
}

fn select(app: &mut PhotocraftApp, layers: &[LayerId]) {
    for (index, layer) in layers.iter().enumerate() {
        let mode = if index == 0 { "replace" } else { "add" };
        app.run("layer.select", json!({"layer": layer.0, "mode": mode})).unwrap();
    }
}

fn paragraph_panel(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(egui::vec2(440.0, 520.0)).build_app(|ui, app| super::character_panel(app, ui, true), app);
    h.run_steps(4);
    h
}

fn pressed(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<&'static str> {
    HORIZONTAL.into_iter().filter(|label| lit(h, label)).collect()
}

#[test]
fn paragraph_panel_shows_the_bottommost_selected_text_alignment_in_either_selection_order() {
    let (app, [left, center, right]) = fixture();
    let mut h = paragraph_panel(app);
    for (layers, expected) in [
        (&[right][..], HORIZONTAL[2]),
        (&[left, center, right], HORIZONTAL[0]),
        (&[right, center, left], HORIZONTAL[0]),
        (&[center, right], HORIZONTAL[1]),
        (&[right, center], HORIZONTAL[1]),
        (&[right, left], HORIZONTAL[0]),
        (&[left, right], HORIZONTAL[0]),
        (&[center, left], HORIZONTAL[0]),
    ] {
        select(h.state_mut(), layers);
        h.run_steps(2);
        assert_eq!(pressed(&h), [expected], "layers selected in order {layers:?}");
    }

    let app = h.state_mut();
    app.run("layer.moveTo", json!({"layer": right.0, "target": left.0, "position": "below"})).unwrap();
    let raster = app.run("layer.new.layer", json!({"name": "Selected raster"})).unwrap();
    let raster = LayerId(raster["layer"].as_u64().unwrap());
    app.run("layer.moveTo", json!({"layer": raster.0, "target": right.0, "position": "below"})).unwrap();
    select(app, &[right, left, raster]);
    h.run_steps(2);
    assert_eq!(pressed(&h), [HORIZONTAL[2]], "after reordering, with a raster layer selected below both");
}

#[test]
fn pressing_the_shown_alignment_updates_every_selected_layer_in_one_undo_step() {
    let (mut app, [left, center, right]) = fixture();
    select(&mut app, &[right, left]);
    let mut h = paragraph_panel(app);
    let before = h.state().session.active().unwrap().history.past_len();

    h.get_by_label(HORIZONTAL[0]).click();
    h.run_steps(3);

    let layers = [left, center, right];
    assert_eq!(layers.map(|id| align_of(h.state(), id)), [TextAlign::Left, TextAlign::Center, TextAlign::Left]);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), before + 1);
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(layers.map(|id| align_of(h.state(), id)), [TextAlign::Left, TextAlign::Center, TextAlign::Right]);
}

#[test]
fn type_options_bar_keeps_its_mixed_indicator() {
    let (mut app, layers) = fixture();
    select(&mut app, &layers);
    let h = bar(app);
    assert!(HORIZONTAL.into_iter().all(|label| !lit(&h, label)));
}
