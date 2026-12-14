//! #17916: Shift-click inserts new point text above the topmost selected root layer.

use egui::Modifiers;
use photocraft_doc::LayerId;
use serde_json::json;

use super::super::layout::hit_layer;
use super::super::mask_replace_selection_tests::{click, new_app};
use crate::PhotocraftApp;
use crate::state::Tool;

fn document() -> (Box<PhotocraftApp>, [LayerId; 3]) {
    let mut app = new_app();
    app.run("layer.new.layer", json!({"name": "Pix"})).unwrap();
    let mut text = |name, x| {
        let result = app.run("type.create", json!({"text": name, "name": name, "x": x, "y": 120, "size": 20, "font": "Inter"})).unwrap();
        LayerId(result["layer"].as_u64().unwrap())
    };
    let alpha = text("Alpha", 60);
    let bravo = text("Bravo", 400);
    let charlie = text("Charlie", 650);
    app.ui.tool = Tool::Type;
    (app, [alpha, bravo, charlie])
}

fn select(app: &mut PhotocraftApp, layer: LayerId, mode: &str) {
    app.run("layer.select", json!({"layer": layer.0, "mode": mode})).unwrap();
}

fn inserted_text(app: &PhotocraftApp) -> LayerId {
    let edit = app.ui.text_edit.as_ref().expect("new point text is open");
    assert!(edit.created && !edit.mask);
    let st = app.session.active().unwrap();
    let id = LayerId(edit.layer);
    assert_eq!(st.selected_layers(), &[id]);
    assert_eq!(st.active_layer, Some(id));
    id
}

fn assert_above(app: &PhotocraftApp, parent: LayerId, new: LayerId) {
    let layers = &app.session.active().unwrap().doc.layers;
    let slot = layers.iter().position(|layer| layer.id == parent).unwrap();
    assert_eq!(layers.get(slot + 1).map(|layer| layer.id), Some(new));
}

#[test]
fn shift_click_places_text_above_the_topmost_layer_in_either_selection_order() {
    for select_top_last in [false, true] {
        let (mut app, [alpha, bravo, charlie]) = document();
        let [first, last] = if select_top_last { [alpha, charlie] } else { [charlie, alpha] };
        select(&mut app, first, "replace");
        select(&mut app, last, "add");
        let st = app.session.active().unwrap();
        assert_eq!(st.active_layer, Some(last));
        assert_eq!(st.selected_layers().len(), 2);
        assert_eq!(hit_layer(&mut app, 410.0, 112.0), Some(bravo));
        click(&mut app, 410.0, 112.0, Modifiers::SHIFT);
        assert_above(&app, charlie, inserted_text(&app));
    }
}

#[test]
fn one_selected_layer_and_plain_click_keep_the_active_layer_anchor() {
    for shift in [false, true] {
        let (mut app, [alpha, _, charlie]) = document();
        if shift {
            select(&mut app, alpha, "replace");
        } else {
            select(&mut app, charlie, "replace");
            select(&mut app, alpha, "add");
        }
        let mods = if shift { Modifiers::SHIFT } else { Modifiers::NONE };
        click(&mut app, 80.0, 300.0, mods);
        assert_above(&app, alpha, inserted_text(&app));
    }
}

#[test]
fn shift_click_with_a_selection_across_groups_keeps_the_active_layer_anchor() {
    let (mut app, [alpha, _, charlie]) = document();
    select(&mut app, alpha, "replace");
    let grouped = app.run("layer.groupLayers", json!({"layer": alpha.0})).unwrap();
    let group = LayerId(grouped["layer"].as_u64().unwrap());
    select(&mut app, charlie, "replace");
    select(&mut app, alpha, "add");
    assert_eq!(app.session.active().unwrap().selected_layers().len(), 2);
    click(&mut app, 410.0, 112.0, Modifiers::SHIFT);
    let new = inserted_text(&app);
    let st = app.session.active().unwrap();
    let children = st.doc.layer(group).unwrap().children().unwrap();
    assert_eq!(children.iter().map(|layer| layer.id).collect::<Vec<_>>(), [alpha, new]);
}
