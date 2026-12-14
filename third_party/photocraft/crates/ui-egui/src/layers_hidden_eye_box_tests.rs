//! A hidden layer's eye cell in the real Layers panel (#20350): the cell keeps its toggle's role, name and off state,
//! and a click on its box shows the layer again. How the box paints (an empty square, no icon, also under the
//! pointer) is craft-layers' `panel_eye` test.

use egui::accesskit::Toggled;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, click, harness};

/// "Hidden" (eye off) over "Shown" over the Background; "Hidden" active.
fn stack() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Shown"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Hidden"})).unwrap();
    s.execute("layer.hideLayers", json!({})).unwrap();
    s
}

fn visible(h: &H, name: &str) -> bool {
    h.state().session.active().unwrap().doc.layers.iter().find(|l| l.name == name).unwrap().visible
}

fn eye_state(h: &H, row: &str) -> Option<Toggled> {
    h.get_by_label(&format!("Visibility {row}")).accesskit_node().toggled()
}

/// The hidden layer's eye cell reads as an off toggle named after its row, the visible layer's as on; a click on the
/// box shows the layer again and the cell turns on.
#[test]
fn a_hidden_layers_eye_box_stays_a_toggle_that_shows_it_again() {
    let mut h = harness(stack());
    assert!(!visible(&h, "Hidden"));
    assert_eq!(eye_state(&h, "Hidden"), Some(Toggled::False), "the box is an off toggle");
    assert_eq!(eye_state(&h, "Shown"), Some(Toggled::True));

    let hidden = h.get_by_label("Visibility Hidden").rect();
    click(&mut h, hidden.center(), egui::Modifiers::NONE);
    assert!(visible(&h, "Hidden"), "a click on the box shows the layer again");
    assert_eq!(eye_state(&h, "Hidden"), Some(Toggled::True));
}
