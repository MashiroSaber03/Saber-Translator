//! #18464: with several layers selected, Edit Contents opens the top-most selected smart object, whichever layer is
//! active, as in the reference application. A given `layer` still opens that layer. A selected group that holds a
//! smart object was not measured: the active layer decides there, as before.

use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::Session;

const EDIT: &str = "layer.smartObjects.editContents";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 24})).unwrap();
    s
}

/// Adds a painted pixel layer on top and returns its id.
fn pixel_layer(s: &mut Session) -> u64 {
    let id = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.edit("setup", |doc, _| {
        doc.layer_mut(LayerId(id)).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 10, 10), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    id
}

/// Adds a smart object on top and returns its id.
fn smart_object(s: &mut Session) -> u64 {
    pixel_layer(s);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap()
}

/// Selects `ids`, the last one as the active layer.
fn select(s: &mut Session, ids: &[u64]) {
    for (i, id) in ids.iter().enumerate() {
        s.execute("layer.select", if i == 0 { json!({"layer": id}) } else { json!({"layer": id, "mode": "add"}) }).unwrap();
    }
    let st = s.active().unwrap();
    assert_eq!(st.active_layer.map(|id| id.0), ids.last().copied());
    assert_eq!(st.selected_layers().len(), ids.len());
}

/// Runs Edit Contents and returns the smart object whose contents it opened.
fn opened(s: &mut Session, params: Value) -> u64 {
    s.execute(EDIT, params).unwrap()["parentLayer"].as_u64().unwrap()
}

#[test]
fn several_selected_smart_objects_open_the_top_most_one() {
    for lower_active in [true, false] {
        let mut s = session();
        let lower = smart_object(&mut s);
        let upper = smart_object(&mut s);
        select(&mut s, &if lower_active { [upper, lower] } else { [lower, upper] });
        assert_eq!(opened(&mut s, json!({})), upper, "lower one active: {lower_active}");
    }
}

#[test]
fn a_smart_object_selected_with_other_layers_is_the_one_opened() {
    let mut s = session();
    let below = pixel_layer(&mut s);
    let smart = smart_object(&mut s);
    let above = pixel_layer(&mut s);
    select(&mut s, &[below, above, smart]);
    assert_eq!(opened(&mut s, json!({})), smart);
    // With a pixel layer active the entry is greyed until #18459; the command itself already opens the smart object.
    let mut s = session();
    let smart = smart_object(&mut s);
    let above = pixel_layer(&mut s);
    select(&mut s, &[smart, above]);
    assert_eq!(super::edit_contents(&mut s, &json!({})).unwrap()["parentLayer"], smart);
}

#[test]
fn a_given_layer_is_opened_whatever_is_selected() {
    let mut s = session();
    let lower = smart_object(&mut s);
    let upper = smart_object(&mut s);
    select(&mut s, &[lower, upper]);
    assert_eq!(opened(&mut s, json!({"layer": lower})), lower);
}

/// Not measured, so the active layer still decides.
#[test]
fn a_selected_group_holding_a_smart_object_keeps_the_active_layer() {
    let mut s = session();
    let lower = smart_object(&mut s);
    let inner = smart_object(&mut s);
    let upper = smart_object(&mut s);
    let group = s.execute("layer.groupLayers", json!({"layer": inner})).unwrap()["layer"].as_u64().unwrap();
    select(&mut s, &[upper, group, lower]);
    assert_eq!(opened(&mut s, json!({})), lower);
}
