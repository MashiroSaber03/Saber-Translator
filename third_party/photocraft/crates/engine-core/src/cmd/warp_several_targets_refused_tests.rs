//! #18500: `edit.transform.warp` refuses, with no History step, the targets the menu greys: more than one layer, a
//! layer that linked layers move with, and a group. One layer still warps. Not measured, so as before: a linked
//! partner that is hidden or locked, and a smart object, type or shape layer among several selected layers.

use super::*;

const WARP: &str = "edit.transform.warp";

fn arc() -> Value {
    json!({"style": "arc", "bend": 50})
}

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn states(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn document() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 160})).unwrap();
    s
}

/// A new pixel layer with a filled rectangle.
fn pixel_layer(s: &mut Session, r: Rect) -> LayerId {
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("fill", |doc, _| {
        let surface = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surface.format(), [1.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(r, &px);
        Ok(())
    })
    .unwrap();
    id
}

/// Three pixel layers, bottom to top.
fn three_layers() -> (Session, [LayerId; 3]) {
    let mut s = document();
    let ids = [Rect::new(10, 10, 70, 60), Rect::new(80, 20, 150, 70), Rect::new(30, 90, 120, 150)].map(|r| pixel_layer(&mut s, r));
    (s, ids)
}

/// Selects `ids`; the last one is the active layer.
fn select(s: &mut Session, ids: &[LayerId]) {
    s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
    for id in &ids[1..] {
        s.execute("layer.select", json!({"layer": id.0, "mode": "add"})).unwrap();
    }
}

/// Groups `ids` and returns the group.
fn group(s: &mut Session, ids: &[LayerId]) -> LayerId {
    select(s, ids);
    LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap())
}

fn link(s: &mut Session, ids: &[LayerId]) {
    select(s, ids);
    s.execute("layer.linkLayers", json!({})).unwrap();
}

/// The warp is refused: the command is disabled for the selection, the call fails, and neither the document nor the
/// History changes.
fn assert_refused(s: &mut Session, params: Value, case: &str) {
    let (before, states_before) = (doc(s).clone(), states(s));
    if params.get("layer").is_none() {
        assert!(s.disabled_reason(WARP).is_some(), "{case}: the command stays enabled");
    }
    let reply = s.execute(WARP, params);
    assert!(reply.is_err(), "{case}: the warp ran, {reply:?}");
    assert!(*doc(s) == before, "{case}: nothing changed");
    assert_eq!(states(s), states_before, "{case}: no History state");
}

/// The warp runs on `layer` alone: it changes, no other layer does, and one History state is added.
fn assert_warps(s: &mut Session, params: Value, layer: LayerId, case: &str) {
    let (before, states_before) = (doc(s).clone(), states(s));
    s.execute(WARP, params).unwrap_or_else(|e| panic!("{case}: {e}"));
    // A group holds its layers, so it differs whenever one of them does: compare the layers themselves.
    for (_, _, l) in doc(s).walk().into_iter().filter(|(_, _, l)| !l.is_group()) {
        assert_eq!(Some(l) != before.layer(l.id), l.id == layer, "{case}: only the warped layer changes, layer {}", l.name);
    }
    assert_eq!(states(s), states_before + 1, "{case}: one History state");
}

#[test]
fn more_than_one_target_is_refused() {
    let (mut s, [a, b, _]) = three_layers();
    select(&mut s, &[a, b]);
    assert_refused(&mut s, arc(), "two layers");
    // A named layer is checked as the active one, and it is still one of two selected layers.
    let mut named = arc();
    named["layer"] = json!(a.0);
    assert_refused(&mut s, named, "a named layer among two selected");
    s.execute("select.rect", json!({"x": 20, "y": 20, "width": 100, "height": 40})).unwrap();
    assert_refused(&mut s, arc(), "two layers with a pixel selection");

    let (mut s, [a, b, c]) = three_layers();
    let g = group(&mut s, &[a, b]);
    select(&mut s, &[g, c]);
    assert_refused(&mut s, arc(), "a group plus a layer");
    select(&mut s, &[a, b]);
    assert_refused(&mut s, arc(), "two layers inside a group");
}

#[test]
fn a_group_is_refused() {
    let (mut s, [a, b, c]) = three_layers();
    let two = group(&mut s, &[a, b]);
    select(&mut s, &[two]);
    assert_refused(&mut s, arc(), "a group with two children");
    let one = group(&mut s, &[c]);
    select(&mut s, &[one]);
    assert_refused(&mut s, arc(), "a group with one child");

    // A call that names the group, with a pixel layer active.
    select(&mut s, &[c]);
    let mut params = arc();
    params["layer"] = json!(two.0);
    assert_refused(&mut s, params, "a named group");

    // The group is refused as the active layer of a selection that holds a smart object too.
    let (mut s, [a, b, c]) = three_layers();
    let g = group(&mut s, &[a, b]);
    select(&mut s, &[c]);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let smart = s.active().unwrap().active_layer.unwrap();
    select(&mut s, &[smart, g]);
    assert!(s.disabled_reason(WARP).is_some_and(|why| why.contains("group")), "the refusal names the group");
    assert_refused(&mut s, arc(), "a group, active, selected with a smart object");
}

#[test]
fn a_layer_that_linked_layers_move_with_is_refused() {
    let (mut s, [a, b, _]) = three_layers();
    link(&mut s, &[a, b]);
    select(&mut s, &[a]);
    assert_refused(&mut s, arc(), "a linked layer");
}

#[test]
fn one_layer_keeps_warping() {
    let (mut s, [a, b, c]) = three_layers();
    select(&mut s, &[c]);
    assert_warps(&mut s, arc(), c, "one pixel layer");

    group(&mut s, &[a, b]);
    select(&mut s, &[a]);
    assert_warps(&mut s, arc(), a, "one layer inside a group");

    select(&mut s, &[b]);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let smart = s.active().unwrap().active_layer.unwrap();
    assert_warps(&mut s, arc(), smart, "a smart object");
}

/// Not measured, so the layer warps alone as before.
#[test]
fn a_hidden_or_locked_linked_partner_keeps_todays_behaviour() {
    for hidden in [true, false] {
        let (mut s, [a, b, _]) = three_layers();
        link(&mut s, &[a, b]);
        s.edit("partner", |doc, _| {
            let partner = doc.layer_mut(b).unwrap();
            if hidden {
                partner.visible = false;
            } else {
                partner.locks = Locks { position: true, ..Locks::default() };
            }
            Ok(())
        })
        .unwrap();
        select(&mut s, &[a]);
        assert_warps(&mut s, arc(), a, if hidden { "a hidden linked partner" } else { "a locked linked partner" });
    }
}

/// Not measured, so the active layer warps as before.
#[test]
fn a_shape_layer_or_a_smart_object_among_the_selected_layers_keeps_todays_behaviour() {
    let (mut s, [a, _, _]) = three_layers();
    let shape = LayerId(s.execute("shape.create", json!({"rect": [130, 100, 40, 30], "fill": "#00ff00"})).unwrap()["layer"].as_u64().unwrap());
    select(&mut s, &[shape, a]);
    assert_warps(&mut s, arc(), a, "a shape layer and a pixel layer");

    let (mut s, [a, b, _]) = three_layers();
    select(&mut s, &[b]);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let smart = s.active().unwrap().active_layer.unwrap();
    select(&mut s, &[smart, a]);
    assert_warps(&mut s, arc(), a, "a smart object and a pixel layer");
}

/// A call that names a layer is checked on that layer, so one outside the selection counts alone.
#[test]
fn a_call_naming_a_layer_outside_the_selection_warps_it() {
    let (mut s, [a, b, c]) = three_layers();
    select(&mut s, &[a, b]);
    let mut params = arc();
    params["layer"] = json!(c.0);
    assert_warps(&mut s, params, c, "a named layer outside the selection");
}
