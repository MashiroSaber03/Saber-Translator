//! #18190: Layer › New › Group from Layers… (`layer.new.groupFromLayers`) is disabled whenever an
//! artboard is among the selected layers, instead of opening the dialog and failing on OK.

use photocraft_doc::LayerId;
use serde_json::{Value, json};

use crate::{EngineError, Session};

const GROUP_FROM_LAYERS: &str = "layer.new.groupFromLayers";

fn layer_id(v: Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// Selects `ids` in order, leaving the last one active.
fn select(s: &mut Session, ids: &[LayerId]) {
    for (i, id) in ids.iter().enumerate() {
        let mode = if i == 0 { "replace" } else { "add" };
        s.execute("layer.select", json!({"layer": id.0, "mode": mode})).unwrap();
    }
    assert_eq!(s.active().unwrap().active_layer, ids.last().copied());
}

fn snapshot(s: &Session) -> (photocraft_doc::layer_tree::LayerTree, Vec<LayerId>, Option<LayerId>, Vec<String>) {
    let d = s.active().unwrap();
    (d.doc.layers.clone(), d.selected_layers().to_vec(), d.active_layer, d.history.entries())
}

fn children(s: &Session, group: LayerId) -> Vec<LayerId> {
    s.active().unwrap().doc.layer(group).unwrap().children().unwrap().iter().map(|l| l.id).collect()
}

/// Builds a document with `board_a` (holding `in_a`), empty `board_b`, and a top-level `loose` layer.
fn fixture() -> (Session, LayerId, LayerId, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 120, "background": "transparent"})).unwrap();
    let in_a = s.active().unwrap().doc.layers[0].id;
    select(&mut s, &[in_a]);
    let board_a = layer_id(s.execute("layer.new.artboardFromLayers", json!({"name": "Board A"})).unwrap());
    assert_eq!(s.active().unwrap().doc.artboard_of(in_a), Some(board_a));

    s.execute("select.deselectLayers", json!({})).unwrap();
    let board_b = layer_id(s.execute("layer.new.artboard", json!({"name": "Board B", "rect": [110, 0, 80, 80]})).unwrap());

    s.execute("select.deselectLayers", json!({})).unwrap();
    let loose = layer_id(s.execute("layer.new.layer", json!({"name": "Loose"})).unwrap());
    assert_eq!(s.active().unwrap().doc.artboard_of(loose), None);

    (s, board_a, in_a, board_b, loose)
}

#[test]
fn disabled_and_refused_whenever_an_artboard_is_selected() {
    let (mut s, board_a, in_a, board_b, loose) = fixture();
    let selections: &[(&str, &[LayerId])] = &[
        ("artboard alone", &[board_a]),
        ("artboard then child", &[board_a, in_a]),
        ("child then artboard", &[in_a, board_a]),
        ("two artboards (A then B)", &[board_a, board_b]),
        ("two artboards (B then A)", &[board_b, board_a]),
        ("artboard then loose layer", &[board_a, loose]),
        ("loose layer then artboard", &[loose, board_a]),
    ];

    for &(case, ids) in selections {
        select(&mut s, ids);
        let why = s.disabled_reason(GROUP_FROM_LAYERS);
        assert!(why.as_deref().is_some_and(|w| w.contains("artboard")), "{case}: expected disabled reason naming artboards, got {why:?}");
        assert!(!s.is_enabled(GROUP_FROM_LAYERS), "{case}: stays enabled");
        assert!(s.precheck(GROUP_FROM_LAYERS, &json!({})).is_err(), "{case}: precheck must refuse");

        for params in [json!({}), json!({"name": "Set", "color": "red"})] {
            let before = snapshot(&s);
            let err = s.execute(GROUP_FROM_LAYERS, params.clone()).unwrap_err();
            assert!(matches!(err, EngineError::Disabled(..)), "{case} {params}: got {err:?}");
            assert!(snapshot(&s) == before, "{case} {params}: changed state");
        }
    }

    // Explicit `layer` calls: naming an artboard, or naming a layer in a selection that holds an
    // artboard, is refused; naming an ordinary layer outside the selection still groups it alone.
    select(&mut s, &[loose]);
    let before = snapshot(&s);
    assert!(matches!(s.execute(GROUP_FROM_LAYERS, json!({"layer": board_a.0})), Err(EngineError::Disabled(..))));
    assert!(snapshot(&s) == before);

    select(&mut s, &[board_a, in_a]);
    let before = snapshot(&s);
    assert!(matches!(s.execute(GROUP_FROM_LAYERS, json!({"layer": in_a.0})), Err(EngineError::Disabled(..))));
    assert!(snapshot(&s) == before);

    let g = layer_id(s.execute(GROUP_FROM_LAYERS, json!({"layer": loose.0})).unwrap());
    assert_eq!(children(&s, g), vec![loose]);
}

#[test]
fn layers_inside_one_or_two_artboards_without_a_selected_artboard_still_group() {
    // Inside one artboard.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 120, "background": "transparent"})).unwrap();
    let a1 = s.active().unwrap().doc.layers[0].id;
    let a2 = layer_id(s.execute("layer.new.layer", json!({"name": "A2"})).unwrap());
    select(&mut s, &[a1, a2]);
    let board = layer_id(s.execute("layer.new.artboardFromLayers", json!({"name": "Board"})).unwrap());

    select(&mut s, &[a1, a2]);
    assert!(s.is_enabled(GROUP_FROM_LAYERS));
    let g = layer_id(s.execute(GROUP_FROM_LAYERS, json!({"name": "InBoard"})).unwrap());
    assert_eq!(s.active().unwrap().doc.artboard_of(g), Some(board));
    assert_eq!(children(&s, g), vec![a1, a2]);

    // Across two artboards, with neither artboard itself selected.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 240, "height": 120, "background": "transparent"})).unwrap();
    let in_a = s.active().unwrap().doc.layers[0].id;
    select(&mut s, &[in_a]);
    let board_a = layer_id(s.execute("layer.new.artboardFromLayers", json!({"name": "Board A"})).unwrap());

    s.execute("select.deselectLayers", json!({})).unwrap();
    let in_b = layer_id(s.execute("layer.new.layer", json!({"name": "In B"})).unwrap());
    select(&mut s, &[in_b]);
    let board_b = layer_id(s.execute("layer.new.artboardFromLayers", json!({"name": "Board B"})).unwrap());

    select(&mut s, &[in_a, in_b]);
    assert!(s.is_enabled(GROUP_FROM_LAYERS));
    let g = layer_id(s.execute(GROUP_FROM_LAYERS, json!({"name": "Across"})).unwrap());
    assert_eq!(s.active().unwrap().doc.artboard_of(g), Some(board_b));
    assert_eq!(children(&s, g), vec![in_a, in_b]);
    assert!(children(&s, board_a).is_empty());
}

#[test]
fn group_layers_keeps_todays_behaviour_with_an_artboard_selected() {
    let (mut s, board_a, in_a, _, _) = fixture();
    for ids in [&[board_a][..], &[board_a, in_a][..]] {
        select(&mut s, ids);
        assert!(s.is_enabled("layer.groupLayers"), "not measured: enabled state stays as today");
        let before = snapshot(&s);
        let err = s.execute("layer.groupLayers", json!({})).unwrap_err();
        assert!(err.to_string().contains("artboards"), "{err}");
        assert!(snapshot(&s) == before);
    }
}
