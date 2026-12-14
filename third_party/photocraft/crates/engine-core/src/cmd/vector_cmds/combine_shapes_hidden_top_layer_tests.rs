use photocraft_doc::LayerId;
use serde_json::json;

use super::{alpha_sum, doc, shape, two_selected_rects};

#[test]
fn combining_shapes_shows_the_result_and_undo_restores_visibility() {
    for (command, expected_area) in [
        ("layer.combineShapes.unite", 2800.0),
        ("layer.combineShapes.subtractFrontShape", 1200.0),
        ("layer.combineShapes.intersectShapeAreas", 400.0),
        ("layer.combineShapes.excludeOverlappingShapes", 2400.0),
    ] {
        for hide_top in [true, false] {
            let (mut session, lower, top) = two_selected_rects(8);
            let hidden = if hide_top { top } else { lower };
            session.execute("layer.setProps", json!({"layer": hidden, "visible": false})).unwrap();
            session.execute("layer.select", json!({"layers": [lower, top]})).unwrap();
            let before = doc(&session).clone();
            let history = session.active().unwrap().history.past_len();

            let result = session.execute(command, json!({})).unwrap();
            assert_eq!(result["layer"], top);
            assert!(doc(&session).layer(LayerId(top)).unwrap().visible, "{command} with {hidden} hidden");
            assert!(doc(&session).layer(LayerId(lower)).is_none());
            assert!((alpha_sum(&shape(&session, top)) - expected_area).abs() < 2.0, "{command} still includes both shapes");
            assert_eq!(session.active().unwrap().history.past_len(), history + 1);

            session.execute("edit.undo", json!({})).unwrap();
            assert_eq!(*doc(&session), before, "{command}: undo restores the original layers and visibility");
        }
    }
}
