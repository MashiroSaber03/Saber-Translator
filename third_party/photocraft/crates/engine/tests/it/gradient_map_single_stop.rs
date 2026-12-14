//! A single Gradient Map stop through the commands (#14704), moved from the engine-core
//! `adjust_params` tests because they run paint commands.

use photocraft_engine::adjust_params::to_params;
use photocraft_engine::{EngineError, Session};
use serde_json::json;

const EDIT: &str = "image.adjustments.gradientMap";
const CREATE: &str = "layer.newAdjustmentLayer.gradientMap";

/// A colourful 16×16 document (`mode`, `depth`) for command tests.
fn colourful(mode: &str, depth: u32) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth})).unwrap();
    for (i, c) in ["#c83c28", "#3c8c50", "#2850b4", "#d2b464"].iter().enumerate() {
        s.execute("select.rect", json!({"x": (i % 2) * 8, "y": (i / 2) * 8, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": c})).unwrap();
    }
    s.execute("select.deselect", json!({})).unwrap();
    s
}

fn pixels(s: &Session) -> Vec<Vec<f32>> {
    let d = s.active().unwrap();
    let bg = d.doc.layers[0].surface().unwrap();
    [(2, 2), (10, 2), (2, 10), (10, 10)].iter().map(|&(x, y)| bg.pixel(x, y)).collect()
}

#[test]
fn gradient_map_single_stop_colors_only_the_selection_and_undoes_in_one_step() {
    for depth in [8, 16, 32] {
        for params in [
            json!({"stops": [[-1, "#00ff00"]]}),
            json!({"source": {"stops": [{"location": 2, "color": [0, 1, 0]}], "midpoints": [], "smoothness": 1, "method": "perceptual"}, "reverse": true}),
        ] {
            let mut s = colourful("rgb", depth);
            s.execute("select.rect", json!({"x": 0, "y": 0, "width": 8, "height": 16})).unwrap();
            let before = pixels(&s);
            let steps = s.active().unwrap().history.past_len();
            s.execute(EDIT, params).unwrap();
            let after = pixels(&s);
            for i in [0, 2] {
                assert_eq!(&after[i][..3], &[0.0, 1.0, 0.0], "{depth}-bit selected pixel {i}");
                assert_eq!(after[i][3], before[i][3]);
            }
            for i in [1, 3] {
                assert_eq!(after[i], before[i], "{depth}-bit unselected pixel {i}");
            }
            let history = &s.active().unwrap().history;
            assert_eq!(history.past_len(), steps + 1);
            assert_eq!(history.undo_label(), Some("Gradient Map"));
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(pixels(&s), before);
        }
    }
}

#[test]
fn gradient_map_script_single_stop_is_editable_and_survives_a_psd_round_trip() {
    for params in [json!({"stops": [[0.4, "#00ff00"]]}), json!({"source": {"stops": [[0.4, "#00ff00"]], "method": "bogus"}})] {
        let mut s = colourful("rgb", 8);
        s.execute(CREATE, params.clone()).unwrap();
        s.execute("layer.setAdjustment", json!({"reverse": true})).unwrap();
        let state = s.active().unwrap();
        let layer = state.doc.layer(state.active_layer.unwrap()).unwrap();
        let photocraft_doc::LayerContent::Adjustment(adjustment) = &layer.content else { panic!("expected adjustment layer") };
        let actual = to_params(adjustment);
        assert_eq!(actual["stops"], json!([[0.0, "#00ff00"], [1.0, "#00ff00"]]));
        assert_eq!(actual["reverse"], true);
        if params.get("source").is_some() {
            assert_eq!(actual["source"]["method"], "classic");
            assert_eq!(actual["source"]["stops"], actual["stops"]);
            assert_eq!(actual["source"]["midpoints"], json!([0.5]));
        }
        let psd = photocraft_io::document_to_psd(&state.doc).unwrap();
        let (reopened, _) = photocraft_io::psd_to_document(&psd);
        let reopened = reopened
            .layers
            .iter()
            .find_map(|layer| match &layer.content {
                photocraft_doc::LayerContent::Adjustment(adjustment) => Some(to_params(adjustment)),
                _ => None,
            })
            .unwrap();
        assert_eq!(reopened["stops"], actual["stops"]);
        assert_eq!(reopened["reverse"], true);
    }
}

/// An unknown method draws Classic, and every command that takes one says so in its result.
#[test]
fn gradient_map_unknown_method_is_reported_in_the_result() {
    let source = |method: serde_json::Value| json!({"source": {"stops": [[0, "#102030"], [1, "#ffcc33"]], "method": method}});
    for (method, warned) in [(json!("wavy"), true), (json!(""), true), (json!(42), true), (json!("LINEAR"), false), (json!(null), false)] {
        let mut s = colourful("rgb", 8);
        let edited = s.execute(EDIT, source(method.clone())).unwrap();
        let created = s.execute(CREATE, source(method.clone())).unwrap();
        assert!(created["layer"].is_u64(), "{created}");
        let set = s.execute("layer.setAdjustment", source(method.clone())).unwrap();
        for r in [edited, created, set] {
            let said = r["warnings"].as_array().is_some_and(|w| w.iter().any(|w| w.as_str().unwrap().contains("source.method")));
            assert_eq!(said, warned, "{method}: {r}");
        }
    }
}

#[test]
fn gradient_map_script_rejects_invalid_stop_counts_and_values_without_an_edit() {
    let mut s = colourful("rgb", 8);
    let before = pixels(&s);
    let steps = s.active().unwrap().history.past_len();
    for stops in [json!("not a list"), json!([]), json!(vec![json!([0, "#00ff00"]); 65]), json!([[0, "bad color"]]), json!([["invalid location", "#00ff00"]])] {
        for command in [EDIT, CREATE] {
            for params in [json!({"stops": stops}), json!({"source": {"stops": stops}})] {
                assert!(matches!(s.execute(command, params.clone()), Err(EngineError::BadParams { .. })), "{command}: {params}");
            }
        }
    }
    assert!(matches!(s.execute(EDIT, json!({"source": {"stops": [[0, "#00ff00"]], "midpoints": [0.5]}})), Err(EngineError::BadParams { .. })));
    assert_eq!(s.active().unwrap().history.past_len(), steps);
    assert_eq!(pixels(&s), before);
}
