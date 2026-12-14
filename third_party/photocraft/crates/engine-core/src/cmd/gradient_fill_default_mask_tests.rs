use photocraft_doc::{BlendMode, Fill, GradientStyle, LayerContent, LayerId};
use serde_json::{Value, json};

use super::{CREATE, new_layer};
use crate::Session;

const MENU: &str = "layer.newFillLayer.gradient";

fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48, "depth": depth})).unwrap();
    s
}

fn drag() -> Value {
    json!({"from": [8, 8], "to": [56, 40], "style": "radial"})
}

fn fill(s: &mut Session, command: &str, params: Value) -> LayerId {
    LayerId(s.execute(command, params).unwrap()["layer"].as_u64().unwrap())
}

fn set_default_mask(s: &mut Session, enabled: bool) {
    s.edit_prefs(|prefs| {
        prefs.dialogs.insert("ui.layersPanelOptions".into(), json!({"useDefaultMasksOnFillLayers": enabled}));
    });
}

#[test]
fn live_gradient_gets_the_same_reveal_all_mask_as_the_menu_fill() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let history = s.active().unwrap().history.entries().len();
        let id = fill(&mut s, CREATE, drag());
        let state = s.active().unwrap();
        let layer = state.doc.layer(id).unwrap();
        assert!(matches!(&layer.content, LayerContent::Fill(Fill::Gradient { style: GradientStyle::Radial, .. })));
        assert_eq!(layer.blend, BlendMode::Normal);
        assert_eq!(layer.opacity, 1.0);
        let mask = layer.mask.as_ref().expect("the default setting adds a layer mask");
        let format = mask.surface.format();
        assert_eq!(format.sample, state.doc.depth);
        assert!(mask.enabled && mask.linked);
        assert_eq!(mask.surface.tile_count(), 0, "the reveal-all mask stays sparse");
        for (x, y) in [(0, 0), (63, 47), (31, 23)] {
            assert_eq!(mask.value(x, y), 1.0, "{depth}-bit at {x},{y}");
        }
        let names = state.history.entries();
        assert_eq!(names.len(), history + 1);
        assert_eq!(names.last().map(String::as_str), Some("New Gradient Fill Layer"));
        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.active().unwrap().doc.layer(id).is_none());
        s.execute("edit.redo", json!({})).unwrap();
        let menu = fill(&mut s, MENU, json!({}));
        let state = s.active().unwrap();
        let mask = state.doc.layer(menu).unwrap().mask.as_ref().unwrap();
        assert_eq!(mask.surface.format(), format);
        assert_eq!(mask.value(31, 23), state.doc.layer(id).unwrap().mask.as_ref().unwrap().value(31, 23));
    }
}

#[test]
fn disabling_the_default_mask_keeps_an_unselected_gradient_unmasked() {
    let mut s = session(8);
    set_default_mask(&mut s, false);
    for (command, params) in [(CREATE, drag()), (MENU, json!({}))] {
        let id = fill(&mut s, command, params);
        assert!(s.active().unwrap().doc.layer(id).unwrap().mask.is_none(), "{command}");
    }
}

#[test]
fn selection_masks_take_precedence_with_either_preference_value() {
    for depth in [8, 16, 32] {
        for enabled in [false, true] {
            let mut s = session(depth);
            set_default_mask(&mut s, enabled);
            let selection = json!({"x": 16, "y": 12, "width": 32, "height": 24, "feather": 3.0});
            s.execute("select.rect", selection.clone()).unwrap();
            let state = s.active().unwrap();
            let preview = new_layer(&s, &state.doc, &drag()).unwrap();
            let canvas = state.doc.bounds();
            let preview_coverage = preview.mask.unwrap().surface.read_region(canvas);
            assert!(preview_coverage.iter().any(|&value| value > 0.0 && value < 1.0), "test selection has a feathered edge");
            let live = fill(&mut s, CREATE, drag());
            assert!(s.active().unwrap().doc.selection.is_none());
            s.execute("select.rect", selection).unwrap();
            let menu = fill(&mut s, MENU, json!({}));
            let state = s.active().unwrap();
            assert!(state.doc.selection.is_none());
            for id in [live, menu] {
                let mask = state.doc.layer(id).unwrap().mask.as_ref().unwrap();
                assert_eq!(mask.surface.format().sample, state.doc.depth);
                assert_eq!(mask.surface.read_region(canvas), preview_coverage, "{depth}-bit with default mask {enabled}");
            }
        }
    }
}
