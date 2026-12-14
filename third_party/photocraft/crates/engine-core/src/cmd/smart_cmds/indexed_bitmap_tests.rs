use super::{ColorMode, Document, Layer, LayerContent, SO, SampleType, Session, SmartObject, SmartSource, specs};
use photocraft_color::Color;
use photocraft_geom::{Affine, Size};
use serde_json::{Value, json};
use std::sync::Arc;

const CONVERT: &str = "layer.smartObjects.convertToSmartObject";
const UPDATE_ALL: &str = "layer.smartObjects.updateAllModifiedContent";

fn document(mode: ColorMode, depth: SampleType) -> Document {
    Document::with_background("Mode", Size::new(8, 8), mode, depth, Color::rgb(0.5, 0.5, 0.5))
}

fn session(doc: Document) -> Session {
    let mut s = crate::session();
    s.add_document(doc, None);
    s
}

#[test]
fn bitmap_and_indexed_disable_new_smart_objects_even_with_an_explicit_target() {
    for (mode, label) in [(ColorMode::Bitmap, "Bitmap"), (ColorMode::Indexed, "Indexed Color")] {
        let mut s = session(document(mode, SampleType::U8));
        for spec in specs().into_iter().filter(|spec| spec.menu == SO) {
            assert!(!s.is_enabled(spec.id), "{mode:?} enabled {}", spec.id);
        }

        let state = s.active().unwrap();
        let doc = state.doc.clone();
        let active = state.active_layer.unwrap();
        let history = state.history.past_len();
        for params in [Value::Null, json!({"layer": active.0})] {
            let refusal = s.execute(CONVERT, params).unwrap_err().to_string();
            assert!(refusal.contains(label), "{refusal}");
            let state = s.active().unwrap();
            assert!(Arc::ptr_eq(&state.doc, &doc));
            assert_eq!(state.active_layer, Some(active));
            assert_eq!(state.history.past_len(), history);
        }
    }
}

#[test]
fn supported_document_modes_keep_their_smart_object_commands_at_each_depth() {
    for mode in [ColorMode::Rgb, ColorMode::Cmyk, ColorMode::Lab, ColorMode::Grayscale] {
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let s = session(document(mode, depth));
            assert!(s.is_enabled(CONVERT), "{mode:?}/{depth:?}");
            assert!(s.is_enabled(UPDATE_ALL), "{mode:?}/{depth:?}");
        }
    }
}

#[test]
fn an_existing_smart_object_retains_its_content_commands() {
    for mode in [ColorMode::Bitmap, ColorMode::Indexed] {
        let mut doc = document(mode, SampleType::U8);
        let source = SmartSource::Embedded { file_name: "Existing.pcraft".into(), bytes: Arc::new(Vec::new()) };
        let layer = Layer::new("Existing", LayerContent::Smart(SmartObject::new(source, Affine::translate(0.0, 0.0), None)));
        let id = doc.insert_above(None, layer);
        let mut s = session(doc);
        s.execute("layer.select", json!({"layer": id.0})).unwrap();

        assert!(s.is_enabled("layer.smartObjects.editContents"), "{mode:?}");
        assert!(s.is_enabled(UPDATE_ALL), "{mode:?}");
    }
}
