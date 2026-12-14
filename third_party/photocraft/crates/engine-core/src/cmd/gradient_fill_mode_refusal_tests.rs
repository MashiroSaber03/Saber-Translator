use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, Fill, LayerContent, LayerId, Size};
use serde_json::{Value, json};

use super::CREATE;
use crate::{EngineError, Session};

fn session(mode: ColorMode, depth: SampleType) -> Session {
    let mut session = crate::session();
    let doc = Document::with_background("Gradient mode", Size::new(64, 64), mode, depth, Color::rgb(1.0, 1.0, 1.0));
    session.add_document(doc, None);
    session
}

fn drag() -> Value {
    json!({"from": [8, 8], "to": [56, 56]})
}

#[test]
fn unsupported_modes_refuse_without_changing_the_document() {
    let cases = [
        (ColorMode::Indexed, "Could not use the gradient tool because it does not work with Indexed Color images (convert image to RGB Color mode to edit)."),
        (ColorMode::Bitmap, "Could not use the gradient tool because it does not work with Bitmap images (convert image to Grayscale mode to edit)."),
        (
            ColorMode::Multichannel,
            "Could not use the gradient tool because it does not work with Multichannel images (convert image to RGB Color mode to edit).",
        ),
    ];

    for (mode, message) in cases {
        let mut session = session(mode, SampleType::U8);
        session.execute("select.all", json!({})).unwrap();
        let state = session.active().unwrap();
        let canvas = state.doc.bounds();
        let selection = state.doc.selection.as_ref().unwrap().read_region(canvas);
        let layers = state.doc.layers.len();
        let active = state.active_layer;
        let steps = state.history.past_len();
        let dirty = state.is_dirty();

        assert_eq!(session.execute(CREATE, drag()).unwrap_err(), EngineError::Other(message.into()), "{mode:?}");

        let state = session.active().unwrap();
        assert_eq!(state.doc.layers.len(), layers, "{mode:?}: no layer added");
        assert_eq!(state.active_layer, active, "{mode:?}: active layer unchanged");
        assert_eq!(state.doc.selection.as_ref().unwrap().read_region(canvas), selection, "{mode:?}: selection unchanged");
        assert_eq!(state.history.past_len(), steps, "{mode:?}: no history state added");
        assert_eq!(state.is_dirty(), dirty, "{mode:?}: dirty state unchanged");
    }
}

#[test]
fn other_modes_keep_creating_gradient_fill_layers() {
    use ColorMode::{Cmyk, Duotone, Grayscale, Lab, Rgb};
    use SampleType::{F32, U8, U16};

    let cases =
        [(Rgb, U8), (Rgb, U16), (Rgb, F32), (Grayscale, U8), (Grayscale, U16), (Grayscale, F32), (Cmyk, U8), (Cmyk, U16), (Lab, U8), (Lab, U16), (Duotone, U8)];

    for (mode, depth) in cases {
        let mut session = session(mode, depth);
        let steps = session.active().unwrap().history.past_len();
        let result = session.execute(CREATE, drag()).unwrap_or_else(|error| panic!("{mode:?}/{depth:?}: {error}"));
        let id = LayerId(result["layer"].as_u64().unwrap());
        let state = session.active().unwrap();
        assert!(matches!(&state.doc.layer(id).unwrap().content, LayerContent::Fill(Fill::Gradient { .. })), "{mode:?}/{depth:?}: gradient fill created");
        assert_eq!(state.history.past_len(), steps + 1, "{mode:?}/{depth:?}: one history state");
    }
}
