//! The Layers row menu has one frame entry, as in the reference (#17327): "Convert to Frame" (no
//! ellipsis) on type and shape rows, "Frame from Layers…" on every other row.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Layer, LayerContent, ShapeLayer, TextLayer};

use super::entries;

const FROM_LAYERS: &str = "layer.new.frameFromLayers";
const CONVERT: &str = "layer.frame.convert";

/// The row menu's frame entries as (label, id).
fn frame_entries(l: &Layer, multi: bool) -> Vec<(&'static str, &'static str)> {
    entries(l, multi, false).into_iter().flatten().filter(|e| e.1 == FROM_LAYERS || e.1 == CONVERT).collect()
}

#[test]
fn one_frame_entry_per_row() {
    let pixels = Layer::raster("Red", PixelFormat::new(ColorMode::Rgb, SampleType::U8, true));
    let text = Layer::new("Text", LayerContent::Text(TextLayer::default()));
    let shape = Layer::new("Rect", LayerContent::Shape(ShapeLayer::default()));
    let group = Layer::group("Group 1", vec![]);
    assert_eq!(frame_entries(&pixels, false), [("Frame from Layers…", FROM_LAYERS)]);
    assert_eq!(frame_entries(&group, false), [("Frame from Layers…", FROM_LAYERS)]);
    assert_eq!(frame_entries(&text, false), [("Convert to Frame", CONVERT)]);
    assert_eq!(frame_entries(&shape, false), [("Convert to Frame", CONVERT)]);
    // Several selected layers: Frame from Layers, whatever the clicked row is.
    assert_eq!(frame_entries(&text, true), [("Frame from Layers…", FROM_LAYERS)]);
}
