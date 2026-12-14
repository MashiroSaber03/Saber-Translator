use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{AlphaChannel, Document, Layer, LayerContent};
use photocraft_geom::Size;
use photocraft_raster::Surface;

fn document() -> Document {
    let mut doc = Document::new("Multichannel", Size::new(3, 2), ColorMode::Multichannel, SampleType::U8);
    let mut background = Layer::raster("Background", doc.pixel_format());
    background.locks.transparency = true;
    background.locks.position = true;
    doc.layers.push(background);
    doc
}

fn warns_about_layers(doc: &Document) -> bool {
    let (psd, warnings) = super::document_to_psd(doc, false, None, None).unwrap();
    assert!(psd.layers().is_empty());
    warnings.iter().any(|warning| warning.contains("layers were not written"))
}

#[test]
fn an_empty_background_row_needs_no_layer_loss_warning() {
    assert!(!warns_about_layers(&document()));
    let mut renamed = document();
    renamed.layers[0].name = "背景".into();
    assert!(!warns_about_layers(&renamed));
}

#[test]
fn flat_export_prints_the_ink_channels_behind_the_empty_background() {
    for depth in [SampleType::U8, SampleType::U16] {
        let mut doc = document();
        doc.depth = depth;
        doc.layers[0].content = LayerContent::Raster(Surface::new(doc.pixel_format()));
        let mut surface = Surface::new(PixelFormat::new(ColorMode::Grayscale, depth, false));
        surface.fill_rect(doc.bounds(), &[1.0]);
        let mut ink = AlphaChannel::new("Black", surface);
        ink.spot = Some((Color::BLACK, 1.0));
        doc.channels.push(ink);
        let original = photocraft_compose::flatten(&doc).get(0, 0);
        assert!(original[0] < 0.3 && original[3] > 0.99, "fixture: {depth:?}: {original:?}");
        let exported = crate::export(&doc, "ink.png", &Default::default()).unwrap();
        let reopened = crate::import("ink.png", &exported.bytes).unwrap().document;
        let pixel = photocraft_compose::flatten(&reopened).get(0, 0);
        assert!(pixel[0] < 0.3 && pixel[3] > 0.99, "{depth:?}: {pixel:?}");
    }
}

#[test]
fn backgrounds_with_stored_or_default_pixels_still_warn() {
    let mut painted = document();
    let bounds = painted.bounds();
    painted.layers[0].surface_mut().unwrap().fill_rect(bounds, &[1.0; 4]);
    assert!(warns_about_layers(&painted));
    let mut default_pixels = document();
    let format = default_pixels.pixel_format();
    default_pixels.layers[0].content = LayerContent::Raster(Surface::with_default(format, &[1.0; 4]));
    assert!(warns_about_layers(&default_pixels));
}

#[test]
fn other_layer_records_still_warn() {
    let mut extra = document();
    let format = extra.pixel_format();
    extra.layers.push(Layer::raster("Other", format));
    assert!(warns_about_layers(&extra));
    let mut normal = document();
    normal.layers[0].locks.position = false;
    assert!(warns_about_layers(&normal));
}
