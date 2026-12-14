use super::*;

fn document(depth: SampleType) -> Document {
    let mut doc = Document::new("Inks", Size::new(3, 2), ColorMode::Multichannel, depth);
    let mut background = Layer::raster("背景", doc.pixel_format());
    background.locks.transparency = true;
    background.locks.position = true;
    doc.layers.push(background);
    doc
}

#[test]
fn layerless_and_sparse_background_images_use_ink_pixels_at_each_depth() {
    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        let mut doc = document(depth);
        assert!(doc.is_multichannel_inks_only());
        doc.layers.clear();
        assert!(doc.is_multichannel_inks_only());
        doc.mode = ColorMode::Rgb;
        assert!(!doc.is_multichannel_inks_only());
    }
}

#[test]
fn real_pixels_and_default_pixels_keep_the_layer_path() {
    let mut doc = document(SampleType::U8);
    doc.layers[0].surface_mut().unwrap().write_pixel(0, 0, &[1.0; 4]);
    assert!(!doc.is_multichannel_inks_only());
    doc.layers[0].content = LayerContent::Raster(Surface::with_default(doc.pixel_format(), &[1.0; 4]));
    assert!(!doc.is_multichannel_inks_only());
}

#[test]
fn other_layer_structures_keep_the_layer_path() {
    let mut doc = document(SampleType::U8);
    doc.layers[0].locks.position = false;
    assert!(!doc.is_multichannel_inks_only());
    doc.layers[0].locks.position = true;
    doc.layers.push(Layer::raster("Other", doc.pixel_format()));
    assert!(!doc.is_multichannel_inks_only());
}

#[test]
fn transparent_tiles_keep_the_ink_path() {
    // An edit that allocates tiles but writes only transparent pixels leaves the row empty.
    let mut doc = document(SampleType::U8);
    doc.layers[0].surface_mut().unwrap().write_pixel(0, 0, &[0.0; 4]);
    assert!(doc.layers[0].surface().unwrap().tile_count() > 0);
    assert!(doc.is_multichannel_inks_only());
}
