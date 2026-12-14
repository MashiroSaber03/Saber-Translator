//! #17416: only TIFF carries the measurement-scale resource among the flat formats.
use std::sync::Arc;

use craft_psd::ImageResource;
use craft_psd::tiff::{resources_from_bytes, resources_to_bytes};
use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{AlphaChannel, Document, Layer, MeasurementScale};
use photocraft_geom::Size;
use photocraft_io::{ExportOptions, annotations_map, export, import};
use photocraft_raster::Surface;

const SCALE: u16 = annotations_map::MEASUREMENT_SCALE;

fn scale() -> MeasurementScale {
    MeasurementScale { pixel_length: 100.0, logical_length: 2.0, units: "cm".into() }
}

fn document(mode: ColorMode, depth: SampleType, layered: bool) -> Document {
    let mut doc = Document::with_background("Scale", Size::new(3, 2), mode, depth, Color::WHITE);
    doc.measurement.scale = scale();
    if layered {
        doc.layers.push(Layer::raster("Top", doc.pixel_format()));
    }
    doc
}

fn tiff(doc: &Document, layered: bool) -> Vec<u8> {
    export(doc, "scale.tif", &ExportOptions { tiff_layers: layered, ..Default::default() }).unwrap().bytes
}

fn resources(bytes: &[u8]) -> Vec<ImageResource> {
    photocraft_codecs::tiff_photoshop_tags(bytes).0.map(|r| resources_from_bytes(r).unwrap().0).unwrap_or_default()
}

#[test]
fn flat_and_layered_tiff_keep_scale_at_each_depth_with_and_without_extra_channels() {
    for mode in [ColorMode::Rgb, ColorMode::Grayscale] {
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            for layered in [false, true] {
                for extras in [false, true] {
                    let mut doc = document(mode, depth, layered);
                    if extras {
                        let mut surface = Surface::new(PixelFormat::new(ColorMode::Grayscale, depth, false));
                        surface.fill_rect(doc.bounds(), &[0.5]);
                        doc.channels.push(AlphaChannel::new("Selection", surface));
                    }
                    let bytes = tiff(&doc, layered);
                    assert_eq!(photocraft_codecs::tiff_photoshop_tags(&bytes).1.is_some(), layered);
                    let res = resources(&bytes);
                    assert_eq!(res.iter().filter(|r| r.id == SCALE).count(), 1);
                    if extras {
                        assert!(res.iter().any(|r| r.id == 1045), "scale must not replace channel resources");
                    }
                    // Format detection, not the filename, chooses the TIFF-only scale import.
                    let back = import("image.data", &bytes).unwrap().document;
                    assert_eq!(back.measurement.scale, doc.measurement.scale, "{mode:?}/{depth:?}/{layered}/{extras}");
                    assert_eq!(back.channels.len(), usize::from(extras));
                    if extras {
                        assert_eq!(back.channels[0].name, "Selection");
                    }
                }
            }
        }
    }
}

#[test]
fn default_scale_adds_neither_a_resource_nor_a_flat_tiff_resource_tag() {
    for layered in [false, true] {
        let mut doc = document(ColorMode::Rgb, SampleType::U8, layered);
        doc.measurement.scale = MeasurementScale::default();
        let bytes = tiff(&doc, layered);
        assert!(!resources(&bytes).iter().any(|r| r.id == SCALE));
        if !layered {
            assert!(photocraft_codecs::tiff_photoshop_tags(&bytes).0.is_none());
        }
        assert!(import("scale.tif", &bytes).unwrap().document.measurement.scale.is_default());
    }
}

#[test]
fn other_flat_formats_keep_their_output_and_default_import_scale() {
    let doc = document(ColorMode::Rgb, SampleType::U8, false);
    let mut default = doc.clone();
    default.measurement.scale = MeasurementScale::default();
    for name in ["scale.png", "scale.jpg", "scale.bmp"] {
        let bytes = export(&doc, name, &Default::default()).unwrap().bytes;
        assert_eq!(bytes, export(&default, name, &Default::default()).unwrap().bytes, "{name}");
        assert!(import(name, &bytes).unwrap().document.measurement.scale.is_default());
    }
}

#[test]
fn preserved_scale_bytes_survive_and_edits_replace_or_remove_them_once() {
    use craft_psd::descriptor::{Descriptor, UnicodeString, Value, VersionedDescriptor};
    let raw = VersionedDescriptor::new(
        Descriptor::new("null")
            .with("pixelLength", Value::Double(100.0))
            .with("logicalLength", Value::Double(2.0))
            .with("logicalUnits", Value::Text(UnicodeString::new("cm")))
            .with("unknown", Value::Integer(7)),
    )
    .to_bytes();
    for layered in [false, true] {
        let mut doc = document(ColorMode::Rgb, SampleType::U8, layered);
        doc.metadata.psd_resources.push((SCALE, "scale label".into(), Arc::new(raw.clone())));
        let first = tiff(&doc, layered);
        let mut back = import("scale.tif", &first).unwrap().document;
        let again = resources(&tiff(&back, layered));
        let resource = again.iter().find(|r| r.id == SCALE).unwrap();
        assert_eq!(resource.data, raw);
        assert_eq!(resource.name.as_slice(), b"scale label");
        back.measurement.scale.logical_length = 3.0;
        let changed = resources(&tiff(&back, layered));
        assert_eq!(changed.iter().filter(|r| r.id == SCALE).count(), 1);
        assert_eq!(annotations_map::scale_from_resource(&changed.iter().find(|r| r.id == SCALE).unwrap().data), Some(back.measurement.scale.clone()));
        back.measurement.scale = MeasurementScale::default();
        assert!(!resources(&tiff(&back, layered)).iter().any(|r| r.id == SCALE));
    }
}

#[test]
fn malformed_scale_data_opens_with_default_and_keeps_the_opaque_resource() {
    let bytes = tiff(&document(ColorMode::Rgb, SampleType::U8, false), false);
    let mut image = photocraft_codecs::decode(&bytes).unwrap();
    let raw = vec![0, 0, 0, 16, 1];
    image.meta.photoshop_resources = Some(resources_to_bytes(&[ImageResource::new(SCALE, raw.clone())]).unwrap());
    let bytes = photocraft_codecs::encode(&image, photocraft_codecs::Format::Tiff, &Default::default()).unwrap();
    let back = import("broken.tif", &bytes).unwrap().document;
    assert!(back.measurement.scale.is_default());
    assert_eq!(resources(&tiff(&back, false)).iter().find(|r| r.id == SCALE).unwrap().data, raw);
    image.meta.photoshop_resources = Some(vec![0xff; 3]);
    let bytes = photocraft_codecs::encode(&image, photocraft_codecs::Format::Tiff, &Default::default()).unwrap();
    assert!(import("broken.tif", &bytes).unwrap().document.measurement.scale.is_default());
}

#[test]
fn a_damaged_layer_tag_still_restores_the_composites_measurement_scale() {
    let doc = document(ColorMode::Rgb, SampleType::U8, true);
    let mut image = photocraft_codecs::decode(&tiff(&doc, true)).unwrap();
    image.meta.photoshop_layers = Some(vec![0xff; 3]);
    let bytes = photocraft_codecs::encode(&image, photocraft_codecs::Format::Tiff, &Default::default()).unwrap();
    let back = import("broken-layer.tif", &bytes).unwrap();
    assert!(!back.warnings.is_empty());
    assert_eq!(back.document.measurement.scale, scale());
}

#[test]
fn flat_tiff_preserves_raw_pascal_scale_names_through_both_import_paths() {
    let raw = annotations_map::write_scale_resource(&scale());
    for extras in [false, true] {
        let mut doc = document(ColorMode::Rgb, SampleType::U8, false);
        if extras {
            let mut surface = Surface::new(PixelFormat::new(ColorMode::Grayscale, SampleType::U8, false));
            surface.fill_rect(doc.bounds(), &[0.5]);
            doc.channels.push(AlphaChannel::new("Selection", surface));
        }
        for name in [b"scale label".to_vec(), vec![0xe9], vec![0xff], vec![0xc3, 0xa9], (0x80..=0xff).collect()] {
            let mut image = photocraft_codecs::decode(&tiff(&doc, false)).unwrap();
            let mut res = image.meta.photoshop_resources.as_deref().map(|bytes| resources_from_bytes(bytes).unwrap().0).unwrap_or_default();
            res.retain(|resource| resource.id != SCALE);
            let mut scale_resource = ImageResource::new(SCALE, raw.clone());
            scale_resource.name = name.clone();
            res.push(scale_resource);
            image.meta.photoshop_resources = Some(resources_to_bytes(&res).unwrap());
            let mut bytes = photocraft_codecs::encode(&image, photocraft_codecs::Format::Tiff, &Default::default()).unwrap();
            for _ in 0..3 {
                let back = import("scale.tif", &bytes).unwrap().document;
                assert_eq!(back.measurement.scale, scale());
                assert_eq!(back.channels.len(), usize::from(extras));
                bytes = tiff(&back, false);
                let res = resources(&bytes);
                let scale_resource = res.iter().find(|resource| resource.id == SCALE).unwrap();
                assert_eq!(scale_resource.name, name, "extras={extras}: names are legacy bytes, even when they resemble UTF-8");
                assert_eq!(scale_resource.data, raw);
            }
        }
    }
}
