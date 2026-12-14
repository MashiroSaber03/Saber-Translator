use photocraft_codecs::{ChannelLayout, Image, SampleType};
use photocraft_doc::Layer;
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

/// Tags the document with the gamma-encoded sRGB profile. Assign Profile can't give a 32-bit document that tag (it
/// assigns sRGB's linear variant, #14239), but a 32-bit file can carry it.
fn tag_gamma_srgb(session: &mut Session) {
    session
        .edit("Embedded sRGB", |doc, _| {
            doc.icc_profile = Some(craft_cms::Builtin::Srgb.profile().to_bytes());
            Ok(())
        })
        .unwrap();
}

fn document(depth: u32, background: &str, alpha: f32) -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 4, "height": 1, "depth": depth, "background": background})).unwrap();
    session
        .edit("Paint samples", |doc, _| {
            let fmt = doc.pixel_format();
            let mut layer = Layer::raster("Samples", fmt);
            let surface = layer.surface_mut().unwrap();
            for (x, rgb) in [(0, [200_u8, 30, 30]), (1, [30, 30, 200]), (2, [0, 0, 0])] {
                let [r, g, b] = rgb.map(|v| f32::from(v) / 255.0);
                surface.fill_rect(Rect::new(x, 0, x + 1, 1), &photocraft_raster::from_rgba(&fmt, [r, g, b, alpha]));
            }
            doc.insert_above(None, layer);
            Ok(())
        })
        .unwrap();
    assert!(session.active().unwrap().doc.icc_profile.is_none());
    session
}

fn export_png(session: &mut Session, convert_to_srgb: bool) -> Image {
    export_image(session, "quick.png", convert_to_srgb)
}

fn export_image(session: &mut Session, name: &str, convert_to_srgb: bool) -> Image {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    session.execute("file.export.exportPreferences", json!({"convertToSrgb": convert_to_srgb})).unwrap();
    let active = session.active().unwrap();
    let (document, history, dirty) = (active.doc.clone(), active.history.past_len(), active.is_dirty());
    session.execute("file.export.quickExport", json!({"path": path.to_str().unwrap()})).unwrap();
    let active = session.active().unwrap();
    assert_eq!(active.doc, document);
    assert_eq!(active.history.past_len(), history);
    assert_eq!(active.is_dirty(), dirty);
    let encoded = photocraft_codecs::decode(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(encoded.sample_type(), SampleType::U8);
    encoded
}

#[test]
fn rgb_png_encodes_linear_samples_only_at_32_bits() {
    for (depth, high, low) in [(8, 200, 30), (16, 200, 30), (32, 229, 96)] {
        let image = export_png(&mut document(depth, "white", 1.0), true);
        assert_eq!(image.layout(), ChannelLayout::Rgb, "{depth} bits");
        assert_eq!(image.data(), &[high, low, low, low, low, high, 0, 0, 0, 255, 255, 255], "{depth} bits");
    }
}

#[test]
fn png_keeps_alpha_and_respects_profile_and_conversion_preferences() {
    let image = export_png(&mut document(32, "transparent", 0.5), true);
    assert_eq!(image.layout(), ChannelLayout::Rgba);
    assert_eq!(&image.data()[..8], &[229, 96, 96, 128, 96, 96, 229, 128]);

    let image = export_png(&mut document(32, "white", 1.0), false);
    assert_eq!(&image.data()[..6], &[200, 30, 30, 30, 30, 200]);

    let mut tagged = document(32, "white", 1.0);
    tag_gamma_srgb(&mut tagged);
    let image = export_png(&mut tagged, true);
    assert_eq!(&image.data()[..6], &[200, 30, 30, 30, 30, 200]);
}

#[test]
fn quick_jpeg_encodes_untagged_rgb32_when_srgb_conversion_is_enabled() {
    for (depth, convert_to_srgb, tagged, expected) in
        [(32, true, false, 96_u8), (32, false, false, 30), (32, true, true, 30), (16, true, false, 30), (8, true, false, 30)]
    {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 16, "height": 16, "depth": depth, "background": "white"})).unwrap();
        session
            .edit("Paint a neutral midtone", |doc, _| {
                let fmt = doc.pixel_format();
                let bounds = doc.bounds();
                let surface = doc.layers[0].surface_mut().unwrap();
                let gray = 30.0 / 255.0;
                surface.fill_rect(bounds, &photocraft_raster::from_rgba(&fmt, [gray, gray, gray, 1.0]));
                Ok(())
            })
            .unwrap();
        assert!(session.active().unwrap().doc.icc_profile.is_none());
        if tagged {
            tag_gamma_srgb(&mut session);
        }
        session.execute("file.export.exportPreferences", json!({"quickExportFormat": "jpg", "jpegQuality": 100})).unwrap();
        let image = export_image(&mut session, "quick.jpg", convert_to_srgb).convert(ChannelLayout::Rgb, SampleType::U8);
        assert_eq!(image.data().len(), 16 * 16 * 3);
        let center = (8 * 16 + 8) * 3;
        for &channel in &image.data()[center..center + 3] {
            assert!(channel.abs_diff(expected) <= 2, "{depth} bits, convert={convert_to_srgb}, tagged={tagged}: {channel}, expected {expected}");
        }
    }
}

#[test]
fn quick_jpeg_mattes_translucent_rgb32_before_the_srgb_transfer() {
    for (background, convert_to_srgb, expected) in [("transparent", true, 188_u8), ("white", true, 188), ("transparent", false, 128)] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 16, "height": 16, "depth": 32, "background": background})).unwrap();
        session
            .edit("Paint half-transparent black", |doc, _| {
                let fmt = doc.pixel_format();
                let mut layer = Layer::raster("Black", fmt);
                layer.surface_mut().unwrap().fill_rect(doc.bounds(), &photocraft_raster::from_rgba(&fmt, [0.0, 0.0, 0.0, 0.5]));
                doc.insert_above(None, layer);
                Ok(())
            })
            .unwrap();
        session.execute("file.export.exportPreferences", json!({"quickExportFormat": "jpg", "jpegQuality": 100})).unwrap();
        let image = export_image(&mut session, "quick.jpg", convert_to_srgb).convert(ChannelLayout::Rgb, SampleType::U8);
        let center = (8 * 16 + 8) * 3;
        for &channel in &image.data()[center..center + 3] {
            assert!(channel.abs_diff(expected) <= 2, "{background}, convert={convert_to_srgb}: {channel}, expected {expected}");
        }
    }
}
