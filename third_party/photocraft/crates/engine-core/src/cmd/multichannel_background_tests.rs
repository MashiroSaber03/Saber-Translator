use photocraft_color::{ColorMode, PixelFormat};
use photocraft_doc::{AlphaChannel, Document};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::json;

use crate::Session;

fn session(depth: u64) -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 3, "height": 2, "mode": "cmyk", "depth": depth, "background": "white"})).unwrap();
    session
        .edit("fixture", |doc, active| {
            let bounds = doc.bounds();
            let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            surface.write_region(bounds, &[0.0, 0.25, 0.5, 0.75, 1.0].repeat(6));
            let mut alpha = Surface::new(PixelFormat::new(ColorMode::Grayscale, doc.depth, false));
            alpha.write_region(bounds, &[0.25; 6]);
            doc.channels.push(AlphaChannel::new("Selection", alpha));
            Ok(())
        })
        .unwrap();
    session
}

fn doc(session: &Session) -> &Document {
    &session.active().unwrap().doc
}

fn assert_background(doc: &Document) {
    assert_eq!(doc.layers.len(), 1);
    let background = doc.background().expect("Multichannel keeps its Background row");
    assert_eq!(background.name, "Background");
    assert!(background.visible);
    assert!(background.locks.transparency && background.locks.position);
    let surface = background.surface().unwrap();
    assert_eq!(surface.format(), doc.pixel_format());
    assert!(surface.content_bounds().is_empty(), "the channels own the image pixels");
}

fn assert_channels_equal(left: &Document, right: &Document, tolerance: f32) {
    assert_eq!(left.channels.len(), right.channels.len());
    for (a, b) in left.channels.iter().zip(&right.channels) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.spot.map(|(ink, _)| ink.to_rgba8()), b.spot.map(|(ink, _)| ink.to_rgba8()));
        for (a, b) in a.surface.read_region(left.bounds()).iter().zip(b.surface.read_region(right.bounds())) {
            assert!((a - b).abs() <= tolerance, "channel pixels changed: {a} vs {b}");
        }
    }
}

#[test]
fn conversion_keeps_a_selected_locked_background_and_the_original_channel_pixels() {
    for depth in [8, 16, 32] {
        let mut session = session(depth);
        let before = doc(&session).clone();
        let pixels = before.background().unwrap().surface().unwrap().read_region(before.bounds());
        let (pixels, remainder) = pixels.as_chunks::<5>();
        assert!(remainder.is_empty(), "the CMYK fixture has five samples per pixel");
        session.execute("image.mode.multichannel", json!({})).unwrap();
        let after = doc(&session);
        assert_eq!(after.mode, ColorMode::Multichannel);
        assert_background(after);
        assert_eq!(session.active().unwrap().active_layer, Some(after.layers[0].id));
        assert_eq!(after.channels.len(), 5);
        assert_eq!(super::ink_names(after), ["Cyan", "Magenta", "Yellow", "Black"]);
        for (channel, ink) in after.channels.iter().take(4).enumerate() {
            let values = ink.surface.read_region(after.bounds());
            assert_eq!(values.len(), pixels.len(), "every source pixel has one ink sample");
            for (value, pixel) in values.iter().zip(pixels) {
                assert_eq!(*value, pixel[channel]);
            }
        }
        assert_eq!(after.channels[4].name, before.channels[0].name);
        assert_eq!(after.channels[4].surface.read_region(after.bounds()), before.channels[0].surface.read_region(before.bounds()));
        session.execute("edit.undo", json!({})).unwrap();
        assert_eq!(doc(&session).mode, ColorMode::Cmyk);
        session.execute("edit.redo", json!({})).unwrap();
        assert_background(doc(&session));
    }
}

#[test]
fn background_leaves_the_ink_render_and_channel_edits_unchanged() {
    for depth in [8, 16, 32] {
        let mut session = session(depth);
        session.execute("image.mode.multichannel", json!({})).unwrap();
        for edited in [false, true] {
            if edited {
                session
                    .edit("ink", |doc, _| {
                        doc.channels[0].surface.write_region(Rect::new(1, 0, 2, 1), &[0.75]);
                        Ok(())
                    })
                    .unwrap();
            }
            let mut legacy = doc(&session).clone();
            legacy.layers.clear();
            assert_eq!(photocraft_compose::flatten(doc(&session)).px, photocraft_compose::flatten(&legacy).px);
        }
    }
}

#[test]
fn conversion_back_keeps_the_same_channel_and_appearance_results() {
    for depth in [8, 16, 32] {
        for target in ["image.mode.cmyk", "image.mode.rgb"] {
            let mut with_background = session(depth);
            let mut legacy = session(depth);
            for session in [&mut with_background, &mut legacy] {
                session.execute("image.mode.multichannel", json!({})).unwrap();
            }
            legacy
                .edit("old representation", |doc, active| {
                    doc.layers.clear();
                    *active = None;
                    Ok(())
                })
                .unwrap();
            assert_eq!(with_background.execute(target, json!({})).unwrap(), legacy.execute(target, json!({})).unwrap());
            let actual = doc(&with_background);
            let expected = doc(&legacy);
            assert_eq!(actual.mode, expected.mode);
            assert_eq!(actual.layers[0].surface().unwrap().read_region(actual.bounds()), expected.layers[0].surface().unwrap().read_region(expected.bounds()));
            assert_channels_equal(actual, expected, 0.0);
        }
    }
}

#[test]
fn native_save_reopens_the_background_and_psd_keeps_the_existing_channel_representation() {
    for depth in [8, 16] {
        let mut session = session(depth);
        session.execute("image.mode.multichannel", json!({})).unwrap();
        let original = doc(&session);
        let native = photocraft_format::save_to_bytes(original, &Default::default()).unwrap();
        let reopened = photocraft_format::load_from_bytes(&native).unwrap();
        assert_background(&reopened);
        assert_channels_equal(original, &reopened, 0.0);
        let psd = photocraft_io::export(original, "image.psd", &Default::default()).unwrap();
        assert!(!psd.warnings.iter().any(|warning| warning.contains("layers were not written")));
        let reopened = photocraft_io::import("image.psd", &psd.bytes).unwrap().document;
        assert!(reopened.layers.is_empty(), "mode-7 PSD still stores channel planes alone");
        assert_channels_equal(original, &reopened, 1.0 / 255.0);
        let actual = photocraft_compose::flatten(&reopened);
        let expected = photocraft_compose::flatten(original);
        for (a, b) in actual.px.iter().zip(&expected.px) {
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() <= 1.0 / 255.0);
            }
        }
    }
}

#[test]
fn layer_new_keeps_the_layer_from_background_slot_greyed() {
    let mut session = session(8);
    session.execute("image.mode.multichannel", json!({})).unwrap();
    // Layer › New shows Layer from Background… in that slot while the document has a Background.
    assert!(doc(&session).background().is_some());
    assert!(!session.is_enabled("layer.new.layerFromBackground"));
    assert!(session.execute("layer.new.layerFromBackground", json!({})).is_err());
    assert_background(doc(&session));
}

#[test]
fn pixel_edits_of_the_background_are_refused_and_the_inks_stay() {
    for depth in [8, 16, 32] {
        let mut session = session(depth);
        session.execute("image.mode.multichannel", json!({})).unwrap();
        let before = doc(&session).clone();
        // Without the row these found no active layer; the empty row must not turn them into
        // edits that report success and change nothing.
        for id in ["image.adjustments.invert", "filter.blur.gaussianBlur", "edit.clear"] {
            assert!(!session.is_enabled(id), "{depth}-bit {id} is greyed");
            let error = session.execute(id, json!({})).unwrap_err().to_string();
            assert!(error.contains("channel"), "{depth}-bit {id}: {error}");
        }
        assert_background(doc(&session));
        assert!(doc(&session).is_multichannel_inks_only());
        assert_channels_equal(&before, doc(&session), 0.0);
    }
}
