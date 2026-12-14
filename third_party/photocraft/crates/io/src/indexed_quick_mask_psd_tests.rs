//! An Indexed Color document saved as PSD in Quick Mask reopens as Indexed Color, in Quick Mask
//! (#19866).

use craft_psd::{ColorMode as PsdMode, PsdFile};
use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{AlphaChannel, ColorIndicates, ColorTable, Document, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

/// A 16-colour Indexed document in Quick Mask over 50,25-150,75, with a non-default overlay.
fn indexed_in_quick_mask() -> Document {
    let mut doc = Document::with_background("indexed", Size::new(200, 100), ColorMode::Rgb, SampleType::U8, Color::rgba(0.0, 0.0, 0.0, 1.0));
    doc.mode = ColorMode::Indexed;
    doc.color_table = Some(ColorTable { colors: (0..16u8).map(|i| [i * 16, 255 - i * 16, i * 8]).collect(), transparent: None });
    let mut mask = Surface::new(PixelFormat::GRAY8);
    mask.write_region(doc.bounds(), &vec![0.0; doc.size.area() as usize]);
    let area = Rect::new(50, 25, 150, 75);
    mask.write_region(area, &vec![1.0; (area.width() * area.height()) as usize]);
    let mut q = AlphaChannel::new("Quick Mask", mask);
    q.color = Color::rgb(0.0, 1.0, 0.0);
    q.opacity = 0.3;
    q.indicates = ColorIndicates::SelectedAreas;
    doc.quick_mask = Some(q);
    doc
}

#[test]
fn indexed_document_in_quick_mask_reopens_indexed_in_quick_mask() {
    let doc = indexed_in_quick_mask();
    let saved = crate::export(&doc, "x.psd", &crate::ExportOptions::default()).unwrap();
    assert!(!saved.warnings.iter().any(|w| w.contains("written as")), "{:?}", saved.warnings);
    let file = PsdFile::from_bytes(&saved.bytes).unwrap();
    assert_eq!(file.header.color_mode, PsdMode::Indexed);
    assert_eq!(file.alpha_channel_names(), ["Quick Mask"]);

    let back = crate::import("x.psd", &saved.bytes).unwrap().document;
    assert_eq!(back.mode, ColorMode::Indexed);
    assert_eq!(back.color_table, doc.color_table);
    assert!(back.channels.is_empty());
    let (q, saved_q) = (back.quick_mask.as_ref().expect("reopens in Quick Mask"), doc.quick_mask.as_ref().unwrap());
    assert_eq!(q.surface.read_region(back.bounds()), saved_q.surface.read_region(doc.bounds()));
    assert_eq!(q.indicates, saved_q.indicates);
    assert!((q.opacity - saved_q.opacity).abs() < 0.01);
    let (a, b) = (q.color.to_rgb(), saved_q.color.to_rgb());
    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.01), "{a:?} vs {b:?}");
    assert!(q.spot.is_none());
}

/// Not measured: an Indexed document with an alpha channel besides its Quick Mask is still
/// written like the others.
#[test]
fn indexed_document_with_alpha_channels_keeps_the_generic_writer() {
    let mut doc = indexed_in_quick_mask();
    doc.channels.push(AlphaChannel::new("Alpha 1", Surface::new(PixelFormat::GRAY8)));
    assert!(crate::palette_map::document_to_psd(&doc, false, None, None).unwrap().is_none());
}
