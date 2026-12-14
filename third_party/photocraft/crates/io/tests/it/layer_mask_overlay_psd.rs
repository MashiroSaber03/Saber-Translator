//! #20336: a PSD keeps its Layer Mask Display Options (the rubylith's colour and opacity) in the
//! global layer mask info, so a reopened file shows the overlay as it was saved.

use craft_psd::file::GlobalLayerMask;
use craft_psd::testgen;
use craft_psd::{Compression, PsdFile, Version};
use photocraft_doc::{Color, MaskOverlay};
use photocraft_io::*;

/// The record the reference application wrote for a document at blue 60 %: colour space 0 (RGB),
/// 16-bit components, opacity in percent, kind 128 and its filler.
const BLUE_60: [u8; 16] = [0, 0, 0, 0, 0, 0, 0xff, 0xff, 0, 0, 0, 60, 0x80, 0, 0, 0];

fn reopen(f: &PsdFile) -> photocraft_doc::Document {
    psd_to_document(&PsdFile::from_bytes(&f.to_bytes().unwrap()).unwrap()).0
}

fn close(a: MaskOverlay, b: MaskOverlay) -> bool {
    let (ca, cb) = (a.color.to_rgb(), b.color.to_rgb());
    (0..3).all(|i| (ca[i] - cb[i]).abs() < 1e-3) && (a.opacity - b.opacity).abs() < 1e-3
}

#[test]
fn a_reference_file_opens_with_its_overlay() {
    let mut f = testgen::small(Version::Psd, Compression::Raw);
    f.global_layer_mask = Some(GlobalLayerMask { data: BLUE_60.to_vec() });
    let o = reopen(&f).mask_overlay.expect("the file's overlay");
    assert!(close(o, MaskOverlay { color: Color::rgb(0.0, 0.0, 1.0), opacity: 0.6 }), "{o:?}");
}

#[test]
fn save_and_reopen_keeps_the_overlay() {
    let (mut d, _) = psd_to_document(&testgen::small(Version::Psd, Compression::Raw));
    let green = MaskOverlay { color: Color::rgb(0.0, 1.0, 0.0), opacity: 0.3 };
    d.mask_overlay = Some(green);
    let back = reopen(&document_to_psd(&d).unwrap()).mask_overlay.expect("saved overlay");
    assert!(close(back, green), "{back:?}");
    // Another value saves as itself, not as the one before.
    d.mask_overlay = Some(MaskOverlay { color: Color::rgb(1.0, 1.0, 0.0), opacity: 0.85 });
    let again = reopen(&document_to_psd(&d).unwrap()).mask_overlay.expect("saved overlay");
    assert!(close(again, d.mask_overlay.unwrap()) && !close(again, green), "{again:?}");
}

#[test]
fn a_file_without_the_record_leaves_it_to_the_session() {
    let mut f = testgen::small(Version::Psd, Compression::Raw);
    for mask in [None, Some(GlobalLayerMask::default())] {
        f.global_layer_mask = mask;
        assert_eq!(reopen(&f).mask_overlay, None);
    }
    // A colour space other than RGB is not read (not measured).
    let mut lab = BLUE_60;
    lab[1] = 7;
    f.global_layer_mask = Some(GlobalLayerMask { data: lab.to_vec() });
    assert_eq!(reopen(&f).mask_overlay, None);
}

#[test]
fn a_record_cut_before_its_kind_is_not_read() {
    let mut f = testgen::small(Version::Psd, Compression::Raw);
    f.global_layer_mask = Some(GlobalLayerMask { data: BLUE_60[..13].to_vec() });
    assert!(reopen(&f).mask_overlay.is_some(), "the record through its kind byte reads");
    f.global_layer_mask = Some(GlobalLayerMask { data: BLUE_60[..12].to_vec() });
    assert_eq!(reopen(&f).mask_overlay, None);
}

#[test]
fn a_document_without_layers_keeps_its_overlay() {
    let mut d = photocraft_doc::Document::new("Flat", photocraft_doc::Size::new(2, 2), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
    assert!(d.layers.is_empty() && d.metadata.psd_global_blocks.is_empty());
    let teal = MaskOverlay { color: Color::rgb(0.0, 0.5, 0.5), opacity: 0.7 };
    d.mask_overlay = Some(teal);
    let back = reopen(&document_to_psd(&d).unwrap()).mask_overlay.expect("saved overlay");
    assert!(close(back, teal), "{back:?}");
}
