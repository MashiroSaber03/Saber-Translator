//! RAW Defaults output sharpening (#17776).

use photocraft_algo::camera_raw::CameraRaw;
use photocraft_raw::testgen::{DngSpec, mosaic};
use serde_json::json;

use crate::prefs::{RawColorSpace, RawSharpen, RawSharpenAmount, SavedPrefsExt};
use crate::{Session, file_cmds};

#[test]
fn saved_media_keep_their_existing_strength_without_an_amount() {
    for (medium, expected) in [("none", None), ("screen", Some((25.0, 1.0))), ("glossy", Some((40.0, 1.0))), ("matte", Some((35.0, 1.2)))] {
        let mut s = crate::session();
        let saved = json!({"rawDefaults": {"sharpenFor": medium}});
        assert!(s.load_prefs_json(&saved.to_string()).unwrap().is_empty());
        let defaults = &s.prefs().raw_defaults;
        assert_eq!(defaults.sharpen_amount, RawSharpenAmount::Standard);
        let mut settings = CameraRaw::default();
        assert_eq!(defaults.apply_output_sharpening(&mut settings), expected.is_some());
        if let Some(pair) = expected {
            assert_eq!((settings.sharpen_amount, settings.sharpen_radius), pair);
        } else {
            assert_eq!(settings, CameraRaw::default());
        }
    }
}

#[test]
fn prefs_set_rejects_unknown_sharpening_amounts_and_keeps_the_previous_choice() {
    let mut s = crate::session();
    let path = "rawDefaults.sharpenAmount";
    for valid in ["low", "standard", "high"] {
        s.execute("prefs.set", json!({"path":path, "value":valid})).unwrap();
        assert_eq!(s.execute("prefs.get", json!({"path":path})).unwrap(), json!(valid));
    }
    for invalid in [json!("medium"), json!(25)] {
        let err = s.execute("prefs.set", json!({"path":path, "value":invalid})).unwrap_err();
        assert!(err.to_string().contains(path), "{err}");
        assert_eq!(s.prefs().raw_defaults.sharpen_amount, RawSharpenAmount::High);
    }
}

#[test]
fn raw_detail_sharpening_takes_precedence_over_output_sharpening() {
    let mut s = crate::session();
    s.execute("prefs.set", json!({"values":{"rawDefaults.sharpenFor":"matte","rawDefaults.sharpenAmount":"high"}})).unwrap();
    let mut detail = CameraRaw::default();
    detail.sharpen_amount = 12.0;
    detail.sharpen_radius = 2.0;
    let mut settings = detail.clone();
    assert!(!s.prefs().raw_defaults.apply_output_sharpening(&mut settings));
    assert_eq!(settings, detail);
}

#[test]
fn quiet_raw_sharpening_levels_order_the_pixel_change_from_unsharpened() {
    let (w, h) = (24, 16);
    // Keep the edge away from clipping so each change in strength can affect the pixels.
    let scene: Vec<_> = (0..w * h).map(|i| if i % w < w / 2 { [0.20; 3] } else { [0.32; 3] }).collect();
    let raw = DngSpec::cfa(w, h, mosaic(&scene, w, [0, 1, 1, 2], 0, 65535)).build();
    let open = |medium, amount| {
        let mut s = crate::session();
        s.execute("edit.colorSettings", json!({"askOnMismatch":false,"askOnMissing":false})).unwrap();
        let mut defaults = s.prefs().raw_defaults.clone();
        defaults.color_space = RawColorSpace::ProPhoto;
        defaults.sharpen_for = medium;
        defaults.sharpen_amount = amount;
        s.batch_raw_open = Some(defaults);
        file_cmds::open_bytes_as(&mut s, "IMG_0001.dng", &raw, None, None).unwrap();
        s
    };
    let pixels = |s: &Session| {
        let doc = &s.active().unwrap().doc;
        photocraft_compose::render(doc, doc.bounds())
    };
    let off = open(RawSharpen::None, RawSharpenAmount::High);
    let unsharpened = pixels(&off);
    let distance = |developed: &[[f32; 4]]| developed.iter().flatten().zip(unsharpened.px.iter().flatten()).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>();
    let [low, standard, high] =
        [RawSharpenAmount::Low, RawSharpenAmount::Standard, RawSharpenAmount::High].map(|amount| pixels(&open(RawSharpen::Screen, amount)));
    let (low_distance, standard_distance, high_distance) = (distance(&low.px), distance(&standard.px), distance(&high.px));
    assert!(0.0 < low_distance && low_distance < standard_distance && standard_distance < high_distance);

    let mut previous = off;
    previous.execute("filter.cameraRaw", json!({"sharpenAmount":25.0,"sharpenRadius":1.0})).unwrap();
    assert_eq!(standard.px.as_slice(), pixels(&previous).px.as_slice());
}
