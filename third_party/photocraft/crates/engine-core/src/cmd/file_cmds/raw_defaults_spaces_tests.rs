//! RAW output profiles, existing saved choices and an unavailable installed profile (#17771).

use craft_cms::{Builtin, Profile};
use photocraft_color::{ColorMode, SampleType};
use photocraft_raw::testgen::{DngSpec, mosaic, scene};
use serde_json::{Value, json};

use crate::prefs::SavedPrefsExt;
use crate::{Session, file_cmds};

use super::RAW_PROFILE_FALLBACK;

fn open(space: &str, depth: &str) -> (Session, Value) {
    let (width, height) = (24, 16);
    let raw = DngSpec::cfa(width, height, mosaic(&scene(width, height), width, [0, 1, 1, 2], 0, 65535)).build();
    let mut session = crate::session();
    session.execute("edit.colorSettings", json!({"askOnMismatch": false, "askOnMissing": false})).unwrap();
    session.execute("prefs.set", json!({"values": {"rawDefaults.colorSpace": space, "rawDefaults.bitDepth": depth}})).unwrap();
    session.batch_raw_open = Some(session.prefs().raw_defaults.clone());
    let result = file_cmds::open_bytes_as(&mut session, "workflow.dng", &raw, None, None).unwrap();
    (session, result)
}

#[test]
fn rec2020_and_lab_are_applied_by_the_raw_open_workflow() {
    for (space, id, mode) in [("rec2020", "rec2020", ColorMode::Rgb), ("lab", "lab-d50", ColorMode::Lab)] {
        for (depth, sample) in [("8", SampleType::U8), ("16", SampleType::U16)] {
            let (session, result) = open(space, depth);
            let doc = &session.active().unwrap().doc;
            assert_eq!((doc.mode, doc.depth), (mode, sample));
            let profile = Profile::parse(doc.icc_profile.as_ref().unwrap()).unwrap();
            assert!(profile.same_colors(Builtin::from_id(id).unwrap().profile()), "{space}/{depth}");
            assert!(!result["warnings"].as_array().unwrap().contains(&json!(RAW_PROFILE_FALLBACK)));
        }
    }
}

#[test]
fn a_missing_saved_profile_opens_with_the_factory_space_and_a_warning() {
    const MISSING: &str = "installed:photocraft-test-unavailable-rgb-profile.icc";
    let (session, result) = open(MISSING, "16");
    let doc = &session.active().unwrap().doc;
    let profile = Profile::parse(doc.icc_profile.as_ref().unwrap()).unwrap();
    assert!(profile.same_colors(Builtin::DisplayP3.profile()));
    assert_eq!(doc.mode, ColorMode::Rgb);
    assert!(result["warnings"].as_array().unwrap().contains(&json!(RAW_PROFILE_FALLBACK)));
    assert_eq!(session.prefs().raw_defaults.color_space.name(), MISSING);
}

#[test]
fn saved_profile_names_round_trip_without_losing_other_raw_settings() {
    for space in ["srgb", "adobeRgb", "proPhoto", "displayP3", "rec2020", "lab", "installed:Saved Working Space.icc"] {
        let mut session = crate::session();
        let saved = json!({"rawDefaults": {"colorSpace": space, "bitDepth": "8", "resolution": 240}});
        assert!(session.load_prefs_json(&saved.to_string()).unwrap().is_empty());
        let defaults = &session.prefs().raw_defaults;
        assert_eq!(defaults.color_space.name(), space);
        assert_eq!(defaults.resolution, 240);
        assert_eq!(defaults.bit_depth, crate::prefs::RawDepth::Eight);
        let encoded = serde_json::to_value(defaults).unwrap();
        assert_eq!(encoded["colorSpace"], space);
    }
    let mut session = crate::session();
    for invalid in [json!("gray"), json!("installed:"), json!(3)] {
        assert!(session.execute("prefs.set", json!({"path": "rawDefaults.colorSpace", "value": invalid})).is_err());
        assert_eq!(session.prefs().raw_defaults.color_space, crate::prefs::RawColorSpace::DisplayP3);
    }
}
