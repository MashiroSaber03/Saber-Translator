//! #17773: RAW Defaults › Resolution is a whole number from 1 to 999, as in the reference
//! application. `prefs.set` refuses anything else, a saved value outside it loads as the nearest
//! one, and Units & Rulers' two resolutions keep their own range.

use super::{SavedPrefsExt, Session};
use serde_json::{Value, json};

const PATH: &str = "rawDefaults.resolution";

fn set(s: &mut Session, path: &str, value: Value) -> crate::Result<Value> {
    s.execute("prefs.set", json!({"path": path, "value": value}))
}

fn get(s: &mut Session) -> Value {
    s.execute("prefs.get", json!({"path": PATH})).unwrap()
}

/// The resolution a session holds after loading a settings file with `resolution` in it.
fn loaded(resolution: Value) -> Value {
    let mut s = crate::session();
    let file = json!({"rawDefaults": {"resolution": resolution, "bitDepth": "8"}}).to_string();
    assert!(s.load_prefs_json(&file).unwrap().is_empty(), "{resolution} is read, not reset");
    assert_eq!(s.prefs().raw_defaults.bit_depth, super::RawDepth::Eight, "the rest of the section loads");
    get(&mut s)
}

#[test]
fn prefs_set_takes_whole_numbers_from_1_to_999() {
    let mut s = crate::session();
    for ok in [json!(1), json!(999), json!(240.0)] {
        set(&mut s, PATH, ok.clone()).unwrap();
        let held = get(&mut s);
        assert!(held.is_u64(), "{ok} is kept as a whole number, which makes the Preferences row one: {held}");
        assert_eq!(held.as_f64(), ok.as_f64());
    }
    for outside in [json!(0), json!(1000), json!(99999), json!(-3)] {
        let e = set(&mut s, PATH, outside.clone()).unwrap_err().to_string();
        assert!(e.contains("999"), "{outside}: the error names the range: {e}");
        assert_eq!(get(&mut s), json!(240), "{outside} changed nothing");
    }
    for not_whole in [json!(72.5), json!("300")] {
        assert!(set(&mut s, PATH, not_whole.clone()).is_err(), "{not_whole} must be refused");
        assert_eq!(get(&mut s), json!(240), "{not_whole} changed nothing");
    }
}

#[test]
fn units_and_rulers_resolutions_keep_their_range() {
    let mut s = crate::session();
    for path in ["unitsAndRulers.printResolution", "unitsAndRulers.screenResolution"] {
        for ok in [json!(10_000), json!(72.5)] {
            set(&mut s, path, ok.clone()).unwrap_or_else(|e| panic!("{path} {ok}: {e}"));
        }
        assert!(set(&mut s, path, json!(10_001)).is_err(), "{path}");
    }
}

#[test]
fn a_saved_value_loads_as_the_nearest_whole_number_in_range() {
    assert_eq!(loaded(json!(240)), json!(240));
    assert_eq!(loaded(json!(5000)), json!(999), "above the range");
    assert_eq!(loaded(json!(1e300)), json!(999));
    assert_eq!(loaded(json!(0)), json!(1), "below the range");
    assert_eq!(loaded(json!(-40)), json!(1));
    assert_eq!(loaded(json!(72.4)), json!(72), "a fraction is rounded");
    assert_eq!(loaded(json!(239.6)), json!(240));
    assert_eq!(loaded(json!(999.4)), json!(999));
}

#[test]
fn a_saved_value_that_is_not_a_number_keeps_the_default() {
    let mut s = crate::session();
    let invalid = s.load_prefs_json(r#"{"rawDefaults":{"resolution":"high","bitDepth":"8"}}"#).unwrap();
    assert_eq!(invalid.iter().map(super::InvalidPref::path).collect::<Vec<_>>(), [PATH]);
    assert_eq!(get(&mut s), json!(300));
    assert_eq!(s.prefs().raw_defaults.bit_depth, super::RawDepth::Eight, "the rest of the section loads");
}

/// A value that reached the session without `prefs.set` or a settings file still opens a raw
/// within the range.
#[test]
fn a_raw_opens_within_the_range_whatever_the_session_holds() {
    use photocraft_raw::testgen::{DngSpec, mosaic, scene};
    let (w, h) = (24, 16);
    let raw = DngSpec::cfa(w, h, mosaic(&scene(w, h), w, [0, 1, 1, 2], 0, 65535)).build();
    let mut s = crate::session();
    s.edit_prefs(|p| p.raw_defaults.resolution = 5000u16.into());
    crate::file_cmds::open_bytes_as(&mut s, "IMG_0001.dng", &raw, None, None).unwrap();
    assert_eq!(s.active().unwrap().doc.resolution_dpi, 999.0);
}
