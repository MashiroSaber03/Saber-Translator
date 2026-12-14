//! #19691: `tools.setColors` clamps every RGB(A) array component to 0..1, as its command doc says,
//! so no stored colour has a component outside 0..1 (before, `[255, 128, 0]` was stored as is and
//! the Color Picker showed R 65025). Hex strings and in-range arrays keep today's behaviour, and
//! non-finite, short or mistyped values still fail or fall back without a panic.

use serde_json::{Value, json};

use crate::Session;

const SET: &str = "tools.setColors";

fn set(s: &mut Session, p: Value) -> crate::Result<Value> {
    s.execute(SET, p)
}

fn in_unit(c: [f32; 4]) -> bool {
    c.iter().all(|v| (0.0..=1.0).contains(v))
}

#[test]
fn components_above_one_are_clamped_to_one() {
    let mut s = crate::session();
    set(&mut s, json!({"foreground": [255, 128, 0], "background": [2.0, 0.5, 1.5, 3.0]})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 1.0, 0.0, 1.0]);
    assert_eq!(s.tools.background, [1.0, 0.5, 1.0, 1.0]);
}

#[test]
fn components_below_zero_are_clamped_to_zero() {
    let mut s = crate::session();
    set(&mut s, json!({"foreground": [-1.0, 0.25, -0.0001, -5.0], "background": [-255, -255, -255]})).unwrap();
    assert_eq!(s.tools.foreground, [0.0, 0.25, 0.0, 0.0]);
    assert_eq!(s.tools.background, [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn huge_finite_components_are_clamped() {
    let mut s = crate::session();
    set(&mut s, json!({"foreground": [3.0e38, -3.0e38, 1.0e10, 1.0e-30]})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 0.0, 1.0, 1.0e-30]);
}

#[test]
fn in_range_arrays_keep_their_exact_values() {
    let mut s = crate::session();
    let fg = [0.0, 0.123_456_7, 1.0, 0.5];
    let bg = [0.999_9, 0.000_1, 0.333_333_34, 1.0];
    set(&mut s, json!({"foreground": fg, "background": bg})).unwrap();
    assert_eq!(s.tools.foreground, fg);
    assert_eq!(s.tools.background, bg);
    // Three components keep alpha 1, as before.
    set(&mut s, json!({"foreground": [0.2, 0.4, 0.6]})).unwrap();
    assert_eq!(s.tools.foreground, [0.2, 0.4, 0.6, 1.0]);
}

#[test]
fn hex_strings_keep_todays_behaviour() {
    let mut s = crate::session();
    set(&mut s, json!({"foreground": "#ff8000", "background": "00ff0080"})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 128.0 / 255.0, 0.0, 1.0]);
    assert_eq!(s.tools.background, [0.0, 1.0, 0.0, 128.0 / 255.0]);
    // An unreadable hex string leaves the colour as it was.
    set(&mut s, json!({"foreground": "#zzzzzz"})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 128.0 / 255.0, 0.0, 1.0]);
}

#[test]
fn a_clamped_foreground_is_what_the_cmyk_memory_keys_on() {
    let mut s = crate::session();
    set(&mut s, json!({"foreground": [255, 0, 0], "foregroundCmyk": [0.0, 1.0, 1.0, 0.0]})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn non_finite_components_are_refused_and_change_nothing() {
    let mut s = crate::session();
    let before = (s.tools.foreground, s.tools.background);
    // JSON has no NaN or infinity literal; 1e39 overflows f32 to infinity.
    for bad in [json!([1.0e39, 0.0, 0.0]), json!([0.0, -1.0e39, 0.0]), json!([0.0, 0.0, 0.0, f64::MAX])] {
        let err = set(&mut s, json!({"foreground": bad})).unwrap_err().to_string();
        assert!(err.contains("foreground"), "{err}");
        let err = set(&mut s, json!({"background": bad})).unwrap_err().to_string();
        assert!(err.contains("background"), "{err}");
    }
    assert_eq!((s.tools.foreground, s.tools.background), before);
}

#[test]
fn wrong_length_and_wrong_type_never_panic_or_store_out_of_range() {
    let bad = [
        json!([]),
        json!([300.0]),
        json!([300.0, 2.0]),
        json!([300.0, 2.0, -4.0, 9.0, 7.0, -1.0]),
        json!(["red", "green", "blue"]),
        json!([null, true, {"r": 1}]),
        json!([[300.0], [2.0], [-4.0]]),
        json!(255),
        json!(true),
        json!({"r": 255, "g": 0, "b": 0}),
        json!(""),
        json!("#"),
        json!("#+f+f+f"),
    ];
    for v in bad {
        let mut s = crate::session();
        for key in ["foreground", "background"] {
            // Each either fails with an error or falls back; none panics or stores a value outside 0..1.
            let _ = set(&mut s, json!({ key: v.clone() }));
            assert!(in_unit(s.tools.foreground), "{v}: {:?}", s.tools.foreground);
            assert!(in_unit(s.tools.background), "{v}: {:?}", s.tools.background);
        }
    }
}

#[test]
fn the_command_doc_says_out_of_range_components_are_clamped() {
    let _installed = crate::session();
    let spec = crate::registry::find(SET).unwrap();
    assert!(spec.params.contains("clamped"), "{}", spec.params);
}

#[test]
fn an_unsent_colour_keeps_its_stored_value_unclamped() {
    // Only a colour read from the request is clamped. An absent, null, short or unreadable value
    // falls back to the stored colour, which stays exactly as it was (e.g. an HDR colour set
    // directly on the session).
    let hdr_fg = [2.0, 0.25, 0.0, 1.0];
    let hdr_bg = [-0.5, 1.5, 0.25, 1.0];
    let unsent = [json!(null), json!([0.5]), json!([0.5, 0.5]), json!("#zzzzzz"), json!(7)];
    for v in unsent {
        let mut s = crate::session();
        s.tools.foreground = hdr_fg;
        s.tools.background = hdr_bg;
        set(&mut s, json!({"foreground": v.clone(), "background": [0.1, 0.2, 0.3]})).unwrap();
        assert_eq!(s.tools.foreground, hdr_fg, "foreground {v}");
        assert_eq!(s.tools.background, [0.1, 0.2, 0.3, 1.0]);
        set(&mut s, json!({"background": v.clone()})).unwrap();
        assert_eq!(s.tools.background, [0.1, 0.2, 0.3, 1.0], "background {v}");
        s.tools.background = hdr_bg;
        set(&mut s, json!({"background": v.clone(), "foreground": "#000000"})).unwrap();
        assert_eq!(s.tools.background, hdr_bg, "background {v}");
        assert_eq!(s.tools.foreground, [0.0, 0.0, 0.0, 1.0]);
    }
    // Only the background sent: the HDR foreground is untouched.
    let mut s = crate::session();
    s.tools.foreground = hdr_fg;
    set(&mut s, json!({"background": [0.0, 0.0, 0.0]})).unwrap();
    assert_eq!(s.tools.foreground, hdr_fg);
}
