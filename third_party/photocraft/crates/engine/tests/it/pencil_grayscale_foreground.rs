//! #17559: the Pencil in a Grayscale document paints the foreground's gray through the colour
//! managed conversion (relative colorimetric into the document's gray, linear in 32 bit), not the
//! Rec. 601 luma sum. Reference values are ink % at the dab centre.

use photocraft_engine::Session;
use serde_json::{Value, json};

fn gray_doc(depth: u32, fg: &str) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 40, "height": 30, "mode": "gray", "depth": depth})).unwrap();
    s.execute("tools.setColors", json!({"foreground": fg, "background": "#ffffff"})).unwrap();
    s
}

fn click(s: &mut Session, extra: Value) {
    let mut p = json!({"points": [[20, 15]], "size": 9});
    if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        o.extend(e.clone());
    }
    s.execute("paint.pencil", p).unwrap();
}

/// Ink % (100 − gray) of the active layer at the dab centre.
fn ink(s: &Session) -> f32 {
    let st = s.active().unwrap();
    let l = st.active_layer.and_then(|id| st.doc.layer(id)).unwrap();
    let v = l.surface().unwrap().rgba(20, 15);
    assert_eq!(v[3], 1.0, "painted");
    (1.0 - v[0]) * 100.0
}

fn assert_ink(got: f32, want: f32, what: &str) {
    assert!((got - want).abs() <= 0.5, "{what}: {got:.2} % ink, want {want} ± 0.5");
}

#[test]
fn foreground_30_120_200_paints_the_reference_gray() {
    for (depth, want) in [(8, 63.5), (16, 63.6), (32, 82.7)] {
        let mut s = gray_doc(depth, "#1e78c8");
        click(&mut s, json!({}));
        assert_ink(ink(&s), want, &format!("Gray {depth}"));
    }
}

#[test]
fn foreground_pure_blue_paints_the_reference_gray() {
    for (depth, want) in [(8, 80.0), (16, 80.1), (32, 93.9)] {
        let mut s = gray_doc(depth, "#0000ff");
        click(&mut s, json!({}));
        assert_ink(ink(&s), want, &format!("Gray {depth}"));
    }
}

#[test]
fn auto_erase_toggles_foreground_white_foreground() {
    for (depth, want) in [(8, 63.5), (16, 63.6), (32, 82.7)] {
        let mut s = gray_doc(depth, "#1e78c8");
        let mut seen = Vec::new();
        for _ in 0..3 {
            click(&mut s, json!({"autoErase": true}));
            seen.push(ink(&s));
        }
        assert_ink(seen[0], want, &format!("Gray {depth}, first click"));
        assert_ink(seen[1], 0.0, &format!("Gray {depth}, second click"));
        assert_ink(seen[2], want, &format!("Gray {depth}, third click"));
    }
}

#[test]
fn black_and_white_stay_exact() {
    for depth in [8, 16, 32] {
        for (fg, want) in [("#000000", 100.0), ("#ffffff", 0.0)] {
            let mut s = gray_doc(depth, fg);
            click(&mut s, json!({}));
            assert!((ink(&s) - want).abs() < 0.01, "Gray {depth} {fg}: {} % ink", ink(&s));
        }
    }
}

/// Not measured, so as before: a Grayscale document with a profile other than the default gray,
/// and RGB documents.
#[test]
fn other_profiles_and_modes_keep_todays_colour() {
    let mut s = gray_doc(8, "#1e78c8");
    s.execute("edit.assignProfile", json!({"profile": "gray-gamma-2.2"})).unwrap();
    click(&mut s, json!({}));
    assert_ink(ink(&s), 60.0, "Gray 8 tagged Gray Gamma 2.2: the luma sum");

    let mut s = Session::new();
    s.execute("file.new", json!({"width": 40, "height": 30, "mode": "rgb", "depth": 8})).unwrap();
    s.execute("tools.setColors", json!({"foreground": "#1e78c8"})).unwrap();
    click(&mut s, json!({}));
    let st = s.active().unwrap();
    let v = st.active_layer.and_then(|id| st.doc.layer(id)).unwrap().surface().unwrap().rgba(20, 15);
    let want = [30.0 / 255.0, 120.0 / 255.0, 200.0 / 255.0];
    assert!((0..3).all(|i| (v[i] - want[i]).abs() < 1e-4), "RGB 8: {v:?}");
}

/// The foreground is RGB in the session's working RGB space, so another working RGB reads the same
/// numbers as another colour: pure green in Adobe RGB (1998) is darker than in sRGB.
#[test]
fn the_foreground_is_read_in_the_working_rgb() {
    let mut s = gray_doc(8, "#00ff00");
    click(&mut s, json!({}));
    let srgb = ink(&s);
    let mut s = gray_doc(8, "#00ff00");
    s.execute("edit.colorSettings", json!({"workingRgb": "adobe-rgb-compat"})).unwrap();
    click(&mut s, json!({}));
    let adobe = ink(&s);
    assert!(adobe > srgb + 3.0, "green: {srgb:.2} % ink in sRGB, {adobe:.2} % in Adobe RGB");
}
