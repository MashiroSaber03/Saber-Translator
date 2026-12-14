//! A live Gradient fill made from the foreground/background colours renders a ramp between them,
//! as the same colours given as hex stops do (#19543).
use super::*;
use crate::Session;

/// Red foreground and blue background, given as 8-bit channels (as the issue's script did):
/// `tools.setColors` keeps them as they are, out of the 0..1 range.
fn red_blue_session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 8, "depth": 8, "background": "white"})).unwrap();
    s.execute("tools.setColors", json!({"foreground": [255, 0, 0], "background": [0, 0, 255]})).unwrap();
    s
}

/// Red and blue channels of the flattened row 4 at `xs`.
fn row(s: &Session, xs: &[usize]) -> Vec<(f32, f32)> {
    let d = s.active().unwrap();
    let flat = photocraft_compose::flatten(&d.doc);
    xs.iter().map(|x| flat.px[4 * 80 + x]).map(|p| (p[0], p[2])).collect()
}

fn assert_ramp(s: &Session, what: &str) {
    // Inside the drag (20..60): red falls and blue rises, and the middle is neither end colour.
    let px = row(s, &[22, 30, 40, 50, 58]);
    for w in px.windows(2) {
        assert!(w[1].0 < w[0].0 && w[1].1 > w[0].1, "{what}: no red-to-blue ramp along the drag: {px:?}");
    }
    let mid = px[2];
    assert!(mid.0 < 0.9 && mid.1 < 0.9 && mid.0 > 0.1 && mid.1 > 0.1, "{what}: the middle is an end colour: {px:?}");
}

#[test]
fn foreground_background_stops_render_a_ramp_like_hex_stops() {
    let cases = [
        ("no stops (the default gradient)", json!({"from": [20, 4], "to": [60, 4]})),
        ("foreground/background stops", json!({"from": [20, 4], "to": [60, 4], "stops": [[0, "foreground"], [1, "background"]]})),
        ("hex stops", json!({"from": [20, 4], "to": [60, 4], "stops": [[0, "#ff0000"], [1, "#0000ff"]]})),
    ];
    for (what, p) in cases {
        let mut s = red_blue_session();
        s.execute(CREATE, p).unwrap();
        assert_ramp(&s, what);
        for method in ["classic", "linear", "perceptual", "smooth"] {
            s.execute(SET, json!({"method": method})).unwrap();
            assert_ramp(&s, &format!("{what}, method {method}"));
        }
    }
}

/// The gradient swatches (options bar, preset picker) draw `resolve`d stops: inside 0..1 too.
#[test]
fn resolved_foreground_background_stops_stay_inside_the_colour_range() {
    let s = red_blue_session();
    for (_, c) in s.presets().gradient.resolve(s.tools.foreground, s.tools.background) {
        assert!(c.iter().all(|v| (0.0..=1.0).contains(v)), "{c:?}");
    }
}
