//! #17480: a Dissolve fill takes its opacity as a whole percent, as the reference application
//! does: 50.4 % paints exactly the 50 % pattern and 50.6 % the 51 % one. Other modes keep the
//! fractional opacity.

use super::*;
use serde_json::json;

/// The pixels of a fresh 64 × 64 white RGB/8 document after `edit.fill` with `params`.
fn filled(params: Value) -> Vec<[f32; 4]> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 64, "background": "white"})).unwrap();
    s.execute(CMD, params).unwrap();
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..64).flat_map(|y| (0..64).map(move |x| (x, y))).map(|(x, y)| surf.rgba(x, y)).collect()
}

fn dissolve(opacity: f64) -> Vec<[f32; 4]> {
    filled(json!({"contents": "black", "mode": "dissolve", "opacity": opacity}))
}

fn differing(a: &[[f32; 4]], b: &[[f32; 4]]) -> usize {
    a.iter().zip(b).filter(|(p, q)| p != q).count()
}

#[test]
fn a_fractional_dissolve_opacity_paints_the_whole_percent_pattern() {
    let (fifty, fifty_one) = (dissolve(50.0), dissolve(51.0));
    assert!(differing(&fifty, &fifty_one) > 0, "50 % and 51 % differ, so the check means something");
    assert_eq!(differing(&dissolve(50.4), &fifty), 0, "50.4 % paints the 50 % pattern");
    assert_eq!(differing(&dissolve(50.6), &fifty_one), 0, "50.6 % paints the 51 % pattern");
    assert_eq!(differing(&dissolve(0.4), &dissolve(0.0)), 0, "0.4 % paints nothing, as 0 %");
    assert_eq!(differing(&dissolve(99.6), &dissolve(100.0)), 0, "99.6 % covers everything, as 100 %");
}

#[test]
fn whole_percent_dissolve_fills_keep_their_pattern() {
    // The pattern is the noise map's: a pixel is black when its noise is below the opacity. The
    // count of black pixels at whole percents is today's, and it grows with the opacity.
    let black = |o: f64| dissolve(o).iter().filter(|p| p[0] == 0.0).count();
    let counts: Vec<usize> = [0.0, 25.0, 50.0, 51.0, 75.0, 100.0].into_iter().map(black).collect();
    assert_eq!(counts[0], 0);
    assert_eq!(counts[5], 64 * 64);
    assert!(counts.windows(2).all(|w| w[0] <= w[1]), "monotone in opacity: {counts:?}");
    // Each whole percent paints the same pixels however its opacity is spelt.
    assert_eq!(differing(&dissolve(50.0), &filled(json!({"contents": "black", "mode": "dissolve", "opacity": 50}))), 0);
}

#[test]
fn other_modes_keep_a_fractional_opacity() {
    let normal = |o: f64| filled(json!({"contents": "black", "mode": "normal", "opacity": o}));
    // 50.4 % of black over white is a slightly darker grey than 50 %.
    let (a, b) = (normal(50.0)[0][0], normal(50.4)[0][0]);
    assert!(b < a, "Normal at 50.4 % ({b}) is darker than at 50 % ({a})");
}
