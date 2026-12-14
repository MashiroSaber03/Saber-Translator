//! #17475: Edit › Fill in a Bitmap document writes black or white only, and its opacity is an on/off threshold at
//! 50 %. Dissolve keeps its random mix; fills in other colour modes still blend greys.

use super::*;
use serde_json::json;

const BLACK_SIDE: (i32, i32) = (75, 50);
const WHITE_SIDE: (i32, i32) = (125, 50);

/// A 200×100 document of `mode`, its left half black, with the selection 50,25-150,75 over both halves.
fn half_black(mode: &str) -> Session {
    let mut s = crate::session();
    let depth = if mode == "bitmap" { 1 } else { 8 };
    s.execute("file.new", json!({"width": 200, "height": 100, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 100})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    s.execute("select.rect", json!({"x": 50, "y": 25, "width": 100, "height": 50})).unwrap();
    s
}

/// The grey sample at (`x`, `y`) of the active layer, 0..1.
fn grey(s: &Session, (x, y): (i32, i32)) -> f32 {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(Rect::new(x, y, x + 1, y + 1))[0]
}

/// Every grey sample of the selected area that is neither black nor white.
fn greys_in_selection(s: &Session) -> Vec<f32> {
    let st = s.active().unwrap();
    let px = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(Rect::new(50, 25, 150, 75));
    px.as_chunks::<2>().0.iter().map(|p| p[0]).filter(|v| *v != 0.0 && *v != 1.0).collect()
}

/// Fills with `params` and returns the grey over the black half and over the white half; asserts that no grey value
/// is left in the selection.
fn fill(params: Value) -> (f32, f32) {
    let mut s = half_black("bitmap");
    s.tools.foreground = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];
    s.execute(CMD, params.clone()).unwrap();
    assert_eq!(greys_in_selection(&s), Vec::<f32>::new(), "{params}: only black or white in a Bitmap document");
    (grey(&s, BLACK_SIDE), grey(&s, WHITE_SIDE))
}

#[test]
fn colours_become_black_or_white() {
    let cases = [
        (json!({"contents": "foreground"}), 0.0),
        (json!({"contents": "color", "color": [100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0]}), 0.0),
        (json!({"contents": "color", "color": [140.0 / 255.0, 140.0 / 255.0, 140.0 / 255.0]}), 1.0),
        (json!({"contents": "black"}), 0.0),
        (json!({"contents": "white"}), 1.0),
    ];
    for (params, want) in cases {
        assert_eq!(fill(params.clone()), (want, want), "{params}");
    }
    // 50% Gray is greyed in a Bitmap document and refused when scripted (#17476).
    assert!(half_black("bitmap").execute(CMD, json!({"contents": "gray"})).is_err());
}

#[test]
fn opacity_is_a_threshold_at_half() {
    // White over black: below 50 % nothing changes, from 50 % it is white.
    assert_eq!(fill(json!({"contents": "white", "opacity": 49})), (0.0, 1.0));
    assert_eq!(fill(json!({"contents": "white", "opacity": 50})), (1.0, 1.0));
    // Black over white, the other way round.
    assert_eq!(fill(json!({"contents": "black", "opacity": 49})), (0.0, 1.0));
    assert_eq!(fill(json!({"contents": "black", "opacity": 50})), (0.0, 0.0));
}

#[test]
fn dissolve_keeps_a_random_mix() {
    let mut s = half_black("bitmap");
    s.execute(CMD, json!({"contents": "white", "mode": "dissolve", "opacity": 50})).unwrap();
    assert_eq!(greys_in_selection(&s), Vec::<f32>::new());
    let st = s.active().unwrap();
    let px = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(Rect::new(50, 25, 100, 75));
    let white = px.as_chunks::<2>().0.iter().filter(|p| p[0] == 1.0).count();
    let all = px.len() / 2;
    assert!(white > 0 && white < all, "a mix over the black half: {white} of {all} white");
}

#[test]
fn darken_and_lighten_keep_their_results() {
    assert_eq!(fill(json!({"contents": "white", "mode": "darken"})), (0.0, 1.0));
    assert_eq!(fill(json!({"contents": "white", "mode": "lighten"})), (1.0, 1.0));
    assert_eq!(fill(json!({"contents": "black", "mode": "darken"})), (0.0, 0.0));
    assert_eq!(fill(json!({"contents": "black", "mode": "lighten"})), (0.0, 1.0));
}

#[test]
fn other_colour_modes_still_blend_greys() {
    let mut s = half_black("grayscale");
    s.execute(CMD, json!({"contents": "white", "opacity": 49})).unwrap();
    let g = grey(&s, BLACK_SIDE);
    assert!(g > 0.0 && g < 1.0, "a grey between black and white: {g}");
}

#[test]
fn an_alpha_channel_kept_through_the_conversion_still_blends_greys() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20, "mode": "grayscale", "depth": 8, "background": "white"})).unwrap();
    s.execute("channel.new", json!({"fill": "black"})).unwrap();
    s.execute("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    s.execute(CMD, json!({"contents": "white", "opacity": 30, "target": {"channel": 0}})).unwrap();
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.mode, ColorMode::Bitmap);
    let g = doc.channels[0].surface.read_region(Rect::new(10, 10, 11, 11))[0];
    assert!(g > 0.0 && g < 1.0, "the channel keeps a grey: {g}");
}
