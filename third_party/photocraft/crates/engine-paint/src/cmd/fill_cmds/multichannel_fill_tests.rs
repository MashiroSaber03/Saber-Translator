//! #17479: Edit › Fill works in a Multichannel document. With no channel targeted it writes the fill's one grey into
//! every ink channel, as the reference application does (Foreground 200,30,30 → 104 in each channel, Background
//! 30,30,200 → 64), blends per channel, and is one "Fill" history step. One targeted channel still takes the fill
//! alone. These greys were measured with Color Settings › Gray at Gray Gamma 2.2, so the fills here set it
//! (#19721: the grey follows the working Gray space).

use super::*;
use serde_json::json;

/// A 64×32 RGB document at `depth` bits, red on the left half and blue on the right, converted to Multichannel
/// (Cyan, Magenta, Yellow; tone 255 = no ink).
fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 32, "mode": "rgb", "depth": depth, "background": "white"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 32, "height": 32})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("select.rect", json!({"x": 32, "y": 0, "width": 32, "height": 32})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#0000ff"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    s
}

/// The tone (0..255, 255 = no ink) of every ink channel at (x, 10).
fn tones(s: &Session, x: i32) -> Vec<i32> {
    let st = s.active().unwrap();
    st.doc
        .channels
        .iter()
        .filter(|c| c.spot.is_some())
        .map(|c| ((1.0 - c.surface.read_region(Rect::new(x, 10, x + 1, 11))[0]) * 255.0).round() as i32)
        .collect()
}

const RED: i32 = 10;
const BLUE: i32 = 50;

fn rgb(r: u8, g: u8, b: u8) -> [f32; 4] {
    [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0, 1.0]
}

/// Every ink of both halves after filling a fresh document with `params`.
fn filled(params: serde_json::Value) -> (Vec<i32>, Vec<i32>) {
    let mut s = session(8);
    s.execute("edit.colorSettings", json!({"workingGray": "gray-gamma-2.2"})).unwrap();
    s.tools.foreground = rgb(200, 30, 30);
    s.tools.background = rgb(30, 30, 200);
    s.execute("edit.fill", params).unwrap();
    (tones(&s, RED), tones(&s, BLUE))
}

fn near(got: &[i32], want: i32, tol: i32) -> bool {
    got.iter().all(|v| (v - want).abs() <= tol)
}

#[test]
fn starts_as_the_measured_inks() {
    let s = session(8);
    assert_eq!((tones(&s, RED), tones(&s, BLUE)), (vec![255, 0, 0], vec![0, 0, 255]));
}

#[test]
fn fill_is_enabled_and_one_history_step() {
    let mut s = session(8);
    assert!(s.is_enabled("edit.fill"), "Edit › Fill is greyed in a Multichannel document");
    let before = s.active().unwrap().history.past_len();
    s.execute("edit.fill", json!({"contents": "white"})).unwrap();
    let st = s.active().unwrap();
    assert_eq!((st.history.past_len(), st.history.undo_label()), (before + 1, Some("Fill")));
}

#[test]
fn colour_fills_write_one_grey_into_every_channel() {
    // (contents, the measured grey, our tolerance): the colours go through the grey, not split into inks.
    for (params, want, tol) in [
        (json!({"contents": "foreground"}), 104, 1),
        (json!({"contents": "background"}), 64, 1),
        (json!({"contents": "color", "color": "#8c8c8c"}), 139, 1),
        (json!({"color": "#8c8c8c"}), 139, 1),
        (json!({"contents": "black"}), 0, 0),
        (json!({"contents": "gray"}), 128, 0),
        (json!({"contents": "white"}), 255, 0),
    ] {
        let (red, blue) = filled(params.clone());
        assert!(near(&red, want, tol) && near(&blue, want, tol), "{params}: red half {red:?}, blue half {blue:?}, want {want} in every channel");
    }
}

#[test]
fn opacity_and_mode_blend_per_channel() {
    let (red, blue) = filled(json!({"contents": "white", "opacity": 50}));
    assert!(near(&red[1..], 128, 1) && red[0] == 255, "white at 50 %: red half {red:?}");
    assert!(near(&blue[..2], 128, 1) && blue[2] == 255, "white at 50 %: blue half {blue:?}");
    let (red, blue) = filled(json!({"contents": "white", "mode": "multiply"}));
    assert_eq!((red, blue), (vec![255, 0, 0], vec![0, 0, 255]), "white Multiply changes nothing");
}

#[test]
fn a_selection_limits_the_fill() {
    let mut s = session(8);
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 32, "height": 32})).unwrap();
    s.execute("edit.fill", json!({"contents": "black"})).unwrap();
    assert_eq!((tones(&s, RED), tones(&s, BLUE)), (vec![0, 0, 0], vec![0, 0, 255]));
}

#[test]
fn pattern_reaches_the_first_channel_and_whitens_the_rest() {
    let mut s = session(8);
    s.execute("edit.fill", json!({"contents": "pattern"})).unwrap();
    let st = s.active().unwrap();
    let inks: Vec<Vec<f32>> = st.doc.channels.iter().filter(|c| c.spot.is_some()).map(|c| c.surface.read_region(st.doc.bounds())).collect();
    assert!(inks[0].iter().any(|d| *d > 0.0), "the pattern left no ink in the first channel");
    for ink in &inks[1..] {
        assert!(ink.iter().all(|d| *d == 0.0), "a channel after the first kept ink");
    }
}

#[test]
fn one_targeted_channel_takes_the_fill_alone() {
    let mut s = session(8);
    s.execute("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    // Today's one-channel fill writes the value into the stored ink (not measured, unchanged here): White inks it.
    s.execute("edit.fill", json!({"contents": "white"})).unwrap();
    let (red, blue) = (tones(&s, RED), tones(&s, BLUE));
    assert_ne!(red[0], 255, "the targeted channel did not change");
    assert_eq!((&red[1..], &blue[1..]), (&[0, 0][..], &[0, 255][..]), "the other channels changed");
}

#[test]
fn deeper_multichannel_refuses_without_changing_anything() {
    for depth in [16, 32] {
        let mut s = session(depth);
        let before = (tones(&s, RED), tones(&s, BLUE), s.active().unwrap().history.past_len());
        assert!(s.execute("edit.fill", json!({"contents": "black"})).is_err(), "{depth}-bit");
        assert_eq!((tones(&s, RED), tones(&s, BLUE), s.active().unwrap().history.past_len()), before, "{depth}-bit");
    }
}

#[test]
fn history_and_content_aware_refuse_without_changing_anything() {
    let mut s = session(8);
    s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
    let before = (tones(&s, RED), tones(&s, BLUE), s.active().unwrap().history.past_len());
    for contents in ["history", "contentAware"] {
        let err = s.execute("edit.fill", json!({"contents": contents})).unwrap_err().to_string();
        assert!(err.contains("Multichannel"), "{contents}: {err}");
        assert_eq!((tones(&s, RED), tones(&s, BLUE), s.active().unwrap().history.past_len()), before, "{contents}");
    }
}

#[test]
fn non_normal_modes_blend_over_the_tone_across_tiles() {
    // Wider than a tile, so the other modes' tile-by-tile tone pass meets a tile border.
    let w = TILE_SIZE * 2 + 40;
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": 16, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 0, "width": w - 20, "height": 16})).unwrap();
    s.execute("edit.fill", json!({"contents": "gray", "mode": "multiply"})).unwrap();
    let st = s.active().unwrap();
    for x in [5, 20, TILE_SIZE - 1, TILE_SIZE, w - 15, w - 5] {
        let inside = (10..w - 10).contains(&x);
        for c in st.doc.channels.iter().filter(|c| c.spot.is_some()) {
            let tone = ((1.0 - c.surface.read_region(Rect::new(x, 8, x + 1, 9))[0]) * 255.0).round() as i32;
            let want = if inside { 128 } else { 255 };
            assert!((tone - want).abs() <= 1, "x {x}: tone {tone}, want {want}");
        }
    }
}
