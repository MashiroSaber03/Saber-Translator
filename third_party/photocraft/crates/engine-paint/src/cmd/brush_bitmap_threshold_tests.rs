//! #17601: in a Bitmap document, the Brush paints only pure black (0) or pure white (255), with no
//! anti-aliased grey rim, chosen by thresholding the foreground at 50 % K in the Gray working space
//! (0..148 black, 149..255 white; red and blue black; green and yellow white). The foreground colour
//! itself stays unchanged, and other colour modes paint as today.

use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, Size};
use serde_json::json;

use crate::Session;

fn bitmap_doc(bg: Color) -> Session {
    let mut s = crate::session();
    s.add_document(Document::with_background("bmp", Size::new(64, 64), ColorMode::Bitmap, SampleType::U8, bg), None);
    s
}

fn gray8(s: &Session, x: i32, y: i32) -> u8 {
    let st = s.active().unwrap();
    let v = st.doc.layers[0].surface().unwrap().rgba(x, y)[0];
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn assert_all_black_or_white(s: &Session, label: &str) {
    for y in 0..64 {
        for x in 0..64 {
            let v = gray8(s, x, y);
            assert!(v == 0 || v == 255, "{label}: pixel ({x},{y}) is grey {v}, expected 0 or 255");
        }
    }
}

#[test]
fn bitmap_brush_paints_only_black_or_white_at_fifty_percent_k_threshold() {
    // Black cases (K >= 50 % in default Dot Gain 20 % Gray working space): painted on white canvas.
    for (hex, name) in [("#000000", "black"), ("#949494", "148,148,148"), ("#ff0000", "red 255,0,0"), ("#0000ff", "blue 0,0,255")] {
        let mut s = bitmap_doc(Color::WHITE);
        s.execute("tools.setColors", json!({"foreground": hex})).unwrap();
        s.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0, "opacity": 1.0})).unwrap();
        assert_all_black_or_white(&s, name);
        assert_eq!(gray8(&s, 32, 32), 0, "{name} paints black on white");
    }

    // White cases (K < 50 %): painted on black canvas.
    for (hex, name) in [("#959595", "149,149,149"), ("#00ff00", "green 0,255,0"), ("#ffff00", "yellow 255,255,0"), ("#ffffff", "white")] {
        let mut s = bitmap_doc(Color::BLACK);
        s.execute("tools.setColors", json!({"foreground": hex})).unwrap();
        s.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0, "opacity": 1.0})).unwrap();
        assert_all_black_or_white(&s, name);
        assert_eq!(gray8(&s, 32, 32), 255, "{name} paints white on black");
    }

    // Same threshold on opposite canvas colours: red on black stays black, green on white stays white.
    let mut s = bitmap_doc(Color::BLACK);
    s.execute("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    s.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0})).unwrap();
    assert_all_black_or_white(&s, "red on black");
    assert_eq!(gray8(&s, 32, 32), 0);

    let mut s = bitmap_doc(Color::WHITE);
    s.execute("tools.setColors", json!({"foreground": "#00ff00"})).unwrap();
    s.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0})).unwrap();
    assert_all_black_or_white(&s, "green on white");
    assert_eq!(gray8(&s, 32, 32), 255);
}

#[test]
fn foreground_colour_and_other_colour_modes_stay_unchanged() {
    let mut s = bitmap_doc(Color::WHITE);
    s.execute("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    s.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0})).unwrap();
    let fg = s.tools.foreground.map(|v| (v * 255.0).round() as u8);
    assert_eq!([fg[0], fg[1], fg[2]], [255, 0, 0], "foreground stays 255,0,0");

    // Grayscale still paints grey levels (148 stays grey, not snapped to 0).
    let mut g = crate::session();
    g.add_document(Document::with_background("gray", Size::new(64, 64), ColorMode::Grayscale, SampleType::U8, Color::WHITE), None);
    g.execute("tools.setColors", json!({"foreground": "#949494"})).unwrap();
    g.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0})).unwrap();
    let mid = gray8(&g, 32, 32);
    assert!(mid > 50 && mid < 200, "Grayscale keeps painting grey: got {mid}");

    // RGB still paints red.
    let mut rgb = crate::session();
    rgb.add_document(Document::with_background("rgb", Size::new(64, 64), ColorMode::Rgb, SampleType::U8, Color::WHITE), None);
    rgb.execute("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    rgb.execute("paint.stroke", json!({"points": [[32, 32]], "size": 21, "hardness": 1.0})).unwrap();
    let px = rgb.active().unwrap().doc.layers[0].surface().unwrap().rgba(32, 32).map(|v| (v * 255.0).round() as u8);
    assert_eq!([px[0], px[1], px[2]], [255, 0, 0], "RGB keeps painting red");
}
