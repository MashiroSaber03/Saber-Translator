//! #17469: in a Grayscale document Edit › Fill with Color or Foreground Color writes the colour as the document takes
//! it, the same grey Background Color already writes (#11940): RGB 0, 0, 255 gives about 69 (the reference measured
//! 69), not its luma 29. Other modes keep the colour; Black, White and 50% Gray stay exact.

use super::*;
use serde_json::json;

const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const GREEN_200: [f32; 4] = [0.0, 200.0 / 255.0, 0.0, 1.0];

/// A white 64×32 document of `mode` at `depth` bits.
fn session(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 32, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s
}

fn pixel(s: &mut Session) -> [f32; 4] {
    let v = s.execute("document.pixel", json!({"x": 50, "y": 20})).unwrap();
    let a: Vec<f32> = v.as_array().unwrap().iter().map(|c| c.as_f64().unwrap() as f32).collect();
    [a[0], a[1], a[2], a[3]]
}

fn level(c: f32) -> i32 {
    (c * 255.0).round() as i32
}

/// The pixel after filling a fresh document with `params`, the foreground and background both set to `c`.
fn filled(mode: &str, depth: u32, c: [f32; 4], params: serde_json::Value) -> [f32; 4] {
    let mut s = session(mode, depth);
    s.tools.foreground = c;
    s.tools.background = c;
    s.execute("edit.fill", params).unwrap();
    pixel(&mut s)
}

fn hex(c: [f32; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}", level(c[0]), level(c[1]), level(c[2]))
}

#[test]
fn gray_8_color_fill_writes_the_converted_gray_not_the_luma() {
    let p = filled("grayscale", 8, [1.0; 4], json!({"contents": "color", "color": "#0000ff"}));
    // The luma grey is 29; the colour as the document takes it is about 69 (sGray gives 70).
    assert!((level(p[0]) - 69).abs() <= 1, "filled pixel {p:?}");
    assert_eq!(level(p[0]), level(p[2]), "the grey is written as equal channels");
}

#[test]
fn color_and_foreground_equal_background_color_at_every_gray_depth() {
    for depth in [8, 16, 32] {
        for c in [BLUE, GREEN_200] {
            let bg = filled("grayscale", depth, c, json!({"contents": "background"}));
            let fg = filled("grayscale", depth, c, json!({"contents": "foreground"}));
            let color = filled("grayscale", depth, c, json!({"contents": "color", "color": hex(c)}));
            // The old `{"color": …}` form without a colour takes the foreground.
            let default = filled("grayscale", depth, c, json!({}));
            for (what, got) in [("foreground", fg), ("color", color), ("default color", default)] {
                assert!((got[0] - bg[0]).abs() < 0.5 / 255.0, "{depth}-bit {}: {what} {got:?}, background {bg:?}", hex(c));
            }
        }
    }
}

#[test]
fn other_modes_keep_the_colour_as_it_is() {
    for c in [BLUE, GREEN_200] {
        let p = filled("rgb", 8, [1.0; 4], json!({"contents": "color", "color": hex(c)}));
        assert_eq!([level(p[0]), level(p[1]), level(p[2])], [level(c[0]), level(c[1]), level(c[2])], "RGB color {p:?}");
        let q = filled("rgb", 8, c, json!({"contents": "foreground"}));
        assert_eq!(q, p, "RGB foreground");
        for mode in ["cmyk", "lab"] {
            let before = filled(mode, 8, c, json!({"contents": "background"}));
            for params in [json!({"contents": "color", "color": hex(c)}), json!({"contents": "foreground"})] {
                let got = filled(mode, 8, c, params.clone());
                assert!(got.iter().zip(before).all(|(a, b)| (a - b).abs() < 0.5 / 255.0), "{mode} {params}: {got:?} vs {before:?}");
            }
        }
    }
}

#[test]
fn black_white_and_gray_stay_exact_in_gray_documents() {
    for depth in [8, 16, 32] {
        for (contents, want) in [("black", 0.0), ("white", 1.0)] {
            let p = filled("grayscale", depth, BLUE, json!({"contents": contents}));
            assert_eq!(p[0], want, "{depth}-bit {contents}");
        }
        let g = filled("grayscale", depth, BLUE, json!({"contents": "gray"}));
        assert!((g[0] - 128.0 / 255.0).abs() < 0.5 / 255.0, "{depth}-bit 50% Gray {g:?}");
        let black = filled("grayscale", depth, [1.0; 4], json!({"contents": "color", "color": "#000000"}));
        let white = filled("grayscale", depth, [0.0, 0.0, 0.0, 1.0], json!({"contents": "color", "color": "#ffffff"}));
        assert_eq!((black[0], white[0]), (0.0, 1.0), "{depth}-bit Color black and white");
    }
}
