//! #17605: in a Bitmap document the toolbar's foreground and background chips draw each colour as its grey
//! equivalent in the Gray working space; the stored colours keep their RGB values. Other modes draw them as stored.

use serde_json::json;

use super::chip_colors;
use crate::PhotocraftApp;

fn app_in(mode: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 8, "height": 8, "mode": mode})).unwrap();
    app.session.tools.foreground = [1.0, 0.0, 0.0, 1.0];
    app.session.tools.background = [0.0, 0.0, 1.0, 1.0];
    app
}

fn levels(c: [f32; 4]) -> [f32; 3] {
    [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0]
}

#[test]
fn bitmap_chips_draw_the_grey_equivalent_and_keep_the_stored_colours() {
    let app = app_in("bitmap");
    let [fg, bg] = chip_colors(&app);
    let [r, g, b] = levels(fg);
    // Measured 129,129,129 in the reference; the conversion gives 129.8.
    assert!((r - 129.0).abs() <= 1.0 && (g - r).abs() < 0.5 && (b - r).abs() < 0.5, "red draws grey: {:?}", levels(fg));
    let [r, g, b] = levels(bg);
    // Blue is darker than red in the same conversion; the background follows the same rule.
    assert!((g - r).abs() < 0.5 && (b - r).abs() < 0.5, "blue draws grey: {:?}", levels(bg));
    assert!((40.0..100.0).contains(&r), "blue's grey equivalent: {r}");
    assert_eq!(fg[3], 1.0);
    assert_eq!(app.session.tools.foreground, [1.0, 0.0, 0.0, 1.0], "the stored foreground keeps its RGB");
    assert_eq!(app.session.tools.background, [0.0, 0.0, 1.0, 1.0], "the stored background keeps its RGB");
}

#[test]
fn other_modes_draw_the_stored_colours() {
    for mode in ["rgb", "gray", "cmyk", "lab"] {
        let app = app_in(mode);
        assert_eq!(chip_colors(&app), [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], "{mode}");
    }
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.session.tools.foreground = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(chip_colors(&app)[0], [1.0, 0.0, 0.0, 1.0], "no document");
}

#[test]
fn bitmap_chips_read_the_stored_colours_as_srgb_whatever_the_rgb_working_space() {
    use photocraft_engine::color_cmds::ColorExt;
    let srgb = chip_colors(&app_in("bitmap"));
    let mut app = app_in("bitmap");
    app.session.color_mut().settings.working_rgb = "display-p3".into();
    let p3 = chip_colors(&app);
    // The tool colours are sRGB: a Display P3 working RGB must not change the grey they draw as.
    for (a, b) in srgb.iter().zip(&p3) {
        let (a, b) = (levels(*a), levels(*b));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 0.5), "sRGB working {a:?}, Display P3 working {b:?}");
    }
}

#[path = "swatches_mask_target_tests.rs"]
mod swatches_mask_target_tests;
