use serde_json::{Value, json};

const MASK_ROW: [f32; 21] =
    [0.0, 15.0, 34.0, 53.0, 73.0, 93.0, 113.0, 131.0, 148.0, 164.0, 178.0, 191.0, 204.0, 215.0, 226.0, 235.0, 242.0, 248.0, 253.0, 255.0, 255.0];

fn row(mode: &str, depth: u8, target: &str, method: &str, stops: Value, opacity: Option<Value>) -> Vec<f32> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 16, "mode": mode, "depth": depth, "background": "transparent"})).unwrap();
    if target == "mask" {
        s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    }
    let mut params = json!({"from": [100, 10], "to": [700, 10], "stops": stops, "method": method, "dither": false, "target": target});
    if let Some(opacity) = opacity {
        params["transparency"] = opacity;
    }
    s.execute("paint.gradient", params.clone()).unwrap();
    let st = s.active().unwrap();
    let surface = crate::channel_cmds::read_target_surface(&st.doc, st.active_layer, &params).unwrap();
    (0..800).map(|x| if target == "mask" { surface.pixel(x, 10)[0] } else { surface.rgba(x, 10)[3] }).map(|value| value * 255.0).collect()
}

fn fade(mode: &str, depth: u8, target: &str, method: &str) -> Vec<f32> {
    row(mode, depth, target, method, json!([[0, "#000000"], [1, "#000000"]]), Some(json!([[0, 100], [1, 0]])))
}

#[test]
fn smooth_transparency_follows_the_measured_layer_mask_fade() {
    for mode in ["rgb", "gray", "cmyk", "lab"] {
        for depth in [8, 16] {
            let output = fade(mode, depth, "mask", "smooth");
            for (i, expected) in MASK_ROW.into_iter().enumerate() {
                let x = 100 + 30 * i;
                assert!((output[x] - expected).abs() <= 2.0, "{mode} {depth}-bit, x={x}: {}, expected {expected}", output[x]);
            }
            assert!(output.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(output[50], 0.0);
            assert_eq!(output[750], 255.0);
        }
    }
}

#[test]
fn smooth_mask_fade_keeps_existing_pixel_deep_mask_and_other_method_curves() {
    let pixels = fade("rgb", 8, "pixels", "smooth");
    let deep_mask = fade("rgb", 32, "mask", "smooth");
    for (x, alpha) in [(50, 255.0), (250, 179.0), (400, 100.0), (550, 35.0), (750, 0.0)] {
        assert!((pixels[x] - alpha).abs() <= 2.0, "pixel alpha at {x}: {}", pixels[x]);
        assert!((deep_mask[x] - (255.0 - alpha)).abs() <= 2.0, "float mask at {x}: {}", deep_mask[x]);
    }

    for method in ["classic", "perceptual", "linear"] {
        let pixels = fade("rgb", 8, "pixels", method);
        let mask = fade("rgb", 8, "mask", method);
        for x in [50, 250, 400, 550, 750] {
            assert!((pixels[x] + mask[x] - 255.0).abs() <= 1.0, "{method} at {x}: pixel {}, mask {}", pixels[x], mask[x]);
        }
    }

    let colors = json!([[0, "#000000"], [1, "#ffffff"]]);
    let opaque = row("rgb", 16, "mask", "smooth", colors.clone(), None);
    assert_eq!(opaque, row("rgb", 16, "mask", "smooth", colors, Some(json!([[0, 100], [1, 100]]))));
    assert_eq!((opaque[50], opaque[750]), (0.0, 255.0));
}
