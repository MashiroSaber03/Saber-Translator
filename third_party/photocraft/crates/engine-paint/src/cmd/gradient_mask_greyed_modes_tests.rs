use photocraft_color::BlendMode;
use serde_json::{Value, json};

use crate::{Session, channel_cmds};

const MASK_LEVEL: f32 = 128.0 / 255.0;

fn seeded_surface(mode: &str, depth: u8, target: &Value) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 8, "mode": mode, "depth": depth, "background": "transparent"})).unwrap();
    match target.as_str() {
        Some("mask") => s.execute("layer.layerMask.revealAll", json!({})).unwrap(),
        Some("quickMask") => s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap(),
        Some("pixels") => Value::Null,
        _ => s.execute("channel.new", json!({})).unwrap(),
    };
    let active = s.active().unwrap().active_layer;
    let params = json!({"target": target});
    s.edit("Seed the backdrop", |doc, _| {
        let (surface, _) = channel_cmds::target_surface(doc, active, &params)?;
        let gray = [MASK_LEVEL];
        let rgba = [MASK_LEVEL, MASK_LEVEL, MASK_LEVEL, 1.0];
        let sample: &[f32] = if target == "pixels" { &rgba } else { &gray };
        for x in 0..40 {
            surface.write_pixel(x, 3, sample);
        }
        Ok(())
    })
    .unwrap();
    s
}

fn gradient_row(mut s: Session, target: &Value, blend: &str) -> Vec<f32> {
    let params = json!({
        "from": [4, 3], "to": [32, 3], "stops": [[0, "#000000"], [1, "#ffffff"]],
        "target": target, "mode": blend, "method": "smooth", "dither": false
    });
    s.execute("paint.gradient", params.clone()).unwrap();
    let state = s.active().unwrap();
    let surface = channel_cmds::read_target_surface(&state.doc, state.active_layer, &params).unwrap();
    (0..40).map(|x| surface.pixel(x, 3)[0]).collect()
}

#[test]
fn nonseparable_gradient_modes_match_normal_throughout_rgb_layer_masks() {
    let target = json!("mask");
    for depth in [8, 16] {
        let normal = gradient_row(seeded_surface("rgb", depth, &target), &target, "normal");
        assert_eq!(normal[0], 0.0);
        assert_eq!(normal[39], 1.0);
        for mode in ["darkerColor", "lighterColor", "hue", "saturation", "color", "luminosity"] {
            assert_eq!(gradient_row(seeded_surface("rgb", depth, &target), &target, mode), normal, "{depth}-bit {mode}");
        }
        let darken = gradient_row(seeded_surface("rgb", depth, &target), &target, "darken");
        assert_eq!(darken[0], 0.0);
        assert!((darken[39] - MASK_LEVEL).abs() < 1.0 / 65535.0);
    }
}

#[test]
fn outside_the_rgb_mask_depths_darker_color_still_keeps_the_darker_backdrop() {
    for (mode, depth, target) in [
        ("rgb", 8, json!("pixels")),
        ("rgb", 8, json!("quickMask")),
        ("rgb", 8, json!({"channel": 0})),
        ("rgb", 32, json!("mask")),
        ("gray", 16, json!("mask")),
    ] {
        let normal = gradient_row(seeded_surface(mode, depth, &target), &target, "normal");
        // Float mask luma can be one representable step below white. Integer storage rounds it.
        let white_tolerance = if depth == 32 { 4.0 * f32::EPSILON } else { 0.0 };
        assert!((normal[39] - 1.0).abs() <= white_tolerance, "{mode} {depth}-bit {target}: {}", normal[39]);
        let row = gradient_row(seeded_surface(mode, depth, &target), &target, BlendMode::DarkerColor.label());
        assert!((row[39] - MASK_LEVEL).abs() < 1.0 / 65535.0, "{mode} {depth}-bit {target}");
    }
}
