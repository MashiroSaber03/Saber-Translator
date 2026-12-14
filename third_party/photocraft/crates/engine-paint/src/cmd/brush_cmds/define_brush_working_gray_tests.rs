//! #18230: RGB brush definitions follow the working Gray used by Mode > Grayscale.

use super::*;
use craft_cms::Builtin;

const COMMANDS: [&str; 2] = ["brush.defineFromSelection", "edit.defineBrushPreset"];

fn rgb_source(depth: u32, rgb: [f32; 3], profile: Builtin) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8, "depth": depth, "background": "white"})).unwrap();
    s.edit("RGB source", |doc, active| {
        doc.icc_profile = Some(profile.profile().to_bytes());
        let bounds = doc.bounds();
        doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(bounds, &[rgb[0], rgb[1], rgb[2], 1.0]);
        Ok(())
    })
    .unwrap();
    s
}

fn define(s: &mut Session, command: &str) -> f32 {
    let doc = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.past_len();
    s.execute(command, json!({"name": "Working gray"})).unwrap();
    assert!(std::sync::Arc::ptr_eq(&doc, &s.active().unwrap().doc));
    assert_eq!(s.active().unwrap().history.past_len(), history);
    let TipShape::Sampled(tip) = &*s.tools.brush.tip else { panic!("expected a sampled tip") };
    (1.0 - tip.get(4, 4)) * 255.0
}

#[test]
fn default_working_gray_matches_measured_dab_values_at_each_depth() {
    for command in COMMANDS {
        for depth in [8, 16, 32] {
            for (rgb, expected) in [([128, 128, 128], 106.0), ([255, 0, 0], 108.0), ([0, 0, 255], 51.0)] {
                let mut s = rgb_source(depth, rgb.map(|v| v as f32 / 255.0), Builtin::Srgb);
                let value = define(&mut s, command);
                assert!((value - expected).abs() <= 2.0, "{command}, depth {depth}, {rgb:?}: {value}");
            }
        }
    }
}

#[test]
fn gray_gamma_22_and_the_document_profile_control_density() {
    for command in COMMANDS {
        for (profile, rgb, expected) in [
            (Builtin::Srgb, [255, 0, 0], 129.0),
            (Builtin::Srgb, [0, 255, 0], 219.0),
            (Builtin::Srgb, [0, 0, 255], 72.0),
            (Builtin::Srgb, [128, 128, 128], 127.0),
            (Builtin::AdobeRgbCompat, [255, 0, 0], 150.0),
        ] {
            let mut s = rgb_source(16, rgb.map(|v| v as f32 / 255.0), profile);
            s.execute("edit.colorSettings", json!({"workingGray": Builtin::GrayGamma22.id()})).unwrap();
            let value = define(&mut s, command);
            assert!((value - expected).abs() <= 2.0, "{command}, {profile:?}, {rgb:?}: {value}");
        }
    }
}

#[test]
fn rgb_density_matches_mode_grayscale_with_the_same_conversion_settings() {
    for command in COMMANDS {
        for gray in [Builtin::DotGain20Compat, Builtin::GrayGamma22] {
            for (intent, bpc) in [("relative", true), ("absolute", false)] {
                let mut s = rgb_source(16, [0.25, 0.5, 0.75], Builtin::AdobeRgbCompat);
                s.execute("edit.colorSettings", json!({"workingGray": gray.id(), "intent": intent, "bpc": bpc})).unwrap();
                let captured = define(&mut s, command);
                s.execute("image.mode.grayscale", json!({})).unwrap();
                let st = s.active().unwrap();
                let expected = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(4, 4)[0] * 255.0;
                assert!((captured - expected).abs() <= 1.0, "{command}, {gray:?}, {intent}, BPC {bpc}: {captured} vs {expected}");
            }
        }
    }
}

#[test]
fn changing_working_gray_keeps_the_existing_preset() {
    let mut s = rgb_source(8, [0.5; 3], Builtin::Srgb);
    let default = define(&mut s, COMMANDS[0]);
    let captured = (*s.tools.brush).clone();
    s.execute("edit.colorSettings", json!({"workingGray": Builtin::GrayGamma22.id()})).unwrap();
    assert_eq!(*s.tools.brush, captured);
    assert_eq!(s.tools.presets.iter().find(|preset| preset.name == "Working gray").unwrap().brush, captured);
    let gamma_22 = define(&mut s, COMMANDS[0]);
    assert!((default - gamma_22).abs() > 15.0, "the next definition follows the new working Gray");
}

#[test]
fn untagged_rgb_keeps_its_existing_source_profile_fallback() {
    let mut tagged = rgb_source(16, [0.25, 0.5, 0.75], Builtin::Srgb);
    let mut untagged = rgb_source(16, [0.25, 0.5, 0.75], Builtin::Srgb);
    untagged
        .edit("Remove source profile", |doc, _| {
            doc.icc_profile = None;
            Ok(())
        })
        .unwrap();
    assert!((define(&mut tagged, COMMANDS[0]) - define(&mut untagged, COMMANDS[0])).abs() <= 1.0 / 255.0);
}

#[test]
fn grayscale_uses_its_stored_channel_with_either_working_gray() {
    for command in COMMANDS {
        for depth in [8, 16, 32] {
            for gray in [Builtin::DotGain20Compat, Builtin::GrayGamma22] {
                let mut s = crate::session();
                s.execute("edit.colorSettings", json!({"workingGray": gray.id()})).unwrap();
                s.execute("file.new", json!({"width": 8, "height": 8, "mode": "gray", "depth": depth, "background": "white"})).unwrap();
                s.edit("Native gray source", |doc, active| {
                    doc.icc_profile = Some(Builtin::DotGain20Compat.profile().to_bytes());
                    let bounds = doc.bounds();
                    doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(bounds, &[0.4, 1.0]);
                    Ok(())
                })
                .unwrap();
                let value = define(&mut s, command);
                assert!((value - 102.0).abs() <= 1.0, "{command}, depth {depth}, {gray:?}: {value}");
            }
        }
    }
}
