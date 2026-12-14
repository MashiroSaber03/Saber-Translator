//! #18163: Layer › New › Group…, Artboard…, Frame from Layers, Layer Via Copy and Layer Via Cut
//! are disabled in Indexed Color, Bitmap and Multichannel documents, while Artboard from Layers…
//! and the layered modes (RGB, Grayscale, CMYK, Lab, plus unmeasured Duotone) keep today's
//! behaviour.

use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, LayerId, Size};
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::{EngineError, Session};

const FIVE: [&str; 5] = ["layer.new.group", "layer.new.artboard", "layer.new.frameFromLayers", "layer.new.layerViaCopy", "layer.new.layerViaCut"];

fn call_params(cmd: &str) -> Value {
    match cmd {
        "layer.new.artboard" => json!({"rect": [0, 0, 16, 16]}),
        _ => json!({}),
    }
}

fn assert_all_five_refused(s: &mut Session, mode_label: &str) {
    assert!(s.precheck("layer.new.group", &json!({})).is_err(), "{mode_label}: New Group precheck must refuse");
    for cmd in FIVE {
        let why = s.disabled_reason(cmd);
        assert!(why.as_deref().is_some_and(|w| w.contains(mode_label)), "{mode_label} {cmd}: expected disabled reason naming `{mode_label}`, got {why:?}");
        assert!(!s.is_enabled(cmd), "{mode_label} {cmd}: stays enabled");

        let doc_before = s.active().unwrap().doc.clone();
        let hist_before = s.active().unwrap().history.entries();
        let err = s.execute(cmd, call_params(cmd)).unwrap_err();
        assert!(matches!(err, EngineError::Disabled(..)), "{mode_label} {cmd}: got {err:?}");
        assert!(std::sync::Arc::ptr_eq(&doc_before, &s.active().unwrap().doc), "{mode_label} {cmd}: touched document");
        assert_eq!(s.active().unwrap().history.entries(), hist_before, "{mode_label} {cmd}: touched History");
    }
}

#[test]
fn bitmap_disables_and_refuses_all_five_commands() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "bitmap", "background": "white"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Bitmap);
    assert_all_five_refused(&mut s, "Bitmap mode");
}

#[test]
fn indexed_color_disables_and_refuses_all_five_commands() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
    assert_all_five_refused(&mut s, "Indexed Color mode");
}

#[test]
fn multichannel_disables_and_refuses_all_five_commands() {
    // Converted Multichannel document (no layers today, #18164).
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "cmyk", "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Multichannel);
    assert_all_five_refused(&mut s, "Multichannel mode");

    // Multichannel document with an active pixel layer, so `frameFromLayers` and `layerViaCut`
    // also hit the mode guard rather than a missing-layer guard.
    let mut layered = crate::session();
    layered.add_document(Document::with_background("mc", Size::new(16, 16), ColorMode::Multichannel, SampleType::U8, Color::BLACK), None);
    assert_all_five_refused(&mut layered, "Multichannel mode");
}

#[test]
fn artboard_from_layers_keeps_its_rule_in_the_three_modes() {
    let mut bmp = crate::session();
    bmp.execute("file.new", json!({"width": 16, "height": 16, "mode": "bitmap", "background": "white"})).unwrap();
    assert!(bmp.is_enabled("layer.new.artboardFromLayers"));

    let mut idx = crate::session();
    idx.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    idx.execute("image.mode.indexedColor", json!({})).unwrap();
    assert!(idx.is_enabled("layer.new.artboardFromLayers"));

    let mut mc = crate::session();
    mc.execute("file.new", json!({"width": 16, "height": 16, "mode": "cmyk", "depth": 8, "background": "white"})).unwrap();
    mc.execute("image.mode.multichannel", json!({})).unwrap();
    // The conversion keeps its Background selected (#18164), and the reference application's
    // right-click menu on that row offers Artboard from Layers….
    assert!(mc.is_enabled("layer.new.artboardFromLayers"));
}

#[test]
fn rgb_grayscale_cmyk_lab_and_duotone_keep_todays_behaviour() {
    let modes: &[(&str, &[u32])] = &[("rgb", &[8, 16, 32]), ("gray", &[8, 16, 32]), ("cmyk", &[8, 16, 32]), ("lab", &[8, 16])];
    for &(mode, depths) in modes {
        for &depth in depths {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth, "background": "white"})).unwrap();
            let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
            s.edit("paint", |doc, _| {
                let px = doc.layer(id).unwrap().surface().unwrap().default_pixel();
                let mut filled = px;
                if let Some(first) = filled.first_mut() {
                    *first = 1.0;
                }
                if let Some(last) = filled.last_mut() {
                    *last = 1.0;
                }
                doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 10, 10), &filled);
                Ok(())
            })
            .unwrap();
            for cmd in FIVE {
                assert!(s.is_enabled(cmd), "{mode} {depth}-bit: {cmd} disabled: {:?}", s.disabled_reason(cmd));
            }
        }
    }

    // Duotone (not measured): stays enabled and runnable.
    for cmd in FIVE {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 16, "height": 16, "mode": "gray", "depth": 8, "background": "white"})).unwrap();
        s.execute("image.mode.duotone", json!({"type": "monotone"})).unwrap();
        assert_eq!(s.active().unwrap().doc.mode, ColorMode::Duotone);
        let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.edit("paint", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 10, 10), &[0.5, 1.0]);
            Ok(())
        })
        .unwrap();
        s.execute("select.rect", json!({"x": 2, "y": 2, "width": 6, "height": 6})).unwrap();
        assert!(s.is_enabled(cmd), "Duotone: {cmd}");
        s.execute(cmd, call_params(cmd)).unwrap_or_else(|e| panic!("Duotone {cmd}: {e}"));
    }

    // Existing preconditions still hold in RGB: no document, no active layer, and non-pixel layer.
    let empty = crate::session();
    for cmd in FIVE {
        assert!(!empty.is_enabled(cmd), "no document: {cmd}");
    }
    let mut rgb = crate::session();
    rgb.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    rgb.execute("layer.new.group", json!({})).unwrap();
    assert!(!rgb.is_enabled("layer.new.layerViaCut"), "group has no pixels");
    rgb.execute("select.deselectLayers", json!({})).unwrap();
    assert!(!rgb.is_enabled("layer.new.frameFromLayers"), "frameFromLayers still needs an active layer");
}

/// #20028: on the Index layer of an Indexed Color document, Group from Layers… and Group Layers
/// (⌘G) are disabled with a reason and refuse to run; an RGB document's layer still groups.
#[test]
fn indexed_index_layer_refuses_both_grouping_commands() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "depth": 8, "background": "transparent"})).unwrap();
    let layer = s.active().unwrap().active_layer.unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(layer).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 6, 6), &[0.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.mode, ColorMode::Indexed);
    let index = st.active_layer.expect("the Index layer is active");
    assert!(!st.doc.is_background(index), "the Index layer is not a Background, so only the mode can refuse it");

    for cmd in ["layer.new.groupFromLayers", "layer.groupLayers"] {
        let why = s.disabled_reason(cmd);
        assert!(why.as_deref().is_some_and(|w| w.contains("Indexed Color mode")), "{cmd}: {why:?}");
        let doc_before = s.active().unwrap().doc.clone();
        let hist_before = s.active().unwrap().history.entries();
        let err = s.execute(cmd, json!({})).unwrap_err();
        assert!(matches!(err, EngineError::Disabled(..)), "{cmd}: got {err:?}");
        assert!(std::sync::Arc::ptr_eq(&doc_before, &s.active().unwrap().doc), "{cmd}: touched the document");
        assert_eq!(s.active().unwrap().history.entries(), hist_before, "{cmd}: touched History");
    }

    for cmd in ["layer.new.groupFromLayers", "layer.groupLayers"] {
        let mut rgb = crate::session();
        rgb.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "depth": 8, "background": "transparent"})).unwrap();
        assert!(rgb.is_enabled(cmd), "RGB {cmd}: {:?}", rgb.disabled_reason(cmd));
        rgb.execute(cmd, json!({})).unwrap_or_else(|e| panic!("RGB {cmd}: {e}"));
    }
}
