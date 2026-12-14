//! #14987: Satin command ranges and preservation of the values a PSD already stores.

use super::{Effect, Satin};
use crate::Session;
use serde_json::json;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

fn satin(s: &Session) -> &Satin {
    let state = s.active().unwrap();
    let layer = state.doc.layer(state.active_layer.unwrap()).unwrap();
    let [Effect::Satin(satin)] = layer.effects.items.as_slice() else { panic!("expected one Satin") };
    satin
}

fn values(satin: &Satin) -> (f32, f32, f32) {
    (satin.angle, satin.distance, satin.size)
}

#[test]
fn satin_clamps_command_values_and_keeps_in_range_angles() {
    for ((angle, distance, size), expected) in
        [((-400.0, 0.0, -5.0), (-360.0, 1.0, 0.0)), ((400.0, 1e9, 1e9), (360.0, 250.0, 250.0)), ((200.0, 140.0, 20.5), (200.0, 140.0, 20.5))]
    {
        let mut s = session();
        s.execute("layer.layerStyle.satin", json!({"angle": angle, "distance": distance, "size": size})).unwrap();
        assert_eq!(values(satin(&s)), expected);
    }
}

#[test]
fn satin_rejects_unknown_keys_and_preserves_explicit_layer_and_enabled() {
    let mut s = session();
    s.execute("layer.new.layer", json!({"name": "Satin Target"})).unwrap();
    let target = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let state = s.active().unwrap();
    let (doc, history, active) = (state.doc.clone(), state.history.past_len(), state.active_layer.unwrap());

    let err = s.execute("layer.layerStyle.satin", json!({"layer": target.0, "enabeld": false})).unwrap_err().to_string();
    assert!(err.contains("unknown parameter `enabeld`"), "{err}");
    let state = s.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&state.doc, &doc));
    assert_eq!(state.history.past_len(), history);

    let result = s.execute("layer.layerStyle.satin", json!({"layer": {"name": "Satin Target"}, "enabled": false})).unwrap();
    assert_eq!(result["layer"], json!(target.0));
    let state = s.active().unwrap();
    let [Effect::Satin(effect)] = state.doc.layer(target).unwrap().effects.items.as_slice() else { panic!("expected Satin on the target layer") };
    assert!(!effect.common.enabled);
    assert!(state.doc.layer(active).unwrap().effects.items.is_empty());
}

#[test]
fn satin_keeps_the_values_reopened_from_psd_when_they_are_unchanged() {
    let mut s = session();
    s.execute("layer.layerStyle.satin", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("Set stored Satin", |doc, _| {
        let layer = doc.layer_mut(id).unwrap();
        let orange = [1.0, 128.0 / 255.0, 0.0, 1.0];
        layer.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::from_xywh(5, 7, 17, 15), &orange);
        let [Effect::Satin(satin)] = layer.effects.items.as_mut_slice() else { panic!("expected one Satin") };
        (satin.angle, satin.distance, satin.size) = (-400.0, 300.0, 310.0);
        Ok(())
    })
    .unwrap();

    let bytes = photocraft_io::export(&s.active().unwrap().doc, "satin.psd", &Default::default()).unwrap().bytes;
    let reopened = photocraft_io::import("satin.psd", &bytes).unwrap().document;
    let imported = reopened
        .layers
        .iter()
        .flat_map(|layer| &layer.effects.items)
        .find_map(|fx| if let Effect::Satin(satin) = fx { Some(satin) } else { None })
        .expect("the PSD still carries the Satin");
    assert_eq!(values(imported), (-400.0, 300.0, 310.0));
    let rendered = photocraft_compose::render(&reopened, reopened.bounds());
    assert_eq!(rendered.px.len(), 32 * 32);
    assert!(rendered.px.iter().any(|pixel| pixel[3] > 0.0));
    let snapshot = serde_json::to_value(Effect::Satin(imported.clone())).unwrap();
    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "satin", "fx": &snapshot, "params": {}}]})).unwrap();
    let before = {
        let doc = &s.active().unwrap().doc;
        photocraft_compose::render(doc, doc.bounds())
    };

    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "satin", "fx": &snapshot, "params": {"angle": -400, "distance": 300, "size": 310}}]}))
        .unwrap();
    assert_eq!(values(satin(&s)), values(imported));
    let doc = &s.active().unwrap().doc;
    assert_eq!(photocraft_compose::render(doc, doc.bounds()).px.as_slice(), before.px.as_slice());

    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "satin", "fx": snapshot, "params": {"distance": 301}}]})).unwrap();
    assert_eq!(values(satin(&s)), (-400.0, 250.0, 310.0));
}

#[test]
fn a_style_preset_keeps_the_existing_satin_values() {
    let mut s = session();
    s.execute("style.presets.new", json!({"name":"Stored Satin", "effects":[["satin", {"angle":-400,"distance":300,"size":310}]]})).unwrap();
    s.execute("style.presets.apply", json!({"preset":"Stored Satin"})).unwrap();
    assert_eq!(values(satin(&s)), (-400.0, 300.0, 310.0));
}
