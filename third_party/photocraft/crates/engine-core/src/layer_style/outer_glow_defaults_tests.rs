//! #14944: the Outer Glow page's factory values (Screen, 35 %, white, Softer, Spread 0, Size 7,
//! Linear, Anti-aliased off, Range 50) and the rule that a glow already stored keeps its own
//! values. The measured pixels of the factory glow sit within 2 levels of the reference
//! application's on the grey test document.

use super::*;
use crate::Session;
use serde_json::json;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

/// The one glow the active layer carries, as an outer glow.
fn outer_glow(s: &Session) -> Glow {
    let d = s.active().unwrap();
    let l = d.doc.layer(d.active_layer.unwrap()).unwrap();
    match l.effects.items.as_slice() {
        [Effect::OuterGlow(g)] => g.clone(),
        other => panic!("no outer glow: {other:?}"),
    }
}

/// #14944: Layer > Layer Style > Outer Glow... on a layer without one starts from the reference
/// application's factory values. The dialog seeds a new instance from `effect_defaults`, and the
/// command without params builds the same effect, so both are checked here.
#[test]
fn a_new_outer_glow_starts_at_the_factory_values() {
    let d = effect_defaults("outerGlow");
    assert_eq!(d["blend"], json!("Screen"), "blend");
    assert_eq!(d["opacity"], json!(35), "opacity");
    assert_eq!(d["color"], json!("#ffffff"), "colour");
    assert_eq!(d["technique"], json!("softer"), "technique");
    assert_eq!(d["spread"], json!(0), "spread");
    assert_eq!(d["size"], json!(7), "size");
    assert_eq!(d["contour"], json!("Linear"), "contour");
    assert_eq!(d["antiAlias"], json!(false), "anti-aliased");
    assert_eq!(d["range"], json!(50), "range");
    assert_eq!(d["noise"], json!(0), "noise");
}

/// #14944: `layer.layerStyle.outerGlow` without params makes the same effect the page starts at.
#[test]
fn an_outer_glow_command_without_params_makes_the_factory_effect() {
    let mut s = session();
    s.execute("layer.layerStyle.outerGlow", json!({})).unwrap();
    let g = outer_glow(&s);
    assert_eq!(g.common.blend, BlendMode::Screen, "blend mode");
    assert!((g.common.opacity * 100.0 - 35.0).abs() < 1e-4, "opacity {} %", g.common.opacity * 100.0);
    let FxPaint::Color(c) = g.paint else { panic!("not a plain colour: {:?}", g.paint) };
    let rgb = c.to_rgb();
    assert!(rgb.iter().all(|v| (v - 1.0).abs() < 1e-4), "colour {rgb:?} is not white");
    assert_eq!((g.technique, g.spread, g.size), (GlowTechnique::Softer, 0.0, 7.0));
    assert!(matches!(g.contour, Contour::Linear), "contour {:?}", g.contour);
    assert!(!g.anti_alias, "anti-aliased");
    assert!((g.range - 0.5).abs() < 1e-4, "range {}", g.range);
    assert_eq!(g.noise, 0.0, "noise");
}

#[test]
fn outer_glow_rejects_unknown_keys_before_editing_the_target_layer() {
    let mut s = session();
    let target = s.active().unwrap().active_layer.unwrap();
    let active = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    let state = s.active().unwrap();
    let before = state.doc.clone();
    let steps = state.history.past_len();
    let id = "layer.layerStyle.outerGlow";

    let error = s.execute(id, json!({"layer": target.0, "antiAlais": true})).unwrap_err();
    assert!(error.to_string().contains("unknown parameter `antiAlais`"), "{error}");
    let state = s.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&state.doc, &before));
    assert_eq!(state.history.past_len(), steps);

    s.execute(id, json!({"layer": target.0, "enabled": false, "antiAlias": true, "technique": "precise", "range": 25, "color": [0.0, 1.0, 0.0]})).unwrap();
    let state = s.active().unwrap();
    let [Effect::OuterGlow(glow)] = state.doc.layer(target).unwrap().effects.items.as_slice() else { panic!("expected one Outer Glow") };
    assert!(!glow.common.enabled);
    assert!(glow.anti_alias);
    assert_eq!(glow.range, 0.25);
    assert_eq!(glow.technique, GlowTechnique::Precise);
    let FxPaint::Color(color) = &glow.paint else { panic!("expected an Outer Glow color") };
    assert_eq!(color.to_rgb(), [0.0, 1.0, 0.0]);
    assert_eq!(state.active_layer.unwrap().0, active);
    assert!(state.doc.layer(state.active_layer.unwrap()).unwrap().effects.items.is_empty());
    assert_eq!(state.history.past_len(), steps + 1);
}

/// #14944: Reset to Default reads these factory values through `layer.layerStyle.defaultFor`
/// until a Make Default stores other ones; the saved values keep winning (the Make Default path
/// is not re-measured, so it keeps today's behaviour).
#[test]
fn reset_to_default_restores_the_outer_glow_factory_values() {
    let mut s = session();
    let d = s.execute("layer.layerStyle.defaultFor", json!({"kind": "outerGlow"})).unwrap();
    assert_eq!(d["user"], json!(false));
    assert_eq!((d["params"]["opacity"].as_f64(), d["params"]["color"].as_str(), d["params"]["size"].as_f64()), (Some(35.0), Some("#ffffff"), Some(7.0)));
    s.execute("layer.layerStyle.makeDefault", json!({"kind": "outerGlow", "params": {"opacity": 12, "size": 3}})).unwrap();
    let saved = s.execute("layer.layerStyle.defaultFor", json!({"kind": "outerGlow"})).unwrap();
    assert_eq!(saved["user"], json!(true));
    assert_eq!((saved["params"]["opacity"].as_f64(), saved["params"]["size"].as_f64()), (Some(12.0), Some(3.0)), "a saved default still wins");
}

/// #14944: an Outer Glow the document already carries keeps the values it was read with. The
/// Layer Style dialog's OK (and so a PSD or `.pcraft` effect edited in it) goes through
/// `layer.layerStyle.replace` with the effect's own snapshot: absent params leave it alone.
#[test]
fn a_stored_outer_glow_keeps_its_own_values_through_replace() {
    let mut s = session();
    s.execute("layer.layerStyle.outerGlow", json!({"opacity": 75, "color": "#ffffbe", "size": 5})).unwrap();
    let stored = outer_glow(&s);
    let snapshot = serde_json::to_value(Effect::OuterGlow(stored.clone())).unwrap();
    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "outerGlow", "params": {}, "fx": snapshot}]})).unwrap();
    let kept = outer_glow(&s);
    assert_eq!(kept, stored, "an edited effect list left the glow's values alone");
    assert!((kept.common.opacity * 100.0 - 75.0).abs() < 1e-4 && (kept.size - 5.0).abs() < 1e-4, "kept {kept:?}");
}
