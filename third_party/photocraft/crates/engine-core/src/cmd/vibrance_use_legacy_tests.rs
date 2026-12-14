//! #18837: Use Legacy of the Vibrance adjustment through the commands. A new Vibrance layer starts
//! with it off, `layer.newAdjustmentLayer.vibrance` and `layer.setAdjustment` take `useLegacy`, other
//! edits keep it, and Image › Adjustments › Vibrance always uses the older method.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Adjustment, Document, Layer, LayerContent, LayerId};
use photocraft_geom::{Rect, Size};
use serde_json::json;

use crate::Session;

const RED: [f32; 4] = [200.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0, 1.0];

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4, "height": 4})).unwrap();
    s
}

fn active_vibrance(s: &Session) -> (f32, f32, bool) {
    let d = s.active().unwrap();
    let layer = d.doc.layer(d.active_layer.unwrap()).unwrap();
    match &layer.content {
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance, saturation, use_legacy, .. }) => (*vibrance, *saturation, *use_legacy),
        other => panic!("not a Vibrance layer: {other:?}"),
    }
}

#[test]
fn a_new_layer_starts_off_and_the_commands_take_use_legacy() {
    let mut s = session();
    s.execute("layer.newAdjustmentLayer.vibrance", json!({"vibrance": 40})).unwrap();
    assert_eq!(active_vibrance(&s), (40.0, 0.0, false), "a new layer uses the current method");
    s.execute("layer.setAdjustment", json!({"useLegacy": true})).unwrap();
    assert_eq!(active_vibrance(&s), (40.0, 0.0, true), "the switch keeps the values");
    s.execute("layer.setAdjustment", json!({"saturation": -20})).unwrap();
    assert_eq!(active_vibrance(&s), (40.0, -20.0, true), "an edit without the key keeps Use Legacy");
    s.execute("layer.setAdjustment", json!({"useLegacy": false})).unwrap();
    assert_eq!(active_vibrance(&s), (40.0, -20.0, false));
    let mut t = session();
    t.execute("layer.newAdjustmentLayer.vibrance", json!({"saturation": 10, "useLegacy": true})).unwrap();
    assert_eq!(active_vibrance(&t), (0.0, 10.0, true));
    assert!(t.execute("layer.setAdjustment", json!({"useLegacy": "yes"})).is_err(), "useLegacy must be true or false");
}

/// A red pixel layer; Image › Adjustments › Vibrance with `params` on it; the red that results.
fn image_vibrance(mut params: serde_json::Value) -> [f32; 3] {
    let mut doc = Document::new("Vibrance", Size::new(2, 2), ColorMode::Rgb, SampleType::U8);
    let mut base = Layer::raster("Base", PixelFormat::RGBA8);
    base.surface_mut().unwrap().fill_rect(Rect::new(0, 0, 2, 2), &RED);
    let id: LayerId = base.id;
    doc.layers = vec![base].into();
    let mut s = crate::session();
    s.add_document(doc, None);
    params["layer"] = json!(id.0);
    s.execute("image.adjustments.vibrance", params).unwrap();
    let p = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().pixel(0, 0);
    [p[0], p[1], p[2]]
}

#[test]
fn image_adjustments_vibrance_keeps_the_older_method() {
    let legacy = Adjustment::Vibrance { vibrance: 0.0, saturation: -100.0, temperature: 0.0, tint: 0.0, use_legacy: true };
    let current = Adjustment::Vibrance { vibrance: 0.0, saturation: -100.0, temperature: 0.0, tint: 0.0, use_legacy: false };
    let want = photocraft_compose::adjust::adjust_color(&legacy, RED);
    let other = photocraft_compose::adjust::adjust_color(&current, RED);
    assert!((0..3).any(|k| (want[k] - other[k]).abs() > 10.0 / 255.0), "the methods differ on red: {want:?} vs {other:?}");
    for params in [json!({"saturation": -100}), json!({"saturation": -100, "useLegacy": false})] {
        let got = image_vibrance(params.clone());
        assert!((0..3).all(|k| (got[k] - want[k]).abs() <= 1.0 / 255.0), "{params}: {got:?}, older method {want:?}");
    }
}

#[test]
fn a_vibrance_saved_before_use_legacy_loads_with_it_on() {
    let old: Adjustment = serde_json::from_value(json!({"Vibrance": {"vibrance": 40.0, "saturation": -20.0}})).unwrap();
    assert!(matches!(old, Adjustment::Vibrance { use_legacy: true, .. }), "{old:?}");
    let new = Adjustment::Vibrance { vibrance: 40.0, saturation: -20.0, temperature: 0.0, tint: 0.0, use_legacy: false };
    assert_eq!(serde_json::from_value::<Adjustment>(serde_json::to_value(&new).unwrap()).unwrap(), new);
}
