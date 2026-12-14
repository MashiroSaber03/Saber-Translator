//! #17898: Edit › Transform › Flip Horizontal and Flip Vertical leave one History step named after
//! the command, and the three rotations one step named "Rotate", on one layer or several. Free
//! Transform and a preset on a layer mask keep "Free Transform".

use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::Session;

const PRESETS: [(&str, &str); 5] = [
    ("edit.transform.flipHorizontal", "Flip Horizontal"),
    ("edit.transform.flipVertical", "Flip Vertical"),
    ("edit.transform.rotate180", "Rotate"),
    ("edit.transform.rotate90Cw", "Rotate"),
    ("edit.transform.rotate90Ccw", "Rotate"),
];

/// A pixel layer with a red block off-centre, so every preset moves pixels.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 160})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("fill", |doc, active| {
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surface.format(), [1.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(Rect::new(20, 30, 90, 70), &px);
        Ok(())
    })
    .unwrap();
    s
}

/// Runs `id` and returns the names of the History steps it added.
fn steps(s: &mut Session, id: &str, p: Value) -> Vec<String> {
    let before = s.active().unwrap().history.entries().len();
    s.execute(id, p).unwrap_or_else(|e| panic!("{id}: {e}"));
    s.active().unwrap().history.entries()[before..].to_vec()
}

#[test]
fn each_preset_on_a_pixel_layer_is_one_step_named_after_it() {
    for (id, name) in PRESETS {
        let mut s = session();
        assert_eq!(steps(&mut s, id, json!({})), [name], "{id}");
    }
}

#[test]
fn a_preset_on_a_pixel_and_a_type_layer_is_one_named_step() {
    for (id, name) in PRESETS {
        let mut s = session();
        let pixels = s.active().unwrap().active_layer.unwrap().0;
        let text = s.execute("type.create", json!({"text": "AB", "x": 120, "y": 120})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layer": pixels})).unwrap();
        s.execute("layer.select", json!({"layer": text, "mode": "add"})).unwrap();
        assert_eq!(steps(&mut s, id, json!({})), [name], "{id}");
    }
}

#[test]
fn free_transform_and_a_targeted_mask_keep_free_transform() {
    let mut s = session();
    assert_eq!(steps(&mut s, "edit.transform", json!({"scaleX": 50, "scaleY": 50})), ["Free Transform"]);
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    assert_eq!(steps(&mut s, "edit.transform.flipHorizontal", json!({"target": "mask"})), ["Free Transform"]);
}
