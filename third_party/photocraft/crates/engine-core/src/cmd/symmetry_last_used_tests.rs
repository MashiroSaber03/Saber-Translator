//! #17379: Symmetry Off remembers the symmetry it turned off, and Last Used Symmetry brings it
//! back where it was, per document.

use photocraft_paint::StrokePoint;
use serde_json::json;

use super::PaintingSymmetry;
use crate::Session;

const LAST_USED: &str = "paint.symmetryLastUsed";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    s
}

fn symmetry(s: &Session) -> Option<PaintingSymmetry> {
    s.active().unwrap().symmetry.clone()
}

#[test]
fn last_used_is_grey_until_symmetry_off_and_while_a_symmetry_is_on() {
    let mut s = session();
    assert!(!s.is_enabled(LAST_USED), "a fresh document has nothing to bring back");
    assert!(s.execute(LAST_USED, json!({})).is_err());

    s.execute("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "grey while the first symmetry is on");

    s.execute("paint.symmetryDisable", json!({})).unwrap();
    assert!(s.is_enabled(LAST_USED), "enabled after Symmetry Off");

    s.execute(LAST_USED, json!({})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "grey again once the symmetry is back on");
}

#[test]
fn a_moved_symmetry_comes_back_where_it_was_and_mirrors_again() {
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    // Transform Symmetry stores its result through `paint.setSymmetry` with a centre and a turn.
    s.execute("paint.setSymmetry", json!({"mode": "vertical", "center": [120, 80], "rotation": 30})).unwrap();
    let moved = symmetry(&s).unwrap();

    s.execute("paint.symmetryDisable", json!({})).unwrap();
    assert!(symmetry(&s).is_none(), "Symmetry Off still turns the symmetry off");

    s.execute(LAST_USED, json!({})).unwrap();
    let back = symmetry(&s).expect("Last Used Symmetry turns it back on");
    assert_eq!(back.preset().map(|p| (p.center, p.rotation)), moved.preset().map(|p| (p.center, p.rotation)), "same centre and angle");
    let stroke = [StrokePoint::new(300.0, 40.0, 1.0)];
    let mirrored = back.reflected_passes(&stroke);
    assert!(!mirrored.is_empty() && mirrored != vec![stroke.to_vec()], "strokes mirror again");
    assert_eq!(mirrored, moved.reflected_passes(&stroke), "across the moved axis");
}

#[test]
fn each_document_has_its_own_last_used_symmetry() {
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "horizontal"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    assert!(s.is_enabled(LAST_USED));

    s.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "the second document has nothing to bring back");
    s.execute("paint.setSymmetry", json!({"mode": "dual"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();

    assert!(s.set_active(0));
    s.execute(LAST_USED, json!({})).unwrap();
    assert_eq!(symmetry(&s).and_then(|p| p.preset()).map(|p| p.mode.id()), Some("horizontal"), "the first document gets its own symmetry back");
}

#[test]
fn the_remembered_symmetry_stays_on_its_pixels_through_a_crop() {
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "vertical", "center": [200, 150], "rotation": 0})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("image.crop", json!({"x": 100, "y": 0, "width": 300, "height": 300})).unwrap();

    s.execute(LAST_USED, json!({})).unwrap();
    let center = symmetry(&s).and_then(|p| p.preset()).map(|p| p.center);
    assert_eq!(center, Some([100.0, 150.0]), "the axis moved left with the pixels it was on");
}

#[test]
fn a_symmetry_from_a_layer_path_comes_back_with_another_layer_selected() {
    let mut s = session();
    s.execute("shape.create", json!({"kind": "rect", "rect": [100, 50, 120, 80], "fill": "#ff0000"})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "layer"})).unwrap();
    let axis = symmetry(&s).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();

    s.execute("layer.new.layer", json!({})).unwrap();
    assert!(s.is_enabled(LAST_USED), "the shape layer's path is still there");
    s.execute(LAST_USED, json!({})).unwrap();
    assert_eq!(symmetry(&s), Some(axis), "the axis taken from the shape layer comes back");
}

#[test]
fn a_path_symmetry_whose_path_is_deleted_has_nothing_to_bring_back() {
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"knots": [[100, 50], [150, 50], [200, 100]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    assert!(s.is_enabled(LAST_USED));

    s.execute("path.delete", json!({"name": "Path 1"})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "grey once the symmetry path is gone");
    assert!(s.execute(LAST_USED, json!({})).is_err());
    assert!(symmetry(&s).is_none());
}

#[test]
fn the_remembered_path_symmetry_follows_rename_path_and_save_path() {
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"knots": [[100, 50], [150, 50], [200, 100]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("path.rename", json!({"name": "Path 1", "to": "Axis"})).unwrap();
    assert!(s.is_enabled(LAST_USED), "the renamed path is still there");
    s.execute(LAST_USED, json!({})).unwrap();
    assert_eq!(symmetry(&s).as_ref().and_then(PaintingSymmetry::path_source), Some("Axis"));

    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[10, 10], [10, 200]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("path.rename", json!({"name": "work", "to": "Saved"})).unwrap();
    assert!(s.is_enabled(LAST_USED), "Save Path keeps the Work Path as a named path");
    s.execute("path.delete", json!({"name": "Saved"})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "grey once the saved path is deleted");
}

#[test]
fn renaming_a_saved_path_from_or_to_layer_leaves_the_layer_symmetry_alone() {
    let mut s = session();
    s.execute("shape.create", json!({"kind": "rect", "rect": [100, 50, 120, 80], "fill": "#ff0000"})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "layer"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("path.set", json!({"name": "layer", "path": {"subpaths": [{"knots": [[10, 10], [10, 200]]}]}})).unwrap();
    s.execute("path.rename", json!({"name": "layer", "to": "Other"})).unwrap();
    s.execute(LAST_USED, json!({})).unwrap();
    assert_eq!(symmetry(&s).as_ref().and_then(PaintingSymmetry::path_source), Some("layer"), "still the active layer's path");

    s.execute("path.set", json!({"name": "Axis", "path": {"subpaths": [{"knots": [[10, 10], [10, 200]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Axis"})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("path.rename", json!({"name": "Axis", "to": "layer"})).unwrap();
    assert!(!s.is_enabled(LAST_USED), "not turned into the active layer's path: `Axis` is gone");
}

#[test]
fn last_used_is_a_symmetry_path_state_that_makes_its_path_active_again() {
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "vertical", "history": true})).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    let active = |s: &Session| s.active().unwrap().doc.paths.iter().any(|p| p.symmetry.as_ref().is_some_and(|sym| sym.active));
    assert!(!active(&s));

    s.execute(LAST_USED, json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.history.undo_label(), Some(super::SYMMETRY_PATH));
    assert!(active(&s), "the type's path is the active symmetry path again");
    assert_eq!(symmetry(&s).as_ref().and_then(PaintingSymmetry::bound_path), Some("Vertical Symmetry 1"));

    assert!(s.undo());
    assert!(symmetry(&s).is_none() && !active(&s), "Undo turns it off again");
    assert!(s.is_enabled(LAST_USED));
}

#[test]
fn last_used_mirrors_across_the_path_as_it_is_now() {
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"knots": [[100, 50], [100, 250]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    let before = symmetry(&s).unwrap();
    s.execute("paint.symmetryDisable", json!({})).unwrap();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"knots": [[300, 50], [300, 250]]}]}})).unwrap();

    s.execute(LAST_USED, json!({})).unwrap();
    let stroke = [StrokePoint::new(200.0, 100.0, 1.0)];
    let mirrored = symmetry(&s).unwrap().reflected_passes(&stroke);
    assert_ne!(mirrored, before.reflected_passes(&stroke), "across the edited path, not the axis it had");
}
