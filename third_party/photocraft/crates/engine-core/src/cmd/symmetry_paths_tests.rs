//! #17376: every symmetry the symmetry menu chooses is a path "<Type> Symmetry N" in the Paths panel,
//! exactly one of them the active symmetry, with its own history state; Symmetry Off and Make Symmetry
//! Path are "Symmetry Path" states, and undo brings back the active symmetry before them.

use photocraft_paint::StrokePoint;
use serde_json::json;

use crate::Session;
use crate::symmetry_cmds::PaintingSymmetry;

/// An 800x600 document, the size the reference was measured on.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    s
}

/// The symmetry menu's choice of `mode`.
fn choose(s: &mut Session, mode: &str) {
    s.execute("paint.setSymmetry", json!({"mode": mode, "history": true})).unwrap();
}

/// The document's symmetry paths, top to bottom: name and whether it is the active one.
fn symmetry_paths(s: &Session) -> Vec<(String, bool)> {
    s.active().unwrap().doc.paths.iter().filter_map(|p| Some((p.name.clone(), p.symmetry.as_ref()?.active))).collect()
}

/// The newest history state's name.
fn last_step(s: &Session) -> String {
    s.active().unwrap().history.undo_label().unwrap_or_default().to_owned()
}

/// The mode of the symmetry in force, or "path:<source>" for a path symmetry.
fn in_force(s: &Session) -> Option<String> {
    match s.active().unwrap().symmetry.as_ref()? {
        PaintingSymmetry::Preset(p, _) => Some(p.mode.id().to_owned()),
        PaintingSymmetry::Path(axis) => Some(format!("path:{}", axis.source)),
    }
}

/// The ends of every subpath of the saved path `name`, each pair in either order.
fn axes(s: &Session, name: &str) -> Vec<[[f64; 2]; 2]> {
    let st = s.active().unwrap();
    let path = &st.doc.paths.iter().find(|p| p.name == name).unwrap().path;
    path.subpaths
        .iter()
        .map(|sub| {
            let (a, b) = (sub.knots.first().unwrap().anchor, sub.knots.last().unwrap().anchor);
            let mut ends = [[a.x, a.y], [b.x, b.y]];
            ends.sort_by(|p, q| p.partial_cmp(q).unwrap());
            ends
        })
        .collect()
}

/// A line's two ends.
type Line = [[f64; 2]; 2];

fn near(a: Line, b: Line) -> bool {
    a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6)
}

#[test]
fn choosing_a_type_again_adds_the_next_numbered_path_and_makes_it_the_active_one() {
    let mut s = session();
    choose(&mut s, "vertical");
    assert_eq!(last_step(&s), "New Symmetry Path");
    choose(&mut s, "vertical");
    assert_eq!(symmetry_paths(&s), [("Vertical Symmetry 1".to_owned(), false), ("Vertical Symmetry 2".to_owned(), true)]);
    choose(&mut s, "dual");
    let paths = symmetry_paths(&s);
    assert_eq!(paths.last(), Some(&("Dual Axis Symmetry 1".to_owned(), true)), "each type counts on its own: {paths:?}");
    assert_eq!(paths.iter().filter(|(_, active)| *active).count(), 1, "exactly one symmetry path is active: {paths:?}");
}

#[test]
fn symmetry_paths_are_centred_and_span_three_quarters_of_the_canvas() {
    let mut s = session();
    let expected: [(&str, &str, &[Line]); 4] = [
        ("vertical", "Vertical Symmetry 1", &[[[400.0, 75.0], [400.0, 525.0]]]),
        ("horizontal", "Horizontal Symmetry 1", &[[[100.0, 300.0], [700.0, 300.0]]]),
        ("dual", "Dual Axis Symmetry 1", &[[[400.0, 75.0], [400.0, 525.0]], [[100.0, 300.0], [700.0, 300.0]]]),
        ("diagonal", "Diagonal Symmetry 1", &[[[100.0, 75.0], [700.0, 525.0]]]),
    ];
    for (mode, name, lines) in expected {
        choose(&mut s, mode);
        let got = axes(&s, name);
        assert!(got.len() == lines.len() && got.iter().zip(lines).all(|(a, b)| near(*a, *b)), "{mode}: {got:?}");
    }
}

#[test]
fn history_names_and_undo_bring_back_the_active_symmetry_before_them() {
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"knots": [[100, 50], [150, 50], [200, 100]]}]}})).unwrap();
    choose(&mut s, "vertical");
    choose(&mut s, "horizontal");

    s.execute("paint.symmetryDisable", json!({})).unwrap();
    assert_eq!(last_step(&s), "Symmetry Path");
    assert_eq!(in_force(&s), None);
    let off = [("Vertical Symmetry 1".to_owned(), false), ("Horizontal Symmetry 1".to_owned(), false)];
    assert_eq!(symmetry_paths(&s), off, "Symmetry Off leaves the paths, none active");
    assert!(s.undo());
    assert_eq!(in_force(&s).as_deref(), Some("horizontal"), "undo of Symmetry Off brings the symmetry back");
    assert_eq!(symmetry_paths(&s).last(), Some(&("Horizontal Symmetry 1".to_owned(), true)));

    // Make Symmetry Path on a plain path: it keeps its name and becomes the active symmetry.
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    assert_eq!(last_step(&s), "Symmetry Path");
    assert_eq!(in_force(&s).as_deref(), Some("path:Path 1"));
    let paths = symmetry_paths(&s);
    assert!(paths.contains(&("Path 1".to_owned(), true)) && paths.iter().filter(|(_, active)| *active).count() == 1, "{paths:?}");

    // Making an older type's path active again mirrors across its axes as when it was chosen.
    s.execute("paint.symmetryFromPath", json!({"name": "Vertical Symmetry 1"})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("vertical"));
    assert!(s.undo());
    assert_eq!(in_force(&s).as_deref(), Some("path:Path 1"), "undo brings the previous active symmetry back");
    assert!(symmetry_paths(&s).contains(&("Path 1".to_owned(), true)));

    // Deleting the active symmetry path is a Delete Path state and leaves symmetry off.
    s.execute("path.delete", json!({"name": "Path 1"})).unwrap();
    assert_eq!(last_step(&s), "Delete Path");
    assert_eq!(in_force(&s), None);

    // Undo back past both choices: no symmetry and no symmetry path.
    while s.active().unwrap().history.undo_label().is_some_and(|label| label != "Save Path") {
        assert!(s.undo());
    }
    assert_eq!(in_force(&s), None);
    assert!(symmetry_paths(&s).is_empty());
}

#[test]
fn deleting_the_active_type_path_turns_symmetry_off_and_undo_brings_it_back() {
    let mut s = session();
    choose(&mut s, "vertical");
    choose(&mut s, "horizontal");
    s.execute("path.delete", json!({"name": "Vertical Symmetry 1"})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("horizontal"), "an inactive symmetry path goes without the symmetry");
    s.execute("path.delete", json!({"name": "Horizontal Symmetry 1"})).unwrap();
    assert_eq!(last_step(&s), "Delete Path");
    assert_eq!(in_force(&s), None, "deleting the active symmetry path leaves symmetry off");
    assert!(s.undo());
    assert_eq!(in_force(&s).as_deref(), Some("horizontal"));
    assert_eq!(symmetry_paths(&s), [("Horizontal Symmetry 1".to_owned(), true)]);
}

#[test]
fn strokes_mirror_across_the_whole_axis_beyond_the_drawn_path() {
    let mut s = session();
    choose(&mut s, "vertical");
    let st = s.active().unwrap();
    // Above the path's top end at y = 75.
    let mirrored = st.symmetry.as_ref().unwrap().reflected_passes(&[StrokePoint::new(300.0, 10.0, 1.0)]);
    let p = mirrored[0][0];
    assert!((p.x - 500.0).abs() < 1e-9 && (p.y - 10.0).abs() < 1e-9, "{p:?}");
}

#[test]
fn a_document_opens_with_the_symmetry_of_its_active_symmetry_path() {
    let mut s = session();
    choose(&mut s, "diagonal");
    choose(&mut s, "vertical");
    let doc = (*s.active().unwrap().doc).clone();
    let bytes = photocraft_format::save_to_bytes(&doc, &Default::default()).unwrap();
    let reopened = crate::DocState::new(photocraft_format::load_from_bytes(&bytes).unwrap(), None);
    assert_eq!(reopened.doc.paths.iter().filter(|p| p.symmetry.is_some()).count(), 2, "the symmetry paths survive saving");
    let point = [StrokePoint::new(130.0, 20.0, 1.0)];
    let mirror = |symmetry: Option<&PaintingSymmetry>| symmetry.map(|sym| sym.reflected_passes(&point)[0][0]);
    let (before, after) = (mirror(s.active().unwrap().symmetry.as_ref()).unwrap(), mirror(reopened.symmetry.as_ref()).expect("a symmetry is in force"));
    assert!((before.x - after.x).abs() < 1e-9 && (before.y - after.y).abs() < 1e-9, "the active one mirrors as before saving: {before:?} {after:?}");
    assert_eq!(reopened.symmetry.as_ref().and_then(PaintingSymmetry::preset).map(|p| p.mode.id()), Some("vertical"));
}

/// The x where a stroke at (300, 300) mirrors to.
fn mirror_x(s: &Session) -> Option<f64> {
    let passes = s.active().unwrap().symmetry.as_ref()?.reflected_passes(&[StrokePoint::new(300.0, 300.0, 1.0)]);
    Some(passes[0][0].x)
}

/// A vertical line at `x`, as `path.set` takes it.
fn line(x: f64) -> serde_json::Value {
    json!({"subpaths": [{"closed": false, "knots": [[x, 0], [x, 600]]}]})
}

#[test]
fn the_symmetry_follows_its_saved_path_through_edits_renames_and_saving_the_work_path() {
    // Editing the path the symmetry is taken from moves the symmetry; Undo puts the old axis back.
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": line(400.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    s.execute("path.set", json!({"name": "Path 1", "path": line(350.0)})).unwrap();
    assert_eq!(mirror_x(&s), Some(400.0), "strokes mirror across the edited path");
    assert!(s.undo());
    assert_eq!(mirror_x(&s), Some(500.0), "undo puts the old axis back");

    // A type's path edited by hand: the symmetry it stands for moves with it.
    let mut s = session();
    choose(&mut s, "vertical");
    s.execute("path.set", json!({"name": "Vertical Symmetry 1", "path": line(350.0)})).unwrap();
    assert_eq!(mirror_x(&s), Some(400.0));

    // A renamed source keeps the symmetry, and deleting it under its new name turns symmetry off.
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": line(400.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    s.execute("path.rename", json!({"name": "Path 1", "to": "Axis"})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("path:Axis"));
    assert!(s.undo());
    assert_eq!(in_force(&s).as_deref(), Some("path:Path 1"), "undo of the rename names the old path again");
    assert!(s.redo());
    s.execute("path.delete", json!({"name": "Axis"})).unwrap();
    assert_eq!(in_force(&s), None);

    // Saving the work path the symmetry is taken from makes the saved path the active symmetry,
    // which the document then opens with.
    let mut s = session();
    s.execute("path.set", json!({"name": "work", "path": line(400.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("path.rename", json!({"name": "work", "to": "Saved"})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("path:Saved"));
    assert_eq!(symmetry_paths(&s), [("Saved".to_owned(), true)]);
    let reopened = crate::DocState::new((*s.active().unwrap().doc).clone(), None);
    assert_eq!(reopened.symmetry, s.active().unwrap().symmetry, "the document opens with the saved path's symmetry");
}

#[test]
fn transform_symmetry_moves_only_the_path_of_the_symmetry_in_force() {
    // A tool setting replaced the Vertical path's symmetry: the box moves the setting, not the path,
    // also when the setting draws nearly the same axis.
    for (mode, x) in [("horizontal", 400.0), ("vertical", 400.0003)] {
        let mut s = session();
        choose(&mut s, "vertical");
        s.execute("paint.setSymmetry", json!({"mode": mode, "center": [x, 300]})).unwrap();
        let vertical = axes(&s, "Vertical Symmetry 1");
        s.execute("paint.transformSymmetry", json!({"matrix": [1, 0, 0, 1, 50, 50]})).unwrap();
        assert_eq!(axes(&s, "Vertical Symmetry 1"), vertical, "{mode}: the path of a symmetry not in force stays put");
    }

    // A shear of a Dual path: the path is drawn anew from the squared-up symmetry.
    let mut s = session();
    choose(&mut s, "dual");
    s.execute("paint.transformSymmetry", json!({"matrix": [1, 0, 0.5, 1, 0, 0]})).unwrap();
    let st = s.active().unwrap();
    let named = st.doc.paths.iter().find(|p| p.name == "Dual Axis Symmetry 1").unwrap();
    let preset = st.symmetry.as_ref().and_then(PaintingSymmetry::preset).unwrap();
    assert!(crate::symmetry_cmds::draws(&preset, named), "the sheared path draws the symmetry in force, which the document reopens with");

    // An uneven Image Size of turned Dual axes squares the symmetry up again: its path is drawn
    // anew, and still moves with the symmetry.
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "dual", "rotation": 45, "history": true})).unwrap();
    s.execute("image.imageSize", json!({"width": 1600, "height": 600})).unwrap();
    let st = s.active().unwrap();
    let preset = st.symmetry.as_ref().and_then(PaintingSymmetry::preset).unwrap();
    let named = st.doc.paths.iter().find(|p| p.name == "Dual Axis Symmetry 1").unwrap();
    assert!(crate::symmetry_cmds::draws(&preset, named), "the path draws the squared-up symmetry");
    let before = axes(&s, "Dual Axis Symmetry 1");
    s.execute("paint.transformSymmetry", json!({"matrix": [1, 0, 0, 1, 50, 0]})).unwrap();
    assert_ne!(axes(&s, "Dual Axis Symmetry 1"), before, "Transform Symmetry still moves the path");

    // A stretched Radial path keeps its first spoke and its count but not its even spacing: it is
    // drawn anew, so its spokes stay evenly spaced as the symmetry's are.
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "radial", "axes": 6, "history": true})).unwrap();
    s.execute("paint.transformSymmetry", json!({"matrix": [2, 0, 0, 1, 0, 0]})).unwrap();
    let st = s.active().unwrap();
    let path = &st.doc.paths.iter().find(|p| p.name == "Radial Symmetry 1").unwrap().path;
    let spokes: Vec<f64> = path
        .subpaths
        .iter()
        .map(|sub| {
            let (a, b) = (sub.knots.first().unwrap().anchor, sub.knots.last().unwrap().anchor);
            (b.y - a.y).atan2(b.x - a.x).to_degrees()
        })
        .collect();
    assert_eq!(spokes.len(), 6);
    for pair in spokes.windows(2) {
        let step = (pair[1] - pair[0]).rem_euclid(360.0);
        assert!((step - 60.0).abs() < 1e-6, "the spokes stay 60 degrees apart: {spokes:?}");
    }

    // A smaller Radial path mirrored left to right keeps its spokes, in the reverse order: it is
    // kept as it was, not drawn anew at the default size.
    let mut s = session();
    s.execute("paint.setSymmetry", json!({"mode": "radial", "axes": 6, "history": true})).unwrap();
    s.execute("paint.transformSymmetry", json!({"matrix": [0.5, 0, 0, 0.5, 200, 150]})).unwrap();
    let small = axes(&s, "Radial Symmetry 1");
    s.execute("paint.transformSymmetry", json!({"matrix": [-1, 0, 0, 1, 800, 0]})).unwrap();
    let mut mirrored: Vec<Line> = small.iter().map(|ends| ends.map(|[x, y]| [800.0 - x, y])).collect();
    for ends in &mut mirrored {
        ends.sort_by(|p, q| p.partial_cmp(q).unwrap());
    }
    let after = axes(&s, "Radial Symmetry 1");
    assert!(mirrored.iter().all(|m| after.iter().any(|a| near(*a, *m))), "the mirrored path keeps its size: {after:?} {mirrored:?}");
}

#[test]
fn a_symmetry_path_edited_into_no_axis_ends_the_symmetry_and_is_no_longer_active() {
    let mut s = session();
    s.execute("path.set", json!({"name": "Path 1", "path": line(400.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "Path 1"})).unwrap();
    s.execute("path.set", json!({"name": "Path 1", "path": {"subpaths": [{"closed": false, "knots": [[10, 10], [10, 10]]}]}})).unwrap();
    assert_eq!((in_force(&s), symmetry_paths(&s)), (None, vec![("Path 1".to_owned(), false)]));
    assert!(s.undo());
    assert_eq!((in_force(&s).as_deref(), symmetry_paths(&s)), (Some("path:Path 1"), vec![("Path 1".to_owned(), true)]));

    // A path symmetry's source can't take the name that stands for the active layer's path.
    assert!(s.execute("path.rename", json!({"name": "Path 1", "to": "layer"})).is_err());
    assert_eq!(in_force(&s).as_deref(), Some("path:Path 1"));
}

#[test]
fn a_snapshot_brings_back_the_symmetry_of_the_paths_it_restores() {
    let mut s = session();
    choose(&mut s, "vertical");
    s.execute("history.newSnapshot", json!({})).unwrap();
    s.execute("path.rename", json!({"name": "Vertical Symmetry 1", "to": "Axis"})).unwrap();
    s.execute("history.selectSnapshot", json!({"snapshot": 1})).unwrap();
    let st = s.active().unwrap();
    let named = st.doc.paths.iter().find(|p| p.name == "Vertical Symmetry 1").unwrap();
    assert!(crate::symmetry_cmds::is_symmetry_of(st.symmetry.as_ref(), named), "the restored row is the symmetry in force");
    assert!(s.undo());
    assert_eq!(s.active().unwrap().symmetry.as_ref().and_then(PaintingSymmetry::bound_path), Some("Axis"), "undo puts the renamed binding back");

    // A tool setting stays what it is.
    s.execute("paint.setSymmetry", json!({"mode": "horizontal"})).unwrap();
    s.execute("history.selectSnapshot", json!({"snapshot": 1})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("horizontal"));

    // A work-path symmetry with a snapshot that has no work path: its active symmetry path is the
    // symmetry, as when the document is opened.
    s.execute("path.set", json!({"name": "work", "path": line(300.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("history.selectSnapshot", json!({"snapshot": 1})).unwrap();
    assert_eq!(in_force(&s).as_deref(), Some("vertical"));

    // A snapshot whose work path gives no axis: symmetry is off, not the saved path's.
    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"closed": false, "knots": [[10, 10], [10, 10]]}]}})).unwrap();
    s.execute("history.newSnapshot", json!({})).unwrap();
    s.execute("path.set", json!({"name": "work", "path": line(300.0)})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("history.selectSnapshot", json!({"snapshot": 2})).unwrap();
    assert_eq!(in_force(&s), None);
}

#[test]
fn a_path_edited_into_no_axis_is_no_longer_active_even_under_a_tool_setting() {
    let mut s = session();
    choose(&mut s, "vertical");
    s.execute("paint.setSymmetry", json!({"mode": "horizontal"})).unwrap();
    s.execute("path.set", json!({"name": "Vertical Symmetry 1", "path": {"subpaths": [{"closed": false, "knots": [[10, 10], [10, 10]]}]}})).unwrap();
    assert_eq!(symmetry_paths(&s), [("Vertical Symmetry 1".to_owned(), false)]);
    assert_eq!(in_force(&s).as_deref(), Some("horizontal"), "the tool setting stays");
    assert!(s.undo());
    assert_eq!(symmetry_paths(&s), [("Vertical Symmetry 1".to_owned(), true)]);
}

#[test]
fn a_radial_or_mandala_path_gives_back_its_centre_turn_and_segment_count() {
    for (mode, axes, name) in [("radial", 7, "Radial Symmetry 1"), ("mandala", 5, "Mandala Symmetry 1")] {
        let mut s = session();
        s.execute("paint.setSymmetry", json!({"mode": mode, "center": [300, 250], "rotation": 20, "axes": axes, "history": true})).unwrap();
        assert_eq!(symmetry_paths(&s), [(name.to_owned(), true)]);
        let chosen = s.active().unwrap().symmetry.as_ref().and_then(PaintingSymmetry::preset).unwrap();
        let same = |p: photocraft_paint::symmetry::PresetSymmetry| {
            let turn = (p.rotation - chosen.rotation).rem_euclid(360.0);
            p.mode == chosen.mode
                && p.axes == chosen.axes
                && (p.center[0] - chosen.center[0]).abs() < 1e-6
                && (p.center[1] - chosen.center[1]).abs() < 1e-6
                && (turn < 1e-6 || 360.0 - turn < 1e-6)
        };
        choose(&mut s, "vertical");
        s.execute("paint.symmetryFromPath", json!({"name": name})).unwrap();
        let again = s.active().unwrap().symmetry.as_ref().and_then(PaintingSymmetry::preset).unwrap();
        assert!(same(again), "{mode}: made active again {again:?}, chosen {chosen:?}");
        let doc = (*s.active().unwrap().doc).clone();
        let reopened =
            crate::DocState::new(photocraft_format::load_from_bytes(&photocraft_format::save_to_bytes(&doc, &Default::default()).unwrap()).unwrap(), None);
        let opened = reopened.symmetry.as_ref().and_then(PaintingSymmetry::preset).unwrap();
        assert!(same(opened), "{mode}: reopened {opened:?}, chosen {chosen:?}");
    }
}
