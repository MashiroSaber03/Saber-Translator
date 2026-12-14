//! Choosing a symmetry type, and Transform Symmetry, put the symmetry in the Free Transform box (#17381).
use super::*;
use craft::behavior::kurbo::Vec2;
use photocraft_engine::Session;
use photocraft_paint::StrokePoint;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 80})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Brush;
    app
}

fn step(app: &PhotocraftApp) -> Option<String> {
    app.session.active().and_then(|st| st.history.undo_label()).map(str::to_owned)
}

/// Drags the open box `dx` to the right, as a move inside it would.
fn move_box(app: &mut PhotocraftApp, dx: f64) {
    let t = app.ui.transform.as_mut().expect("the box is open");
    t.edit_box(|b| {
        b.quad = b.quad.map(|p| p + Vec2::new(dx, 0.0));
        b.pivot += Vec2::new(dx, 0.0);
    });
}

fn mirror_x(app: &PhotocraftApp, x: f64) -> f64 {
    let symmetry = app.session.active().and_then(|st| st.symmetry.clone()).expect("a symmetry");
    let passes = symmetry.reflected_passes(&[StrokePoint::new(x, 40.0, 1.0)]);
    passes.last().and_then(|pass| pass.first()).map(|p| p.x).expect("a mirrored pass")
}

#[test]
fn choosing_a_type_opens_the_box_and_enter_or_escape_keep_it_placed() {
    for enter in [true, false] {
        let mut app = app();
        let ctx = app.ctx().clone();
        pick(&mut app, &ctx, SymmetryCommand::Mode(FwMode::Vertical));
        assert!(in_box(&app), "the new symmetry is in the transform box at once");
        let placed = preset(&app).expect("vertical symmetry");
        if enter {
            crate::transform_tool::commit(&mut app);
        } else {
            crate::transform_tool::cancel(&mut app);
        }
        assert!(app.ui.transform.is_none());
        assert_eq!(preset(&app), Some(placed), "the symmetry stays where it was placed (enter: {enter})");
        assert_eq!(step(&app).as_deref(), Some("New Symmetry Path"));
    }
}

#[test]
fn moving_the_box_moves_the_axis_strokes_mirror_across_and_undo_puts_it_back() {
    let mut app = app();
    let ctx = app.ctx().clone();
    pick(&mut app, &ctx, SymmetryCommand::Mode(FwMode::Vertical));
    let before = preset(&app).expect("vertical symmetry").center;
    move_box(&mut app, 20.0);
    crate::transform_tool::commit(&mut app);
    assert!(app.ui.transform.is_none(), "the commit closes the box");
    let after = preset(&app).expect("still a vertical symmetry").center;
    assert!((after[0] - before[0] - 20.0).abs() < 1e-9 && (after[1] - before[1]).abs() < 1e-9, "the axis moved with the box: {before:?} to {after:?}");
    assert_eq!(step(&app).as_deref(), Some("Transform Path"));
    let mirrored = mirror_x(&app, after[0] + 10.0);
    assert!((mirrored - (after[0] - 10.0)).abs() < 1e-9, "a stroke mirrors across the moved axis: {mirrored}");

    assert!(app.session.undo());
    assert_eq!(preset(&app).map(|p| p.center), Some(before), "undoing Transform Path puts the axis back");
    assert!(app.session.redo());
    assert_eq!(preset(&app).map(|p| p.center), Some(after), "redo moves it again");
}

#[test]
fn transform_symmetry_opens_the_same_box_for_a_straight_and_a_path_symmetry() {
    let mut app = app();
    let ctx = app.ctx().clone();
    app.run("paint.setSymmetry", json!({"mode": "horizontal"})).unwrap();
    pick(&mut app, &ctx, SymmetryCommand::Transform);
    assert!(in_box(&app), "a straight symmetry opens in the box");
    crate::transform_tool::cancel(&mut app);

    app.run("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    pick(&mut app, &ctx, SymmetryCommand::FromPath("work".into()));
    pick(&mut app, &ctx, SymmetryCommand::Transform);
    assert!(in_box(&app), "a path symmetry opens in the same box");
    let before = mirror_x(&app, 40.0);
    move_box(&mut app, 20.0);
    crate::transform_tool::commit(&mut app);
    assert_eq!(step(&app).as_deref(), Some("Transform Path"));
    let work = app.session.active().and_then(|st| st.doc.work_path.clone()).and_then(|p| p.control_bounds()).expect("the work path");
    assert!(work.0 > 30.0, "the symmetry's path moved with the box: {work:?}");
    let after = mirror_x(&app, 40.0);
    assert!(after > before, "strokes mirror across the moved path: {before} to {after}");
    assert!(app.session.undo());
    assert!((mirror_x(&app, 40.0) - before).abs() < 1e-9, "undo puts the path symmetry back");
}

/// Make Symmetry Path on a Paths row replaces the symmetry an open box frames: the box closes, so
/// its move never lands on the new symmetry's path.
#[test]
fn replacing_the_symmetry_closes_its_open_box() {
    let mut app = app();
    let ctx = app.ctx().clone();
    app.run("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    pick(&mut app, &ctx, SymmetryCommand::Mode(FwMode::Vertical));
    move_box(&mut app, 20.0);
    app.run("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    assert!(app.ui.transform.is_none(), "the box of the replaced symmetry is gone");
    crate::transform_tool::commit(&mut app);
    let x = app.session.active().unwrap().doc.work_path.as_ref().unwrap().control_bounds().unwrap().0;
    assert_eq!(x, 30.0, "the new symmetry's path stays where it was");
}

/// A replacement that fails leaves the box and its move as they were.
#[test]
fn a_failed_replacement_keeps_the_box() {
    let mut app = app();
    let ctx = app.ctx().clone();
    pick(&mut app, &ctx, SymmetryCommand::Mode(FwMode::Vertical));
    move_box(&mut app, 20.0);
    assert!(app.run("paint.setSymmetry", json!({"mode": "sideways"})).is_err());
    assert!(in_box(&app), "the box stays open");
    crate::transform_tool::commit(&mut app);
    assert_eq!(preset(&app).map(|p| p.center[0]), Some(70.0), "its move still lands");
}

/// Handles opened before an Image Size don't put the old centre back: they close without storing.
#[test]
fn handles_opened_before_image_size_store_nothing() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    begin_handles(&mut app).unwrap();
    app.run("image.imageSize", json!({"width": 200, "height": 80})).unwrap();
    let resized = preset(&app).expect("a symmetry").center;
    commit(&mut app);
    assert!(!is_open(&app));
    assert_eq!(preset(&app).map(|p| p.center), Some(resized), "the resized symmetry stays");
}
