//! #19684: with one anchor selected in Direct Selection, ⌘T opens the box over the whole component
//! the anchor sits on, and Flip or Rotate then moves only that anchor. Measured on a closed rectangle
//! (675,75) (675,325) (475,325) (475,75) with (675,325) selected: the box spans 475,75 to 675,325,
//! Flip Horizontal puts the anchor at (475,325) and the other three stay; Cancel adds no step.

use egui::Modifiers;
use photocraft_doc::vector::Path;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

/// Saved path Path 1: the measured rectangle, plus an open line elsewhere that is not part of its
/// component. Targeted in the Paths panel, Direct Selection on, the corner (675,325) selected.
fn one_anchor_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.sync_views();
    let path = json!({"subpaths": [
        {"closed": true, "knots": [[675, 75], [675, 325], [475, 325], [475, 75]]},
        {"closed": false, "knots": [[100, 500], [300, 500]]},
    ]});
    app.run("path.set", json!({"name": "Path 1", "path": path})).unwrap();
    app.ui.selected_path = Some("Path 1".into());
    app.ui.tool = Tool::DirectSelection;
    testing::click(&mut app, [675.0, 325.0], Modifiers::NONE);
    assert_eq!(app.ui.direct_selection.anchors, vec![[0, 1]], "one corner anchor is selected");
    app
}

fn menu(app: &mut PhotocraftApp, id: &str) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, json!({})).unwrap_or_else(|e| panic!("{id}: {e}"));
}

fn path1(app: &PhotocraftApp) -> Path {
    app.session.active().unwrap().doc.paths.iter().find(|p| p.name == "Path 1").map(|p| p.path.clone()).expect("Path 1 is there")
}

fn anchors(path: &Path, sub: usize) -> Vec<[f64; 2]> {
    path.subpaths[sub].knots.iter().map(|k| [k.anchor.x, k.anchor.y]).collect()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// Flip Horizontal mirrors the selected anchor across the box's vertical centre line; Rotate 180°
/// turns it about the box's centre. Either way the box frames the rectangle, not the whole path,
/// and the unselected anchors stay where they were.
#[test]
fn flip_or_rotate_moves_only_the_selected_anchor() {
    for (id, moved) in [("edit.transform.flipHorizontal", [475.0, 325.0]), ("edit.transform.rotate180", [475.0, 75.0])] {
        let mut app = one_anchor_app();
        let before = path1(&app);
        let n = steps(&app);
        menu(&mut app, "edit.freeTransform");
        let rect = app.ui.transform.as_ref().expect("the box opened").rect_array();
        assert_eq!(rect, [475.0, 75.0, 675.0, 325.0], "{id}: the box frames the anchor's component");
        menu(&mut app, id);
        crate::transform_tool::commit(&mut app);
        assert!(app.ui.transform.is_none(), "{id}: the box closed: {}", app.ui.status);
        let after = path1(&app);
        let mut expected = anchors(&before, 0);
        expected[1] = moved;
        assert_eq!(anchors(&after, 0), expected, "{id}: only the selected anchor moved");
        assert_eq!(anchors(&after, 1), anchors(&before, 1), "{id}: the other subpath stayed");
        assert_eq!(steps(&app), n + 1, "{id}: one history step");
    }
}

/// Cancel puts the anchor back and adds no history step.
#[test]
fn cancel_leaves_the_path_unchanged() {
    let mut app = one_anchor_app();
    let before = anchors(&path1(&app), 0);
    let n = steps(&app);
    menu(&mut app, "edit.freeTransform");
    menu(&mut app, "edit.transform.flipHorizontal");
    crate::transform_tool::cancel(&mut app);
    assert!(app.ui.transform.is_none(), "the box closed");
    assert_eq!(anchors(&path1(&app), 0), before, "the path is unchanged");
    assert_eq!(steps(&app), n, "no step was added");
}

/// Warp then OK on the one selected anchor commits: the box's frame goes with the warp, because the
/// lone anchor's own bounds have no area. The path is bent, in one history step.
#[test]
fn warp_then_ok_on_one_anchor_commits() {
    use craft::draw::ui::transform::TransformEdit;
    use photocraft_geom::warp::{Warp, WarpStyle};

    let mut app = one_anchor_app();
    let n = steps(&app);
    menu(&mut app, "edit.freeTransform");
    menu(&mut app, "edit.transform.warp");
    let bounds = app.ui.transform.as_ref().expect("the box opened").rect_array();
    assert_eq!(bounds, [475.0, 75.0, 675.0, 325.0], "the box frames the anchor's component");
    let warp = Warp { style: WarpStyle::Arc, bend: 50.0, ..Warp::none(bounds) };
    let now = app.nudge_bundle.now;
    let _ = app.ui.transform.as_mut().unwrap().session.apply(TransformEdit::Warp(crate::state::SessionWarp::new(warp, false)), now);
    crate::transform_tool::commit(&mut app);
    assert!(app.ui.transform.is_none(), "the box closed: {}", app.ui.status);
    assert_eq!(steps(&app), n + 1, "one history step");
}
