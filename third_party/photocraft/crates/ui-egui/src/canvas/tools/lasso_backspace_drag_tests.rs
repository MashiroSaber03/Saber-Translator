//! #18127: Backspace or Delete pressed while the Lasso's mouse button is still held is ignored, as measured in the
//! reference application: the drag goes on, the release makes the same selection as without the key with one "Lasso"
//! step, and no layer is deleted. With no gesture in progress the keys keep their usual route. Driven through the
//! real canvas and the app's key route.

use egui::{Key, Modifiers};
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

/// 800 x 600 on white, an opaque pixel layer "Red" active, no selection, the Lasso.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.run("layer.new.layer", json!({"name": "Red"})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.ui.tool = Tool::Lasso;
    app
}

fn layers(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().doc.layers.len()
}

fn steps(app: &PhotocraftApp) -> Vec<String> {
    app.session.active().unwrap().history.entries().iter().map(ToString::to_string).collect()
}

/// The selection's bounds and its value on a coarse grid over the document.
fn selection(app: &PhotocraftApp) -> Option<(Rect, Vec<u8>)> {
    let st = app.session.active()?;
    let sel = st.doc.selection.as_ref()?;
    let grid = (0..600).step_by(10).flat_map(|y| (0..800).step_by(10).map(move |x| (x, y)));
    Some((sel.content_bounds(), grid.map(|(x, y)| (sel.pixel(x, y)[0] * 255.0).round() as u8).collect()))
}

/// Press at 100,100, drag to 300,100, `key` with the button held (none: no key), drag to 200,300 and release.
fn lasso(app: &mut PhotocraftApp, key: Option<Key>) {
    testing::press(app, [100.0, 100.0], Modifiers::NONE);
    testing::move_to(app, [200.0, 100.0], Modifiers::NONE);
    testing::move_to(app, [300.0, 100.0], Modifiers::NONE);
    if let Some(key) = key {
        testing::key(app, key, Modifiers::NONE);
    }
    testing::move_to(app, [250.0, 200.0], Modifiers::NONE);
    testing::move_to(app, [200.0, 300.0], Modifiers::NONE);
    testing::release(app, [200.0, 300.0], Modifiers::NONE);
}

#[test]
fn a_delete_key_during_a_held_lasso_drag_changes_nothing() {
    let mut plain = app();
    let before = steps(&plain);
    lasso(&mut plain, None);
    let expected = selection(&plain).expect("the drag selects");
    assert!(!expected.0.is_empty(), "the outline encloses pixels");
    assert_eq!(steps(&plain)[before.len()..], ["Lasso"], "without a key: one Lasso step");
    for key in [Key::Backspace, Key::Delete] {
        let mut app = app();
        let (before, count) = (steps(&app), layers(&app));
        lasso(&mut app, Some(key));
        assert_eq!(layers(&app), count, "{key:?}: the layer is still there");
        assert_eq!(steps(&app)[..before.len()], before[..], "{key:?}: the earlier steps stay");
        assert_eq!(steps(&app)[before.len()..], ["Lasso"], "{key:?}: one Lasso step and nothing else");
        assert_eq!(selection(&app).as_ref(), Some(&expected), "{key:?}: the same selection as without the key");
    }
}

#[test]
fn a_delete_key_with_no_lasso_gesture_keeps_its_route() {
    for key in [Key::Backspace, Key::Delete] {
        let mut app = app();
        let count = layers(&app);
        testing::key(&mut app, key, Modifiers::NONE);
        assert_eq!(layers(&app), count - 1, "{key:?}: no selection and no gesture: the active layer is deleted");
        assert_eq!(steps(&app).last().map(String::as_str), Some("Delete Layer"), "{key:?}");
    }
}
