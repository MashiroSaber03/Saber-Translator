//! Free Transform presses on an open box (#11103): clicks keep their rules. A click on the box
//! moves nothing, a jittery click outside it on the image leaves it as it was, a double-click on it
//! commits. The box's drag start and the preview's mip levels are the framework's (`TransformBox`,
//! `PreviewTextures`).

use egui::Modifiers;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

/// An 800 × 600 document with a red block (x 100..300, y 100..300) on layer "Paint" and Free
/// Transform controls enabled.
fn move_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.extras.snap = false;
    app.ui.tool = Tool::Move;
    let paint = LayerId(app.run("layer.new.layer", json!({"name": "Paint"})).unwrap()["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": paint.0})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 200})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool_options.move_show_transform = true;
    app
}

fn app() -> Box<PhotocraftApp> {
    let mut app = move_app();
    let app_ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &app_ctx, "edit.freeTransform", json!({})).unwrap();
    testing::frame(&mut app);
    assert!(app.ui.transform.is_some(), "Free Transform is open");
    app
}

fn quad(app: &PhotocraftApp) -> [[f64; 2]; 4] {
    app.ui.transform.as_ref().expect("the box is open").quad_array()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn a_click_on_the_box_moves_nothing_and_keeps_it_open() {
    let mut app = app();
    let (start, before) = (quad(&app), steps(&app));
    testing::click(&mut app, [200.0, 200.0], Modifiers::NONE);
    assert!(app.ui.transform.is_some());
    assert_eq!(quad(&app), start);
    assert_eq!(steps(&app), before);
}

#[test]
fn a_jittery_click_outside_the_box_on_the_image_leaves_it_as_it_was() {
    let mut app = app();
    let pivot = |app: &PhotocraftApp| app.ui.transform.as_ref().map(|t| t.session.pivot());
    let (start, at) = (quad(&app), pivot(&app));
    // Only the Background has pixels here (#11100): the box stays open.
    testing::press(&mut app, [600.0, 450.0], Modifiers::NONE);
    testing::move_to(&mut app, [601.0, 450.0], Modifiers::NONE);
    testing::release(&mut app, [601.0, 450.0], Modifiers::NONE);
    assert!(app.ui.transform.is_some(), "the box stays open");
    assert_eq!((quad(&app), pivot(&app)), (start, at), "the jitter's turn is put back");
}

#[test]
fn a_double_click_on_the_box_still_commits() {
    let mut app = app();
    // Moved 10 px first: committing an unchanged box adds no History step.
    app.ui.transform.as_mut().unwrap().edit_box(|b| *b = b.moved((10.0, 0.0).into()));
    testing::frame(&mut app);
    let before = steps(&app);
    testing::double_click(&mut app, [200.0, 200.0], Modifiers::NONE);
    testing::frame(&mut app);
    assert!(app.ui.transform.is_none(), "committed");
    assert_eq!(steps(&app), before + 1);
}

#[test]
fn move_controls_follow_the_first_pixel_and_keep_the_grip_when_the_preview_arrives() {
    let mut app = move_app();
    app.session.set_cooperative_jobs(true);
    let before = steps(&app);
    testing::press(&mut app, [300.0, 300.0], Modifiers::NONE);
    testing::move_to(&mut app, [301.0, 301.0], Modifiers::NONE);
    let first = quad(&app)[2];
    assert!((first[0] - 301.0).abs() < 0.5 && (first[1] - 301.0).abs() < 0.5, "{first:?}");
    testing::frame(&mut app);
    assert_eq!(quad(&app)[2], first, "publishing the preview preserves the gesture");
    assert_eq!(crate::transform_tool::moving_texel(&app, [150, 150]).0, Some(egui::Color32::RED));
    testing::move_to(&mut app, [315.0, 315.0], Modifiers::NONE);
    testing::release(&mut app, [315.0, 315.0], Modifiers::NONE);
    let last = quad(&app)[2];
    assert!((last[0] - 315.0).abs() < 0.5 && (last[1] - 315.0).abs() < 0.5, "{last:?}");
    assert_eq!(steps(&app), before);
    crate::transform_tool::commit(&mut app);
    assert_eq!(steps(&app), before + 1);
}

#[test]
fn the_first_drag_of_a_rotated_smart_object_keeps_its_placed_corners() {
    let mut app = move_app();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app.run("edit.transform", json!({"rotate": 30})).unwrap();
    app.session.set_cooperative_jobs(true);
    let st = app.session.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    let (_, corners) = photocraft_engine::smart_cmds::placed_box(&st.doc, layer).unwrap();
    let grip = corners[2];
    let dx = grip[0] - corners[0][0];
    let dy = grip[1] - corners[0][1];
    let length = dx.hypot(dy);
    let to = [grip[0] + 2.0 * dx / length, grip[1] + 2.0 * dy / length];
    testing::press(&mut app, grip, Modifiers::NONE);
    testing::move_to(&mut app, to, Modifiers::NONE);
    let moved = quad(&app);
    let distance = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    assert!(distance(moved[2], to) < 0.75, "the rotated grip follows the pointer");
    assert!(distance(moved[0], corners[0]) < 0.75, "the opposite corner stays anchored");
    testing::frame(&mut app);
    assert!(crate::transform_tool::preview_ready(&app));
    assert_eq!(quad(&app), moved, "installing the preview preserves the placed box");
    testing::release(&mut app, to, Modifiers::NONE);
}

#[test]
fn a_pending_controls_preview_keeps_the_source_visible_and_can_be_canceled_or_committed() {
    for commit in [false, true] {
        let mut app = move_app();
        let first = app.session.active().unwrap().active_layer.unwrap();
        app.run("layer.duplicate", json!({"inPlace": true})).unwrap();
        app.run("layer.select", json!({"layer": first.0, "mode": "add"})).unwrap();
        app.session.set_cooperative_jobs(true);
        let original = app.session.active().unwrap().doc.clone();
        let before = steps(&app);
        let ctx = app.ctx().clone();
        crate::transform_tool::begin_from_controls(&mut app, &ctx).unwrap();
        let t = app.ui.transform.as_mut().expect("the session can already receive the gesture");
        let layers = t.layers.clone();
        assert_eq!(layers.len(), 2);
        t.edit_box(|b| *b = b.moved((8.0, 0.0).into()));
        let (shown, key) = crate::canvas::display_doc(&mut app, 0);
        assert!(std::sync::Arc::ptr_eq(&shown, &original) && key == 0, "show the original until the moving pixels can replace it");
        if commit {
            crate::transform_tool::commit(&mut app);
        } else {
            crate::transform_tool::cancel(&mut app);
        }
        testing::frame(&mut app);
        assert!(app.ui.transform.is_none() && app.transform_preview.is_none());
        assert_eq!(steps(&app), before + usize::from(commit));
        let doc = &app.session.active().unwrap().doc;
        for id in layers {
            let bounds = photocraft_engine::transform_cmds::transform_frame(doc, doc.layer(LayerId(id)).unwrap());
            assert_eq!(bounds.x0, if commit { 108 } else { 100 });
        }
    }
}

#[test]
fn a_large_layer_opens_on_the_same_gesture_as_a_small_one() {
    // Two small painted patches give the layer a >16 MP frame without a full-size fixture.
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 4608, "height": 4608, "background": "transparent"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    for at in [100, 4500] {
        app.run("select.rect", json!({"x": at, "y": at, "width": 1, "height": 1})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.sync_views();
    let view = &mut app.ui.views[0];
    view.center = [200.0, 200.0];
    view.zoom = 1.0;
    view.clear_pending();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_show_transform = true;
    app.ui.extras.snap = false;
    app.background_jobs = true;
    let before = steps(&app);
    testing::press(&mut app, [100.0, 100.0], Modifiers::NONE);
    testing::move_to(&mut app, [101.0, 101.0], Modifiers::NONE);
    let corner = quad(&app)[0];
    assert!((corner[0] - 101.0).abs() < 0.5 && (corner[1] - 101.0).abs() < 0.5, "{corner:?}");
    crate::transform_tool::cancel(&mut app);
    testing::release(&mut app, [101.0, 101.0], Modifiers::NONE);
    assert!(app.ui.transform.is_none());
    assert_eq!(steps(&app), before);
}

#[test]
fn edits_while_preparing_are_visible_when_selected_pixels_land() {
    let mut app = move_app();
    app.session.set_cooperative_jobs(true);
    let st = app.session.active().unwrap();
    let paint = st.active_layer.unwrap();
    let background = st.doc.layers[0].id;
    app.run("select.rect", json!({"x": 150, "y": 150, "width": 50, "height": 50})).unwrap();
    let ctx = app.ctx().clone();
    crate::transform_tool::begin_from_controls(&mut app, &ctx).unwrap();
    app.run("layer.setProps", json!({"layer": paint.0, "opacity": 0.5})).unwrap();
    app.run("layer.setProps", json!({"layer": background.0, "visible": false})).unwrap();
    testing::frame(&mut app);
    testing::frame(&mut app);
    let (shown, _) = crate::canvas::display_doc(&mut app, 0);
    assert!(!shown.layer(background).unwrap().visible);
    let under = shown.layer(paint).unwrap().surface().unwrap();
    assert!(under.sample_channel(160, 160, 3) < 0.01, "the lifted part is absent from the background");
    assert!(under.sample_channel(110, 110, 3) > 0.99, "unselected pixels stay in place");
    assert_eq!(crate::transform_tool::moving_texel(&app, [160, 160]).0, Some(egui::Color32::RED));
    assert_eq!(app.transform_preview.as_ref().unwrap().opacity, 0.5);
}
