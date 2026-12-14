//! #17719: primary Eyedropper gestures sample the inactive tile without activating it.

use crate::PhotocraftApp;
use crate::canvas::{document_display::CanvasHost, testing};
use crate::state::Tool;
use craft::behavior::{PointerButton, kurbo::Point};
use craft::color_ui::ui::{SampleSize, SampleSource};
use craft::keymap::Mods;
use craft::ui::canvas::ToolHost;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::{Pos2, ViewportId, vec2};
use serde_json::json;

fn fill(app: &mut PhotocraftApp, rect: photocraft_geom::Rect, color: &[f32]) {
    app.session
        .edit("Fixture", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(rect, color);
            Ok(())
        })
        .unwrap();
}

fn scene(cmyk: bool, zoom: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 800, "height": 600, "name": "A", "background": "white"})).unwrap();
    let (mode, background) = if cmyk { ("cmyk", "transparent") } else { ("rgb", "#f0c814") };
    app.run("file.new", json!({"width": 400, "height": 300, "name": "B", "mode": mode, "background": background})).unwrap();
    if cmyk {
        fill(&mut app, photocraft_geom::Rect::new(0, 0, 400, 300), &[0.75, 0.25, 0.0, 0.0, 1.0]);
    } else {
        app.run("layer.new.layer", json!({"name": "Cyan"})).unwrap();
        let cyan = app.session.active().unwrap().active_layer.unwrap();
        fill(&mut app, photocraft_geom::Rect::new(0, 0, 200, 300), &[20.0 / 255.0, 180.0 / 255.0, 200.0 / 255.0, 1.0]);
        app.run("layer.new.layer", json!({"name": "Orange"})).unwrap();
        fill(&mut app, photocraft_geom::Rect::new(100, 0, 300, 300), &[250.0 / 255.0, 120.0 / 255.0, 0.0, 1.0]);
        app.run("layer.select", json!({"layer": cyan.0})).unwrap();
    }
    app.run("document.activate", json!({"document": 0})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Eyedropper;
    app.ui.extras.rulers = false;
    app.ui.panels.context_task_bar = false;
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "window.arrange.tileAllVertically", json!({})).unwrap();
    app.ui.views[0].zoom = 0.5;
    app.ui.views[1].zoom = zoom;
    for view in &mut app.ui.views {
        view.pending.clear();
    }
    testing::window(&mut app, vec2(1300.0, 930.0));
    testing::shown(&mut app);
    app
}

fn at_b(app: &PhotocraftApp, x: f64) -> Pos2 {
    let view = ToolHost::shown_space(app.ctx(), CanvasHost::main(1).canvas_id()).expect("B is shown").view;
    let pos = view.to_screen(Point::new(x, 150.0));
    assert!(view.rect.contains(pos));
    pos
}

fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..16 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the inactive tile did not receive the queued input");
}

fn click(app: &mut PhotocraftApp, x: f64, mods: Mods) {
    let at = at_b(app, x);
    let host = WindowHost::of(app.ctx());
    host.inject_click(ViewportId::ROOT, at, PointerButton::Primary, 1, mods, false);
    settle(app, &host);
}

fn history(app: &PhotocraftApp) -> Vec<(u64, u64)> {
    app.session.documents().iter().map(|state| (state.revision, state.history.generation())).collect()
}

fn assert_color(actual: [f32; 4], expected: [f32; 3]) {
    assert!(actual.into_iter().zip(expected).all(|(a, e)| (a - e).abs() <= 1.0 / 255.0), "sample {actual:?} should be {expected:?}");
}

#[test]
fn inactive_tile_uses_its_layers_zoom_and_sample_box_for_both_swatches() {
    let mut app = scene(false, 1.0);
    let before = history(&app);
    click(&mut app, 150.0, Mods::NONE);
    assert_color(app.session.tools.foreground, [250.0, 120.0, 0.0].map(|v| v / 255.0));
    assert_eq!(app.session.active_index(), Some(0));

    app.ui.tool_options.eyedropper.source = SampleSource::Current;
    click(&mut app, 150.0, Mods::ALT);
    assert_color(app.session.tools.background, [20.0, 180.0, 200.0].map(|v| v / 255.0));
    let unchanged = app.session.tools.foreground;
    click(&mut app, 250.0, Mods::NONE);
    assert_eq!(app.session.tools.foreground, unchanged, "a transparent sample must not read A or the visible composite");

    app.ui.tool_options.eyedropper.size = SampleSize::Avg11;
    app.ui.tool_options.eyedropper.source = SampleSource::All;
    let st = &app.session.documents()[1];
    let [r, g, b, _] = photocraft_engine::sample_cmds::sample_color_at(
        &st.doc,
        st.active_layer,
        100.0,
        150.0,
        11,
        Some(1.0),
        photocraft_engine::sample_cmds::SampleLayers::parse(SampleSource::All.id()).unwrap(),
    );
    assert!(r > 20.0 / 255.0 && r < 250.0 / 255.0, "the sample spans both colors");
    click(&mut app, 100.0, Mods::NONE);
    assert_color(app.session.tools.foreground, [r, g, b]);
    assert_eq!(app.session.active_index(), Some(0));
    assert_eq!(history(&app), before);
}

#[test]
fn a_held_drag_keeps_its_inactive_source_across_frames() {
    let mut app = scene(false, 1.0);
    app.ui.tool_options.eyedropper.source = SampleSource::Current;
    let before = history(&app);
    let host = WindowHost::of(app.ctx());
    // A point inside the displayed image but beyond the current layer's painted half.
    let from = at_b(&app, 250.0);
    let to = at_b(&app, 150.0);
    let unchanged = app.session.tools.foreground;
    host.inject_click(ViewportId::ROOT, from, PointerButton::Primary, 1, Mods::NONE, true);
    settle(&mut app, &host);
    assert_eq!(app.session.active_index(), Some(0));
    assert_eq!(app.session.tools.foreground, unchanged);
    testing::frame(&mut app);
    host.inject_move(ViewportId::ROOT, to, Mods::NONE, 0.0);
    settle(&mut app, &host);
    assert_color(app.session.tools.foreground, [20.0, 180.0, 200.0].map(|v| v / 255.0));
    host.inject_release(ViewportId::ROOT, Some(to), Released::Button(PointerButton::Primary));
    settle(&mut app, &host);
    assert_eq!(app.session.active_index(), Some(0));
    assert_eq!(history(&app), before);
}

#[test]
fn cmyk_picks_record_native_inks_without_switching_the_rgb_document() {
    let mut app = scene(true, 1.0);
    let before = history(&app);
    click(&mut app, 150.0, Mods::NONE);
    let actual = app.session.tools.picked_role_cmyk(0).expect("the inactive document supplied native inks");
    assert!(actual.into_iter().zip([0.75, 0.25, 0.0, 0.0]).all(|(a, e)| (a - e).abs() <= 1.0 / 255.0));
    assert_eq!(app.session.active_index(), Some(0));
    assert_eq!(history(&app), before);
}

#[test]
fn a_floating_window_drag_keeps_its_inactive_source_across_frames() {
    super::super::document_windows::eyedropper_floating_window_tests::verify_inactive_floating_drag();
}

#[test]
fn modifier_presses_and_unmeasured_lower_zoom_keep_pane_activation() {
    for (zoom, mods) in [
        (1.0, Mods { shift: true, ..Mods::NONE }),
        (1.0, Mods { shift: true, alt: true, ..Mods::NONE }),
        // Ctrl on Windows and Linux (Command on macOS); `Mods::ctrl` folds into it off macOS.
        (1.0, Mods::CMD),
        (0.5, Mods::NONE),
    ] {
        let mut app = scene(false, zoom);
        let colors = (app.session.tools.foreground, app.session.tools.background);
        let before = history(&app);
        click(&mut app, 150.0, mods);
        assert_eq!(app.session.active_index(), Some(1), "zoom {zoom}, {mods:?}");
        assert_eq!((app.session.tools.foreground, app.session.tools.background), colors);
        assert_eq!(history(&app), before);
    }
}

#[test]
fn lower_zoom_in_the_single_main_canvas_keeps_its_activation_route() {
    for (zoom, active) in [(0.5, 1), (1.0, 0)] {
        let mut app = scene(false, zoom);
        let ctx = app.ctx().clone();
        crate::menus::invoke(&mut app, &ctx, "window.arrange.consolidateAllToTabs", json!({})).unwrap();
        let floating = app.session.documents()[0].doc.id;
        crate::menus::invoke(&mut app, &ctx, "window.arrange.floatInWindow", json!({"document": floating.0})).unwrap();
        app.ui.views[1].zoom = zoom;
        app.ui.views[1].pending.clear();
        testing::shown(&mut app);
        assert!(crate::view_cmds::document_is_floating(&app, floating));
        assert!(app.ui.document_windows.arrangement.is_none());
        assert_eq!(app.session.active_index(), Some(0));
        assert_eq!(super::single_canvas_document(&app), Some(1));
        assert!((app.ui.views[1].zoom - zoom).abs() < f32::EPSILON);
        let colors = (app.session.tools.foreground, app.session.tools.background);
        let before = history(&app);

        click(&mut app, 150.0, Mods::NONE);
        assert_eq!(app.session.active_index(), Some(active), "at zoom {zoom}");
        if active == 1 {
            assert_eq!((app.session.tools.foreground, app.session.tools.background), colors);
        } else {
            assert_color(app.session.tools.foreground, [250.0, 120.0, 0.0].map(|v| v / 255.0));
        }
        assert_eq!(history(&app), before);
    }
}
