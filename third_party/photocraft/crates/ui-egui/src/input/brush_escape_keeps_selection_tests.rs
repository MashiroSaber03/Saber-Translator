//! #17609: with the Brush tool and no stroke, Escape leaves the selection alone and adds no
//! History state. It still resets a rotated view and leaves a full screen mode first; other tools
//! keep the idle Escape deselect (#2674).

use egui::{Key, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// A 600x500 document with a selection of 100,100 - 500,400 and `tool` active.
fn harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 500})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 400, "height": 300})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_context(ctx).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    h
}

fn selection_bounds(h: &Harness<'static, Box<PhotocraftApp>>) -> Option<photocraft_geom::Rect> {
    h.state().session.active().unwrap().doc.selection.as_ref().map(|m| m.content_bounds())
}

fn history(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.entries().len()
}

fn escape(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.key_press(Key::Escape);
    h.run_steps(2);
}

const SELECTED: photocraft_geom::Rect = photocraft_geom::Rect { x0: 100, y0: 100, x1: 500, y1: 400 };

#[test]
fn brush_escape_keeps_the_selection_and_adds_no_history_state() {
    let mut h = harness(Tool::Brush);
    let steps = history(&h);
    escape(&mut h);
    assert_eq!(selection_bounds(&h), Some(SELECTED), "the selection stays");
    assert_eq!(history(&h), steps, "no Deselect state");
    escape(&mut h);
    assert_eq!(selection_bounds(&h), Some(SELECTED), "a second Escape changes nothing either");
    assert!(!h.state().ui.status_error, "no error: {}", h.state().ui.status);
}

#[test]
fn brush_escape_still_resets_a_rotated_view_and_leaves_full_screen() {
    let mut h = harness(Tool::Brush);
    h.state_mut().ui.views[0].rotation = 40.0;
    escape(&mut h);
    assert_eq!(h.state().ui.views[0].rotation, 0.0, "the rotated view is reset");
    h.state_mut().ui.view.screen_mode = craft::ui::shell::ScreenMode::FullScreen;
    h.run_steps(2);
    escape(&mut h);
    assert_eq!(h.state().ui.view.screen_mode, craft::ui::shell::ScreenMode::Standard, "full screen is left");
    assert_eq!(selection_bounds(&h), Some(SELECTED), "the selection stays");
}

#[test]
fn other_tools_still_deselect_on_escape() {
    for tool in [Tool::Pencil, Tool::Move, Tool::RectMarquee] {
        let mut h = harness(tool);
        escape(&mut h);
        assert_eq!(selection_bounds(&h), None, "{tool:?}: Escape deselects as before");
    }
}
