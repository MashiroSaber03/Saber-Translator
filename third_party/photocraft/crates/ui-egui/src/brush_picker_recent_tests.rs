//! #11884: the Brush Preset picker's row of recently used brushes under the search field. The framework picker draws
//! the row and its gear box; PhotoCraft notes the current preset once per frame, wherever it was chosen, and remembers
//! Show Recent Brushes with the picker's other view settings.

use crate::app::framework::BuildApp as _;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::*;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    app
}

fn names(app: &PhotocraftApp) -> Vec<String> {
    app.session.tools.presets.iter().map(|p| p.name.clone()).collect()
}

/// Picks preset `name` the way any route does, then runs the frame's note.
fn pick(app: &mut PhotocraftApp, name: &str) {
    app.run("tools.setBrush", json!({ "preset": name })).unwrap();
    note_recent(app);
}

fn recent(app: &PhotocraftApp) -> Vec<String> {
    app.ui
        .brush_picker_state
        .recent
        .iter()
        .map(|key| match key {
            BrushKey::Preset(name) => name.clone(),
            BrushKey::Folder { group, .. } => format!("folder {group}"),
        })
        .collect()
}

#[test]
fn the_current_preset_goes_to_the_front_once() {
    let mut app = app();
    let n = names(&app);
    assert!(n.len() >= 4, "{n:?}");
    for name in [&n[0], &n[1], &n[2]] {
        pick(&mut app, name);
    }
    assert_eq!(recent(&app), [n[2].clone(), n[1].clone(), n[0].clone()], "newest first");
    pick(&mut app, &n[0]);
    assert_eq!(recent(&app), [n[0].clone(), n[2].clone(), n[1].clone()], "moved to the front, not twice");
}

#[test]
fn the_row_keeps_at_most_eight() {
    let max = BrushPickerState::<BrushKey>::RECENT_MAX;
    let mut app = app();
    let n = names(&app);
    assert!(n.len() > max + 2, "enough built-in presets: {}", n.len());
    for name in n.iter().take(max + 3) {
        pick(&mut app, name);
    }
    let r = recent(&app);
    assert_eq!(r.len(), max);
    assert_eq!(r[0], n[max + 2], "the newest stays");
    assert!(!r.contains(&n[0]), "the oldest dropped");
}

#[test]
fn a_preset_changed_anywhere_is_noted_by_the_frame() {
    let mut app = app();
    let n = names(&app);
    app.run("tools.setBrush", json!({ "preset": n[1] })).unwrap();
    assert!(recent(&app).is_empty(), "nothing until a frame runs");
    note_recent(&mut app);
    assert_eq!(recent(&app), [n[1].clone()]);
    let revision = app.ui.brush_picker_state.revision();
    note_recent(&mut app);
    assert_eq!(app.ui.brush_picker_state.revision(), revision, "a frame with nothing new writes nothing");
}

#[test]
fn a_deleted_preset_leaves_the_row() {
    let mut app = app();
    let n = names(&app);
    pick(&mut app, &n[0]);
    pick(&mut app, &n[1]);
    app.run("brush.presets.delete", json!({ "name": n[0] })).unwrap();
    note_recent(&mut app);
    assert_eq!(recent(&app), [n[1].clone()], "no stale entry");
}

#[test]
fn a_preset_picked_in_another_case_is_noted_by_its_own_name() {
    let mut app = app();
    let n = names(&app);
    let shouted = n[1].to_ascii_uppercase();
    assert_ne!(shouted, n[1], "the preset's name has lower-case letters");
    pick(&mut app, &shouted);
    assert_eq!(recent(&app), [n[1].clone()], "noted under the preset's own name");
}

#[test]
fn show_recent_brushes_is_remembered_and_shows_by_default() {
    let mut app = app();
    restore(&mut app);
    assert!(app.ui.brush_picker_state.recent_row, "the row shows by default");
    let mut settings = app.ui.brush_picker_state.settings();
    settings.recent_row = false;
    save(&mut app, &settings);
    let saved = app.session.prefs().brush_picker.clone();
    let mut fresh = self::app();
    fresh.session.prefs.edit(|p| p.brush_picker = saved);
    restore(&mut fresh);
    assert!(!fresh.ui.brush_picker_state.recent_row, "the hidden row stays hidden after a restart");
}

/// The canvas picker, opened near the canvas's top left (room below for the whole gear menu).
fn harness(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1200.0, 900.0)).with_step_dt(1.0 / 60.0).with_context(app.ctx().clone()).build_app(
        |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            // The canvas shows the picker itself (`canvas_tool_menu::run`).
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let r = h.state().last_canvas_rect;
    open(h.state_mut(), [r.left() + 20.0, r.top() + 10.0]);
    h.run_steps(3);
    h
}

#[test]
fn the_gear_box_hides_the_row_and_saves_the_view() {
    let mut app = app();
    let n = names(&app);
    pick(&mut app, &n[2]);
    let mut h = harness(app);
    assert!(h.query_by_label("Recent brushes").is_some(), "the row shows under the search field");
    h.get_by_label("Brush Preset Options").click();
    h.run_steps(2);
    h.get_by_label("Show Recent Brushes").click();
    h.run_steps(3);
    assert!(!h.state().ui.brush_picker_state.recent_row, "the box turned the row off");
    assert!(h.query_by_label("Recent brushes").is_none(), "the row is hidden");
    assert_eq!(h.state().session.prefs().brush_picker["recent_row"], json!(false), "remembered with the picker's view");
}
