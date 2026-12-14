//! #17626: Brush-specific preset defaults, including true startup and remembered brushes.
use std::sync::Arc;

use craft::settings::testing::MemoryFiles;
use craft::settings::{Location, OpenOptions, Settings, SettingsFiles, SettingsStore};
use egui::Modifiers;
use photocraft_engine::paint::{BrushSettings, Control, Dynamic, Pose, ShapeDynamics, Transfer};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), Default::default())
}

fn invoke(app: &mut PhotocraftApp, command: &str, params: Value) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, command, params).unwrap();
}

fn assert_defaults(brush: &BrushSettings) {
    let shape = &brush.shape_dynamics;
    assert!(shape.enabled);
    assert_eq!(shape.size, Dynamic::controlled(Control::PenPressure));
    assert_eq!(shape.tilt_scale, 2.0);
    assert_eq!(shape.roundness.minimum, 0.25);
    assert_eq!((shape.angle.control, shape.roundness.control), (Control::Off, Control::Off));
    assert_eq!(brush.transfer, Transfer::default());
    assert_eq!(brush.pose, Pose::default());
    assert!(!brush.pressure_size && !brush.pressure_opacity);
}

/// Load the real settings-store startup path from a small synthetic TOML preferences file.
fn stored(mut prefs: Value) -> Box<PhotocraftApp> {
    const DIR: &str = "/memory/brush-default-pressure";
    prefs["schema_version"] = json!(<photocraft_engine::prefs::SavedPrefs as Settings>::SCHEMA_VERSION);
    let files = Arc::new(MemoryFiles::new());
    files.write(&std::path::Path::new(DIR).join("config.toml"), &toml::to_string(&prefs).unwrap()).unwrap();
    let options = OpenOptions::new(Location::Dir(DIR.into())).files(files);
    let services = crate::Services { settings: Some(SettingsStore::<photocraft_engine::prefs::SavedPrefs>::open_with(options)), ..Default::default() };
    PhotocraftApp::new(photocraft_engine::Session::new(), services)
}

#[test]
fn the_first_brush_selection_initializes_the_live_startup_owner_without_resetting_its_tip() {
    let mut app = app();
    assert_eq!(app.ui.brush_tool, Tool::Brush);
    let before = (*app.session.tools.brush).clone();
    invoke(&mut app, "tools.select.brush", json!({}));
    assert_defaults(&app.session.tools.brush);
    assert_eq!(
        (app.session.tools.brush.size, app.session.tools.brush.hardness, app.session.tools.brush.spacing),
        (before.size, before.hardness, before.spacing)
    );
}

#[test]
fn picking_another_tool_first_preserves_its_inheritance_and_still_initializes_brush() {
    let mut app = app();
    let before = (*app.session.tools.brush).clone();
    invoke(&mut app, "tools.select.blur", json!({}));
    assert_eq!(app.session.tools.brush.shape_dynamics, before.shape_dynamics, "Blur keeps its inherited settings");
    invoke(&mut app, "tools.select.brush", json!({}));
    assert_defaults(&app.session.tools.brush);
}

#[test]
fn tools_first_picked_after_the_brush_preset_do_not_inherit_its_pressure_size() {
    for tool in ["patternStamp", "blur", "mixerBrush"] {
        for mut app in [app(), stored(json!({"selectedTool": "Brush"}))] {
            invoke(&mut app, "tools.select.brush", json!({}));
            assert_defaults(&app.session.tools.brush);
            invoke(&mut app, &format!("tools.select.{tool}"), json!({}));
            assert_eq!(app.session.tools.brush.shape_dynamics, ShapeDynamics::default(), "{tool}");
            invoke(&mut app, "tools.select.brush", json!({}));
            assert_defaults(&app.session.tools.brush);
        }
    }
}

#[test]
fn a_brush_with_edited_dynamics_still_passes_them_on() {
    let mut app = app();
    invoke(&mut app, "tools.select.brush", json!({}));
    app.run("tools.setBrush", json!({"brush": {"shapeDynamics": {"tiltScale": 1.5}}})).unwrap();
    let edited = app.session.tools.brush.shape_dynamics.clone();
    invoke(&mut app, "tools.select.blur", json!({}));
    assert_eq!(app.session.tools.brush.shape_dynamics, edited);
}

#[test]
fn startup_with_brush_selected_and_no_remembered_brush_initializes_before_the_first_frame() {
    let app = stored(json!({"selectedTool": "Brush"}));
    assert_eq!(app.ui.tool, Tool::Brush);
    assert_defaults(&app.session.tools.brush);
}

#[test]
fn reset_tool_and_reset_all_restore_the_measured_brush_preset_and_off_overrides() {
    for command in ["tool.reset", "tool.resetAll"] {
        let mut app = app();
        invoke(&mut app, "tools.select.brush", json!({}));
        app.run(
            "tools.setBrush",
            json!({"brush": {
                "shapeDynamics": {"enabled": false, "size": {"control": "off", "minimum": 0.8, "jitter": 0.7}, "tiltScale": 0, "roundness": {"minimum": 0}},
                "transfer": {"enabled": true}, "pose": {"enabled": true}, "pressureSize": true, "pressureOpacity": true
            }}),
        )
        .unwrap();
        invoke(&mut app, command, json!({"confirmed": true}));
        assert_defaults(&app.session.tools.brush);
        assert_eq!((app.session.tools.brush.size, app.session.tools.brush.hardness, app.session.tools.brush.spacing), (13.0, 0.0, 0.25));
    }
}

fn w50(pressure: Option<f32>) -> usize {
    let mut app = app();
    app.run("file.new", json!({"width": 200, "height": 100})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    invoke(&mut app, "tools.select.brush", json!({}));
    invoke(&mut app, "tool.reset", json!({}));
    app.run("tools.setBrush", json!({"brush": {"size": 41, "hardness": 0.0, "smoothing": {"amount": 0.0}}})).unwrap();
    if let Some(pressure) = pressure {
        // A pen reading even at full pressure: the test helper feeds a mouse at 1.0 otherwise.
        app.stylus.feed.set(Some(crate::stylus::PenSample { pressure, ..Default::default() }));
        tool_event(&mut app, ToolEvent::Down { x: 30.0, y: 50.0, pressure }, Modifiers::NONE);
        for x in (40..=170).step_by(10) {
            tool_event(&mut app, ToolEvent::Move { x: f64::from(x), y: 50.0, pressure }, Modifiers::NONE);
        }
        tool_event(&mut app, ToolEvent::Up { x: 170.0, y: 50.0 }, Modifiers::NONE);
        assert!(!app.ui.status_error, "{}", app.ui.status);
    } else {
        app.run("paint.stroke", json!({"points": [[30, 50], [170, 50]]})).unwrap();
    }
    let state = app.session.active().unwrap();
    let surface = state.doc.layer(state.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..100).filter(|&y| surface.rgba(100, y)[3] >= 128.0 / 255.0).count()
}

#[test]
fn the_soft_41px_tip_has_the_measured_half_full_and_mouse_w50() {
    let half = w50(Some(0.5));
    let full = w50(Some(1.0));
    assert!((14..=16).contains(&half), "half-pressure w50={half}");
    assert!((30..=32).contains(&full), "full-pressure w50={full}");
    assert_eq!(w50(None), full, "mouse points without pressure keep full size");
}

#[test]
fn explicitly_remembered_brush_settings_survive_startup_and_selection() {
    let brush = json!({"size": 27, "shapeDynamics": {"enabled": false, "size": {"control": "off"}, "tiltScale": 1.25, "roundness": {"minimum": 0.6}}, "pressureOpacity": true});
    let expected = photocraft_engine::brush_cmds::restored_settings(&photocraft_engine::Session::new(), &brush).unwrap();
    let mut app = stored(json!({"selectedTool":"Brush", "lastBrush":{"brush":brush}, "toolBrushes":{"owner":"Brush","brushes":{}}}));
    assert_eq!(*app.session.tools.brush, expected);
    invoke(&mut app, "tools.select.brush", json!({}));
    assert_eq!(*app.session.tools.brush, expected);
}

#[test]
fn other_saved_owners_and_their_saved_brush_are_not_reinitialized() {
    let other = json!({"size": 49, "opacity": 0.7, "shapeDynamics": {"enabled": false}});
    let brush = json!({"size": 31, "shapeDynamics": {"enabled": false, "tiltScale": 0.5}});
    for remembered in [None, Some(brush.clone())] {
        let brushes = remembered.as_ref().map_or_else(|| json!({}), |brush| json!({"Brush":brush}));
        let mut app = stored(json!({"selectedTool":"Eraser", "lastBrush":{"brush":other}, "toolBrushes":{"owner":"Eraser","brushes":brushes}}));
        let before = (*app.session.tools.brush).clone();
        assert_eq!(app.ui.brush_tool, Tool::Eraser);
        assert_eq!(before.size, 49.0);
        assert!(!before.shape_dynamics.enabled);
        invoke(&mut app, "tools.select.brush", json!({}));
        if let Some(remembered) = remembered {
            let expected = photocraft_engine::brush_cmds::restored_settings(&app.session, &remembered).unwrap();
            assert_eq!(*app.session.tools.brush, expected);
        } else {
            assert_defaults(&app.session.tools.brush);
        }
        let saved_other = app.ui.tool_brushes.iter().find(|(tool, _)| *tool == Tool::Eraser).unwrap();
        assert_eq!(saved_other.1, before);
    }
}

#[test]
fn generic_defaults_and_explicit_scripted_brushes_are_unchanged() {
    let mut session = photocraft_engine::Session::new();
    assert_eq!(session.tools.brush.shape_dynamics, ShapeDynamics::default());
    session.execute("tools.setBrush", json!({"brush": {"size": 43}})).unwrap();
    let before = (*session.tools.brush).clone();
    let mut app = PhotocraftApp::new(session, Default::default());
    invoke(&mut app, "tools.select.brush", json!({}));
    assert_eq!(*app.session.tools.brush, before);
    app.run("tools.setBrush", json!({"reset":true})).unwrap();
    assert_eq!(app.session.tools.brush.shape_dynamics, ShapeDynamics::default(), "script reset stays generic");
}

#[test]
fn stable_neighboring_tool_defaults_do_not_gain_brush_dynamics() {
    for tool in [Tool::BackgroundEraser, Tool::Healing, Tool::CloneStamp] {
        let fresh = super::fresh_brush(tool, &BrushSettings::default());
        assert_eq!(fresh.shape_dynamics, ShapeDynamics::default(), "{tool:?}");
        assert_eq!(fresh.transfer, Transfer::default(), "{tool:?}");
    }
}
