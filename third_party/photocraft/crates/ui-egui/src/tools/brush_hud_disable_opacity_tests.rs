use serde_json::json;

use super::*;

use crate::canvas::testing;

const OPACITY: f32 = 0.473;

fn app(vary: bool, disable: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 0.5, "opacity": OPACITY}})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": vary})).unwrap();
    app.run("prefs.set", json!({"path": "tools.disableBrushOpacityOnHud", "value": disable})).unwrap();
    app.sync_views();
    testing::on_a_mac(&app);
    app
}

fn drag(app: &mut PhotocraftApp, x: f64, y: f64) {
    let chord = egui::Modifiers { alt: true, ctrl: true, ..Default::default() };
    testing::press(app, [100.0, 50.0], chord);
    testing::move_to(app, [x, y], chord);
    testing::release(app, [x, y], chord);
}

#[test]
fn the_brush_hud_opacity_preference_defaults_off_in_saved_settings() {
    use photocraft_engine::prefs::Tools;

    let old: Tools = serde_json::from_value(json!({"varyRoundBrushHardnessOnHud": false})).unwrap();
    assert!(!old.disable_brush_opacity_on_hud);
    assert_eq!(serde_json::to_value(old).unwrap()["disableBrushOpacityOnHud"], json!(false));
}

#[test]
fn disabling_brush_hud_opacity_keeps_exact_opacity_and_still_resizes() {
    let mut app = app(false, true);
    drag(&mut app, 100.0, 75.0);
    let brush = &app.session.tools.brush;
    assert_eq!((brush.size, brush.hardness, brush.opacity), (40.0, 0.5, OPACITY));

    drag(&mut app, 125.0, 50.0);
    let brush = &app.session.tools.brush;
    assert!(brush.size > 40.0);
    assert_eq!((brush.hardness, brush.opacity), (0.5, OPACITY));
}

#[test]
fn the_brush_hud_keeps_the_enabled_level_axes() {
    let mut opacity = app(false, false);
    drag(&mut opacity, 100.0, 75.0);
    assert!(opacity.session.tools.brush.opacity > OPACITY);
    assert_eq!(opacity.session.tools.brush.hardness, 0.5);

    for disable in [false, true] {
        let mut hardness = app(true, disable);
        drag(&mut hardness, 100.0, 75.0);
        assert!(hardness.session.tools.brush.hardness > 0.5);
        assert_eq!(hardness.session.tools.brush.opacity, OPACITY);
    }
}

#[test]
fn cancelling_the_hud_restores_exact_opacity_after_the_preference_turns_on() {
    for disabled_at_start in [false, true] {
        let mut app = app(false, disabled_at_start);
        let chord = egui::Modifiers { alt: true, ctrl: true, ..Default::default() };
        testing::press(&mut app, [100.0, 50.0], chord);
        // A movement right, then one down: the Brush judges each movement on its own (#17614).
        testing::move_to(&mut app, [125.0, 50.0], chord);
        testing::move_to(&mut app, [125.0, 75.0], chord);
        assert!(app.session.tools.brush.size > 40.0);
        if disabled_at_start {
            assert_eq!(app.session.tools.brush.opacity, OPACITY);
        } else {
            assert!(app.session.tools.brush.opacity > OPACITY);
            app.run("prefs.set", json!({"path": "tools.disableBrushOpacityOnHud", "value": true})).unwrap();
        }

        // A lost pointer puts the start values back; Escape keeps the values reached (#17615).
        let mut resize = std::mem::take(&mut app.brush_resize);
        resize.cancel(&mut app, craft::behavior::CancelReason::Blur);
        app.brush_resize = resize;
        let brush = &app.session.tools.brush;
        assert_eq!((brush.size, brush.hardness, brush.opacity), (40.0, 0.5, OPACITY));
    }
}
