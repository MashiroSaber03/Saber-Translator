//! A Brush press on a mask protected by Lock All reports the same refusal as on the layer pixels.

use egui::Modifiers;
use serde_json::json;

use super::brush_refusal_alert_tests::{alerts, app, steps};
use crate::canvas::{ToolEvent, tool_event};
use crate::{PhotocraftApp, state::Tool};

fn scene(lock: &str) -> Result<Box<PhotocraftApp>, String> {
    let mut app = app(Tool::Brush);
    app.background_jobs = false;
    app.run("layer.layerMask.revealAll", json!({}))?;
    app.run("channel.target", json!({"channel": "mask"}))?;
    app.run("tools.setColors", json!({"foreground": "#000000"}))?;
    app.run("layer.lockLayers", json!({ (lock): true }))?;
    app.session.tools.brush.size = 21.0;
    app.session.tools.brush.hardness = 1.0;
    assert_eq!(crate::canvas::paint_target(&app), json!("mask"));
    Ok(app)
}

fn click(app: &mut PhotocraftApp) {
    tool_event(app, ToolEvent::Down { x: 32.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 32.0, y: 32.0 }, Modifiers::NONE);
}

fn mask_level(app: &PhotocraftApp) -> Result<f32, String> {
    let st = app.session.active().ok_or("missing test document")?;
    let layer = st.active_layer.and_then(|id| st.doc.layer(id)).ok_or("missing test layer")?;
    let mask = layer.mask.as_ref().ok_or("missing test mask")?;
    Ok(mask.surface.pixel(32, 32)[0])
}

#[test]
fn brush_on_a_fully_locked_layer_mask_opens_one_alert_per_attempt() -> Result<(), String> {
    let mut app = scene("all")?;
    let before = steps(&app);
    assert_eq!(mask_level(&app)?, 1.0);
    for _ in 0..2 {
        click(&mut app);
        assert_eq!(alerts(&app), ["Could not use the brush tool because the layer is locked."]);
        assert_eq!(mask_level(&app)?, 1.0);
        assert_eq!(steps(&app), before);
        let id = app.framework.dialogs.open_dialogs().first().map(|d| d.id).ok_or("missing lock alert")?;
        let ctx = app.ctx().clone();
        crate::dialogs::confirm(&mut app, &ctx, id)?;
        assert!(alerts(&app).is_empty());
    }
    Ok(())
}

#[test]
fn pixel_transparency_and_position_locks_allow_brushing_the_mask() -> Result<(), String> {
    for lock in ["pixels", "transparency", "position"] {
        let mut app = scene(lock)?;
        let before = steps(&app);
        assert_eq!(mask_level(&app)?, 1.0);
        click(&mut app);
        assert!(alerts(&app).is_empty(), "{lock} must not show an alert");
        assert_eq!(mask_level(&app)?, 0.0, "{lock} must not block painting the mask");
        assert_eq!(steps(&app), before + 1);
    }
    Ok(())
}
