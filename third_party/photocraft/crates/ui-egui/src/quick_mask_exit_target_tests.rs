//! Quick Mask exit returns the Pencil and panels to layer pixels (#17564).

use craft::layers::ui::tree::{LayerPart, LayerTree};
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::control::{ControlRequest, Reply};
use crate::panels::{channels_panel, layers_tree::PhotoLayers, toolbar};
use crate::state::Tool;

fn app() -> Result<Box<PhotocraftApp>, String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 48, "background": "transparent"}))?;
    app.ui.tool = Tool::Pencil;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 3}}))?;
    app.run("tools.setColors", json!({"foreground": "#0000ff", "background": "#ffff00"}))?;
    Ok(app)
}

fn swatches(app: &PhotocraftApp) -> [[f32; 4]; 2] {
    [app.session.tools.foreground, app.session.tools.background]
}

fn pencil_click(app: &mut PhotocraftApp) {
    tool_event(app, ToolEvent::Down { x: 20.5, y: 20.5, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 20.5, y: 20.5 }, Modifiers::NONE);
}

fn active_layer(app: &PhotocraftApp) -> Option<&photocraft_doc::Layer> {
    let st = app.session.active()?;
    st.doc.layer(st.active_layer?)
}

fn toggle(app: &mut PhotocraftApp, expected: bool, via_control: bool) -> Result<(), String> {
    if via_control {
        let ctx = app.ctx().clone();
        let (request, _reply) = ControlRequest::new("engine.execute", json!({"command": toolbar::QUICK_MASK}));
        let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else {
            return Err("Quick Mask must finish synchronously".into());
        };
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["result"]["quickMask"], expected);
    } else {
        assert_eq!(app.run(toolbar::QUICK_MASK, json!({}))?["quickMask"], expected);
    }
    Ok(())
}

#[test]
fn leaving_quick_mask_returns_pencil_panels_and_swatches_to_layer_pixels() -> Result<(), String> {
    for via_control in [false, true] {
        let mut app = app()?;
        let rgb = swatches(&app);
        app.run("layer.layerMask.revealAll", json!({}))?;
        assert!(app.layer_mask_targeted());
        app.run("tools.setColors", json!({"foreground": "#000000", "background": "#ffffff"}))?;
        assert_ne!(swatches(&app), rgb);
        let layer = active_layer(&app).ok_or("missing active layer")?;
        let before_pixel = layer.surface().ok_or("missing layer pixels")?.rgba(20, 20);
        let before_mask = layer.mask.as_ref().ok_or("missing layer mask")?.surface.sample_channel(20, 20, 0);

        toggle(&mut app, true, via_control)?;
        toggle(&mut app, false, via_control)?;
        let exit_swatches = swatches(&app);
        let exit_targets: Vec<_> = channels_panel::rows(&app).into_iter().filter(|row| row.targeted).map(|row| row.key).collect();
        let st = app.session.active().ok_or("missing active document")?;
        let exit_layer_target = PhotoLayers::new(&app, st, &app.ui.layer_filter, false, None).selection().target;
        pencil_click(&mut app);

        let layer = active_layer(&app).ok_or("missing active layer")?;
        let mask = layer.mask.as_ref().ok_or("missing layer mask")?;
        let pixel = layer.surface().ok_or("missing layer pixels")?.rgba(20, 20);
        assert_eq!(
            (pixel, mask.surface.sample_channel(20, 20, 0)),
            (rgb[0], before_mask),
            "Pencil must paint the layer rather than its mask (control: {via_control}, pre-stroke pixel: {before_pixel:?})"
        );
        assert_eq!(exit_layer_target, LayerPart::Pixels, "Layers targets the pixel thumbnail");
        assert!(exit_targets.contains(&channels_panel::Row::Composite));
        assert!(!exit_targets.contains(&channels_panel::Row::LayerMask));
        assert_eq!(exit_swatches, rgb, "the toolbar uses the RGB swatches again");
    }
    Ok(())
}

#[test]
fn leaving_quick_mask_without_a_layer_mask_keeps_the_pixel_target() -> Result<(), String> {
    let mut app = app()?;
    let rgb = swatches(&app);

    toggle(&mut app, true, false)?;
    toggle(&mut app, false, false)?;
    assert_eq!(swatches(&app), rgb);
    assert!(channels_panel::rows(&app).iter().any(|row| row.key == channels_panel::Row::Composite && row.targeted));
    pencil_click(&mut app);
    let layer = active_layer(&app).ok_or("missing active layer")?;
    assert_eq!(layer.surface().ok_or("missing layer pixels")?.rgba(20, 20), rgb[0]);
    Ok(())
}
