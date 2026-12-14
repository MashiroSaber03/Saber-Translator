use craft::color_ui::ui::Well;
use craft::ui::contract::Show as _;
use egui::{Color32, Pos2, RawInput, Rect, Shape, vec2};
use serde_json::json;

use super::super::chip_pair;
use crate::PhotocraftApp;

fn has_fill(shape: &Shape, color: Color32) -> bool {
    match shape {
        Shape::Rect(rect) => rect.fill == color,
        Shape::Mesh(mesh) => mesh.vertices.iter().any(|vertex| vertex.color == color),
        Shape::Vec(shapes) => shapes.iter().any(|shape| has_fill(shape, color)),
        Shape::PaintChunk(shapes) => shapes.iter().any(|clipped| has_fill(&clipped.shape, color)),
        _ => false,
    }
}

fn check_swatches(app: &PhotocraftApp, expected: [Color32; 2], unexpected: [Color32; 2]) {
    let screen_rect = Some(Rect::from_min_size(Pos2::ZERO, vec2(140.0, 140.0)));
    let mut output = app.ctx().run_ui(RawInput { screen_rect, ..Default::default() }, |ui| {
        let mut active = Well::Primary;
        chip_pair(app, &mut active).show(ui);
    });
    output.textures_delta.clear();
    for color in expected {
        assert!(output.shapes.iter().any(|shape| has_fill(&shape.shape, color)), "missing {color:?}");
    }
    for color in unexpected {
        assert!(!output.shapes.iter().any(|shape| has_fill(&shape.shape, color)), "unexpected {color:?}");
    }
}

#[test]
fn toolbar_swatches_show_gray_on_a_mask_or_alpha_without_changing_swatch_colors() -> Result<(), String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    PhotocraftApp::setup_context(app.ctx(), crate::theme::AppTheme::pro());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"}))?;
    app.run("layer.new.layer", json!({"name": "Top"}))?;
    app.run("layer.layerMask.revealAll", json!({}))?;
    app.run("channel.new", json!({"name": "Alpha 1"}))?;
    app.run("channel.target", json!({"channel": "composite"}))?;
    app.run("tools.setColors", json!({"foreground": "#0000ff", "background": "#ffff00"}))?;
    let pixels = [Color32::from_rgb(0, 0, 255), Color32::from_rgb(255, 255, 0)];
    let rgb = [Color32::from_rgb(220, 30, 30), Color32::from_rgb(0, 200, 0)];
    let gray = [Color32::from_gray(87), Color32::from_gray(117)];
    for target in [json!("mask"), json!({"alpha": 0})] {
        app.run("channel.target", json!({"channel": target}))?;
        app.run("tools.setColors", json!({"foreground": "#dc1e1e", "background": "#00c800"}))?;
        let stored = [app.session.tools.foreground, app.session.tools.background];
        check_swatches(&app, gray, rgb);
        assert_eq!([app.session.tools.foreground, app.session.tools.background], stored);
    }
    app.run("channel.target", json!({"channel": "composite"}))?;
    check_swatches(&app, pixels, gray);
    Ok(())
}
