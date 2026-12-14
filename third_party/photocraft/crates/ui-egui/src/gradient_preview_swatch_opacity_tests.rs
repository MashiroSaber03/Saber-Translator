//! #18644: The Classic gradient swatch follows the options bar's Opacity.

use craft::theme::Srgba;
use egui::{Color32, Pos2, Rect, Shape, vec2};
use photocraft_engine::presets::{PresetsExt, gradients::GradientPreset};
use serde_json::json;

use crate::{PhotocraftApp, state::Tool};

fn mesh_has_color(shape: &Shape, color: Color32) -> bool {
    match shape {
        Shape::Vec(shapes) => shapes.iter().any(|shape| mesh_has_color(shape, color)),
        Shape::PaintChunk(shapes) => shapes.iter().any(|clipped| mesh_has_color(&clipped.shape, color)),
        Shape::Mesh(mesh) => mesh.vertices.iter().any(|vertex| vertex.color == color),
        _ => false,
    }
}

#[test]
fn classic_gradient_opacity_changes_the_painted_swatch_only_in_classic_mode() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 50, "height": 50})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = true;
    app.session.presets_mut().gradient = GradientPreset::new("Swatch test", &["#ff00ff", "#ff00ff"]);
    let ctx = app.ctx().clone();
    PhotocraftApp::setup_context(&ctx, crate::theme::AppTheme::pro());

    let draw = |app: &mut PhotocraftApp, alpha: f32| {
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(1400.0, 180.0));
        let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ui| {
            ui.horizontal(|ui| super::bar(app, ui));
        });
        // This fixture inspects the paint shapes without a renderer.
        output.textures_delta.clear();
        let expected = Color32::from(Srgba::new(1.0, 0.0, 1.0, alpha));
        assert!(output.shapes.iter().any(|clipped| mesh_has_color(&clipped.shape, expected)), "the swatch paints at alpha {alpha}");
    };

    app.ui.tool_options.fill_opacity = 100.0;
    draw(&mut app, 1.0);
    app.ui.tool_options.fill_opacity = 10.0;
    draw(&mut app, 0.1);

    app.session.presets_mut().gradient.opacity = vec![(0.0, 0.5), (1.0, 0.5)];
    draw(&mut app, 0.05);
    app.ui.tool_options.gradient_classic = false;
    draw(&mut app, 0.5);
}
