use egui::{Color32, Pos2, Rect, Shape, vec2};
use photocraft_engine::prefs::LineStyle;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::document_display::CanvasHost;

use super::super::state::checked;
use super::invoke;

const GRID: &str = "view.show.grid";
const EXTRAS: &str = "view.extras";

fn shows_color(shape: &Shape, color: Color32) -> bool {
    match shape {
        Shape::Vec(shapes) => shapes.iter().any(|shape| shows_color(shape, color)),
        Shape::PaintChunk(shapes) => shapes.iter().any(|clipped| shows_color(&clipped.shape, color)),
        Shape::LineSegment { stroke, .. } => stroke.color == color,
        Shape::Mesh(mesh) => mesh.vertices.iter().any(|vertex| vertex.color == color),
        _ => false,
    }
}

#[test]
fn toggling_grid_draws_it_without_restoring_hidden_extras() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("view.newGuide", json!({"orientation": "vertical", "position": 150})).unwrap();
    app.session.prefs.edit(|prefs| {
        let g = &mut prefs.guides_grid_and_slices;
        g.grid_color = "#39af42".into();
        g.guide_color = "#bc254d".into();
        g.grid_style = LineStyle::Lines;
        g.guide_style = LineStyle::Lines;
    });
    app.ui.extras.rulers = false;
    app.ui.extras.grid = false;
    app.ui.extras.guides = true;
    app.ui.view.extras = false;
    app.ui.view.show.canvas_guides = true;
    app.sync_views();

    let view = &mut app.ui.views[0];
    view.zoom = 1.0;
    view.center = [200.0, 150.0];
    view.clear_pending();
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0));
    let draw = |app: &mut PhotocraftApp| {
        let input = egui::RawInput { screen_rect: Some(rect), ..Default::default() };
        let view = app.ui.views[0].clone();
        let mut output = ctx.run_ui(input, |ui| {
            crate::canvas::canvas_view(app, ui, CanvasHost::main(0), rect, view.clone(), true);
        });
        output.textures_delta.clear();
        let has_color = |color| output.shapes.iter().any(|clipped| shows_color(&clipped.shape, color));
        (has_color(Color32::from_rgb(0x39, 0xaf, 0x42)), has_color(Color32::from_rgb(0xbc, 0x25, 0x4d)))
    };

    assert_eq!(draw(&mut app), (false, false));
    assert_eq!(invoke(&mut app, &ctx, GRID, json!({})).unwrap(), json!(true));
    assert_eq!(checked(&app, GRID), Some(true));
    assert_eq!(checked(&app, EXTRAS), Some(false));
    assert_eq!(draw(&mut app), (true, false), "Grid appears while the guide stays hidden");

    assert_eq!(invoke(&mut app, &ctx, EXTRAS, json!({})).unwrap(), json!(true));
    assert_eq!(draw(&mut app), (true, true), "turning on Extras restores the guide");
    assert_eq!(invoke(&mut app, &ctx, EXTRAS, json!({})).unwrap(), json!(false));
    assert_eq!(invoke(&mut app, &ctx, GRID, json!({})).unwrap(), json!(false));
    assert_eq!(checked(&app, GRID), Some(false));
    assert_eq!(checked(&app, EXTRAS), Some(false));
    assert_eq!(draw(&mut app), (false, false));
}
