//! #17670: the Crop overlay's guides on the canvas are a light line one physical pixel wide, so they read on a
//! mid-grey image, and every guide looks the same at every zoom.

use super::document_display::CanvasHost;
use super::*;
use craft::behavior::geometry::crop::{CropBox, CropGuide, GuideShow};
use craft::behavior::kurbo::Rect as DocRect;
use egui::epaint::ColorMode;

/// The grey a pixel fully under `color` reads over a grey `under` (premultiplied, as egui paints it).
fn over(color: egui::Color32, under: u8) -> f32 {
    f32::from(color.r()) + f32::from(under) * (1.0 - f32::from(color.a()) / 255.0)
}

/// The open paths longer than a corner bracket that one frame of the Crop canvas paints: the guide lines, as (width
/// in points, colour).
fn guide_strokes(app: &mut PhotocraftApp, zoom: f32, ppp: f32) -> Vec<(f32, egui::Color32)> {
    let ctx = app.ctx().clone();
    ctx.set_pixels_per_point(ppp);
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(700.0, 600.0));
    let rect = Rect::from_min_size(pos2(40.0, 40.0), vec2(600.0, 500.0));
    let view = View { zoom, center: [200.0, 150.0], doc_size: [400, 300], pending: Vec::new(), ..Default::default() };
    let mut shapes = Vec::new();
    for _ in 0..2 {
        let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ui| {
            canvas_view(app, ui, CanvasHost::main(0), rect, view.clone(), true);
        });
        output.textures_delta.clear();
        shapes = output.shapes;
    }
    shapes
        .into_iter()
        .filter_map(|clipped| match clipped.shape {
            egui::Shape::Path(path) if !path.closed && path.points.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() > 40.0 => match path.stroke.color {
                ColorMode::Solid(color) => Some((path.stroke.width, color)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn crop_guides_are_light_one_pixel_lines_for_every_guide_and_zoom() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", serde_json::json!({"width": 400, "height": 300})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.guide_show = GuideShow::Always;
    // A drawn frame: the untouched default frame shows no guide.
    let _ = guide_strokes(&mut app, 1.0, 1.0);
    let _ = app.canvas_tools.crop.tool.crop_to(CropBox::upright(DocRect::new(50.0, 40.0, 350.0, 260.0)));
    for guide in CropGuide::ALL {
        app.ui.tool_options.crop.guide = guide;
        for zoom in [0.5, 1.0, 2.0] {
            for ppp in [1.0, 2.0] {
                let strokes = guide_strokes(&mut app, zoom, ppp);
                let what = format!("{guide:?} at {zoom}x, {ppp} px/pt");
                assert!(!strokes.is_empty(), "{what}: the guide shows");
                for (width, color) in strokes {
                    assert!((width * ppp - 1.0).abs() < 1e-3, "{what}: one physical pixel wide, not {width} points");
                    // The reference application reads 244 over grey 128, 204 over black and 235 over white.
                    let (grey, black, white) = (over(color, 128), over(color, 0), over(color, 255));
                    assert!(grey >= 230.0 && black >= 190.0 && white <= 247.0, "{what}: {grey} / {black} / {white} over grey, black, white");
                }
            }
        }
    }
}
