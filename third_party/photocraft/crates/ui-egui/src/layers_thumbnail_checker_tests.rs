//! The checkerboard behind a layer's picture in the Layers panel: cells of white 255 and grey 204 at the theme's cell
//! size, at every thumbnail size; a mask's picture has none (#20346).

use craft::layers::ui::tree::LayerPart;
use craft::ui::list::ThumbSize;
use craft::ui::primitives::{Checker, CheckerArea};
use craft::ui::style::{DataColor, StyleCx};
use egui::epaint::Shape;
use egui::{Color32, CornerRadius, Pos2, Rect, TextureId, Vec2};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, harness, thumb};

/// 400 x 300 with "Half", a black square at 50 % opacity on transparency, active.
fn half() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Half"})).unwrap();
    s.execute("select.rect", json!({"x": 40, "y": 40, "width": 200, "height": 150})).unwrap();
    s.execute("edit.fill", json!({"contents": "black", "opacity": 50})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s
}

/// The white and grey cells the reference application draws behind a layer's picture.
fn white_and_grey() -> Checker {
    Checker::new().colors(DataColor::new(Color32::from_gray(255)), DataColor::new(Color32::from_gray(204)))
}

/// The texture of the checkerboard `checker` paints with: its two cell colours, cached by them.
fn grid_texture(h: &H, checker: Checker) -> TextureId {
    let area = CheckerArea::Rect(Rect::from_min_size(Pos2::ZERO, Vec2::splat(8.0)), CornerRadius::ZERO);
    match StyleCx::with_root(&h.ctx, |cx| checker.shape(&h.ctx, cx.tokens, area, Pos2::ZERO)) {
        Shape::Rect(r) => r.brush.expect("a checkerboard is a textured rect").fill_texture_id,
        other => panic!("a checkerboard is a textured rect, not {other:?}"),
    }
}

/// The textured rects painted inside `rect`: their texture and the side of one of its texels in points (a
/// checkerboard's cell).
fn textured(h: &H, rect: Rect) -> Vec<(TextureId, f32)> {
    fn walk(shape: &Shape, rect: Rect, out: &mut Vec<(TextureId, f32)>) {
        match shape {
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| walk(shape, rect, out)),
            Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| walk(&clipped.shape, rect, out)),
            Shape::Rect(r) if rect.expand(1.0).contains_rect(r.rect) => {
                if let Some(brush) = &r.brush {
                    // A checkerboard's texture holds two cells across and repeats.
                    out.push((brush.fill_texture_id, r.rect.width() / (2.0 * brush.uv.width())));
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    h.output().shapes.iter().for_each(|clipped| walk(&clipped.shape, rect, &mut out));
    out
}

#[test]
fn a_layer_s_picture_sits_on_white_and_grey_cells_of_the_theme_s_size_at_every_thumbnail_size() {
    let mut h = harness(half());
    let ours = grid_texture(&h, white_and_grey());
    let side = StyleCx::with_root(&h.ctx, |cx| cx.tokens.size.checker);
    for size in [ThumbSize::Small, ThumbSize::Medium, ThumbSize::Large] {
        h.state_mut().ui.layers_settings.options.thumbnail_size = size;
        h.run_steps(12);
        let grids: Vec<_> = textured(&h, thumb(&h, "Half", LayerPart::Pixels)).into_iter().filter(|(texture, _)| *texture == ours).collect();
        assert!(!grids.is_empty(), "{size:?}: the picture sits on white and grey cells");
        for (_, cell) in grids {
            assert!((cell - side).abs() < 0.1, "{size:?}: cells keep the theme's side {side}, got {cell}");
        }
    }
}

#[test]
fn a_mask_s_picture_has_no_checkerboard() {
    let mut s = half();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    let h = harness(s);
    let grids = [grid_texture(&h, white_and_grey()), grid_texture(&h, Checker::new())];
    let shown = |part| textured(&h, thumb(&h, "Half", part)).into_iter().filter(|(texture, _)| grids.contains(texture)).count();
    assert!(shown(LayerPart::Pixels) > 0, "the layer's picture has one");
    assert_eq!(shown(LayerPart::LayerMask), 0, "its mask's has none");
}
