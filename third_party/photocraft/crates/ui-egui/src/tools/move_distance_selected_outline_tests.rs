use craft::behavior::CanvasView;
use craft::behavior::kurbo::Point;
use egui::emath::GuiRounding as _;
use egui::{Color32, Modifiers, Pos2, Shape, Stroke, pos2, vec2};
use serde_json::json;

use super::{CanvasHost, CanvasSpace, PhotocraftApp, Rect, Tool, current, outline_shapes, selected_outline_bounds};
use crate::canvas::document_display::active_view;
use crate::input::shortcut_dispatch::tests::app_harness;

const B: Rect = Rect::new(600.0, 400.0, 750.0, 520.0);
const COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

fn document() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    for (name, x, y, width, height) in [("A", 300, 225, 150, 100), ("B", 600, 400, 150, 120)] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.session.prefs.edit(|prefs| prefs.guides_grid_and_slices.smart_guide_color = "#0bd431".into());
    app.ui.tool = Tool::Move;
    app.ui.view.extras = true;
    app.ui.view.show.smart_guides = true;
    app.sync_views();
    app
}

fn space(ppp: f32) -> CanvasSpace {
    let screen = egui::Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 800.0) / ppp);
    CanvasSpace::new(CanvasView::new(screen, Point::new(500.0, 400.0), CanvasView::points_per_unit(1.0, ppp)), ppp)
}

#[test]
fn selected_outline_uses_the_pixels_immediately_outside_the_layer_at_one_and_two_ppp() {
    let mut app = document();
    assert!(current(&mut app, Some([675.0, 460.0]), true, false).is_none(), "self-hover caches the selected bounds without a measurement");
    let id = CanvasHost::primary(&app, 0).canvas_id();
    for ppp in [1.0, 2.0] {
        let space = space(ppp);
        let bounds = selected_outline_bounds(&app, space, id, space.view.to_screen(B.center())).unwrap();
        let shapes = outline_shapes(bounds, ppp, COLOR).collect::<Vec<_>>();
        let expected = [
            [pos2(599.0, 399.5), pos2(751.0, 399.5)],
            [pos2(599.0, 520.5), pos2(751.0, 520.5)],
            [pos2(599.5, 399.0), pos2(599.5, 521.0)],
            [pos2(750.5, 399.0), pos2(750.5, 521.0)],
        ];
        assert_eq!(shapes.len(), expected.len());
        for (shape, expected) in shapes.iter().zip(expected) {
            let Shape::LineSegment { points, stroke } = shape else { panic!("expected a hairline rule") };
            assert_eq!(points.map(|point| pos2(point.x * ppp, point.y * ppp)), expected);
            assert_eq!(*stroke, Stroke::new(1.0 / ppp, COLOR));
        }
    }
}

#[test]
fn selected_outline_requires_primary_canvas_upright_actual_size_and_one_non_background_layer() {
    let mut app = document();
    assert!(current(&mut app, Some([675.0, 460.0]), true, false).is_none());
    let space = space(1.0);
    let id = CanvasHost::primary(&app, 0).canvas_id();
    let at = space.view.to_screen(B.center());
    assert_eq!(selected_outline_bounds(&app, space, id, at), Some(egui::Rect::from_min_max(pos2(600.0, 400.0), pos2(750.0, 520.0))));
    assert!(selected_outline_bounds(&app, space, egui::Id::unique("another canvas"), at).is_none());
    assert!(selected_outline_bounds(&app, space, id, pos2(-1.0, -1.0)).is_none());
    let turned = CanvasSpace::new(space.view.rotation(15.0), 1.0);
    assert!(selected_outline_bounds(&app, turned, id, at).is_none());
    let zoomed = CanvasSpace::new(CanvasView::new(space.view.rect, space.view.center, 2.0), 1.0);
    assert!(selected_outline_bounds(&app, zoomed, id, at).is_none());
    app.run("layer.select", json!({"name": "A", "mode": "add"})).unwrap();
    assert!(selected_outline_bounds(&app, space, id, at).is_none());
    let background = app.session.active().unwrap().doc.walk().first().unwrap().2.id;
    app.run("layer.select", json!({"layer": background.0})).unwrap();
    assert!(selected_outline_bounds(&app, space, id, at).is_none());
}

fn collect_guide_rules(shape: &Shape, out: &mut Vec<([Pos2; 2], Stroke)>) {
    match shape {
        Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect_guide_rules(shape, out)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| collect_guide_rules(&shape.shape, out)),
        Shape::LineSegment { points, stroke } if stroke.color == COLOR => out.push((*points, *stroke)),
        _ => {}
    }
}

#[test]
fn selected_outline_is_drawn_through_the_canvas_body_even_on_self_hover_and_hides_with_alt() {
    let mut h = app_harness(document());
    h.state_mut().run("view.actualPixels", json!({})).unwrap();
    h.run_steps(24);
    let view = active_view(h.state()).unwrap();
    let ppp = h.ctx.pixels_per_point();
    let bounds = egui::Rect::from_points(&view.quad(B)).round_to_pixels(ppp);
    assert!(view.rect.contains_rect(bounds.expand(1.0 / ppp)), "test layer and its outline are visible at actual size");
    let mut expected = Vec::new();
    for shape in outline_shapes(bounds, ppp, COLOR) {
        collect_guide_rules(&shape, &mut expected);
    }
    assert_eq!(expected.len(), 4);
    for hover in [Point::new(375.0, 270.0), Point::new(500.0, 350.0), B.center()] {
        h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND));
        let screen = view.to_screen(hover);
        assert!(view.rect.contains(screen));
        h.hover_at(screen);
        h.run_steps(2);
        let mut actual = Vec::new();
        for shape in &h.output().shapes {
            collect_guide_rules(&shape.shape, &mut actual);
        }
        assert!(expected.iter().all(|rule| actual.contains(rule)), "the body paints all four edges at {hover:?}: {actual:?}");
        if hover == B.center() {
            assert_eq!(actual, expected, "self-hover draws the outline but no measurements");
        } else {
            assert!(current(h.state_mut(), Some([hover.x, hover.y]), true, false).is_some(), "another layer and empty canvas still measure");
        }
    }
    h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND | Modifiers::ALT));
    h.run_steps(2);
    let mut actual = Vec::new();
    for shape in &h.output().shapes {
        collect_guide_rules(&shape.shape, &mut actual);
    }
    assert!(actual.is_empty(), "Alt suppresses the selection outline along with the measurements");
}
