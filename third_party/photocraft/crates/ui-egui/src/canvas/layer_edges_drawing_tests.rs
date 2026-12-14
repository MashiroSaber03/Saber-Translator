use egui::epaint::{ClippedShape, Mesh};
use serde_json::json;

use super::*;

const BLUE: Color32 = Color32::from_rgb(0, 0, 255);

fn paint_app() -> (Box<PhotocraftApp>, u64, u64, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1200, "height": 800, "background": "white"})).unwrap();
    let background = app.session.active().unwrap().doc.background().unwrap().id.0;
    let mut paint = |name, x| {
        let result = app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": 100, "width": 190, "height": 160})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        result["layer"].as_u64().unwrap()
    };
    let a = paint("First", 101);
    let b = paint("Second", 410);
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.view.extras = true;
    app.ui.view.show.layer_edges = true;
    (app, background, a, b)
}

fn blue_meshes(shapes: &[ClippedShape]) -> Vec<&Mesh> {
    fn add<'a>(shape: &'a egui::Shape, found: &mut Vec<&'a Mesh>) {
        match shape {
            egui::Shape::Mesh(mesh) if mesh.vertices.len() == 8 && mesh.vertices.iter().all(|v| v.color == BLUE) => found.push(mesh),
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| add(shape, found)),
            egui::Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| add(&clipped.shape, found)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    for shape in shapes {
        add(&shape.shape, &mut found);
    }
    found
}

fn covers(mesh: &Mesh, sample: Pos2) -> bool {
    let side = |a: Pos2, b: Pos2| (b.x - a.x) * (sample.y - a.y) - (b.y - a.y) * (sample.x - a.x);
    mesh.indices.as_chunks::<3>().0.iter().any(|tri| {
        let [a, b, c] = (*tri).map(|i| mesh.vertices[i as usize].pos);
        let signs = [side(a, b), side(b, c), side(c, a)];
        signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0)
    })
}

#[test]
fn canvas_draws_one_blue_device_pixel_inside_each_targeted_layer() {
    let (mut app, background, a, b) = paint_app();
    app.run("layer.select", json!({"layer": a})).unwrap();
    for id in [b, background] {
        app.run("layer.select", json!({"layer": id, "mode": "add"})).unwrap();
    }
    assert_eq!(app.session.active().unwrap().selected_layers().len(), 3);

    for ppp in [1.0, 2.0] {
        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::AppTheme::pro());
        ctx.set_pixels_per_point(ppp);
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(650.0, 450.0));
        let view = View { zoom: 2.0 / 3.0, center: [600.0, 400.0], doc_size: [1200, 800], ..Default::default() };
        let mut draw = |extras, layer_edges| {
            app.ui.view.extras = extras;
            app.ui.view.show.layer_edges = layer_edges;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ui| {
                super::super::canvas_view(&mut app, ui, CanvasHost::main(0), rect, view.clone(), true);
            });
            output.textures_delta.clear();
            output
        };
        let frame = draw(true, true);
        assert_eq!(frame.pixels_per_point, ppp);
        let mut outlines = blue_meshes(&frame.shapes);
        outlines.sort_by(|a, b| a.vertices[0].pos.x.total_cmp(&b.vertices[0].pos.x));
        assert_eq!(outlines.len(), 2, "draw both paint layers and skip the Background");
        for mesh in outlines {
            let corner = mesh.vertices[0].pos;
            let inside = mesh.vertices[4].pos;
            assert!(((inside - corner) * ppp - egui::Vec2::splat(1.0)).length() < 0.001);
            assert!(covers(mesh, corner + egui::Vec2::splat(0.5 / ppp)), "the outermost pixel is blue");
            assert!(!covers(mesh, corner + egui::Vec2::splat(1.5 / ppp)), "the next pixel stays untouched");
            assert!(!covers(mesh, corner - egui::Vec2::splat(0.5 / ppp)), "the line stays inside");
        }
        assert!(blue_meshes(&draw(false, true).shapes).is_empty(), "Extras hides Layer Edges");
        assert!(blue_meshes(&draw(true, false).shapes).is_empty(), "Layer Edges off draws nothing");
    }
}

#[test]
fn snapping_keeps_thin_and_fractional_layer_bounds_at_half_zoom() {
    use craft::behavior::kurbo::BezPath;

    let screen = Rect::from_min_size(Pos2::ZERO, egui::Vec2::splat(400.0));
    let view = CanvasView::new(screen, Point::new(200.0, 200.0), 0.5);
    let mut edges = BezPath::new();
    let cases = [
        ([1.0, 11.0, 2.0, 52.0], [100.5, 106.0, 101.0, 126.0]),
        ([11.0, 1.0, 52.0, 2.0], [106.0, 100.5, 126.0, 101.0]),
        ([1.0, 10.0, 2.0, 51.0], [100.5, 105.0, 101.0, 125.5]),
        ([10.0, 1.0, 51.0, 2.0], [105.0, 100.5, 125.5, 101.0]),
    ];
    for ([x0, y0, x1, y1], _) in cases {
        edges.move_to((x0, y0));
        edges.line_to((x1, y0));
        edges.line_to((x1, y1));
        edges.line_to((x0, y1));
        edges.close_path();
    }
    let shapes = layer_edge_shapes(&view, 1.0, &edges);
    assert_eq!(shapes.len(), cases.len(), "no one-document-pixel target disappears");
    for (shape, (_, [x0, y0, x1, y1])) in shapes.iter().zip(cases) {
        let egui::Shape::Mesh(mesh) = shape else { panic!("expected a layer outline mesh") };
        let [a, b, c, d] = [egui::pos2(x0, y0), egui::pos2(x1, y0), egui::pos2(x1, y1), egui::pos2(x0, y1)];
        assert_eq!(mesh.vertices[..4].iter().map(|v| v.pos).collect::<Vec<_>>(), [a, b, c, d]);
    }
}
