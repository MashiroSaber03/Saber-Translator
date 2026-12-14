//! #17726: the panel's diagonal mesh preserves the shared ramp's vertex-color behavior.

use egui::{Mesh, Pos2, Rect, pos2};

use super::*;

fn rect() -> Rect {
    Rect::from_min_max(pos2(10.0, 20.0), pos2(74.0, 84.0))
}

#[test]
fn panel_mesh_runs_from_top_left_to_bottom_right_with_equal_color_on_cross_diagonals() {
    let bounds = rect();
    let mesh = diagonal_gradient_mesh(bounds, &[(0.0, Srgba::BLACK), (1.0, Srgba::WHITE)]).unwrap();
    let first = mesh.vertices.first().unwrap();
    let last = mesh.vertices.last().unwrap();
    assert_eq!(first.pos, bounds.left_top());
    assert_eq!(first.color, Color32::BLACK);
    assert_eq!(last.pos, bounds.right_bottom());
    assert_eq!(last.color, Color32::WHITE);
    let (pairs, remainder) = mesh.vertices.as_chunks::<2>();
    assert!(remainder.is_empty(), "every contour has two vertices");
    for [a, b] in pairs {
        assert_eq!(a.color, b.color, "both ends of a diagonal contour share the same color");
        for vertex in [a, b] {
            let at = ((vertex.pos.x - bounds.left()) / bounds.width() + (vertex.pos.y - bounds.top()) / bounds.height()) * 0.5;
            assert!((f32::from(vertex.color.r()) - at * 255.0).abs() <= 1.0);
        }
    }
    let middle: Vec<_> = mesh.vertices.iter().filter(|v| v.pos == bounds.right_top() || v.pos == bounds.left_bottom()).collect();
    assert_eq!(middle.len(), 2);
    assert_eq!(middle[0].color, middle[1].color);
    assert!(middle[0].color.r() > 120 && middle[0].color.r() < 135);
    assert!((mesh_area(&mesh) - bounds.area()).abs() < 0.01, "the diagonal bands cover the square without gaps");
}

fn mesh_area(mesh: &Mesh) -> f32 {
    let (triangles, remainder) = mesh.indices.as_chunks::<3>();
    assert!(remainder.is_empty(), "the mesh contains complete triangles");
    triangles
        .iter()
        .map(|[a, b, c]| {
            let (a, b, c) = (mesh.vertices[*a as usize].pos, mesh.vertices[*b as usize].pos, mesh.vertices[*c as usize].pos);
            let (ab, ac) = (b - a, c - a);
            (ab.x * ac.y - ab.y * ac.x).abs() * 0.5
        })
        .sum()
}

#[test]
fn transparent_colors_keep_premultiplied_interpolation_and_exact_stop_colors() {
    let bounds = rect();
    let red_transparent = Srgba::new(1.0, 0.0, 0.0, 0.0);
    let blue = Srgba::new(0.0, 0.0, 1.0, 1.0);
    let colors = [(0.0, red_transparent), (0.25, blue), (1.0, Srgba::WHITE)];
    let mesh = diagonal_gradient_mesh(bounds, &colors).unwrap();
    assert_eq!(mesh.vertices.first().unwrap().color, Color32::TRANSPARENT);
    for vertex in &mesh.vertices {
        let at = ((vertex.pos.x - bounds.left()) / bounds.width() + (vertex.pos.y - bounds.top()) / bounds.height()) * 0.5;
        if at <= 0.25 {
            assert_eq!(vertex.color.r(), 0, "hidden transparent red cannot bleed into blue");
            assert_eq!(vertex.color.b(), vertex.color.a());
        }
        if (at - 0.25).abs() < 1e-6 {
            assert_eq!(vertex.color, Color32::BLUE, "the existing ramp's stop is exact");
        }
    }
}

#[test]
fn stop_edges_extend_and_hard_steps_remain_distinct() {
    let bounds = rect();
    let colors = [(0.2, Srgba::BLACK), (0.5, Srgba::BLACK), (0.5, Srgba::WHITE), (0.8, Srgba::WHITE)];
    let mesh = diagonal_gradient_mesh(bounds, &colors).unwrap();
    assert_eq!(mesh.vertices.first().unwrap().color, Color32::BLACK);
    assert_eq!(mesh.vertices.last().unwrap().color, Color32::WHITE);
    let at_middle: Vec<_> = mesh.vertices.iter().filter(|v| v.pos == bounds.right_top()).map(|v| v.color).collect();
    assert_eq!(at_middle, [Color32::BLACK, Color32::WHITE]);
    assert!((mesh_area(&mesh) - bounds.area()).abs() < 0.01);
}

#[test]
fn empty_or_invalid_thumbnail_geometry_produces_no_mesh() {
    let colors = [(0.0, Srgba::BLACK), (1.0, Srgba::WHITE)];
    assert!(diagonal_gradient_mesh(rect(), &[]).is_none());
    assert!(diagonal_gradient_mesh(Rect::from_min_max(Pos2::ZERO, Pos2::ZERO), &colors).is_none());
    assert!(diagonal_gradient_mesh(Rect::from_min_max(Pos2::ZERO, pos2(f32::NAN, 64.0)), &colors).is_none());
}

#[test]
fn the_gradients_panel_renders_square_cells_and_keeps_named_selection() {
    use egui_kittest::kittest::Queryable;

    let name = "Diagonal panel test";
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.session.presets_mut().gradients.clear();
    app.run("gradient.presets.new", json!({"name": name, "group": "Test", "stops": [[0.0, "#ff0000"], [1.0, "#0000ff"]]})).unwrap();
    let mut h = crate::input::shortcut_dispatch::tests::app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.gradients", json!({})).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.float", json!({"panel": "gradients", "x": 400, "y": 140, "width": 360, "height": 400})).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.window", json!({"panel": "gradients", "native": false})).unwrap();
    h.run_steps(6);
    let row = h.query_by_label_contains(name).expect("the gradient retains its accessible preset name");
    let bounds = row.rect();
    row.click();
    h.run_steps(4);
    assert_eq!(h.state().ui.presets_ui.selected.get(GRADIENTS.id).map(String::as_str), Some(name));
    let mesh = h.output().shapes.iter().find_map(|shape| colored_mesh(&shape.shape, bounds)).expect("the visible preset paints its gradient");
    let painted = mesh.calc_bounds();
    assert!((painted.width() - painted.height()).abs() < 0.1, "panel thumbnails are square: {painted:?}");
}

fn colored_mesh(shape: &egui::Shape, row: Rect) -> Option<&Mesh> {
    match shape {
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| colored_mesh(shape, row)),
        egui::Shape::PaintChunk(shapes) => shapes.iter().find_map(|shape| colored_mesh(&shape.shape, row)),
        egui::Shape::Mesh(mesh)
            if row.contains(mesh.calc_bounds().center())
                && mesh.vertices.iter().any(|v| v.color == Color32::RED)
                && mesh.vertices.iter().any(|v| v.color == Color32::BLUE) =>
        {
            Some(mesh)
        }
        _ => None,
    }
}
