//! #14288: the Shape Name thumbnail shows the path that the command stores.

use craft::keymap::Mods;
use craft::ui::dialog::DialogId;
use egui::accesskit::Role;
use egui::{Color32, Event, Modifiers, PointerButton, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use photocraft_doc::vector::{Knot, Path, PathOp, Subpath};
use serde_json::json;

use super::custom_shape_image;
use crate::PhotocraftApp;
use crate::new_layer_ui::testing::{fields, set, top};

const COMMAND: &str = "edit.defineCustomShape";
type H = Harness<'static, Box<PhotocraftApp>>;

fn polygon(points: &[[f64; 2]], closed: bool, op: PathOp) -> Subpath {
    Subpath { knots: points.iter().map(|[x, y]| Knot::corner(*x, *y)).collect(), closed, op }
}

fn rectangle() -> Path {
    Path { subpaths: vec![polygon(&[[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [0.0, 100.0]], true, PathOp::Combine)], ..Default::default() }
}

fn pixel(image: &egui::ColorImage, x: usize, y: usize) -> Color32 {
    image.pixels[y * image.size[0] + x]
}

#[test]
fn a_rectangle_fits_as_a_centred_white_band_on_black() {
    let image = custom_shape_image(Some(&rectangle()));
    assert_eq!(image.size[0], image.size[1]);
    assert_eq!(pixel(&image, 32, 32), Color32::WHITE);
    assert_eq!(pixel(&image, 32, 5), Color32::BLACK);
    assert_eq!(pixel(&image, 32, 58), Color32::BLACK);
    let on: Vec<(usize, usize)> = image.pixels.iter().enumerate().filter(|(_, p)| p.r() > 128).map(|(i, _)| (i % 64, i / 64)).collect();
    let left = on.iter().map(|p| p.0).min().unwrap();
    let right = on.iter().map(|p| p.0).max().unwrap();
    let top = on.iter().map(|p| p.1).min().unwrap();
    let bottom = on.iter().map(|p| p.1).max().unwrap();
    assert!(((right - left + 1) as f64 / (bottom - top + 1) as f64 - 1.5).abs() < 0.1);
    assert!((left + right).abs_diff(63) <= 1 && (top + bottom).abs_diff(63) <= 1);
}

#[test]
fn holes_are_black_and_open_paths_are_filled_without_changing_the_path() {
    let mut hole = rectangle();
    hole.subpaths.push(polygon(&[[40.0, 25.0], [110.0, 25.0], [110.0, 75.0], [40.0, 75.0]], true, PathOp::Subtract));
    let image = custom_shape_image(Some(&hole));
    assert_eq!(pixel(&image, 32, 32), Color32::BLACK);
    assert_eq!(pixel(&image, 10, 32), Color32::WHITE);
    let open = Path { subpaths: vec![polygon(&[[0.0, 0.0], [150.0, 0.0], [75.0, 100.0]], false, PathOp::Combine)], ..Default::default() };
    let original = open.clone();
    let image = custom_shape_image(Some(&open));
    assert_eq!(pixel(&image, 32, 25), Color32::WHITE);
    assert_eq!(open, original);
}

#[test]
fn degenerate_paths_show_an_empty_black_square() {
    for points in [vec![[10.0, 10.0]], vec![[0.0, 0.0], [0.0, 100.0]], vec![[0.0, 10.0], [100.0, 10.0]]] {
        let path = Path { subpaths: vec![polygon(&points, false, PathOp::Combine)], ..Default::default() };
        let image = custom_shape_image(Some(&path));
        assert_eq!(image.size, [64, 64]);
        assert_eq!(image.pixels.len(), 64 * 64);
        assert!(image.pixels.iter().all(|p| *p == Color32::BLACK));
    }
    assert!(custom_shape_image(None).pixels.iter().all(|p| *p == Color32::BLACK));
}

fn dialog(path: Path, pen: bool) -> (H, DialogId) {
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.background_jobs = false;
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.session
            .edit("fixture", |doc, _| {
                doc.work_path = Some(path.clone());
                Ok(())
            })
            .unwrap();
        app.ui.selected_path = Some("work".into());
        app.ui.tool = crate::state::Tool::Pen;
        app
    });
    h.run_steps(3);
    let ctx = h.ctx.clone();
    if pen {
        let tool = crate::state::Tool::Pen;
        assert!(crate::canvas::canvas_tool_menu::open_at(h.state_mut(), tool, Mods::NONE, pos2(30.0, 30.0), [20.0, 20.0], None));
        crate::canvas::canvas_tool_menu::choose(h.state_mut(), &ctx, COMMAND);
    } else {
        crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    }
    let id = top(h.state());
    h.run_steps(4);
    (h, id)
}

#[test]
fn both_entry_points_show_a_read_only_thumbnail_left_of_name_and_store_the_path() {
    for pen in [false, true] {
        let path = rectangle();
        let (mut h, id) = dialog(path.clone(), pen);
        let image = h.get_by_role_and_label(Role::Image, "Shape preview").rect();
        let name = h.get_by_role_and_label(Role::TextInput, "Name").rect();
        assert!(image.right() <= name.left(), "the image is left of Name");
        assert!((image.width() - image.height()).abs() < 1.0);
        let before = fields(h.state(), id).clone();
        h.event(Event::PointerMoved(image.center()));
        for pressed in [true, false] {
            h.event(Event::PointerButton { pos: image.center(), button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        }
        h.run_steps(3);
        assert_eq!(fields(h.state(), id), &before);
        assert!(h.state().session.edit_state.custom_shapes.is_empty());
        set(h.state_mut(), id, "name", json!("Thumbnail shape")).unwrap();
        assert_eq!(fields(h.state(), id).text("path"), pen.then_some("work"));
        assert!(h.state().session.active().unwrap().doc.work_path.is_some());
        let ctx = h.ctx.clone();
        crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap_or_else(|error| panic!("pen={pen}: {error}"));
        assert_eq!(h.state().session.edit_state.custom_shapes.last().unwrap().path, path);
    }
}

#[test]
fn path_resolution_is_the_same_for_preview_and_command_with_a_layer_path() {
    let (mut h, id) = dialog(rectangle(), false);
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.state_mut().run("shape.create", json!({"kind": "rect", "rect": [200, 100, 50, 80], "fill": "#ff0000"})).unwrap();
    // Creating a shape intentionally clears the Work Path. Restore the independent target
    // after that command, so this fixture actually contains both paths being combined.
    h.state_mut()
        .session
        .edit("restore targeted work path", |doc, _| {
            doc.work_path = Some(rectangle());
            Ok(())
        })
        .unwrap();
    let st = h.state().session.active().unwrap();
    let expected = photocraft_engine::edit_menu_cmds::custom_shape_path(&st.doc, st.active_layer, Some("work")).unwrap();
    assert_eq!(expected.subpaths.len(), 2, "the targeted and layer paths are both present");
    crate::canvas::canvas_tool_menu::pen_dialogs::open(h.state_mut(), COMMAND, "work");
    let id = top(h.state());
    set(h.state_mut(), id, "name", json!("Combined")).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    let stored = &h.state().session.edit_state.custom_shapes.last().unwrap().path;
    assert_eq!(stored, &expected);
}
