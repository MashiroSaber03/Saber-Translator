//! #16825: draft-only cursor previews reuse the application's shared PaintedCursor artwork.
use craft::behavior::{IconId, PaintedCursor};
use craft::ui::dialog::DialogId;
use craft::ui::patterns::preferences::SettingsDraft;
use craft::ui::primitives::painted_image;
use craft::ui::runtime::env::Env;
use egui::accesskit::Role;
use egui::{Color32, Shape, TextureId, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::{CURSOR_CROSSHAIR, CURSOR_OTHER, CURSOR_PAINTING, cursor_preview_image, other_preview, painting_preview};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;
const PAINTING: &str = "Painting Cursors";
const OTHER: &str = "Other Cursors";

fn harness() -> H {
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.background_jobs = false;
        crate::prefs_ui::open_preferences(&mut app, "cursors");
        app
    });
    h.run_steps(5);
    h
}

fn draft(painting: &str, crosshair: bool, other: &str) -> SettingsDraft {
    let mut draft = SettingsDraft::default();
    draft.set(CURSOR_PAINTING, &painting);
    draft.set(CURSOR_CROSSHAIR, &crosshair);
    draft.set(CURSOR_OTHER, &other);
    draft
}

fn image(h: &H, cursor: &PaintedCursor, painting: bool) -> egui::ColorImage {
    let bitmap = painted_image(&Env::of_root(&h.ctx), cursor, 1.0).expect("the shared cursor has bounded art");
    cursor_preview_image(Some(&bitmap), 1.0, painting)
}

/// Each 65 x 38 picture painted inside the named group, as its texture and the part of it the mesh
/// samples: the store packs small pictures into shared pages, so a new picture can keep the page's
/// texture id and differ only in its place on the page.
fn textures(h: &H, name: &str) -> Vec<(TextureId, [u32; 4])> {
    fn collect(shape: &Shape, rect: egui::Rect, output: &mut Vec<(TextureId, [u32; 4])>) {
        match shape {
            Shape::Mesh(mesh) if !mesh.vertices.is_empty() && mesh.vertices.iter().all(|vertex| rect.expand(0.1).contains(vertex.pos)) => {
                let bounds = mesh.calc_bounds();
                if (bounds.width() - 65.0).abs() < 0.1 && (bounds.height() - 38.0).abs() < 0.1 {
                    let uv = mesh.vertices.iter().fold(egui::Rect::NOTHING, |uv, vertex| uv.union(egui::Rect::from_min_max(vertex.uv, vertex.uv)));
                    output.push((mesh.texture_id, [uv.min.x, uv.min.y, uv.max.x, uv.max.y].map(f32::to_bits)));
                }
            }
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, rect, output)),
            _ => {}
        }
    }
    let rect = h.get_by_role_and_label(Role::Group, name).rect();
    let mut output = Vec::new();
    for shape in &h.output().shapes {
        collect(&shape.shape, rect, &mut output);
    }
    assert!(!output.is_empty(), "{name} paints an actual picture texture");
    output
}

#[test]
fn painting_choices_and_both_marked_tip_sizes_reuse_the_canvas_cursor_shapes() {
    let h = harness();
    let mut images = Vec::new();
    for (choice, mark, expected) in [
        ("standard", false, PaintedCursor::tool(crate::icons::tool_icon(crate::state::Tool::Brush), vec2(12.0, 12.0), None)),
        ("precise", false, PaintedCursor::PreciseCrosshair),
        ("normalTip", false, PaintedCursor::circle(5.0)),
        ("fullSizeTip", false, PaintedCursor::circle(10.0)),
        ("normalTip", true, PaintedCursor::circle(5.0).marked(true, None)),
        ("fullSizeTip", true, PaintedCursor::circle(10.0).marked(true, None)),
    ] {
        let actual = painting_preview(&draft(choice, mark, "standard"));
        assert_eq!(actual, expected);
        let painted = image(&h, &actual, true);
        assert_eq!(painted.size, [65, 38]);
        assert!(!images.contains(&painted.pixels), "each selected cursor state paints its own preview");
        images.push(painted.pixels);
    }
    assert_eq!(painting_preview(&draft("standard", true, "standard")), painting_preview(&draft("standard", false, "standard")));
    assert_eq!(painting_preview(&draft("precise", true, "standard")), PaintedCursor::PreciseCrosshair);
    assert_ne!(painting_preview(&draft("precise", false, "precise")), other_preview(&draft("precise", false, "precise")));
}

#[test]
fn other_choices_use_the_shared_eyedropper_and_crosshair_over_original_cyan_art() {
    let h = harness();
    let standard = other_preview(&draft("normalTip", false, "standard"));
    assert_eq!(standard, PaintedCursor::tool(IconId::new("eyedropper"), vec2(2.0, 22.0), None));
    let precise = other_preview(&draft("normalTip", false, "precise"));
    assert_eq!(precise, PaintedCursor::Crosshair);
    let cyan = image(&h, &standard, false);
    let red = image(&h, &painting_preview(&draft("normalTip", false, "standard")), true);
    assert_ne!(cyan.pixels, image(&h, &precise, false).pixels);
    assert_eq!(cyan.pixels.get(26 * 65 + 10), Some(&Color32::from_rgb(0, 255, 255)));
    assert_eq!(red.pixels.get(26 * 65 + 10), Some(&Color32::RED));
    assert_ne!(cyan.pixels, cursor_preview_image(None, 1.0, false).pixels, "the shared cursor art is present above the stroke");
}

#[test]
fn painting_time_suppression_and_leash_settings_do_not_change_either_preview() {
    let h = harness();
    let mut settings = draft("fullSizeTip", true, "precise");
    let before_painting = image(&h, &painting_preview(&settings), true);
    let before_other = image(&h, &other_preview(&settings), false);
    for path in ["cursors.showOnlyCrosshairWhilePainting", "cursors.noCursorWhilePainting", "cursors.showBrushLeashWhileSmoothing"] {
        settings.set(path, &true);
    }
    settings.set("cursors.brushLeashColor", &"#34a890");
    assert_eq!(image(&h, &painting_preview(&settings), true).pixels, before_painting.pixels);
    assert_eq!(image(&h, &other_preview(&settings), false).pixels, before_other.pixels);
}

#[test]
fn the_real_page_updates_its_pictures_before_ok_and_cancel_keeps_saved_preferences() {
    let mut h = harness();
    let saved = h.state().session.prefs().cursors.clone();
    let first = textures(&h, PAINTING);
    let other = textures(&h, OTHER);
    h.get_by_role_and_label(Role::Group, "Painting Cursors").get_by_role_and_label(Role::RadioButton, "Full Size Brush Tip").click();
    h.run_steps(3);
    let full = textures(&h, PAINTING);
    assert_ne!(full, first);
    assert_eq!(textures(&h, OTHER), other);
    h.get_by_role_and_label(Role::CheckBox, "Show Crosshair in Brush Tip").click();
    h.run_steps(3);
    let marked = textures(&h, PAINTING);
    assert_ne!(marked, full);
    h.get_by_role_and_label(Role::CheckBox, "Show Only Crosshair While Painting").click();
    h.run_steps(3);
    assert_eq!(textures(&h, PAINTING), marked);
    h.get_by_role_and_label(Role::Group, "Other Cursors").get_by_role_and_label(Role::RadioButton, "Precise").click();
    h.run_steps(3);
    assert_ne!(textures(&h, OTHER), other);
    assert_eq!(h.state().session.prefs().cursors, saved);
    let id: DialogId = h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some("preferences")).unwrap().id;
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().session.prefs().cursors, saved);
}

#[test]
fn raster_allocation_stays_bounded_for_bad_or_extreme_display_scales() {
    for scale in [f32::NAN, f32::INFINITY, -1.0, 0.0, 1.0, 2.0, f32::MAX] {
        let image = cursor_preview_image(None, scale, true);
        assert!(image.size[0] > 0 && image.size[0] <= 520);
        assert!(image.size[1] > 0 && image.size[1] <= 304);
        assert_eq!(image.pixels.len(), image.size[0] * image.size[1]);
    }
}
