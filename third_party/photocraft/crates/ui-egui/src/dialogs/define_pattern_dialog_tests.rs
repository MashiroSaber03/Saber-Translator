//! #14301: the Pattern Name dialog's layout, keyboard flow and real capture thumbnail.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{ColorMode, Document, Layer, LayerMask, PixelFormat, SampleType, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::json;

use super::define_pattern_dialog::thumbnail;
use crate::{PhotocraftApp, Services};

fn source(depth: SampleType) -> Box<PhotocraftApp> {
    let mut doc = Document::new("Tile.jpg", Size::new(8, 4), ColorMode::Rgb, depth);
    let mut pixels = Layer::raster("Tile", doc.pixel_format());
    pixels.surface_mut().unwrap().fill_rect(doc.bounds(), &[0.0, 1.0, 0.0, 1.0]);
    pixels.surface_mut().unwrap().fill_rect(Rect::new(2, 1, 6, 3), &[1.0, 0.0, 0.0, 0.5]);
    let mut mask = LayerMask::reveal_all();
    mask.surface.fill_rect(Rect::new(2, 1, 3, 2), &[0.0]);
    pixels.mask = Some(mask);
    doc.layers.push(pixels);
    let mut hidden = Layer::raster("Hidden blue", doc.pixel_format());
    hidden.surface_mut().unwrap().fill_rect(doc.bounds(), &[0.0, 0.0, 1.0, 1.0]);
    hidden.visible = false;
    doc.layers.push(hidden);
    let mut selection = Surface::new(PixelFormat::GRAY8);
    selection.fill_rect(Rect::new(2, 1, 6, 3), &[1.0]);
    doc.selection = Some(selection);
    let mut session = photocraft_engine::Session::new();
    session.add_document(doc, None);
    PhotocraftApp::new(session, Services::default())
}

fn dialog() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = source(SampleType::U8);
    super::filter_dialog::open(&mut app, "edit.definePattern").unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(900.0, 700.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

#[test]
fn thumbnail_matches_selected_merged_visible_tile_at_each_depth() {
    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        let mut app = source(depth);
        let preview = thumbnail(&app).unwrap();
        assert_eq!(preview.size, [4, 4], "square white-backed thumbnail of a 4x2 tile");
        assert!(preview.pixels[..4].iter().all(|p| *p == egui::Color32::WHITE), "white letterbox");
        assert_eq!(preview.pixels[4], egui::Color32::WHITE, "masked pixel remains transparent over white");
        let pink = preview.pixels[5];
        assert_eq!(pink.r(), 255, "hidden blue and green outside the capture do not leak into the preview");
        assert!((126..=129).contains(&pink.g()) && pink.b() == pink.g(), "real red at half alpha over white: {pink:?}");
        let result = app.run("edit.definePattern", json!({"name": "Selected tile"})).unwrap();
        let id = result["pattern"].as_str().unwrap();
        let pattern = app.session.patterns.items.iter().find(|p| p.id == id).unwrap();
        assert_eq!((pattern.width, pattern.height), (4, 2));
        assert_eq!(pattern.surface.format().sample, depth, "the preview never changes capture depth");
        assert!(pattern.surface.pixel(0, 0).last().unwrap().abs() < 0.01, "masked pixel stays transparent in the real tile");
        let px = pattern.surface.pixel(1, 0);
        assert!(px[0] > 0.99 && px[1] < 0.01 && px[2] < 0.01 && (px[3] - 0.5).abs() < 0.01, "{px:?}");
    }
}

#[test]
fn no_selection_uses_canvas_and_preview_allocation_is_bounded() {
    let mut app = source(SampleType::F32);
    let doc = std::sync::Arc::make_mut(app.session.active_mut().unwrap().doc_mut());
    doc.selection = None;
    doc.size = Size::new(512, 256);
    let image = thumbnail(&app).unwrap();
    assert_eq!(image.size, [64, 64]);
    assert_eq!(image.pixels.len(), 64 * 64);
    assert_eq!(photocraft_engine::pattern_cmds::default_capture_bounds(&app.session).unwrap(), Rect::new(0, 0, 512, 256));
    std::sync::Arc::make_mut(app.session.active_mut().unwrap().doc_mut()).size = Size::new(8001, 1);
    assert!(thumbnail(&app).unwrap_err().contains("8000"), "command size refusal happens before rendering");
}

#[test]
fn name_dialog_has_thumbnail_name_and_vertical_buttons_without_size_caption() {
    let h = dialog();
    assert!(h.query_by_role_and_label(Role::Dialog, "Pattern Name").is_some());
    let image = h.get_by_role_and_label(Role::Image, "Pattern preview").rect();
    let name = h.get_by_role_and_label(Role::TextInput, "Name:");
    assert_eq!(name.accesskit_node().value().as_deref(), Some("Tile"));
    let name = name.rect();
    let ok = h.get_by_role_and_label(Role::Button, "OK").rect();
    let cancel = h.get_by_role_and_label(Role::Button, "Cancel").rect();
    assert!(image.right() <= name.left(), "thumbnail sits to the left of Name");
    assert!((image.width() - image.height()).abs() < 1.0, "square thumbnail");
    assert!(ok.left() >= name.right() && cancel.top() >= ok.bottom(), "OK and Cancel are vertical on the right");
    assert!(h.query_all_by_role(Role::Label).all(|n| !n.accesskit_node().label().is_some_and(|s| s.contains("px"))), "no size caption");
}

#[test]
fn default_name_is_selected_and_enter_creates_only_the_replacement() {
    let mut h = dialog();
    let before = h.state().session.patterns.items.len();
    assert!(h.get_by_role_and_label(Role::TextInput, "Name:").is_focused());
    h.event(egui::Event::Text("New tile".into()));
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert_eq!(h.state().session.patterns.items.len(), before + 1);
    assert!(h.state().session.patterns.items.iter().any(|p| p.name == "New tile"));
    assert!(h.query_by_role_and_label(Role::Dialog, "Pattern Name").is_none());
}

#[test]
fn enter_accepts_prefilled_name_without_typing() {
    let mut h = dialog();
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.state().session.patterns.items.iter().any(|p| p.name == "Tile"));
}

#[test]
fn cancel_and_escape_create_no_pattern_even_after_typing() {
    for escape in [false, true] {
        let mut h = dialog();
        let before = h.state().session.patterns.items.clone();
        h.event(egui::Event::Text("Discard me".into()));
        h.run_steps(2);
        if escape {
            h.key_press(egui::Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Button, "Cancel").click();
        }
        h.run_steps(4);
        assert_eq!(h.state().session.patterns.items, before);
        assert!(h.query_by_role_and_label(Role::Dialog, "Pattern Name").is_none());
    }
}

#[test]
fn automation_keeps_the_text_field_type_and_normal_confirmation_path() {
    let mut h = dialog();
    let id = h.state().framework.dialogs.stack().top().unwrap();
    let ctx = h.ctx.clone();
    assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, "name", json!(42)).is_err());
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "name", json!("Automated tile")).unwrap();
    super::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
    assert!(h.state().session.patterns.items.iter().any(|p| p.name == "Automated tile"));
    assert!(h.state().framework.dialogs.stack().is_empty());
}

#[test]
fn replacement_name_row_keeps_the_document_derived_persistence_opt_out() {
    let mut app = source(SampleType::U8);
    let command = "edit.definePattern";
    let spec = photocraft_engine::commands::find(command).unwrap();
    let params = super::filter_dialog::params(&mut app, command, spec.params);
    let fields = super::filter_dialog::fields(&app, command, &params);
    let params = super::define_pattern_dialog::rows(&app, &fields, params).unwrap();
    assert!(!params.iter().find(|p| p.key == "name").unwrap().is_remembered());
}

#[test]
fn confirmed_name_does_not_replace_the_next_documents_default() {
    let mut h = dialog();
    h.event(egui::Event::Text("Custom tile".into()));
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.state().session.patterns.items.iter().any(|p| p.name == "Custom tile"));
    assert!(h.state().framework.dialogs.stack().is_empty());

    let mut next = Document::new("Other.jpg", Size::new(8, 4), ColorMode::Rgb, SampleType::U8);
    next.layers.push(Layer::raster("Other tile", next.pixel_format()));
    h.state_mut().session.add_document(next, None);
    super::filter_dialog::open(h.state_mut(), "edit.definePattern").unwrap();
    h.run_steps(4);
    let name = h.get_by_role_and_label(Role::TextInput, "Name:");
    assert_eq!(name.accesskit_node().value().as_deref(), Some("Other"));
    assert!(name.is_focused());
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.state().session.patterns.items.iter().any(|p| p.name == "Other"));
}
