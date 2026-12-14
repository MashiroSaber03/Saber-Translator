//! Inspect the title bar that the floating-window path actually draws, using PhotoCraft's bundled mark.

use craft::ui::shell::{Title, TitleBar};
use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::Role;
use egui::{Rect, Shape, TextureId, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable as _;

const TITLE: &str = "Floated @ 85% (RGB/8)";

fn window_bar(show: impl FnMut(&mut egui::Ui) + 'static) -> Harness<'static, ()> {
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    crate::PhotocraftApp::setup_window(&ctx, crate::theme::AppTheme::pro(), Decision { frame, overridden: None, desktop }, None);
    ctx.set_embed_viewports(false);
    let mut h = Harness::builder().with_context(ctx).with_size(vec2(600.0, 160.0)).build_ui(show);
    h.run_steps(4);
    h
}

fn painted(h: &Harness<'static, ()>, bounds: impl Fn(&Shape) -> Option<Rect>) -> Option<Rect> {
    fn find(shape: &Shape, bounds: &impl Fn(&Shape) -> Option<Rect>) -> Option<Rect> {
        match shape {
            Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, bounds)),
            Shape::PaintChunk(shapes) => shapes.iter().find_map(|shape| find(&shape.shape, bounds)),
            _ => bounds(shape),
        }
    }
    h.output().shapes.iter().find_map(|shape| find(&shape.shape, &bounds))
}

#[test]
fn the_floating_title_bar_paints_the_app_mark_left_of_the_unchanged_title_and_captions() {
    let bare = window_bar(|ui| {
        let _ = TitleBar::new().show_titled(ui, Title::new(TITLE), |_, _| {}, |_, _| {});
    });
    let branded = window_bar(|ui| {
        super::window_title_bar(ui, Title::new(TITLE)).expect("the window uses the integrated bar");
    });
    let title = |h: &Harness<'static, ()>| {
        painted(h, |shape| match shape {
            Shape::Text(text) if text.galley.text() == TITLE => Some(text.visual_bounding_rect()),
            _ => None,
        })
        .expect("the document title is drawn")
    };
    let reference_title = title(&bare);
    let branded_title = title(&branded);
    assert!((branded_title.center().x - reference_title.center().x).abs() <= 1.0, "a short title stays on its centre line");
    let left_picture = |shape: &Shape| match shape {
        Shape::Mesh(mesh) if mesh.texture_id != TextureId::default() => {
            let rect = mesh.calc_bounds();
            (rect.right() < branded_title.left() && rect.contains(egui::pos2(rect.center().x, branded_title.center().y))).then_some(rect)
        }
        _ => None,
    };
    assert!(painted(&bare, left_picture).is_none(), "the plain title bar has no mark");
    assert!(painted(&branded, left_picture).is_some(), "the floating bar paints the mark at the start");
    assert!(branded.query_all_by_role(Role::Image).next().is_none(), "the mark is decorative");
    for name in ["Minimize", "Maximize", "Close"] {
        let caption = |h: &Harness<'static, ()>| h.get_by_role_and_label(Role::Button, name).rect();
        assert_eq!(caption(&branded), caption(&bare), "{name} stays at its original position");
    }
}
