//! The Curves Properties panel's Edit points icon on a layer drawn with the pencil.

use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{Adjustment, LayerContent};
use serde_json::json;

use crate::PhotocraftApp;

/// The active layer's Curves pencil flag.
fn pencil(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<bool> {
    let s = h.state().session.active()?;
    match &s.doc.layer(s.active_layer?)?.content {
        LayerContent::Adjustment(Adjustment::Curves { pencil, .. }) => Some(*pencil),
        _ => None,
    }
}

// #21925: from the pencil, the Edit points icon in Properties turns the layer back to point curves, as the dialog's does: the
// panel writes its whole value over the layer's record, so it has to say the pencil is off, not leave it out.
#[test]
fn edit_points_in_properties_leaves_the_pencil() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 16, "height": 8})).unwrap();
    session.execute("layer.newAdjustmentLayer.curves", json!({})).unwrap();
    session.execute("layer.setAdjustment", json!({"pencil": true})).unwrap();
    let app = PhotocraftApp::new(session, Default::default());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(320.0, 700.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            crate::i18n::with_language(crate::i18n::Lang::EN, || super::properties::panel(app, ui));
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    assert_eq!(pencil(&h), Some(true), "the layer starts drawn with the pencil");
    h.get_by_label("Edit points to modify the curve").click();
    h.run_steps(4);
    assert_eq!(pencil(&h), Some(false), "Edit points leaves the pencil");
}

// Properties' Reset on a layer drawn with the pencil goes back to the default point curve, not a drawn copy of it: the
// default params leave `pencil` out as well.
#[test]
fn reset_leaves_the_pencil() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 16, "height": 8})).unwrap();
    session.execute("layer.newAdjustmentLayer.curves", json!({})).unwrap();
    let app = PhotocraftApp::new(session, Default::default());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(320.0, 700.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            app.frame += 1;
            crate::i18n::with_language(crate::i18n::Lang::EN, || super::properties::panel(app, ui));
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h.get_by_label("Draw to modify the curve").click();
    h.run_steps(4);
    assert_eq!(pencil(&h), Some(true), "the layer is drawn with the pencil");
    h.get_by_label("Reset to defaults").click();
    h.run_steps(4);
    assert_eq!(pencil(&h), Some(false), "Reset leaves the pencil");
}
