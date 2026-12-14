//! #16824: the real Cursors page edits the existing draft keys and picker lifecycle.
use craft::ui::dialog::DialogId;
use craft::ui::patterns::preferences::PrefValue;
use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;
const CROSSHAIR: &str = "Show Crosshair in Brush Tip";
const ONLY: &str = "Show Only Crosshair While Painting";

fn harness(stored: bool) -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.background_jobs = false;
        app.run("prefs.set", json!({"values": {"cursors.showCrosshairInBrushTip": stored}})).unwrap();
        crate::prefs_ui::open_preferences(&mut app, "cursors");
        app
    });
    h.run_steps(5);
    h
}

fn preferences(h: &H) -> DialogId {
    h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some("preferences")).unwrap().id
}

fn draft(h: &H) -> Value {
    h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some("preferences")).unwrap().fields.unwrap()["values"]["cursors"].clone()
}

fn painting(h: &mut H, label: &str) {
    h.get_by_role_and_label(Role::Group, "Painting Cursors").get_by_role_and_label(Role::RadioButton, label).click();
    h.run_steps(3);
}

fn check(h: &H, label: &str) -> (bool, bool) {
    let node = h.get_by_role_and_label(Role::CheckBox, label);
    let node = node.accesskit_node();
    (!node.is_disabled(), node.toggled() == Some(Toggled::True))
}

#[test]
fn three_groups_have_ordered_radios_title_case_labels_and_only_implemented_controls() {
    let h = harness(false);
    let paint = h.get_by_role_and_label(Role::Group, "Painting Cursors");
    let other = h.get_by_role_and_label(Role::Group, "Other Cursors");
    let preview = h.get_by_role_and_label(Role::Group, "Brush Preview");
    assert!(paint.rect().right() <= other.rect().left() && other.rect().right() <= preview.rect().left());
    let radios: Vec<_> = ["Standard", "Precise", "Normal Brush Tip", "Full Size Brush Tip"]
        .into_iter()
        .map(|label| paint.get_by_role_and_label(Role::RadioButton, label))
        .collect();
    assert!(radios.windows(2).all(|pair| pair[0].rect().center().y < pair[1].rect().center().y));
    assert_eq!(radios[2].accesskit_node().toggled(), Some(Toggled::True));
    assert_eq!(other.get_by_role_and_label(Role::RadioButton, "Standard").accesskit_node().toggled(), Some(Toggled::True));
    assert_eq!(check(&h, CROSSHAIR), (true, false));
    assert_eq!(check(&h, ONLY), (true, false));
    assert!(preview.query_all_by_label("Brush Preview Color").next().is_some());
    for (label, expected) in [
        (CROSSHAIR, "Draws a crosshair at the center of the brush outline."),
        (ONLY, "Shows just a crosshair during a stroke, which keeps large brushes responsive."),
        ("Brush Preview Color", "The color of the preview shown while you edit a brush."),
    ] {
        assert_eq!(h.get_by_label(label).accesskit_node().description().as_deref(), Some(expected));
    }
}

#[test]
fn precise_forces_only_the_shown_check_and_standard_keeps_the_stored_check() {
    for stored in [false, true] {
        let mut h = harness(stored);
        painting(&mut h, "Standard");
        assert_eq!(check(&h, CROSSHAIR), (false, stored));
        assert_eq!(check(&h, ONLY), (false, false));
        painting(&mut h, "Precise");
        assert_eq!(check(&h, CROSSHAIR), (false, true));
        assert_eq!(check(&h, ONLY), (false, false));
        assert_eq!(draft(&h)["showCrosshairInBrushTip"], stored);
        assert_eq!(h.state().session.prefs().cursors.show_crosshair_in_brush_tip, stored);
        for label in ["Normal Brush Tip", "Full Size Brush Tip"] {
            painting(&mut h, label);
            assert_eq!(check(&h, CROSSHAIR), (true, stored));
            assert_eq!(check(&h, ONLY), (true, false));
        }
    }
}

#[test]
fn existing_keys_are_edited_by_radios_and_checks_and_cancel_discards_the_draft() {
    let mut h = harness(false);
    painting(&mut h, "Full Size Brush Tip");
    h.get_by_role_and_label(Role::CheckBox, CROSSHAIR).click();
    h.run_steps(2);
    h.get_by_role_and_label(Role::CheckBox, ONLY).click();
    h.run_steps(2);
    h.get_by_role_and_label(Role::Group, "Other Cursors").get_by_role_and_label(Role::RadioButton, "Precise").click();
    h.run_steps(3);
    let values = draft(&h);
    assert_eq!(values["painting"], "fullSizeTip");
    assert_eq!(values["other"], "precise");
    assert_eq!(values["showCrosshairInBrushTip"], true);
    assert_eq!(values["showOnlyCrosshairWhilePainting"], true);
    let ctx = h.ctx.clone();
    let id = preferences(&h);
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    let saved = &h.state().session.prefs().cursors;
    assert_eq!(
        serde_json::to_value(saved).unwrap(),
        json!({"painting":"normalTip", "brushTipOutline":"bold", "other":"standard", "showCrosshairInBrushTip":false, "showOnlyCrosshairWhilePainting":false, "noCursorWhilePainting":false, "brushPreviewColor":"#ff0000",
               "showBrushLeashWhileSmoothing":false, "brushLeashColor":"#ff4aff"})
    );
}

#[test]
fn preview_swatch_opens_the_named_existing_picker_and_cancel_preferences_discards_its_ok() {
    let mut h = harness(false);
    h.get_by_label("Brush Preview Color").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Dialog, "Color Picker (Brush Preview Color)");
    let picker = h.state().framework.dialogs.open_dialogs().last().unwrap().id;
    let ctx = h.ctx.clone();
    crate::color_picker_ui::testing::set_color(h.state_mut(), picker, "#123456");
    crate::dialogs::confirm(h.state_mut(), &ctx, picker).unwrap();
    h.run_steps(4);
    assert_eq!(draft(&h)["brushPreviewColor"], "#123456");
    assert_eq!(h.state().session.prefs().cursors.brush_preview_color, "#ff0000");
    // The next picker opens with the just-edited draft swatch, before Apply/OK on Preferences.
    h.get_by_label("Brush Preview Color").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Dialog, "Color Picker (Brush Preview Color)");
    let picker = h.state().framework.dialogs.open_dialogs().last().unwrap().id;
    assert_eq!(crate::color_picker_ui::testing::current(h.state(), picker).unwrap().color.to_hex(), "#123456");
    crate::dialogs::cancel(h.state_mut(), &ctx, picker).unwrap();
    let id = preferences(&h);
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert_eq!(h.state().session.prefs().cursors.brush_preview_color, "#ff0000");
    assert!(!crate::color_picker_ui::window_picker_open(h.state(), crate::color_picker_ui::PickWindow::Preferences));
}

#[test]
fn applying_precise_does_not_write_the_forced_crosshair_and_old_values_load() {
    let mut h = harness(false);
    assert!(crate::prefs_ui::set_draft(h.state_mut(), "cursors.painting", PrefValue::Choice("precise".into())));
    h.run_steps(3);
    assert_eq!(check(&h, CROSSHAIR), (false, true));
    crate::prefs_ui::apply_window(h.state_mut()).unwrap();
    assert_eq!(serde_json::to_value(h.state().session.prefs().cursors.painting).unwrap(), "precise");
    assert!(!h.state().session.prefs().cursors.show_crosshair_in_brush_tip);
    for value in ["standard", "precise", "normalTip", "fullSizeTip"] {
        let mut old = serde_json::to_value(photocraft_engine::prefs::Cursors::default()).unwrap();
        old["painting"] = json!(value);
        let loaded: photocraft_engine::prefs::Cursors = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(serde_json::to_value(loaded).unwrap(), old);
    }
}
