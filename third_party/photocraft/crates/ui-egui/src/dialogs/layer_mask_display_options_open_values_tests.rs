use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use serde_json::json;

use super::{COMMAND, open};
use crate::PhotocraftApp;

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run(COMMAND, json!({"channel": "mask", "color": "#0000ff", "opacity": 80})).unwrap();
    let harness = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(900.0, 750.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                crate::dialogs::run(app, ui);
            }
        },
        app,
    );
    PhotocraftApp::setup_context(&harness.ctx, Default::default());
    harness
}

#[test]
fn layer_mask_dialog_displays_the_saved_opacity_and_seeds_the_nested_picker() {
    let mut h = harness();
    open(h.state_mut(), &json!("mask")).unwrap();
    h.run_steps(4);
    let opacity =
        h.query_all_by_role(Role::SpinButton).find(|node| node.accesskit_node().label().is_some_and(|label| label.trim_end_matches(':') == "Opacity")).unwrap();
    assert_eq!(opacity.accesskit_node().numeric_value(), Some(80.0));
    h.get_by_role(Role::ColorWell).click();
    h.run_steps(4);
    let picker = crate::color_picker_ui::top(h.state()).expect("the overlay swatch opens a picker");
    let color = crate::color_picker_ui::testing::current(h.state(), picker).expect("the picker has a starting color");
    assert_eq!(color.color.to_rgb_array(), [0.0, 0.0, 1.0]);
    crate::dialogs::testing::cancel(h.state_mut(), picker).unwrap();
    h.run_steps(4);
    h.get_by_label("OK").click();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.is_empty());
    let saved = &h.state().session.prefs().layer_mask_overlay;
    assert_eq!((saved.color.as_str(), saved.opacity), ("#0000ff", 80.0));
}

#[test]
fn layer_mask_dialog_keeps_unedited_preferences_through_ok_cancel_and_escape() {
    let mut h = harness();
    h.state_mut().run("prefs.set", json!({"path": "layerMaskOverlay.opacity", "value": 79.5})).unwrap();
    for action in ["OK", "Cancel", "Escape", "Apply"] {
        let id = open(h.state_mut(), &json!("mask")).unwrap();
        h.run_steps(4);
        if action != "OK" {
            let ctx = h.ctx.clone();
            h.state_mut().framework.dialogs.set_json_field(&ctx, id, "color", json!([0.0, 1.0, 0.0])).unwrap();
            h.run_steps(2);
        }
        match action {
            "Escape" => h.key_press(egui::Key::Escape),
            "Cancel" => h.get_by_label("Cancel").click(),
            _ => h.get_by_label("OK").click(),
        }
        h.run_steps(4);
        assert!(h.state().framework.dialogs.is_empty(), "{action} should close the form");
        // Unedited: nothing is confirmed, so the preference keeps its unrounded value. An edit confirms the
        // document's own options (#20334): the new colour with the opacity the document holds, 80 from the fixture.
        let expected = if action == "Apply" { ("#00ff00", 80.0) } else { ("#0000ff", 79.5) };
        let saved = &h.state().session.prefs().layer_mask_overlay;
        assert_eq!((saved.color.as_str(), saved.opacity), expected, "{action}");
    }
}
