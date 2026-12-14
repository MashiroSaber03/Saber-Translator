use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use serde_json::json;

use crate::PhotocraftApp;
use crate::dialogs::channel_options_ui;

#[test]
fn only_the_layer_mask_swatch_names_the_nested_picker_mask_color() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run("layer.new.layer", json!({"name": "Masked"})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.new", json!({"name": "Alpha"})).unwrap();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(900.0, 750.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                crate::dialogs::run(app, ui);
            }
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());

    for (channel, parent_title, picker_title) in [
        (json!("mask"), "Layer Mask Display Options", "Color Picker (Mask Color)"),
        (json!(0), "Channel Options", "Color Picker (Color)"),
        (json!("quickMask"), "Quick Mask Options", "Color Picker (Color)"),
    ] {
        let parent = channel_options_ui::open(h.state_mut(), &channel).expect("the channel options are available");
        h.run_steps(4);
        h.get_by_role_and_label(Role::Dialog, parent_title).get_by_role_and_label(Role::ColorWell, "Color").click();
        h.run_steps(4);

        let picker = super::top(h.state()).expect("the Color swatch opens a picker");
        assert!(h.query_all_by_role(Role::Dialog).any(|node| node.accesskit_node().label().as_deref() == Some(picker_title)), "{parent_title}");
        crate::dialogs::testing::cancel(h.state_mut(), picker).unwrap();
        crate::dialogs::testing::cancel(h.state_mut(), parent).unwrap();
        h.run_steps(4);
    }
}
