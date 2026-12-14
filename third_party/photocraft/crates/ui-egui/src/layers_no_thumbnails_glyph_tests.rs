//! No Thumbnails: each Layers row keeps a glyph of its kind where its picture was, and its accessible description
//! names the kind in words, so the glyph is not the only signal of it (#20345).

use craft::ui::list::ThumbSize;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;

#[test]
fn no_thumbnails_rows_name_their_kind_in_the_description() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 160, "height": 120})).unwrap();
    session.execute("layer.new.layer", json!({"name": "Red"})).unwrap();
    let video = session.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap();
    session.execute("layer.setProps", json!({"layer": video, "name": "Clip"})).unwrap();
    let mut harness = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), session, crate::Services::default())
    });
    harness.state_mut().ui.layers_settings.options.thumbnail_size = ThumbSize::None;
    harness.run_steps(8);
    let said = |name: &str| harness.get_by_role_and_label(Role::TreeItem, name).accesskit_node().description().unwrap_or_default();
    let (red, clip) = (said("Red"), said("Clip"));
    assert!(red.contains("pixel layer"), "{red}");
    assert!(clip.contains("video layer") && !clip.contains("pixel layer"), "{clip}");
}
