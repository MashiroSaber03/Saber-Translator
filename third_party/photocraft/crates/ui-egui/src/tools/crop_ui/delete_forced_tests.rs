//! #17676: in Indexed, Bitmap and Multichannel documents the Crop options bar shows Delete Cropped Pixels greyed and
//! checked, the tool crops as with it on, and the stored option keeps the user's value for the next RGB document.

use egui::accesskit::{Role, Toggled};
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const BOX: &str = "Delete Cropped Pixels";

/// The options bar of the Crop tool over a white RGB document, with Delete Cropped Pixels stored off.
fn bar() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.delete_pixels = false;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1800.0, 300.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(move |ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

/// The check box as (checked, enabled).
fn check_box(h: &H) -> (bool, bool) {
    let node = h.get_by_role_and_label(Role::CheckBox, BOX);
    (node.accesskit_node().toggled() == Some(Toggled::True), !node.accesskit_node().is_disabled())
}

fn run(h: &mut H, id: &str, p: serde_json::Value) {
    h.state_mut().run(id, p).unwrap();
    h.run_steps(3);
}

#[test]
fn the_forced_modes_grey_the_box_checked_and_keep_the_stored_option() {
    let modes = [
        ("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false})),
        ("image.mode.multichannel", json!({})),
        ("image.mode.bitmap", json!({"method": "threshold"})),
    ];
    for (id, p) in modes {
        let mut h = bar();
        assert_eq!(check_box(&h), (false, true), "RGB: the user's own value, enabled");
        if id == "image.mode.bitmap" {
            run(&mut h, "image.mode.grayscale", json!({}));
        }
        run(&mut h, id, p);
        assert_eq!(check_box(&h), (true, false), "{id}: greyed and checked");
        // A click on the greyed box changes nothing.
        h.get_by_role_and_label(Role::CheckBox, BOX).click();
        h.run_steps(3);
        assert_eq!(check_box(&h), (true, false), "{id}: still greyed and checked after a click");
        assert!(!h.state().ui.tool_options.crop.delete_pixels, "{id}: the stored option is unchanged");
        assert!(super::settings(h.state()).delete_pixels, "{id}: the tool crops with it on");
        // Back in RGB the user's value shows again.
        let undo = if id == "image.mode.bitmap" { 2 } else { 1 };
        for _ in 0..undo {
            run(&mut h, "edit.undo", json!({}));
        }
        assert_eq!(h.state().session.active().unwrap().doc.mode, photocraft_doc::ColorMode::Rgb);
        assert_eq!(check_box(&h), (false, true), "{id} undone: the user's own value, enabled");
    }
}

/// The tool reports the options it ran with; the forced value must not end up stored.
#[test]
fn a_settings_report_keeps_the_stored_option() {
    let mut h = bar();
    run(&mut h, "image.mode.multichannel", json!({}));
    let app = h.state_mut();
    let reported = super::settings(app);
    assert!(reported.delete_pixels);
    super::handle_event(app, craft::draw::ui::crop::CropEvent::Settings(reported));
    assert!(!app.ui.tool_options.crop.delete_pixels, "the stored option keeps the user's off");
}
