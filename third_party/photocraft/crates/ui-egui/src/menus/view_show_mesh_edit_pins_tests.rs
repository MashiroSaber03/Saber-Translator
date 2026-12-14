//! #18535: Mesh defaults on and shares pin-warp Show Mesh; Edit Pins hides blur pins.

use egui::{Pos2, Rect, vec2};
use photocraft_geom::Rect as DocRect;
use serde_json::json;

use super::invoke;
use crate::PhotocraftApp;
use crate::blur_pins::{self, COMMAND};
use crate::menus::view_cmds::Show;
use crate::tools::puppet_ui::{self, begin, control};

fn paint_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.session.execute("file.new", json!({"width": 100, "height": 80, "depth": 8})).unwrap();
    app.session.execute("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("paint", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(DocRect::new(20, 30, 80, 50), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.sync_views();
    app
}

#[test]
fn mesh_defaults_on_and_edit_pins_defaults_on() {
    let show = Show::default();
    assert!(show.mesh);
    assert!(show.edit_pins);
}

#[test]
fn pin_warp_show_mesh_writes_view_show_mesh() {
    let mut app = paint_app();
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx, "edit.puppetWarp").unwrap();
    assert!(app.ui.view.show.mesh);
    assert!(app.distort.puppet.as_ref().unwrap().warp.show_mesh());

    control(&mut app, &json!({"showMesh": false})).unwrap();
    assert!(!app.ui.view.show.mesh);
    assert!(!app.distort.puppet.as_ref().unwrap().warp.show_mesh());
}

#[test]
fn begin_takes_view_show_mesh() {
    let mut app = paint_app();
    app.ui.view.show.mesh = false;
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx, "edit.puppetWarp").unwrap();
    assert!(!app.distort.puppet.as_ref().unwrap().warp.show_mesh());
}

#[test]
fn menu_mesh_reaches_an_open_pin_warp() {
    let mut app = paint_app();
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx, "edit.puppetWarp").unwrap();
    assert_eq!(invoke(&mut app, &ctx, "view.show.mesh", json!({})).unwrap(), json!(false));
    assert!(!app.ui.view.show.mesh);

    ctx.run_ui(Default::default(), |ui| puppet_ui::options_bar(&mut app, ui)).textures_delta.clear();
    assert!(!app.distort.puppet.as_ref().unwrap().warp.show_mesh());
}

fn blur_dialog_app() -> Box<PhotocraftApp> {
    use craft::ui::patterns::form_dialogs::HostedParamDialog;

    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    crate::filter_dialog::open(&mut app, COMMAND).unwrap();
    assert!(app.framework.dialogs.get::<HostedParamDialog>().is_some());
    app
}

/// Whether the overlay's gate lets a pass through, and that a pass with the gate shut leaves the dialog as it was.
#[test]
fn edit_pins_off_hides_blur_pins_and_on_shows_them() {
    use craft::ui::patterns::form_dialogs::HostedParamDialog;

    let mut app = blur_dialog_app();
    app.ui.view.extras = true;
    app.ui.view.show.edit_pins = true;
    assert!(blur_pins::pins_shown(&app));
    app.ui.view.show.edit_pins = false;
    assert!(!blur_pins::pins_shown(&app), "Edit Pins off hides the pins");

    // A pass over the open dialog with Edit Pins off draws and changes nothing.
    let ctx = app.ctx().clone();
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0));
    let before = app.framework.dialogs.get::<HostedParamDialog>().map(|d| d.fields().clone());
    crate::testing::run_ui(&ctx, egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ui| blur_pins::overlay(&mut app, ui, rect));
    assert_eq!(app.framework.dialogs.get::<HostedParamDialog>().map(|d| d.fields().clone()), before);
}

/// Show Extras is a separate switch: with it off the pins stay (the gate the PR first used, `View::shows`, hid them).
#[test]
fn show_extras_off_does_not_hide_blur_pins() {
    let mut app = blur_dialog_app();
    app.ui.view.show.edit_pins = true;
    app.ui.view.extras = false;
    assert!(blur_pins::pins_shown(&app), "Show Extras off hid the pins, which only Edit Pins does");
    app.ui.view.extras = true;
    assert!(blur_pins::pins_shown(&app));
}

#[test]
fn turning_mesh_on_from_the_options_bar_leaves_show_extras_alone() {
    let mut app = paint_app();
    let ctx = app.ctx().clone();
    begin(&mut app, &ctx, "edit.puppetWarp").unwrap();
    control(&mut app, &json!({"showMesh": false})).unwrap();
    app.ui.view.extras = false;
    control(&mut app, &json!({"showMesh": true})).unwrap();
    assert!(app.ui.view.show.mesh);
    assert!(!app.ui.view.extras);
}
