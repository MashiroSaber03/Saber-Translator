//! The Info panel's hint line while the foreground or background Color Picker is open (#19717).

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::{PhotocraftApp, Services};

const HINT: &str = "Click image to choose new color";

/// Whether the docked Info panel shows the picker hint, as the accessibility tree reads it.
fn shows_hint(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    let info = h.get_by_role_and_label(Role::TabPanel, "Info");
    info.query_by_label_contains(HINT).is_some()
}

/// Opening either tool colour's picker shows the hint in the open Info panel; closing it, with no command run, takes
/// the hint away again.
#[test]
fn info_panel_hints_a_click_on_the_image_while_a_tool_color_picker_is_open() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    for which in ["foreground", "background"] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
        app.run("file.new", json!({"width": 64, "height": 48, "background": "white"})).unwrap();
        app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
        panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
        let mut h = app_harness(app);
        assert!(!shows_hint(&h), "{which}: no hint before the picker opens");

        // The Color panel's and the toolbar's chips open the picker without running a command.
        let id = crate::color_picker_ui::open(h.state_mut(), which);
        h.run_steps(4);
        assert!(shows_hint(&h), "{which}: the hint shows while the picker is open");

        let ctx = h.state().ctx().clone();
        assert!(h.state_mut().framework.dialogs.cancel_by_id(&ctx, id));
        h.run_steps(4);
        assert!(!shows_hint(&h), "{which}: the hint goes when the picker closes");
    }
}

/// With the system colour dialog chosen, the picker stands aside for it and never samples the image, so the panel shows
/// no hint; when the system dialog cannot open and the app's own picker shows instead, the hint shows (#19868).
#[test]
fn info_panel_hints_only_while_the_open_picker_samples_the_image() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 48, "background": "white"})).unwrap();
    app.run("prefs.set", json!({"values": {"general.colorPicker": "system"}})).unwrap();
    app.system_picks.fake = Some(Vec::new());
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    let mut h = app_harness(app);

    crate::color_picker_ui::open(h.state_mut(), "foreground");
    h.run_steps(4);
    assert!(!shows_hint(&h), "the system dialog takes no click on the image");

    let (_, sender) = h.state().system_picks.fake.as_ref().and_then(|fake| fake.last()).expect("the system dialog opened");
    sender.send(Err("no system dialog".into())).expect("the app waits for the answer");
    h.run_steps(4);
    assert!(shows_hint(&h), "the app's own picker that stands in samples the image");
}
