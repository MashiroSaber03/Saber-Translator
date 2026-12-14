//! #19555: The real Layers panel keeps its controls visible and inactive between documents.

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::click;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const CONTROLS: &[(Role, &str)] = &[
    (Role::ComboBox, "Filter type"),
    (Role::Button, "Filter for pixel layers"),
    (Role::Button, "Filter for adjustment layers"),
    (Role::Button, "Filter for type layers"),
    (Role::Button, "Filter for shape layers"),
    (Role::Button, "Filter for smart objects"),
    (Role::ComboBox, "Blend Mode"),
    (Role::SpinButton, "Opacity"),
    (Role::Button, "Lock transparent pixels"),
    (Role::Button, "Lock image pixels"),
    (Role::Button, "Lock position"),
    (Role::Button, "Prevent auto-nesting in and out of Artboards and Frames"),
    (Role::Button, "Lock all"),
    (Role::SpinButton, "Fill"),
    (Role::Button, "Delete layer"),
    (Role::Button, "Create a new layer"),
    (Role::Button, "Create a new group"),
    (Role::Button, "Create new fill or adjustment layer"),
    (Role::Button, "Add a mask"),
    (Role::Button, "Add a layer style"),
    (Role::Button, "Link layers"),
];

fn app() -> AppHarness {
    let mut session = Session::new();
    session.edit_prefs(|prefs| prefs.general.auto_show_home_screen = false);
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), session, Default::default())
    });
    let ctx = h.ctx.clone();
    let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &request);
    h.state_mut().ui.layers_settings.show_filters = true;
    h.run_steps(8);
    h
}

fn assert_empty_layers(h: &AppHarness) {
    assert!(h.state().session.documents().is_empty());
    let panel = h.get_by_role_and_label(Role::TabPanel, "Layers");
    let list = panel.get_by_role_and_label(Role::List, "Layers");
    assert!(list.query_all_by_role(Role::TreeItem).next().is_none(), "the list has no placeholder or stale layer rows");
    assert!(panel.query_by_label("No document").is_none());
    for &(role, name) in CONTROLS {
        assert!(panel.get_by_role_and_label(role, name).accesskit_node().is_disabled(), "{name} is disabled with no document");
    }
}

#[test]
fn the_layers_panel_keeps_its_disabled_controls_before_opening_and_after_closing_the_last_document() {
    let mut h = app();
    assert_empty_layers(&h);

    h.state_mut().run("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
    h.run_steps(6);
    let panel = h.get_by_role_and_label(Role::TabPanel, "Layers");
    assert!(panel.get_by_role_and_label(Role::List, "Layers").query_by_role_and_label(Role::TreeItem, "Layer 1").is_some());
    for (role, name) in [
        (Role::ComboBox, "Filter type"),
        (Role::ComboBox, "Blend Mode"),
        (Role::SpinButton, "Opacity"),
        (Role::Button, "Lock all"),
        (Role::SpinButton, "Fill"),
        (Role::Button, "Create a new layer"),
    ] {
        assert!(!panel.get_by_role_and_label(role, name).accesskit_node().is_disabled(), "{name} is enabled with an editable layer");
    }

    h.state_mut().run("file.close", json!({"document": 0})).unwrap();
    h.run_steps(6);
    assert_empty_layers(&h);
}

#[test]
fn clicking_disabled_layers_controls_leaves_the_empty_workspace_inactive() {
    let mut h = app();
    let filter = h.state().ui.layer_filter.clone();
    let menu_count = h.query_all_by_role(Role::Menu).count();
    let picker_count = h.query_all_by_role(Role::ListBox).count();
    for (role, name) in [
        (Role::ComboBox, "Filter type"),
        (Role::Button, "Filter for pixel layers"),
        (Role::Button, "Create a new layer"),
        (Role::Button, "Create a new group"),
        (Role::Button, "Create new fill or adjustment layer"),
        (Role::Button, "Add a layer style"),
    ] {
        let panel = h.get_by_role_and_label(Role::TabPanel, "Layers");
        let at = panel.get_by_role_and_label(role, name).rect().center();
        click(&mut h, at, Modifiers::NONE);
        assert!(!h.state().dialog_open(), "{name} did not open a dialog");
        assert_eq!(h.query_all_by_role(Role::Menu).count(), menu_count, "{name} did not open a menu");
        assert_eq!(h.query_all_by_role(Role::ListBox).count(), picker_count, "{name} did not open a picker");
        assert_eq!(h.state().ui.layer_filter, filter, "{name} left the filter alone");
    }
    for name in ["Create new fill or adjustment layer", "Add a layer style"] {
        let pos = h.get_by_role_and_label(Role::TabPanel, "Layers").get_by_role_and_label(Role::Button, name).rect().center();
        h.event(Event::PointerMoved(pos));
        h.step();
        for pressed in [true, false] {
            h.event(Event::PointerButton { pos, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
            h.step();
        }
        h.run_steps(3);
        assert_eq!(h.query_all_by_role(Role::Menu).count(), menu_count, "{name} did not open a menu on right-click");
    }
    assert_empty_layers(&h);
}
