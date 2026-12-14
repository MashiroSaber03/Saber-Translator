//! The Info panel's hint line for the Polygonal Lasso (#18118).

use egui::{Event, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

const HINT: &str = if cfg!(target_os = "macos") {
    "Click to place the selection's points; Shift, Option and Command add options."
} else {
    "Click to place the selection's points; Shift, Alt and Ctrl add options."
};

/// The Info panel's line `label`, not the status node, which keeps the line's announcement for a moment after it
/// (craft-libs e272db5).
fn line<'h>(h: &'h Harness<'static, Box<PhotocraftApp>>, label: &'h str) -> Option<egui_kittest::Node<'h>> {
    h.query_all_by_label(label).find(|node| node.accesskit_node().role() != egui::accesskit::Role::Status)
}

fn info_harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160})).unwrap();
    crate::tool_memory::select(&mut app, tool);
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    app_harness(app)
}

#[test]
fn info_shows_the_polygonal_lasso_hint_while_the_tool_is_active() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::PolygonLasso);
    assert!(line(&h, HINT).is_some(), "the hint shows with the Polygonal Lasso active");

    // The line names the modifier keys, so holding one keeps it.
    for mods in [Modifiers::SHIFT, Modifiers::ALT, Modifiers::COMMAND] {
        h.event(Event::ModifiersChanged(mods));
        h.run_steps(4);
        assert!(line(&h, HINT).is_some(), "the hint stays while {mods:?} is held");
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));

    crate::tool_memory::select(h.state_mut(), Tool::Lasso);
    h.run_steps(4);
    assert!(line(&h, HINT).is_none(), "the other lassos do not show it");

    crate::tool_memory::select(h.state_mut(), Tool::PolygonLasso);
    h.run_steps(4);
    assert!(line(&h, HINT).is_some(), "it comes back with the tool");
}

#[test]
fn info_has_no_polygonal_lasso_hint_without_a_document() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness(Tool::PolygonLasso);
    h.state_mut().run("file.close", json!({"save": false})).unwrap();
    h.run_steps(4);
    assert!(line(&h, HINT).is_none());
}
