//! Alt with the Brush (its temporary Eyedropper) shows a short hint in the Info panel (#17730).

use egui::accesskit::Role;
use egui::{Event, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

const PICK: &str = "Click to choose a new foreground color";

fn harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160})).unwrap();
    app.ui.tool = tool;
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    app_harness(app)
}

fn shows_pick(h: &mut Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) -> bool {
    h.event(Event::ModifiersChanged(mods));
    h.run_steps(4);
    h.query_by_role_and_label(Role::Label, PICK).is_some()
}

#[test]
fn info_brush_alt_shows_the_temporary_eyedropper_hint() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness(Tool::Brush);
    assert!(!shows_pick(&mut h, Modifiers::NONE));
    assert!(shows_pick(&mut h, Modifiers::ALT));
    assert!(!shows_pick(&mut h, Modifiers::NONE), "releasing Alt takes the hint away again");
}

#[test]
fn info_other_painting_tools_with_alt_keep_no_hint() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    for tool in [Tool::Pencil, Tool::PaintBucket] {
        let mut h = harness(tool);
        assert!(!shows_pick(&mut h, Modifiers::ALT), "{tool:?} with Alt is not measured and keeps today's behaviour");
    }
}
