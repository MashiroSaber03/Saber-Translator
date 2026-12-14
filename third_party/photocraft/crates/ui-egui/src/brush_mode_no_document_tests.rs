//! Brush and Pencil cannot select the transparency-only modes when the workspace has no document.
use craft::ui::patterns::blend_keys::BlendStep;
use egui::{accesskit::Role, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use photocraft_doc::BlendMode;
use serde_json::json;

use super::{Item, current, enabled};
use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::blend_keys::{fired, test_fired};
use crate::options_bar_mode_wheel_tests::wheel;
use crate::state::Tool;

fn empty(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app
}

#[test]
fn brush_and_pencil_disable_behind_and_clear_until_there_is_a_transparent_layer() {
    for tool in [Tool::Brush, Tool::Pencil] {
        let mut app = empty(tool);
        for item in [Item::Behind, Item::Clear] {
            assert!(!enabled(&app, item), "{tool:?} {item:?}");
        }
        assert!(enabled(&app, Item::Blend(BlendMode::Multiply)));

        let mut h = Harness::builder().with_size(vec2(1800.0, 900.0)).with_step_dt(1.0 / 60.0).build_app(|ui, app| crate::panels::options_bar(app, ui), app);
        h.run_steps(4);
        h.get_by_role_and_label(Role::ComboBox, "Mode").click();
        h.run_steps(3);
        for label in ["Behind", "Clear"] {
            assert!(h.get_by_label(label).accesskit_node().is_disabled(), "{tool:?} {label}");
        }
        assert!(!h.get_by_label("Multiply").accesskit_node().is_disabled());
        h.get_by_label("Clear").click();
        h.run_steps(3);
        assert_eq!(current(h.state(), tool), Some(Item::Blend(BlendMode::Normal)));

        app = empty(tool);
        app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
        assert!(!enabled(&app, Item::Behind) && !enabled(&app, Item::Clear));
        app.run("layer.new.layer", json!({})).unwrap();
        assert!(enabled(&app, Item::Behind) && enabled(&app, Item::Clear));
    }
}

#[test]
fn the_wheel_and_shift_shortcuts_skip_both_modes_without_a_document() {
    for tool in [Tool::Brush, Tool::Pencil] {
        let mut app = empty(tool);
        app.run("tools.setBrush", json!({"brush": {"mode": "Dissolve"}})).unwrap();

        let mut h = Harness::builder().with_size(vec2(1800.0, 900.0)).with_step_dt(1.0 / 60.0).build_app(|ui, app| crate::panels::options_bar(app, ui), app);
        h.run_steps(4);
        let at = h.get_by_role_and_label(Role::ComboBox, "Mode").rect().center();
        wheel(&mut h, at, -1.0);
        assert_eq!(current(h.state(), tool), Some(Item::Blend(BlendMode::Darken)));
        assert!(fired(h.state_mut(), &test_fired(BlendStep::Previous.into())));
        assert_eq!(current(h.state(), tool), Some(Item::Blend(BlendMode::Dissolve)));
        assert!(fired(h.state_mut(), &test_fired(BlendStep::Next.into())));
        assert_eq!(current(h.state(), tool), Some(Item::Blend(BlendMode::Darken)));
    }
}
