use egui::accesskit::Role;
use egui::{Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::{PresetsExt, tools::ToolPreset};
use serde_json::json;

use super::TOOL_PRESETS;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::{PhotocraftApp, Services, Tool};

fn hover(h: &mut Harness<'_, Box<PhotocraftApp>>, point: Pos2) -> Vec<String> {
    h.hover_at(point);
    h.run_steps(45);
    h.query_all_by_role(Role::Tooltip).filter_map(|node| node.accesskit_node().label()).collect()
}

#[test]
fn tool_preset_rows_show_the_full_name_wherever_the_row_is_hovered() {
    let short = "Soft Round 100 px";
    let long = "Long Tool Preset Name for Testing Elision and the Unchanged Accessible Brush Tool Name".repeat(4);
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.ui.tool = Tool::Brush;
    app.session.presets_mut().tool_presets =
        [short, long.as_str()].into_iter().map(|name| ToolPreset { name: name.to_owned(), tool: "brush".into(), options: json!({}) }).collect();
    let mut h = app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.toolPresets", json!({"show": true})).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.window", json!({"panel": "toolPresets", "native": false})).unwrap();
    h.run_steps(6);

    let short_label = format!("{short}, Brush Tool");
    let short_row = h.get_by_label(&short_label).rect();
    let long_row = h.get_by_label(&format!("{long}, Brush Tool")).rect();
    let y = short_row.center().y;
    let icon = pos2(short_row.left() + short_row.height() * 0.5, y);
    let label = pos2(short_row.left() + short_row.height() + 12.0, y);
    let trailing = pos2(short_row.right() - 8.0, y);
    let bottom = short_row.bottom().max(long_row.bottom());
    let footer = h.get_by_role_and_label(Role::CheckBox, "Current Tool Only").rect();
    assert!(footer.top() > bottom, "the list has space below its last row");
    let blank = pos2(long_row.center().x, (bottom + footer.top()) * 0.5);

    for point in [icon, label, trailing] {
        assert_eq!(hover(&mut h, point), [short], "full name at {point:?}");
    }
    assert_eq!(hover(&mut h, long_row.center()), [long.as_str()]);
    assert!(hover(&mut h, blank).is_empty());

    h.get_by_label(&short_label).click();
    h.run_steps(4);
    assert_eq!(h.state().ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some(short));
    assert!(hover(&mut h, blank).is_empty());
    assert_eq!(hover(&mut h, trailing), [short]);
    assert_eq!(h.get_by_label(&short_label).accesskit_node().label().as_deref(), Some(short_label.as_str()));
}
