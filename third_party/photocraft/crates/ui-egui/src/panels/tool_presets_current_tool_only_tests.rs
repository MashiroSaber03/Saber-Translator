//! The Tool Presets panel filters a fresh profile and keeps a user's choice across restarts.

use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::{PresetsExt, tools::ToolPreset};
use serde_json::json;

use crate::input::shortcut_dispatch::tests::app_harness;
use crate::{PhotocraftApp, Services, Tool};

const FILTER: &str = "Current Tool Only";
const BRUSH: &str = "Filter fixture brush";
const CROP: &str = "Filter fixture crop";
const EMPTY: &str = "No tool presets are defined for the current tool.";

type H = Harness<'static, Box<PhotocraftApp>>;

fn open_panel(services: Services) -> Result<H, String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), services);
    app.run("file.new", json!({"width": 64, "height": 48}))?;
    app.ui.tool = Tool::Brush;
    app.session.presets_mut().tool_presets =
        [(BRUSH, "brush"), (CROP, "crop")].map(|(name, tool)| ToolPreset { name: name.into(), tool: tool.into(), options: json!({}) }).into();
    let mut h = app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.toolPresets", json!({"show": true}))?;
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.window", json!({"panel": "toolPresets", "native": false}))?;
    h.run_steps(6);
    Ok(h)
}

fn filter_state(h: &H) -> Option<Toggled> {
    h.get_by_role_and_label(Role::CheckBox, FILTER).accesskit_node().toggled()
}

#[test]
fn tool_presets_filter_a_fresh_profile_and_explain_an_empty_current_tool() -> Result<(), String> {
    let mut h = open_panel(Services::default())?;
    assert_eq!(filter_state(&h), Some(Toggled::True));
    assert!(h.query_by_label_contains(BRUSH).is_some());
    assert!(h.query_by_label_contains(CROP).is_none());
    assert!(h.query_by_label(EMPTY).is_none());

    h.state_mut().ui.tool = Tool::RectMarquee;
    h.run_steps(4);
    assert_eq!(filter_state(&h), Some(Toggled::True));
    assert!(h.query_by_label_contains(BRUSH).is_none());
    assert!(h.query_by_label_contains(CROP).is_none());
    assert!(h.query_by_label(EMPTY).is_some());
    Ok(())
}

#[test]
fn tool_presets_keep_the_unchecked_filter_after_a_restart() -> Result<(), String> {
    use std::sync::Arc;

    let files = Arc::new(craft::settings::testing::MemoryFiles::new());
    let dir = std::env::temp_dir().join("photocraft-tool-presets-current-tool-only");
    let launch = || {
        let options = photocraft_engine::prefs::store_options(Some(&dir)).files(files.clone());
        open_panel(Services { settings: Some(craft::settings::SettingsStore::open_with(options)), ..Default::default() })
    };
    let mut h = launch()?;
    h.get_by_role_and_label(Role::CheckBox, FILTER).click();
    h.run_steps(4);
    assert_eq!(filter_state(&h), Some(Toggled::False));
    assert!(h.query_by_label_contains(BRUSH).is_some());
    assert!(h.query_by_label_contains(CROP).is_some());

    crate::prefs_ui::save_preferences(h.state_mut())?;
    drop(h);

    let restarted = launch()?;
    assert_eq!(filter_state(&restarted), Some(Toggled::False));
    assert!(restarted.query_by_label_contains(BRUSH).is_some());
    assert!(restarted.query_by_label_contains(CROP).is_some());
    Ok(())
}
