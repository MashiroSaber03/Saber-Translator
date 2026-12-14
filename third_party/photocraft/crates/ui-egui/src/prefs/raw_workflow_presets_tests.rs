//! #17777: RAW Defaults › Preset. New Workflow Preset… names the current workflow settings and chooses them; choosing a
//! preset fills the settings, and any change to them shows Custom again. Presets survive a restart, and saved settings
//! from before presets load with Custom and none.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::prefs::{RawColorSpace, RawDefaults, RawDepth, RawSharpen, RawSharpenAmount, SavedPrefsExt};
use serde_json::json;

use super::super::{apply_window, save_preferences, window_open};
use super::raw_workflow_presets::{choose, save, shown, untitled};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const PROMPT: &str = "New Workflow Preset";

/// Preferences open on RAW Defaults, on a store in memory.
fn window(files: &std::sync::Arc<craft::settings::testing::MemoryFiles>, setup: impl FnOnce(&mut PhotocraftApp) + 'static) -> H {
    let h = super::super::tests::prefs_harness(files, "rawDefaults", egui::vec2(1280.0, 800.0), setup);
    assert!(window_open(h.state()), "Preferences did not open");
    h
}

/// What the Preset select shows.
fn preset_shown(h: &H) -> String {
    h.get_by_role_and_label(Role::ComboBox, "Preset").accesskit_node().value().unwrap_or_default().to_string()
}

/// Picks `option` from the Preset select.
fn pick(h: &mut H, option: &str) {
    h.get_by_role_and_label(Role::ComboBox, "Preset").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::ListBoxOption, option).click();
    h.run_steps(4);
}

fn raw(h: &H) -> RawDefaults {
    h.state().session.prefs().raw_defaults.clone()
}

#[test]
fn new_workflow_preset_names_the_settings_and_chooses_them_across_a_restart() {
    let (_, files) = super::super::tests::app_with_store();
    let mut h = window(&files, |app| {
        app.session.execute("prefs.set", json!({"values": {"rawDefaults.resolution": 240, "rawDefaults.sharpenFor": "glossy"}})).unwrap();
    });
    assert_eq!(preset_shown(&h), "Custom");
    let preset = h.get_by_role_and_label(Role::ComboBox, "Preset").rect();
    assert!(preset.bottom() <= h.get_by_role_and_label(Role::ComboBox, "Color space").rect().top(), "Preset comes above the workflow settings");

    pick(&mut h, "New Workflow Preset…");
    assert!(h.query_by_role_and_label(Role::Dialog, PROMPT).is_some(), "the prompt is a dialog named New Workflow Preset");
    let name = h.get_by_role_and_label(Role::TextInput, "Name:");
    assert!(name.is_focused(), "focus starts in Name");
    assert_eq!(name.accesskit_node().value().as_deref(), Some("Untitled-1"));
    // The suggested name is selected: typing replaces it.
    h.event(egui::Event::Text("Print".into()));
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Dialog, PROMPT).is_none(), "Enter is OK");
    assert!(window_open(h.state()), "Enter in the prompt leaves Preferences open");
    assert_eq!(preset_shown(&h), "Print");

    apply_window(h.state_mut()).unwrap();
    let saved = raw(&h);
    assert_eq!(saved.workflow_preset, "Print");
    assert_eq!(saved.workflow_presets.len(), 1);
    assert_eq!((saved.workflow_presets[0].resolution, saved.workflow_presets[0].sharpen_for), (240, RawSharpen::Glossy));
    save_preferences(h.state_mut()).unwrap();

    let restarted = window(&files, |_| {});
    assert_eq!(raw(&restarted).workflow_presets, saved.workflow_presets);
    assert_eq!(preset_shown(&restarted), "Print");
}

#[test]
fn escape_and_cancel_keep_custom() {
    for escape in [true, false] {
        let (_, files) = super::super::tests::app_with_store();
        let mut h = window(&files, |_| {});
        pick(&mut h, "New Workflow Preset…");
        h.event(egui::Event::Text("Discard".into()));
        h.run_steps(2);
        if escape {
            h.key_press(egui::Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Dialog, PROMPT).get_by_label("Cancel").click();
        }
        h.run_steps(4);
        assert!(h.query_by_role_and_label(Role::Dialog, PROMPT).is_none(), "escape {escape}: the prompt closes");
        assert!(window_open(h.state()), "escape {escape}: Preferences stays open");
        assert!(h.get_by_role_and_label(Role::ComboBox, "Preset").is_focused(), "escape {escape}: focus goes back to Preset");
        assert_eq!(preset_shown(&h), "Custom");
        apply_window(h.state_mut()).unwrap();
        assert!(raw(&h).workflow_presets.is_empty(), "escape {escape}");
    }
}

#[test]
fn choosing_a_preset_fills_the_settings() {
    let (_, files) = super::super::tests::app_with_store();
    let mut h = window(&files, |app| {
        let preset = json!([{"name": "Web", "colorSpace": "srgb", "bitDepth": "8", "resolution": 72, "sharpenFor": "screen", "sharpenAmount": "low", "openAsSmartObject": true}]);
        app.session.execute("prefs.set", json!({"path": "rawDefaults.workflowPresets", "value": preset})).unwrap();
    });
    assert_eq!(preset_shown(&h), "Custom", "a saved preset is not chosen by itself");
    pick(&mut h, "Web");
    assert_eq!(preset_shown(&h), "Web");
    apply_window(h.state_mut()).unwrap();
    let raw = raw(&h);
    assert_eq!(
        (raw.color_space, raw.bit_depth, raw.resolution, raw.sharpen_for, raw.sharpen_amount, raw.open_as_smart_object),
        (RawColorSpace::Srgb, RawDepth::Eight, 72, RawSharpen::Screen, RawSharpenAmount::Low, true)
    );
    assert_eq!(raw.workflow_preset, "Web");
}

/// Each workflow setting, changed away from a chosen preset, shows Custom; settings outside the workflow do not.
#[test]
fn changing_any_workflow_setting_shows_custom() {
    let mut chosen = RawDefaults::default();
    save(&mut chosen, "Mine");
    assert_eq!(shown(&chosen).map(|p| p.name.as_str()), Some("Mine"));
    let edits: [fn(&mut RawDefaults); 6] = [
        |r| r.color_space = RawColorSpace::ProPhoto,
        |r| r.bit_depth = RawDepth::Eight,
        |r| r.resolution += 1,
        |r| r.sharpen_for = RawSharpen::Matte,
        |r| r.sharpen_amount = RawSharpenAmount::High,
        |r| r.open_as_smart_object = !r.open_as_smart_object,
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut raw = chosen.clone();
        edit(&mut raw);
        assert!(shown(&raw).is_none(), "edit {i} still shows the preset");
        assert!(choose(&mut raw, "Mine"));
        assert_eq!(shown(&raw).map(|p| p.name.as_str()), Some("Mine"), "edit {i}: choosing again restores it");
    }
    let mut unrelated = chosen.clone();
    unrelated.apply_auto_tone = !unrelated.apply_auto_tone;
    assert!(shown(&unrelated).is_some(), "Apply Auto Tone is not a workflow setting");
}

#[test]
fn the_suggested_name_skips_names_in_use() {
    let mut raw = RawDefaults::default();
    let first = untitled(&raw);
    save(&mut raw, &first);
    assert_ne!(untitled(&raw), first);
}

/// Settings saved before presets load with Custom and none; automation sets both with `prefs.set`.
#[test]
fn settings_without_presets_load_as_custom_and_prefs_set_reaches_them() {
    let mut s = photocraft_engine::Session::new();
    let saved = json!({"rawDefaults": {"colorSpace": "srgb", "resolution": 200}}).to_string();
    assert!(s.load_prefs_json(&saved).unwrap().is_empty());
    let raw = &s.prefs().raw_defaults;
    assert!(raw.workflow_presets.is_empty() && raw.workflow_preset.is_empty());
    assert_eq!(raw.resolution, 200, "the settings still load");

    let mut next = raw.clone();
    save(&mut next, "Saved");
    let values = json!({"rawDefaults.workflowPresets": next.workflow_presets, "rawDefaults.workflowPreset": "Saved"});
    s.execute("prefs.set", json!({ "values": values })).unwrap();
    assert_eq!(shown(&s.prefs().raw_defaults).map(|p| p.name.as_str()), Some("Saved"));
}

/// Preferences closed while the prompt is open, here by the dialog host as automation does, opens again without it.
#[test]
fn a_reopened_window_starts_without_the_prompt() {
    let (_, files) = super::super::tests::app_with_store();
    let mut h = window(&files, |_| {});
    pick(&mut h, "New Workflow Preset…");
    h.event(egui::Event::Text("Unfinished".into()));
    h.run_steps(2);
    let ctx = h.ctx.clone();
    assert!(h.state_mut().framework.dialogs.cancel_by_id(&ctx, craft::ui::dialog::dialog_id("photocraft.preferences")));
    h.run_steps(4);
    assert!(!window_open(h.state()));
    assert!(h.query_by_role_and_label(Role::Dialog, PROMPT).is_none(), "the prompt goes with the window");

    super::super::open_preferences(h.state_mut(), "rawDefaults");
    h.run_steps(4);
    assert!(window_open(h.state()));
    assert!(h.query_by_role_and_label(Role::Dialog, PROMPT).is_none(), "the reopened window has no prompt");
    assert_eq!(preset_shown(&h), "Custom");
}
