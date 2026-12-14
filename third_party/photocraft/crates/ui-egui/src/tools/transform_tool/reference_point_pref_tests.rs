//! The reference point's Tools preference, options bar, and saved form share one setting.

use std::path::Path;
use std::sync::Arc;

use craft::settings::SettingsFiles;
use craft::settings::testing::MemoryFiles;
use egui::accesskit::{Role, Toggled};
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::prefs::SavedPrefsExt;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::Tool;

const PREF: &str = "tools.showReferencePoint";
const PREF_LABEL: &str = "Show Reference Point when using Transform";
const BAR_LABEL: &str = "Show Reference Point";
const POINT_LABEL: &str = "Reference point";
const CONFIG: &str = "/memory/photocraft/config.toml";
type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness(files: &Arc<MemoryFiles>) -> AppHarness {
    let files = Arc::clone(files);
    // Leave room for the checkbox in the options bar's scrollable row.
    let mut h = Harness::builder().with_size(egui::vec2(2400.0, 1000.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::testing::services_over(&files));
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.run("shape.create", json!({"kind": "rect", "rect": [100, 100, 100, 80], "fill": "#ff0000"})).unwrap();
        app
    });
    h.run_steps(4);
    h
}

fn invoke(h: &mut AppHarness, id: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, id, json!({})).unwrap();
    h.run_steps(4);
}

fn pref(app: &PhotocraftApp) -> Option<Value> {
    app.session.prefs().get(PREF)
}

fn assert_checked(h: &AppHarness, label: &str, on: bool) {
    let state = if on { Toggled::True } else { Toggled::False };
    assert_eq!(h.get_by_role_and_label(Role::CheckBox, label).accesskit_node().toggled(), Some(state), "{label}");
}

fn assert_transform(h: &mut AppHarness, show: bool) {
    assert_checked(h, BAR_LABEL, show);
    assert_eq!(h.query_all_by_role_and_label(Role::Button, POINT_LABEL).next().is_some(), show, "the canvas reference point");
    let transform = &h.state().ui.transform.as_ref().expect("Free Transform is open").session;
    assert_eq!(transform.reference_point(), show, "the box's visibility");
    if show {
        assert_eq!(transform.pivot(), transform.rect().center(), "the reference point begins at the center");
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let ctx = h.ctx.clone();
        let (request, _receiver) = crate::control::ControlRequest::new("ui.inspect", json!({}));
        let crate::control::Reply::Done(reply) = crate::control::handle(h.state_mut(), &ctx, &request) else {
            panic!("ui.inspect returns immediately");
        };
        assert_eq!(reply["result"]["toolOptions"]["transform"]["showReferencePoint"], json!(show), "the control response agrees with the canvas");
    }
}

fn change_in_preferences(h: &mut AppHarness, before: bool) {
    invoke(h, "edit.preferences.tools");
    assert_checked(h, PREF_LABEL, before);
    h.get_by_role_and_label(Role::CheckBox, PREF_LABEL).focus();
    h.run_steps(2);
    h.key_press(Key::Space);
    h.run_steps(3);
    assert_checked(h, PREF_LABEL, !before);
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert_eq!(pref(h.state()), Some(json!(!before)));
}

fn cancel_transform(h: &mut AppHarness) {
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(h.state().ui.transform.is_none(), "Escape closes Free Transform");
}

#[test]
fn preference_and_options_bar_share_the_reference_point_across_restart() {
    let files = Arc::new(MemoryFiles::new());
    let mut h = harness(&files);
    // The preferences dialog previews the OS language on Auto. Its test selectors are English.
    h.state_mut().session.prefs.edit(|prefs| prefs.interface.language = "en".into());
    change_in_preferences(&mut h, false);
    invoke(&mut h, "edit.freeTransform");
    assert_transform(&mut h, true);
    cancel_transform(&mut h);

    change_in_preferences(&mut h, true);
    invoke(&mut h, "edit.freeTransform");
    assert_transform(&mut h, false);
    let checkbox = h.get_by_role_and_label(Role::CheckBox, BAR_LABEL).rect().center();
    // The framework's sweepable checkbox sees the press and release on separate frames.
    crate::layers_panel_nodes::click(&mut h, checkbox, Modifiers::NONE);
    assert_eq!(pref(h.state()), Some(json!(true)), "the options bar writes the preference");
    assert_transform(&mut h, true);
    cancel_transform(&mut h);

    invoke(&mut h, "edit.preferences.tools");
    assert_checked(&h, PREF_LABEL, true);
    h.key_press(Key::Escape);
    h.run_steps(4);
    crate::tool_memory::save_on_exit(h.state_mut()).unwrap();
    drop(h);

    let mut restarted = harness(&files);
    invoke(&mut restarted, "edit.freeTransform");
    assert_transform(&mut restarted, true);
}

fn assert_migrated(app: &PhotocraftApp, show: bool) {
    assert_eq!(pref(app), Some(json!(show)));
    assert!(app.ui.tool_options.transform.relative_position, "the other tool option survives");
    let options = &app.session.prefs().tool_options;
    assert!(options.get("transform_reference_point").is_none());
    assert!(options["transform"].get("showReferencePoint").is_none(), "visibility is stored only in Tools");
}

#[test]
fn old_reference_point_memory_loads_from_native_and_legacy_files() {
    for (toml, json, show) in [
        (
            "[toolOptions.transform]\nshowReferencePoint = true\nrelativePosition = true",
            json!({"toolOptions": {"transform": {"showReferencePoint": true, "relativePosition": true}}}),
            true,
        ),
        (
            "[toolOptions]\ntransform_reference_point = true\ntransform_relative_position = true",
            json!({"toolOptions": {"transform_reference_point": true, "transform_relative_position": true}}),
            true,
        ),
        (
            "[tools]\nshowReferencePoint = false\n[toolOptions.transform]\nshowReferencePoint = true\nrelativePosition = true",
            json!({"tools": {"showReferencePoint": false}, "toolOptions": {"transform": {"showReferencePoint": true, "relativePosition": true}}}),
            false,
        ),
        (
            "[toolOptions.transform]\nshowReferencePoint = \"bad\"\nrelativePosition = true",
            json!({"toolOptions": {"transform": {"showReferencePoint": "bad", "relativePosition": true}}}),
            false,
        ),
        (
            "[toolOptions]\ntransform_reference_point = true\n[toolOptions.transform]\nshowReferencePoint = \"bad\"\nrelativePosition = true",
            json!({"toolOptions": {"transform_reference_point": true, "transform": {"showReferencePoint": "bad", "relativePosition": true}}}),
            true,
        ),
    ] {
        let files = Arc::new(MemoryFiles::new());
        files.write(Path::new(CONFIG), &format!("schema_version = 1\n{toml}\n")).unwrap();
        let native = PhotocraftApp::new(photocraft_engine::Session::new(), crate::testing::services_over(&files));
        assert_migrated(&native, show);

        let mut session = photocraft_engine::Session::new();
        assert!(session.load_prefs_json(&json.to_string()).unwrap().is_empty());
        let legacy = PhotocraftApp::new(session, crate::Services::default());
        assert_migrated(&legacy, show);
    }
}

#[test]
fn move_preset_restores_its_reference_point_snapshot_after_reset_all_tools() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("prefs.set", json!({"path": PREF, "value": true})).unwrap();
    let params = crate::preset_panels::tool_presets::new_params(&app, Tool::Move);
    let saved = app.run("tool.presets.new", params).unwrap();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "tool.resetAll", json!({"confirmed": true})).unwrap();
    assert_eq!(pref(&app), Some(json!(false)));
    crate::preset_panels::select_tool_preset(&mut app, saved["name"].as_str().unwrap());
    assert_eq!(pref(&app), Some(json!(true)));
}
