//! The real PhotoCraft dialog and engine preference command, exercised with built-in format names.

use egui::accesskit::Role;
use egui::{Key, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use photocraft_engine::prefs::SavedPrefsExt;
use serde_json::json;

use super::{COMMAND, SaveFormats};
use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn open(h: &mut AppHarness) {
    assert!(h.state().session.is_enabled(COMMAND));
    let ctx = h.state().ctx().clone();
    assert!(crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap()["dialog"].is_string());
    h.run_steps(4);
}

fn draft(h: &AppHarness) -> SaveFormats {
    let dialog = h
        .state()
        .framework
        .dialogs
        .open_dialogs()
        .into_iter()
        .find_map(|dialog| dialog.fields.filter(|fields| fields["__command"] == COMMAND))
        .expect("the format dialog is open");
    serde_json::from_value(json!({"enabled": dialog["enabled"], "disabled": dialog["disabled"]})).unwrap()
}

fn drag(h: &mut AppHarness, from: Pos2, to: Pos2) {
    h.hover_at(from);
    h.run_steps(2);
    h.drag_at(from);
    h.run_steps(2);
    for step in 1..=6 {
        h.hover_at(from + (to - from) * (step as f32 / 6.0));
        h.run_steps(2);
    }
    h.drop_at(to);
    h.run_steps(4);
}

fn button(h: &mut AppHarness, label: &str) {
    h.get_by_role_and_label(Role::Button, label).click();
    h.run_steps(4);
}

#[test]
fn save_format_orders_are_atomic_and_survive_reloading_preferences() {
    let mut session = Session::new();
    let defaults = SaveFormats::default();
    assert_eq!(session.execute(COMMAND, json!({})).unwrap(), json!(defaults));

    let mut customized = defaults.clone();
    customized.enabled.retain(|id| id != "bmp" && id != "gif");
    customized.disabled = vec!["gif".into(), "bmp".into()];
    customized.enabled.rotate_left(2);
    assert_eq!(session.execute(COMMAND, json!(customized)).unwrap(), json!(customized));

    for invalid in [
        json!({"enabled": ["psd"], "disabled": ["psb"]}),
        json!({"enabled": customized.enabled, "disabled": ["gif", "gif"]}),
        json!({"enabled": customized.enabled, "disabled": ["gif", "future"]}),
        json!({"enabled": customized.enabled}),
        json!({"list": true, "enabled": customized.enabled, "disabled": customized.disabled}),
    ] {
        assert!(session.execute(COMMAND, invalid).is_err());
        assert_eq!(session.execute(COMMAND, json!({"list": true})).unwrap(), json!(customized));
    }

    let mut next = Session::new();
    next.load_prefs_json(&session.prefs_to_json()).unwrap();
    assert_eq!(next.execute(COMMAND, json!({})).unwrap(), json!(customized));
    let mut older = session.prefs_value();
    older["saveFormats"] = json!({"enabled": ["gif", "psd", "future"], "disabled": ["jpg", "psb", "gif"]});
    next.load_prefs_json(&older.to_string()).unwrap();
    let recovered = &next.prefs().save_formats;
    assert_eq!(recovered.enabled[..2], ["gif", "psd"]);
    assert!(recovered.enabled.iter().any(|id| id == "psb"));
    assert_eq!(recovered.disabled, ["jpg"]);
    assert_eq!(recovered.enabled.len() + recovered.disabled.len(), defaults.enabled.len());
}

#[test]
fn save_format_dialog_reorders_both_lists_and_done_is_the_only_commit() {
    let mut h = app_harness(PhotocraftApp::new(Session::new(), crate::Services::default()));
    assert!(h.state().session.active().is_none(), "the command works with no document");
    let defaults = SaveFormats::default();
    open(&mut h);
    assert_eq!(draft(&h), defaults);
    let enabled = "Save Dialog File Format Options";
    let disabled = "Disabled File Formats";
    let right = h.get_by_role_and_label(Role::List, disabled).rect();
    assert!(right.is_positive(), "the accessible empty list has a drop area");
    let psd = h.get_by_label("PSD Document").rect();
    drag(&mut h, psd.center(), right.center());
    assert_eq!(draft(&h), defaults, "the layered format cannot move to the disabled list");

    let bmp = h.get_by_label("BMP").rect();
    drag(&mut h, bmp.center(), egui::pos2(psd.center().x, psd.bottom() - 2.0));
    assert_eq!(&draft(&h).enabled[..2], ["bmp", "psd"], "even the lower half of a row inserts before it");
    let bmp_at_top = h.get_by_label("BMP").rect();
    drag(&mut h, bmp_at_top.center(), right.center());
    assert_eq!(draft(&h).disabled, ["bmp"], "an empty disabled list accepts the first row");
    let gif = h.get_by_label("GIF").rect();
    let disabled_bmp = h.get_by_role_and_label(Role::List, disabled).get_by_label("BMP").rect();
    drag(&mut h, gif.center(), disabled_bmp.center());
    assert_eq!(draft(&h).disabled, ["gif", "bmp"]);
    assert_eq!(h.state().session.prefs().save_formats, defaults, "moving rows edits only the open draft");

    button(&mut h, "Done");
    assert_eq!(h.state().session.prefs().save_formats.disabled, ["gif", "bmp"]);
    open(&mut h);
    assert_eq!(draft(&h).disabled, ["gif", "bmp"]);
    button(&mut h, "Restore Defaults");
    assert_eq!(draft(&h), defaults);
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::List, enabled).is_none());
    assert_eq!(h.state().session.prefs().save_formats.disabled, ["gif", "bmp"], "Escape discards Restore Defaults");
}

#[test]
fn keyboard_buttons_move_a_selected_format_and_clear_keeps_both_required_formats() {
    let mut h = app_harness(PhotocraftApp::new(Session::new(), crate::Services::default()));
    open(&mut h);
    let saved = h.state().session.prefs().save_formats.clone();
    h.get_by_label("BMP").click();
    h.run_steps(3);
    h.get_by_role_and_label(Role::Button, "Disable Format").focus();
    h.run_steps(2);
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert_eq!(draft(&h).disabled, ["bmp"], "the focused button accepts keyboard activation");
    let list = h.get_by_role_and_label(Role::List, "Disabled File Formats");
    let bmp = list.get_by_label("BMP");
    assert!(list.is_focused() || bmp.is_focused(), "focus moves to the list that now contains the format");

    button(&mut h, "Clear Formats");
    let clear = draft(&h);
    assert_eq!(clear.enabled, ["psd", "psb"]);
    assert!(clear.disabled.iter().eq(saved.enabled.iter().filter(|id| !matches!(id.as_str(), "psd" | "psb"))));
    let from = h.get_by_role_and_label(Role::List, "Disabled File Formats").get_by_label("GIF").rect();
    let to = h.get_by_role_and_label(Role::List, "Save Dialog File Format Options").rect();
    drag(&mut h, from.center(), to.center());
    assert_eq!(draft(&h).enabled, ["psd", "psb", "gif"], "blank space below the enabled rows appends");
    button(&mut h, "Cancel");
    assert_eq!(h.state().session.prefs().save_formats, saved);
}
