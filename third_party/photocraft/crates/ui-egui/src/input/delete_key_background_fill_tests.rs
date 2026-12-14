//! #18438: Delete / Backspace with a selection on the Background opens Fill, not Clear.

use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog};
use craft::ui::runtime::memory::{SaveKey, set_saved_value};
use egui::{Key, Modifiers};
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::delete_key_command;
use crate::input::shortcut_dispatch::tests::{app_harness, tap};
use crate::state::Tool;

fn app_with_background_selection() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Layer 1"})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    let bg = app.session.active().unwrap().doc.background().unwrap().id;
    app.run("layer.select", json!({"layer": bg.0})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    app
}

#[test]
fn delete_on_background_with_a_selection_opens_fill() {
    let app = app_with_background_selection();
    assert_eq!(delete_key_command(&app, "edit.clear".into()), crate::fill_ui::COMMAND);
}

#[test]
fn delete_on_a_normal_layer_keeps_clear() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Layer 1"})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    assert_eq!(delete_key_command(&app, "edit.clear".into()), "edit.clear");
}

/// Indexed Color and Bitmap documents refuse Content-Aware, so Delete there keeps clearing the selection instead of
/// opening a Fill whose OK would fail.
#[test]
fn delete_on_an_indexed_or_bitmap_background_keeps_clear() {
    let mut app = app_with_background_selection();
    app.run("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    assert_eq!(delete_key_command(&app, "edit.clear".into()), "edit.clear");

    let mut app = app_with_background_selection();
    app.run("image.mode.grayscale", json!({})).unwrap();
    app.run("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    assert_eq!(delete_key_command(&app, "edit.clear".into()), "edit.clear");
}

#[test]
fn delete_key_command_passes_other_commands_through() {
    let app = app_with_background_selection();
    assert_eq!(delete_key_command(&app, "layer.delete".into()), "layer.delete");
}

/// The fields of the open Fill dialog.
fn fill_fields(app: &PhotocraftApp) -> DialogFields {
    let dialog = app.framework.dialogs.open_dialogs().into_iter().rev().find(|d| d.key.as_deref() == Some(crate::fill_ui::COMMAND)).expect("Fill is open");
    app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog.id).expect("a parameter dialog").fields().clone()
}

/// An earlier Fill remembered Pattern at 40 % Multiply, under the key the dialog remembers its values by
/// (`dialogs::params::memory_scope`).
fn remember_another_fill(app: &PhotocraftApp) {
    let mut saved = DialogFields::new();
    saved.set("contents", "pattern");
    saved.set("mode", "multiply");
    saved.set("opacity", 40.0);
    saved.set("preserveTransparency", true);
    set_saved_value::<Option<DialogFields>>(app.ctx(), &SaveKey::named(format!("photocraft.{}", crate::fill_ui::COMMAND)), Some(saved));
}

/// The Delete key opens Fill on Content-Aware, Color Adaptation on, Normal, 100 % and Preserve Transparency off, over
/// whatever an earlier Fill remembered.
#[test]
fn delete_opens_fill_on_content_aware_over_remembered_values() {
    let app = app_with_background_selection();
    remember_another_fill(&app);
    let mut h = app_harness(app);
    tap(&mut h, Key::Delete, Modifiers::NONE);
    let f = fill_fields(h.state());
    assert_eq!(f.text("contents"), Some("contentAware"));
    assert_eq!(f.bool("colorAdaptation"), Some(true));
    assert_eq!(f.text("mode"), Some("normal"));
    assert_eq!(f.number("opacity"), Some(100.0));
    assert_eq!(f.bool("preserveTransparency"), Some(false));
}

/// Edit › Fill keeps its own opening: the default Contents on the Background, and the remembered values once there are
/// some.
#[test]
fn edit_fill_on_the_background_keeps_its_opening_values() {
    let mut app = app_with_background_selection();
    crate::fill_ui::open(&mut app);
    assert_eq!(fill_fields(&app).text("contents"), Some("foreground"));

    let mut app = app_with_background_selection();
    remember_another_fill(&app);
    crate::fill_ui::open(&mut app);
    let f = fill_fields(&app);
    assert_eq!((f.text("contents"), f.number("opacity")), (Some("pattern"), Some(40.0)));
}

fn fill_is_open(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.open_dialogs().iter().any(|d| d.key.as_deref() == Some(crate::fill_ui::COMMAND))
}

fn history_len(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.entries().len()
}

/// Backspace is Delete's other key: it opens Fill the same way.
#[test]
fn backspace_on_background_with_a_selection_opens_fill() {
    let mut h = app_harness(app_with_background_selection());
    tap(&mut h, Key::Backspace, Modifiers::NONE);
    assert!(fill_is_open(h.state()));
    assert_eq!(fill_fields(h.state()).text("contents"), Some("contentAware"));
}

/// Cancelling the dialog the key opened changes nothing: no History step.
#[test]
fn escape_on_the_delete_fill_dialog_leaves_no_history_step() {
    let mut h = app_harness(app_with_background_selection());
    let before = history_len(h.state());
    tap(&mut h, Key::Delete, Modifiers::NONE);
    assert!(fill_is_open(h.state()));
    tap(&mut h, Key::Escape, Modifiers::NONE);
    assert!(!fill_is_open(h.state()), "Escape closed Fill");
    assert_eq!(history_len(h.state()), before);
}

/// Edit › Clear is not the key: it still clears at once, with no dialog.
#[test]
fn edit_clear_on_the_background_still_clears_without_fill() {
    let mut app = app_with_background_selection();
    let before = history_len(&app);
    app.run("edit.clear", json!({})).unwrap();
    assert!(!fill_is_open(&app));
    assert!(history_len(&app) > before, "Clear made a History step");
}

#[test]
fn custom_clear_shortcut_matches_menu_clear_on_a_background_selection() {
    let background_pixels = |app: &PhotocraftApp| {
        let doc = &app.session.active().unwrap().doc;
        doc.background().unwrap().surface().unwrap().read_region(doc.bounds())
    };
    let mut expected = app_with_background_selection();
    expected.run("tools.setColors", json!({ "background": "#00ff00" })).unwrap();
    let ctx = expected.ctx().clone();
    crate::menus::invoke(&mut expected, &ctx, "edit.clear", json!({})).unwrap();
    assert!(!fill_is_open(&expected));

    let mut app = app_with_background_selection();
    app.run("tools.setColors", json!({ "background": "#00ff00" })).unwrap();
    app.session.edit_prefs(|prefs| {
        prefs.shortcuts.insert("edit.clear".into(), "Shift+F9".into());
    });
    let mut h = app_harness(app);
    h.hover_at(h.state().last_canvas_rect.center());
    h.run_steps(2);
    let before = background_pixels(h.state());
    let expected_pixels = background_pixels(&expected);
    assert!(before != expected_pixels, "menu Clear changed the selected pixels");

    tap(&mut h, Key::F9, Modifiers::SHIFT);
    assert!(!fill_is_open(h.state()), "Clear must not open the Delete key's Fill dialog");
    assert!(background_pixels(h.state()) == expected_pixels, "the shortcut clears the same pixels as the menu");
    assert_eq!(h.state().session.active().unwrap().history.entries(), expected.session.active().unwrap().history.entries());
}

/// The path tools own Delete: it deletes the selected path or anchors, so a selection on the Background does not
/// open Fill under them.
#[test]
fn delete_under_a_path_tool_does_not_open_fill() {
    for tool in [Tool::Pen, Tool::PathSelection, Tool::DirectSelection] {
        let mut app = app_with_background_selection();
        app.ui.tool = tool;
        assert_eq!(delete_key_command(&app, "edit.clear".into()), "edit.clear", "{tool:?}");
        let mut h = app_harness(app);
        tap(&mut h, Key::Delete, Modifiers::NONE);
        assert!(!fill_is_open(h.state()), "{tool:?}");
    }
}

/// A path tool held with its letter from Brush is the active tool: Delete belongs to the path, so Fill stays closed.
#[test]
fn delete_under_a_held_path_tool_does_not_open_fill() {
    let mut app = app_with_background_selection();
    app.ui.tool = Tool::Pen;
    app.ui.spring = Some(crate::input::spring_tools::Spring {
        previous: Tool::Brush,
        tool: Tool::Pen,
        keys: vec!['P'],
        since: 0.0,
        up: None,
        used: false,
        released: false,
    });
    assert_eq!(delete_key_command(&app, "edit.clear".into()), "edit.clear");
}
