//! #19017: Tool Presets clears its highlight on external tool changes and keeps a preset's own tool switch.

use craft::keymap::Mods;
use egui::{Key, Modifiers};
use egui_kittest::kittest::Queryable;

use super::*;
use crate::shortcut_dispatch::tests::{app_harness, tap};

const BRUSH: &str = "Highlight test Brush";

fn app(current_tool_only: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.run("tool.presets.new", json!({"name": BRUSH, "tool": "brush", "options": {}})).unwrap();
    remember_current_tool_only(&mut app, current_tool_only);
    crate::tool_memory::select(&mut app, Tool::Brush);
    app
}

fn event(app: &mut PhotocraftApp, event: PresetEvent<PresetKey>) {
    let ctx = app.ctx().clone();
    apply(app, &ctx, TOOL_PRESETS, &[], &[], vec![event]);
}

fn pick(app: &mut PhotocraftApp) {
    event(app, PresetEvent::select(PresetKey::Item(BRUSH.into()), Mods::NONE));
    assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some(BRUSH));
}

#[test]
fn tool_commands_and_control_clear_selection_even_with_the_panel_closed() {
    for only in [false, true] {
        let mut app = app(only);
        pick(&mut app);
        app.ui.presets_ui.selected.insert("patterns".into(), "keep this panel".into());
        let ctx = app.ctx().clone();
        crate::menus::invoke(&mut app, &ctx, "tools.select.gradient", json!({})).unwrap();
        assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
        crate::menus::invoke(&mut app, &ctx, "tools.select.brush", json!({})).unwrap();
        assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id), "returning to Brush does not restore the highlight");
        assert_eq!(app.ui.presets_ui.selected.get("patterns").map(String::as_str), Some("keep this panel"));

        pick(&mut app);
        let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"tool": "eraser"}));
        let crate::control::Reply::Done(reply) = crate::control::handle(&mut app, &ctx, &request) else {
            panic!("ui.set must reply synchronously");
        };
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(app.ui.tool, Tool::Eraser);
        assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
    }
}

#[test]
fn toolbar_and_shortcuts_clear_the_highlight() {
    for only in [false, true] {
        let mut app = app(only);
        pick(&mut app);
        let mut h = app_harness(app);
        h.get_by_label("Gradient Tool").click();
        h.run_steps(6);
        assert_eq!(h.state().ui.tool, Tool::Gradient);
        assert!(!h.state().ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
        tap(&mut h, Key::B, Modifiers::NONE);
        assert_eq!(h.state().ui.tool, Tool::Brush);
        pick(h.state_mut());
        tap(&mut h, Key::G, Modifiers::NONE);
        assert_eq!(h.state().ui.tool, Tool::Gradient);
        assert!(!h.state().ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
    }
}

#[test]
fn a_clicked_preset_keeps_its_highlight_when_it_switches_tools() {
    for only in [false, true] {
        let mut app = app(only);
        crate::tool_memory::select(&mut app, Tool::Eraser);
        pick(&mut app);
        assert_eq!(app.ui.tool, Tool::Brush);
        crate::tool_memory::select(&mut app, Tool::Brush);
        assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some(BRUSH), "choosing the same tool keeps the highlight");
    }
}

#[test]
fn new_rename_and_delete_keep_their_selection_behavior() {
    for only in [false, true] {
        let mut app = app(only);
        event(&mut app, PresetEvent::Footer(PresetFooterEvent::New));
        let name = app.ui.presets_ui.selected.get(TOOL_PRESETS.id).unwrap().clone();
        crate::tool_memory::ended_by_tool(&mut app);
        assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id), Some(&name), "a new preset remains highlighted");
        event(&mut app, PresetEvent::rename(PresetKey::Item(name), "Renamed highlight test"));
        assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some("Renamed highlight test"));
        event(&mut app, PresetEvent::Delete(PresetKey::Item("Renamed highlight test".into())));
        let question = crate::dialogs::alerts::prompt_tagged::<PendingToolPresetDelete>(&app).expect("delete asks first");
        assert!(app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id), "the highlight stays while the question is open");
        let ctx = app.ctx().clone();
        crate::dialogs::confirm(&mut app, &ctx, question).unwrap();
        assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
    }
}

/// Flipping a pen is temporary, while an explicit choice during the override owns the tool.
#[test]
fn a_temporary_pen_eraser_keeps_the_preset_but_an_explicit_eraser_clears_it() {
    use crate::stylus::{PenSample, Stylus};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    for only in [false, true] {
        for platform in [false, true] {
            let mut app = app(only);
            pick(&mut app);
            let eraser = Arc::new(AtomicBool::new(false));
            if platform {
                let read = Arc::clone(&eraser);
                app.services.pen_end = Some(Box::new(move || Some(read.load(Ordering::Relaxed))));
            }
            let set_end = |app: &mut PhotocraftApp, flipped| {
                eraser.store(flipped, Ordering::Relaxed);
                if !platform {
                    app.stylus.feed.set(Some(PenSample { eraser: flipped, ..Default::default() }));
                }
            };
            set_end(&mut app, false);
            assert!(!Stylus::sync_eraser_tool(&mut app));
            for _ in 0..2 {
                set_end(&mut app, true);
                assert!(Stylus::sync_eraser_tool(&mut app));
                assert_eq!(app.ui.tool, Tool::Eraser);
                assert_eq!(crate::tool_memory::selected(&app), Tool::Brush);
                assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some(BRUSH));
                set_end(&mut app, false);
                assert!(Stylus::sync_eraser_tool(&mut app));
                assert_eq!(app.ui.tool, Tool::Brush);
                assert_eq!(app.ui.presets_ui.selected.get(TOOL_PRESETS.id).map(String::as_str), Some(BRUSH));
            }
            set_end(&mut app, true);
            assert!(Stylus::sync_eraser_tool(&mut app));
            crate::tool_memory::select(&mut app, Tool::Eraser);
            assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
            set_end(&mut app, false);
            assert!(!Stylus::sync_eraser_tool(&mut app));
            assert_eq!(app.ui.tool, Tool::Eraser, "an explicit selection is not undone by the pen tip");
            assert!(!app.ui.presets_ui.selected.contains_key(TOOL_PRESETS.id));
        }
    }
}
