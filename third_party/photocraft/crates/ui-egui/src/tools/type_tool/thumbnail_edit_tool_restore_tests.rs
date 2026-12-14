//! Pointer and keyboard coverage for temporary Type edits started by a Layers thumbnail.

use craft::keymap::{Mods, Platform};
use craft::layers::ui::tree::LayerPart;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::layers_panel_nodes::{click, layer_id, name_point, thumb};
use crate::{PhotocraftApp, state::Tool};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;
const TEXT: &str = "Caption";
const OTHER: &str = "Other layer";

fn harness(start: Tool, orientation: &str) -> AppHarness {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 200, "height": 150})).unwrap();
    s.execute("type.create", json!({"name": TEXT, "text": "Test caption", "x": 25, "y": 60, "orientation": orientation})).unwrap();
    s.execute("layer.new.layer", json!({"name": OTHER})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default());
        app.run("prefs.set", json!({"path": "interface.language", "value": "en"})).unwrap();
        app.ui.tool = start;
        app
    });
    let ctx = h.ctx.clone();
    let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &request);
    h.run_steps(8);
    h
}

fn open_thumbnail_edit(h: &mut AppHarness, edit_tool: Tool) {
    let at = thumb(h, TEXT, LayerPart::Pixels).center();
    h.hover_at(at);
    h.run_steps(1);
    for pressed in [true, false, true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    h.run_steps(2);
    let app = h.state();
    assert_eq!(app.ui.tool, edit_tool);
    let edit = app.ui.text_edit.as_ref().expect("double-click starts the edit");
    assert_eq!(edit.layer, layer_id(app, TEXT).0);
    assert_eq!((edit.anchor, edit.caret), (0, "Test caption".len()));
}

#[derive(Clone, Copy, Debug)]
enum Exit {
    Escape,
    CommitButton,
    CommandEnter,
    CancelButton,
    AnotherLayer,
}

#[test]
fn thumbnail_text_edit_restores_move_and_brush_on_all_normal_exits() {
    for start in [Tool::Move, Tool::Brush] {
        for exit in [Exit::Escape, Exit::CommitButton, Exit::CommandEnter, Exit::CancelButton, Exit::AnotherLayer] {
            let mut h = harness(start, "horizontal");
            open_thumbnail_edit(&mut h, Tool::Type);
            match exit {
                Exit::Escape => {
                    h.key_press(Key::Escape);
                }
                Exit::CommitButton => {
                    h.get_by_role_and_label(Role::Button, "Commit any current edits").click();
                }
                Exit::CommandEnter => {
                    h.key_press_modifiers(Mods { cmd: true, ..Mods::NONE }.to_egui(Platform::current()), Key::Enter);
                }
                Exit::CancelButton => {
                    h.get_by_role_and_label(Role::Button, "Cancel any current edits").click();
                }
                Exit::AnotherLayer => {
                    let at = name_point(&h, OTHER);
                    click(&mut h, at, Modifiers::NONE);
                }
            }
            h.run_steps(4);
            assert!(h.state().ui.text_edit.is_none(), "{start:?} via {exit:?}");
            assert_eq!(h.state().ui.tool, start, "{exit:?} restores {start:?}");
            assert_eq!(h.state().ui.text_edit_return_tool, None);
            if matches!(exit, Exit::AnotherLayer) {
                assert_eq!(h.state().session.active().unwrap().active_layer, Some(layer_id(h.state(), OTHER)));
            }
        }
    }
}

#[test]
fn thumbnail_text_edit_keeps_type_or_temporarily_switches_to_vertical_type() {
    for (start, orientation, during) in [(Tool::Type, "horizontal", Tool::Type), (Tool::Brush, "vertical", Tool::VerticalType)] {
        let mut h = harness(start, orientation);
        open_thumbnail_edit(&mut h, during);
        h.key_press(Key::Escape);
        h.run_steps(4);
        assert!(h.state().ui.text_edit.is_none());
        assert_eq!(h.state().ui.tool, start);
    }
}
