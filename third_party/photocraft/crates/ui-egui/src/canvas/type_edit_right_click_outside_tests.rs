//! A first plain right-click off a live Type edit commits. Later clicks use the normal canvas menu.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::canvas::ContextSource;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::{Modifiers, ViewportId};
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use super::{ContextPopup, MenuKind, context_popup};
use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

const ON_IMAGE: [f64; 2] = [310.0, 226.0];
const PASTEBOARD: [f64; 2] = [-10.0, 130.0];
const PARAGRAPH_BLANK: [f64; 2] = [154.0, 185.0];

fn editing_app(paragraph: bool) -> (Box<PhotocraftApp>, LayerId, usize) {
    editing_from_tool(paragraph, Tool::Move)
}

fn editing_from_tool(paragraph: bool, previous_tool: Tool) -> (Box<PhotocraftApp>, LayerId, usize) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 280, "background": "white"})).unwrap();
    let params = if paragraph {
        json!({"text": "Hello wrold", "size": 22, "box": [0, 0, 166, 132]})
    } else {
        json!({"text": "Hello wrold", "size": 22, "x": 36, "y": 78})
    };
    let layer = LayerId(app.run("type.create", params).unwrap()["layer"].as_u64().unwrap());
    if paragraph {
        app.run("type.edit", json!({"layer": layer.0, "transform": [1.0, 0.18, -0.24, 1.0, 116.0, 94.0]})).unwrap();
    }
    let history = app.session.active().unwrap().history.past_len();
    app.ui.tool = previous_tool;
    let ctx = app.ctx().clone();
    crate::type_tool::edit_active(&mut app, &ctx).unwrap();
    testing::shown(&mut app);
    (app, layer, history)
}

fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the window host did not deliver the test input");
}

fn type_suffix(app: &mut PhotocraftApp) {
    testing::key(app, egui::Key::End, Modifiers::NONE);
    let host = WindowHost::of(app.ctx());
    host.inject_text(ViewportId::ROOT, "X");
    settle(app, &host);
}

fn text(app: &PhotocraftApp, layer: LayerId) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(layer).unwrap().content else { panic!("the edit remains a type layer") };
    &text.text
}

fn assert_committed(app: &PhotocraftApp, layer: LayerId, history: usize) -> &str {
    assert!(app.ui.text_edit.is_none(), "the Type editing session ended");
    assert_eq!(text(app, layer), "Hello wroldX");
    let history_after = &app.session.active().unwrap().history;
    assert_eq!(history_after.past_len(), history + 1, "the session adds one undo step");
    history_after.undo_label().expect("the Type commit has an Undo label")
}

#[test]
fn a_plain_outside_right_click_commits_like_left_click_before_the_normal_menu() {
    // Entering the editor from another tool returns to that tool on commit, so its menu is the next one.
    for (previous_tool, paragraph, outside) in [(Tool::Type, false, ON_IMAGE), (Tool::Type, true, PASTEBOARD), (Tool::Move, false, ON_IMAGE)] {
        let (mut left, left_layer, left_history) = editing_from_tool(paragraph, previous_tool);
        type_suffix(&mut left);
        testing::click(&mut left, outside, Modifiers::NONE);
        let left_label = assert_committed(&left, left_layer, left_history);
        assert_eq!(left.ui.tool, previous_tool);

        let (mut right, right_layer, right_history) = editing_from_tool(paragraph, previous_tool);
        type_suffix(&mut right);
        testing::secondary_click(&mut right, outside, Modifiers::NONE);
        assert_eq!(assert_committed(&right, right_layer, right_history), left_label);
        assert_eq!(right.ui.tool, previous_tool);
        assert!(right.ui.canvas_tool_menu.is_none(), "the commit consumes the click");

        testing::secondary_click(&mut right, outside, Modifiers::NONE);
        let menu = right.ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind);
        match previous_tool {
            Tool::Move => assert!(
                matches!(menu, Some(MenuKind::Layers { layers, isolate: false, .. }) if layers.iter().any(|(_, name)| name == "Background")),
                "the restored Move tool opens the layer menu at the background: {menu:?}"
            ),
            _ if paragraph => assert_eq!(menu, Some(&MenuKind::Pasteboard)),
            _ => assert_eq!(menu, Some(&MenuKind::Tool)),
        }
        assert_eq!(assert_committed(&right, right_layer, right_history), left_label);
        right.run("edit.undo", json!({})).unwrap();
        assert_eq!(text(&right, right_layer), "Hello wrold", "one Undo restores the original text");
    }
}

#[test]
fn a_plain_right_click_inside_the_transformed_paragraph_box_keeps_the_editor_open() {
    let (mut app, layer, history) = editing_app(true);
    // This point is inside the transformed box, well below its only line of text.
    testing::secondary_click(&mut app, PARAGRAPH_BLANK, Modifiers::NONE);
    assert!(matches!(app.ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind), Some(MenuKind::TypeEdit { .. })));
    assert_eq!(app.ui.text_edit.as_ref().map(|edit| edit.layer), Some(layer.0));
    assert_eq!(app.session.active().unwrap().history.past_len(), history);
}

#[test]
fn modified_right_clicks_and_keyboard_context_keep_the_live_edit() {
    for mods in [Modifiers::SHIFT, Modifiers::ALT, Modifiers::CTRL, Modifiers::COMMAND] {
        let (mut app, layer, history) = editing_app(false);
        // On macOS a bare Control key is distinct from the logical Command modifier.
        if mods == Modifiers::CTRL {
            testing::on_a_mac(&app);
        }
        if mods == Modifiers::COMMAND {
            // The full Type transform is drawn only while Command is held. A regular simulated
            // click releases the modifier and removes that menu's anchor before the assertion.
            let before_overlay = craft::ui::runtime::overlay::top(app.ctx());
            let at = testing::to_screen(&app, ON_IMAGE);
            let host = WindowHost::of(app.ctx());
            host.inject_click(ViewportId::ROOT, at, PointerButton::Secondary, 1, Mods { cmd: true, ..Mods::NONE }, true);
            settle(&mut app, &host);
            host.inject_release(ViewportId::ROOT, Some(at), Released::Button(PointerButton::Secondary));
            settle(&mut app, &host);
            assert!(craft::ui::runtime::pointer::mods(app.ctx()).cmd, "Command is still held while inspecting the popup");
            assert_eq!(app.ui.text_edit.as_ref().map(|edit| edit.layer), Some(layer.0));
            assert_eq!(app.session.active().unwrap().history.past_len(), history);
            assert!(app.ui.canvas_tool_menu.is_none(), "the app canvas menu does not replace the Type transform menu");
            let overlay = craft::ui::runtime::overlay::top(app.ctx());
            assert!(overlay.is_some() && overlay != before_overlay, "the Type transform opens its own context menu");
            host.inject_release(ViewportId::ROOT, None, Released::All);
            settle(&mut app, &host);
        } else {
            testing::secondary_click(&mut app, ON_IMAGE, mods);
            let menu = app.ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind);
            assert!(matches!(menu, Some(MenuKind::TypeEdit { .. })), "{mods:?}: {menu:?}");
        }
        assert_eq!(app.ui.text_edit.as_ref().map(|edit| edit.layer), Some(layer.0));
        assert_eq!(app.session.active().unwrap().history.past_len(), history);
    }

    let (mut app, layer, history) = editing_app(false);
    assert!(matches!(context_popup(&mut app, Tool::Type, Mods::NONE, ON_IMAGE, ContextSource::Key), Some(ContextPopup::Menu(MenuKind::TypeEdit { .. }))));
    assert_eq!(app.ui.text_edit.as_ref().map(|edit| edit.layer), Some(layer.0));
    assert_eq!(app.session.active().unwrap().history.past_len(), history);
}

#[test]
fn a_secondary_drag_on_the_background_does_not_commit() {
    let (mut app, layer, history) = editing_app(false);
    let from = testing::to_screen(&app, ON_IMAGE);
    let to = testing::to_screen(&app, [355.0, 245.0]);
    let host = WindowHost::of(app.ctx());
    host.inject_click(ViewportId::ROOT, from, PointerButton::Secondary, 1, Mods::NONE, true);
    settle(&mut app, &host);
    host.inject_move(ViewportId::ROOT, to, Mods::NONE, 0.0);
    settle(&mut app, &host);
    host.inject_release(ViewportId::ROOT, Some(to), Released::Button(PointerButton::Secondary));
    settle(&mut app, &host);
    assert!(matches!(app.ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind), Some(MenuKind::TypeEdit { .. })));
    assert_eq!(app.ui.text_edit.as_ref().map(|edit| edit.layer), Some(layer.0));
    assert_eq!(app.session.active().unwrap().history.past_len(), history);
}
