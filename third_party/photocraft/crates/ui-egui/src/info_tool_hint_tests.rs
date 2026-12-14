//! The Info panel follows the Gradient tool and its temporary Move mode (#17534).

use craft::ui::runtime::frame::take_output;
use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

const GRADIENT: &str = "Drag to fill with a gradient.";
const MOVE: &str = "Drag to move the layer or selection.";
#[cfg(not(target_os = "macos"))]
const MOVE_MODIFIERS: &str = "Shift and Alt change the move options.";
#[cfg(target_os = "macos")]
const MOVE_MODIFIERS: &str = "Shift and Option change the move options.";

fn info_harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160})).unwrap();
    app.ui.tool = Tool::Gradient;
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    let mut h = app_harness(app);
    grow_info_group(&mut h);
    h
}

/// Drags the splitter under the Info group down. The Info group opens at its default height, which scrolls the hint
/// lines out of view and lays them out with no height, so a test that reads the lines' positions grows it first.
pub(super) fn grow_info_group(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    let info = h.get_by_role_and_label(Role::TabPanel, "Info").rect();
    let splitter = h
        .query_all_by_role_and_label(Role::Splitter, "Resize panels")
        .map(|node| node.rect())
        .find(|rect| rect.width() > rect.height() && rect.x_range().contains(info.center().x) && rect.y_range().contains(info.bottom()))
        .expect("a splitter under the Info group");
    let (from, to) = (splitter.center(), splitter.center() + vec2(0.0, 200.0));
    h.event(Event::PointerMoved(from));
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerMoved(to));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
    assert!(h.get_by_role_and_label(Role::TabPanel, "Info").rect().height() > info.height(), "the Info group grew");
}

fn count_announcements(h: &mut Harness<'_, Box<PhotocraftApp>>, expected: &str) -> usize {
    let mut count = 0;
    for _ in 0..4 {
        h.run_steps(1);
        // The app drains the previous frame's output before it takes more input.
        count += take_output(&h.ctx).announcements.iter().filter(|text| text.as_str() == expected).count();
    }
    count
}

#[test]
fn info_gradient_hint_tracks_modifiers_and_leaves_other_tools_alone() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness();
    // A floating Info panel tall enough for the readouts and both hint lines: a node out of the panel's view reports
    // only the part of it that shows.
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.float", json!({"panel": "info", "x": 400, "y": 120, "width": 320, "height": 520})).unwrap();
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some());

    for mods in [Modifiers::SHIFT, Modifiers::ALT] {
        h.event(Event::ModifiersChanged(mods));
        h.run_steps(4);
        assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_none());
        assert!(h.query_by_role_and_label(Role::Label, MOVE).is_none());
    }

    let command = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::default() };
    let announcement = format!("{MOVE} {MOVE_MODIFIERS}");
    h.event(Event::ModifiersChanged(command));
    let announced = count_announcements(&mut h, &announcement);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_none());
    let move_line = h.get_by_role_and_label(Role::Label, MOVE).rect();
    let options_line = h.get_by_role_and_label(Role::Label, MOVE_MODIFIERS).rect();
    assert!(move_line.top() < options_line.top());
    assert_eq!(announced, 1);
    assert_eq!(count_announcements(&mut h, &announcement), 0, "holding the modifier does not repeat the hint");

    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some());
    assert!(h.query_by_role_and_label(Role::Label, MOVE).is_none());

    h.state_mut().ui.tool = Tool::Brush;
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_none());
    assert!(h.query_by_role_and_label(Role::Label, MOVE).is_none());
}

#[test]
fn info_gradient_hint_survives_modes_a_live_drag_and_indexed_color() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = info_harness();
    let start = h.state().last_canvas_rect.center();
    let end = start + vec2(24.0, 0.0);
    let button = |pos, pressed| Event::PointerButton { pos, pressed, button: PointerButton::Primary, modifiers: Modifiers::NONE };
    h.input_mut().events.extend([Event::PointerMoved(start), button(start, true)]);
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerMoved(end));
    h.run_steps(2);
    assert!(h.state().canvas_tools.gradient.from.is_some(), "a live Gradient gesture reached the canvas");
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some());
    h.input_mut().events.push(button(end, false));
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some(), "the live handles leave the hint visible");

    h.state_mut().ui.tool_options.gradient_classic = true;
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some());

    h.state_mut().run("file.new", json!({"width": 240, "height": 160, "background": "white"})).unwrap();
    h.state_mut().run("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false})).unwrap();
    h.input_mut().events.push(Event::PointerMoved(egui::pos2(5.0, 5.0)));
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Label, GRADIENT).is_some());
}
