use std::sync::Arc;

use egui::accesskit::Role;
use egui::{Key, Modifiers, Rect, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::input::shortcut_dispatch::tests::app_harness;
use crate::{PhotocraftApp, Services};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn invoke(h: &mut AppHarness, command: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap();
    h.run_steps(4);
}

fn open_transform() -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    for (command, params) in [
        ("file.new", json!({"width": 400, "height": 300})),
        ("layer.new.layer", json!({})),
        ("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 60})),
        ("edit.fill", json!({"color": "#ff0000"})),
        ("select.deselect", json!({})),
    ] {
        app.run(command, params).unwrap();
    }
    let mut h = app_harness(app);
    invoke(&mut h, "view.screenMode.standard");
    invoke(&mut h, "edit.freeTransform");
    assert!(task_bar_shown(&h), "the fixture shows the transform task bar");
    h
}

fn shift_tab(h: &mut AppHarness) {
    h.key_press_modifiers(Modifiers::SHIFT, Key::Tab);
    h.run_steps(6);
}

fn dock_shown(h: &AppHarness) -> bool {
    h.query_all_by_label_contains("Create a new layer").next().is_some()
}

fn task_bar_shown(h: &AppHarness) -> bool {
    let mut bars = h.query_all_by_role_and_label(Role::Group, "Contextual Task Bar");
    bars.any(|bar| bar.query_by_role_and_label(Role::Button, "Flip Horizontal").is_some())
}

fn tool_controls_shown(h: &AppHarness) -> bool {
    h.query_all_by_label("Options").next().is_some() && h.query_all_by_label_contains("Move Tool").next().is_some()
}

#[test]
fn shift_tab_hides_and_restores_the_transform_task_bar_without_editing() {
    let mut h = open_transform();
    assert!(dock_shown(&h) && tool_controls_shown(&h));
    let document = h.state().session.active().unwrap().doc.clone();
    let history = h.state().session.active().unwrap().history.past_len();
    let session = h.state().ui.transform.as_ref().unwrap().id;
    let view = &h.state().ui.views[0];
    let (zoom, center) = (view.zoom, view.center);

    for shown in [false, true, false] {
        shift_tab(&mut h);
        assert_eq!(dock_shown(&h), shown);
        assert_eq!(task_bar_shown(&h), shown);
        assert_eq!(super::shown_rect(h.state(), &h.ctx).is_some(), shown);
        assert!(tool_controls_shown(&h));
        assert_eq!(h.state().ui.transform.as_ref().map(|transform| transform.id), Some(session));
        let view = &h.state().ui.views[0];
        assert_eq!((view.zoom, view.center), (zoom, center));
        assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
    }

    h.key_press(Key::Escape);
    h.run_steps(6);
    assert!(h.state().ui.transform.is_none());
    assert!(!dock_shown(&h) && !task_bar_shown(&h));
    let active = h.state().session.active().unwrap();
    assert!(Arc::ptr_eq(&active.doc, &document));
    assert_eq!(active.history.past_len(), history);
}

#[test]
fn restoring_the_dock_respects_both_explicit_ways_to_hide_the_task_bar() {
    for hide_from_window_menu in [true, false] {
        let mut h = open_transform();
        if hide_from_window_menu {
            invoke(&mut h, "window.panel.contextualTaskBar");
        } else {
            let [x0, y0, x1, y1] = super::shown_rect(h.state(), &h.ctx).unwrap();
            let bar = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
            h.query_all_by_label("More options")
                .find(|node| bar.contains(node.rect().center()))
                .expect("the transform task bar has its own More options button")
                .click();
            h.run_steps(4);
            h.get_by_label("Hide bar").click();
            h.run_steps(4);
        }
        assert!(!h.state().ui.panels.context_task_bar);
        shift_tab(&mut h);
        assert!(!dock_shown(&h) && !task_bar_shown(&h));
        shift_tab(&mut h);
        assert!(dock_shown(&h) && !task_bar_shown(&h));
        assert!(h.state().ui.transform.is_some());
    }
}
