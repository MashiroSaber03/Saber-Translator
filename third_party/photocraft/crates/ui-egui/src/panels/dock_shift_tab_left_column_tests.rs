//! The Standard-mode shortcuts hide and restore the rendered dock without editing its layout.

use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::probe;
use crate::{PhotocraftApp, state::Tool, theme::AppTheme};

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("prefs.set", json!({"path": "interface.language", "value": "en"})).unwrap();
        app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
        app.ui.tool = Tool::Move;
        app
    });
    h.run_steps(4);
    h
}

fn press_tab(h: &mut Harness<'_, Box<PhotocraftApp>>, modifiers: Modifiers) {
    h.hover_at(h.state().last_canvas_rect.center());
    h.run_steps(2);
    h.key_press_modifiers(modifiers, Key::Tab);
    h.run_steps(4);
}

fn toolbar_shown(h: &Harness<'_, Box<PhotocraftApp>>) -> bool {
    // The front tool of the Lasso slot, which the Selection Brush leads.
    h.query_all_by_label("Selection Brush Tool").next().is_some()
}

#[test]
fn shift_tab_hides_the_toolbar_with_the_inboard_left_column_and_restores_both() {
    let mut h = harness();
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.move", json!({"panel": "layers", "anchor": "toolbar", "zone": "right"})).unwrap();
    h.run_steps(4);

    let layers = probe::group_rect(&h, "layers").expect("left panel column is drawn");
    let color = probe::group_rect(&h, "color").expect("right panel column is drawn");
    let canvas = h.state().last_canvas_rect;
    let zoom = h.state().current_zoom();
    assert!(layers.right() <= canvas.left() + 1.0 && color.left() >= canvas.right() - 1.0);
    assert!(toolbar_shown(&h));
    assert!(h.query_all_by_label("File").next().is_some());
    assert!(h.query_all_by_label("Show Transform Controls").next().is_some());

    press_tab(&mut h, Modifiers::SHIFT);
    assert!(!toolbar_shown(&h));
    assert!(probe::group_rect(&h, "layers").is_none() && probe::group_rect(&h, "color").is_none());
    assert!(h.query_all_by_label("File").next().is_some());
    assert!(h.query_all_by_label("Show Transform Controls").next().is_some());
    let expanded = h.state().last_canvas_rect;
    assert!(expanded.left() < canvas.left() && expanded.right() > canvas.right());
    assert_eq!(h.state().current_zoom(), zoom);

    press_tab(&mut h, Modifiers::SHIFT);
    assert!(toolbar_shown(&h));
    assert_eq!(probe::group_rect(&h, "layers"), Some(layers));
    assert_eq!(probe::group_rect(&h, "color"), Some(color));

    press_tab(&mut h, Modifiers::NONE);
    assert!(!toolbar_shown(&h));
    assert!(probe::group_rect(&h, "layers").is_none() && probe::group_rect(&h, "color").is_none());
    assert!(h.query_all_by_label("File").next().is_some());
    assert!(h.query_all_by_label("Show Transform Controls").next().is_none());
    let tab_canvas = h.state().last_canvas_rect;
    assert_eq!((expanded.left(), expanded.right()), (tab_canvas.left(), tab_canvas.right()));
}

#[test]
fn shift_tab_keeps_the_toolbar_when_it_is_the_only_left_column() {
    let mut h = harness();
    assert!(toolbar_shown(&h) && probe::group_rect(&h, "layers").is_some());
    press_tab(&mut h, Modifiers::SHIFT);
    assert!(toolbar_shown(&h));
    assert!(probe::group_rect(&h, "layers").is_none());
}
