//! Double-clicking the Rotate View icon in the Hand slot runs Reset View (#18744).

use super::*;
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

/// Use 60 Hz frames so two clicks fall inside the double-click interval.
fn harness(documents: usize) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_step_dt(1.0 / 60.0).with_size(egui::vec2(1200.0, 1100.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("prefs.set", json!({"values": {"general.animatedZoom": false}})).expect("disable zoom animation");
        // Home hides the toolbar, so the empty-document case uses the workspace.
        app.session.edit_prefs(|prefs| prefs.general.auto_show_home_screen = false);
        for _ in 0..documents {
            app.run("file.new", json!({"width": 3000, "height": 2000})).expect("new document");
        }
        app.ui.tool = Tool::RotateView;
        app.ui.remember_group_tool(Tool::RotateView);
        app
    });
    h.run_steps(4);
    h
}

/// The shown tool's rail button, excluding the options-bar button and the flyout corner.
fn slot(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> egui::Pos2 {
    h.query_all_by_label(label).rfind(|node| node.rect().width() >= 16.0).expect("the toolbar shows the tool").rect().center()
}

fn click(h: &mut Harness<'static, Box<PhotocraftApp>>, at: egui::Pos2) {
    h.event(egui::Event::PointerMoved(at));
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
}

#[test]
fn double_click_on_the_rotate_view_slot_resets_only_the_active_angle() {
    let mut h = harness(2);
    h.state_mut().ui.views[0].rotation = -23.0;
    let active = &mut h.state_mut().ui.views[1];
    active.rotation = 37.0;
    active.zoom = 0.75;
    active.center = [1400.0, 900.0];
    h.run_steps(4);
    let before = h.state().ui.views[1].clone();
    let other = h.state().ui.views[0].clone();
    let doc = h.state().session.active().expect("active document").doc.clone();
    let history = h.state().session.active().expect("active document").history.past_len();
    let at = slot(&h, "Rotate View Tool");
    click(&mut h, at);
    assert_eq!(h.state().ui.views[1].rotation, 37.0, "one click only selects Rotate View");
    click(&mut h, at);
    h.run_steps(4);
    let after = &h.state().ui.views[1];
    assert_eq!(after.rotation, 0.0, "the second click runs Reset View");
    assert_eq!((after.zoom, after.center), (before.zoom, before.center));
    assert_eq!(h.state().ui.views[0], other, "the other document keeps its view");
    assert_eq!(h.state().ui.tool, Tool::RotateView);
    let session = h.state().session.active().expect("active document");
    assert!(std::sync::Arc::ptr_eq(&session.doc, &doc));
    assert_eq!(session.history.past_len(), history);
}

#[test]
fn double_click_on_rotate_view_without_a_document_keeps_the_tool_selected() {
    let mut h = harness(0);
    let at = slot(&h, "Rotate View Tool");
    click(&mut h, at);
    click(&mut h, at);
    h.run_steps(4);
    assert_eq!(h.state().ui.tool, Tool::RotateView);
    assert!(h.state().ui.views.is_empty());
    assert!(h.state().session.active().is_none());
}

#[test]
fn hand_and_zoom_keep_their_double_click_actions() {
    for (tool, label) in [(Tool::Hand, "Hand Tool"), (Tool::Zoom, "Zoom Tool")] {
        let mut h = harness(1);
        h.state_mut().ui.tool = tool;
        h.state_mut().ui.remember_group_tool(tool);
        let view = &mut h.state_mut().ui.views[0];
        view.zoom = 0.75;
        view.center = [1400.0, 900.0];
        h.run_steps(4);
        let at = slot(&h, label);
        click(&mut h, at);
        click(&mut h, at);
        h.run_steps(4);
        let view = &h.state().ui.views[0];
        if tool == Tool::Hand {
            assert!(view.zoom > 0.0 && view.zoom < 0.75, "Hand fits the large document on screen");
            let [dx, dy] = [view.center[0] - 1500.0, view.center[1] - 1000.0];
            assert!(dx > 0.0 && (dx - dy).abs() < 1e-3, "centred clear of the scroll bars: {:?}", view.center);
        } else {
            assert_eq!(view.zoom, 1.0, "Zoom shows actual pixels");
        }
    }
}
