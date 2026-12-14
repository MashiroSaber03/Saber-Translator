//! #18158: a lock click in the Layers panel with an artboard selected makes the Artboard tool current, as in the
//! reference application. Locking a normal layer, or a lock set by a command, keeps the tool.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// 1000 × 700 with Board1 holding layer A, and D, a loose layer; `board` picks which is selected. Move tool.
fn harness(board: bool) -> (H, u64) {
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 1000, "height": 700, "background": "white"})).unwrap();
        app
    });
    let app = h.state_mut();
    let b = app.run("layer.new.artboard", json!({"rect": [50, 50, 400, 400], "name": "Board1"})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.new.layer", json!({"name": "A"})).unwrap();
    let d = app.run("layer.new.layer", json!({"name": "D"})).unwrap()["layer"].as_u64().unwrap();
    let picked = if board { b } else { d };
    app.run("layer.select", json!({"layer": picked})).unwrap();
    app.ui.tool = Tool::Move;
    h.run_steps(6);
    (h, picked)
}

fn locked(h: &H, id: u64) -> bool {
    h.state().session.active().unwrap().doc.layer(photocraft_doc::LayerId(id)).unwrap().locks.all
}

#[test]
fn a_lock_click_on_a_selected_artboard_makes_the_artboard_tool_current() {
    let (mut h, board) = harness(true);
    assert!(h.state().session.active().unwrap().doc.layer(photocraft_doc::LayerId(board)).unwrap().artboard().is_some());
    h.get_by_label("Lock all").click();
    h.run_steps(3);
    assert!(locked(&h, board), "the board locks");
    assert_eq!(h.state().ui.tool, Tool::Artboard, "the Artboard tool is current");
}

#[test]
fn a_lock_click_on_a_normal_layer_keeps_the_tool() {
    let (mut h, layer) = harness(false);
    h.get_by_label("Lock all").click();
    h.run_steps(3);
    assert!(locked(&h, layer), "the layer locks");
    assert_eq!(h.state().ui.tool, Tool::Move);
}

#[test]
fn a_lock_set_by_a_command_keeps_the_tool() {
    let (mut h, board) = harness(true);
    h.state_mut().run("layer.setProps", json!({"layer": board, "locks": {"all": true}})).unwrap();
    h.run_steps(3);
    assert!(locked(&h, board), "the board locks");
    assert_eq!(h.state().ui.tool, Tool::Move);
}
