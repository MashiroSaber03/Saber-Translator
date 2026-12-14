use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _receiver) = ControlRequest::new(method, params);
    let reply = if let Reply::Done(reply) = handle(app, &ctx, &request) { reply } else { Value::Null };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

#[test]
fn selection_tools_remember_their_own_modes() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let mode = |app: &mut PhotocraftApp| call(app, "ui.inspect", json!({}))["selectionMode"].clone();
    call(&mut app, "ui.set", json!({"tool":"singleRowMarquee","selectionMode":3}));
    call(&mut app, "ui.set", json!({"tool":"rectMarquee"}));
    assert_eq!(mode(&mut app), 0, "an untouched Rectangular Marquee starts in New mode");
    call(&mut app, "ui.set", json!({"tool":"lasso","selectionMode":1}));
    call(&mut app, "ui.set", json!({"tool":"singleRowMarquee"}));
    assert_eq!(mode(&mut app), 3, "the Single Row Marquee keeps Intersect");
    call(&mut app, "engine.execute", json!({"command":"tool.reset"}));
    assert_eq!(mode(&mut app), 0, "Reset Tool restores New");
    call(&mut app, "ui.set", json!({"tool":"lasso"}));
    assert_eq!(mode(&mut app), 1, "Reset Tool does not reset the Lasso");
}

#[test]
fn automation_and_tool_memory_ignore_modes_for_tools_without_the_control() {
    use photocraft_engine::prefs::SavedPrefsExt;

    let mut session = photocraft_engine::Session::new();
    session.load_prefs_json(r#"{"toolOptions":{"selection_modes":{"brush":3,"quickSelection":3,"lasso":1}}}"#).unwrap();
    let mut app = PhotocraftApp::new(session, Default::default());
    crate::tool_memory::restore(&mut app);

    for tool in ["brush", "quickSelection"] {
        call(&mut app, "ui.set", json!({"tool":tool}));
        assert_eq!(call(&mut app, "ui.inspect", json!({}))["selectionMode"], 0, "{tool} ignores a saved mode");
        call(&mut app, "ui.set", json!({"selectionMode":3}));
        let state = call(&mut app, "ui.inspect", json!({}));
        assert_eq!(state["selectionMode"], 0, "{tool} ignores a requested mode");
        assert!(state["toolOptions"]["selection_modes"].get(tool).is_none(), "{tool} cannot keep a mode");
    }
    call(&mut app, "ui.set", json!({"tool":"lasso"}));
    assert_eq!(call(&mut app, "ui.inspect", json!({}))["selectionMode"], 1, "the Lasso still restores Add");
}

#[test]
fn the_bar_shows_each_tools_own_selection_operation() {
    use egui::accesskit::{Role, Toggled};
    use egui_kittest::kittest::{NodeT, Queryable};

    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.run("prefs.set", json!({"path":"interface.language","value":"en"})).unwrap();
        app.run("file.new", json!({"width":64,"height":64})).unwrap();
        app
    });
    h.run_steps(4);
    call(h.state_mut(), "ui.set", json!({"tool":"singleRowMarquee"}));
    h.run_steps(4);
    h.get_by_role_and_label(Role::RadioButton, "Intersect with selection").click();
    h.run_steps(4);
    call(h.state_mut(), "ui.set", json!({"tool":"rectMarquee"}));
    h.run_steps(4);
    assert_eq!(h.get_by_role_and_label(Role::RadioButton, "New selection").accesskit_node().toggled(), Some(Toggled::True));
    call(h.state_mut(), "ui.set", json!({"tool":"singleRowMarquee"}));
    h.run_steps(4);
    assert_eq!(h.get_by_role_and_label(Role::RadioButton, "Intersect with selection").accesskit_node().toggled(), Some(Toggled::True));
}

#[test]
fn selection_modes_survive_tool_memory_reload_and_reset_all_clears_them() {
    use photocraft_engine::prefs::SavedPrefsExt;

    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    call(&mut app, "ui.set", json!({"tool":"patch","selectionMode":2}));
    call(&mut app, "ui.set", json!({"tool":"lasso","selectionMode":1}));
    let ctx = app.ctx().clone();
    crate::tool_memory::persist(&mut app, &ctx);

    let mut session = photocraft_engine::Session::new();
    session.load_prefs_json(&app.session.prefs_to_json()).unwrap();
    let mut restored = PhotocraftApp::new(session, Default::default());
    crate::tool_memory::restore(&mut restored);
    assert_eq!(restored.ui.selection_mode(), 1, "the restored Lasso keeps Add");
    call(&mut restored, "ui.set", json!({"tool":"patch"}));
    assert_eq!(restored.ui.selection_mode(), 2, "an inactive tool's mode also survived");

    call(&mut restored, "engine.execute", json!({"command":"tool.resetAll","params":{"confirmed":true}}));
    assert_eq!(restored.ui.selection_mode(), 0);
    call(&mut restored, "ui.set", json!({"tool":"lasso"}));
    assert_eq!(restored.ui.selection_mode(), 0, "Reset All clears inactive tools too");
}
