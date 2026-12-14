//! #12359: a canvas right-click menu belongs to the document it was opened on. When another
//! document becomes active it closes (`close_stale`), `ui.context.choose` refuses its rows with an error
//! and closes it, and neither document changes. With its document still active it works as before.

use serde_json::{Value, json};

use super::count_tests::{call, right_click};
use super::*;

/// Document A (64 × 48, a pixel layer "Ink" with a selection) and document B (the same, active
/// after it opens), then A active again, with `tool`.
fn two_documents(tool: Tool) -> (Box<PhotocraftApp>, egui::Context) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    for _ in 0..2 {
        app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
        app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
        app.run("edit.fill", json!({"color": "#dc1e1e"})).unwrap();
        app.run("select.rect", json!({"x": 8, "y": 8, "width": 20, "height": 16})).unwrap();
    }
    activate(&mut app, 0);
    app.sync_views();
    app.ui.tool = tool;
    let ctx = app.ctx().clone();
    (app, ctx)
}

fn activate(app: &mut PhotocraftApp, index: usize) {
    app.run("document.activate", json!({"document": index})).unwrap();
}

/// Each document's layer count and history length, by tab.
fn state(app: &PhotocraftApp) -> Vec<(usize, usize)> {
    app.session.documents().iter().map(|d| (d.doc.layers.len(), d.history.past_len())).collect()
}

fn choose(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str) -> Value {
    call(app, ctx, "ui.context.choose", json!({"id": id}))
}

#[test]
fn a_selection_row_chosen_after_a_document_switch_runs_nowhere() {
    let (mut app, ctx) = two_documents(Tool::RectMarquee);
    right_click(&mut app, 16.0, 16.0);
    assert!(app.ui.canvas_tool_menu.is_some(), "the menu opens on A");
    let before = state(&app);
    let rejected = call(&mut app, &ctx, "engine.execute", json!({"command": "document.activate", "params": {"document": 1, "ofset": 1}}));
    assert_eq!(rejected["ok"], false, "the mistaken switch is refused: {rejected}");
    assert!(rejected.to_string().contains("unknown parameter `ofset`"), "{rejected}");
    assert_eq!(app.session.active_index(), Some(0), "A remains active");
    assert!(app.ui.canvas_tool_menu.is_some(), "the menu stays open on A");
    // Document B becomes active over the control channel, as in the issue.
    let r = call(&mut app, &ctx, "engine.execute", json!({"command": "document.activate", "params": {"document": 1}}));
    assert_eq!(r["ok"], true, "{r}");
    let r = choose(&mut app, &ctx, "layer.new.layerViaCut");
    assert_eq!(r["ok"], false, "the row is refused: {r}");
    assert!(app.ui.canvas_tool_menu.is_none(), "and the menu closes");
    assert_eq!(state(&app), before, "neither document changed");
}

#[test]
fn a_layer_row_chosen_after_a_document_switch_runs_nowhere() {
    let (mut app, ctx) = two_documents(Tool::Count);
    right_click(&mut app, 40.0, 40.0);
    assert!(app.ui.canvas_tool_menu.is_some(), "the Count tool's layer menu opens on A");
    let menu = app.ui.canvas_tool_menu.clone().unwrap();
    assert!(entries(&app, &menu).iter().any(|e| e.is_item() && e.is_enabled()), "rows are enabled on A");
    let before = state(&app);
    activate(&mut app, 1);
    assert!(entries(&app, &menu).iter().all(|e| !e.is_enabled()), "on B every row lists greyed");
    let r = choose(&mut app, &ctx, "layer.delete");
    assert_eq!(r["ok"], false, "{r}");
    assert!(app.ui.canvas_tool_menu.is_none());
    assert_eq!(state(&app), before, "B's layer is still there, and A's");
}

#[test]
fn the_menu_closes_when_another_document_becomes_active() {
    let (mut app, _ctx) = two_documents(Tool::RectMarquee);
    right_click(&mut app, 16.0, 16.0);
    let menu = app.ui.canvas_tool_menu.clone().unwrap();
    assert!(menu.doc.is_some(), "the menu records its document");
    assert!(available(&app, &menu, "layer.new.layerViaCut"));
    activate(&mut app, 1);
    assert!(!available(&app, &menu, "layer.new.layerViaCut"), "no row is available on another document");
    assert!(!entry_enabled(&app, &menu, "layer.new.layerViaCut"), "and none lists as enabled");
    // Even when the switch reached the menu before `sync_views` did, the next frame closes it.
    app.ui.canvas_tool_menu = Some(menu);
    close_stale(&mut app);
    assert!(app.ui.canvas_tool_menu.is_none(), "the next frame closes it");
}

#[test]
fn the_menu_still_works_on_its_own_document() {
    let (mut app, ctx) = two_documents(Tool::RectMarquee);
    right_click(&mut app, 16.0, 16.0);
    let layers = app.session.active().unwrap().doc.layers.len();
    // Its document stays active: the recorded document matches, so the row runs. (A switch away
    // closes the menu for good, `sync_views`, even when the document comes back.)
    let r = choose(&mut app, &ctx, "layer.new.layerViaCut");
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(app.session.active().unwrap().doc.layers.len(), layers + 1, "Layer Via Cut ran on A");
}
