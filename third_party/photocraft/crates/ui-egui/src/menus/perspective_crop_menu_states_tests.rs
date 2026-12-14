//! #18076 through the Perspective Crop canvas and the menu control channel.

use std::collections::BTreeMap;

use craft::keymap::CommandRef;
use craft::ui::docking::WorkspaceCommands;
use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::testing::{ToolEvent, tool_event};
use crate::control::{ControlRequest, Reply};
use crate::perspective_crop_ui;
use crate::state::Tool;

fn control(app: &mut PhotocraftApp, method: &str, params: Value) -> Result<Value, String> {
    let ctx = app.ctx().clone();
    let (request, _reply) = ControlRequest::new(method, params);
    match crate::control::handle(app, &ctx, &request) {
        Reply::Done(reply) if reply["ok"] == true => Ok(reply["result"].clone()),
        Reply::Done(reply) => Err(reply["error"].as_str().unwrap_or_default().to_owned()),
        _ => panic!("expected an immediate reply to {method}"),
    }
}

fn states(app: &mut PhotocraftApp) -> BTreeMap<String, bool> {
    control(app, "ui.menu.list", json!({}))
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| Some((row["id"].as_str()?.to_owned(), row["enabled"].as_bool()?)))
        .collect()
}

fn pointer(app: &mut PhotocraftApp, event: ToolEvent) {
    tool_event(app, event, Modifiers::NONE);
}

#[test]
fn a_complete_quad_gates_file_and_window_actions_until_cleared() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    for name in ["First", "Second"] {
        app.run("file.new", json!({"name": name, "width": 200, "height": 150})).unwrap();
    }
    app.sync_views();
    app.session.set_active(0);
    app.ui.tool = Tool::PerspectiveCrop;
    *app.ui.recent_files = vec!["recent.png".into()];
    let saved = crate::menus::workspace_ui::save(&mut app, "Example").unwrap();
    let saved_id = format!("window.workspace.{saved}");

    let idle = states(&mut app);
    let blocked = [
        "file.new",
        "file.open",
        "file.openRecent.0",
        "file.clearRecent",
        "file.closeAll",
        "file.closeOthers",
        "file.fileInfo",
        "window.document.1",
        "window.arrange.twoUpVertical",
        "window.workspace.essentials",
        &saved_id,
        "workspace.new",
        "workspace.delete",
        "workspace.lock",
        "window.panel.adjustments",
        "window.panel.contextualTaskBar",
    ];
    for id in blocked {
        assert!(idle[id], "{id} starts enabled");
    }

    pointer(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 });
    pointer(&mut app, ToolEvent::Up { x: 20.0, y: 20.0 });
    assert!(perspective_crop_ui::pending(&app) && perspective_crop_ui::quad(&app).is_none());
    assert_eq!(states(&mut app), idle, "one corner leaves the menus alone");
    perspective_crop_ui::cancel(&mut app);

    pointer(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 });
    pointer(&mut app, ToolEvent::Move { x: 120.0, y: 90.0, pressure: 1.0 });
    pointer(&mut app, ToolEvent::Up { x: 120.0, y: 90.0 });
    assert!(perspective_crop_ui::quad(&app).is_some());

    let drawing = states(&mut app);
    let (gate, rules) = crate::menus::menu_gate(&app);
    let rows = crate::menus::menu_rows(&app);
    for id in blocked {
        assert!(!drawing[id], "{id} is disabled with a completed quad");
        assert!(!crate::menus::row(&rows, id).unwrap().enabled, "{id} is disabled in the menu model");
        assert!(!gate.allows_under(&rules, &CommandRef::new(id)), "{id} is blocked by the native menu gate");
    }
    for cmd in [WorkspaceCommands::Reset, WorkspaceCommands::New, WorkspaceCommands::Delete, WorkspaceCommands::Lock] {
        assert!(!crate::menus::allows(&app, &cmd.into()), "{cmd:?} is blocked under its runtime command");
    }
    for (menu, enabled) in [("Edit", true), ("Window", false)] {
        let row = rows.iter().find(|row| row.command.id == "edit.keyboardShortcuts" && row.path[0] == menu).unwrap();
        assert_eq!(row.enabled, enabled, "Keyboard Shortcuts in {menu}");
    }
    assert!(crate::menus::allows(&app, &CommandRef::new("file.revealInFinder")), "the tab menu keeps Reveal in Finder");
    assert!(crate::menus::allows(&app, &CommandRef::new("file.export.presets.list")), "headless preset access is unchanged");
    for id in ["file.close", "file.save", "file.saveAs", "file.saveACopy", "file.exit", "window.document.0", "view.zoomIn", "edit.copy"] {
        assert_eq!(drawing[id], idle[id], "{id} keeps its ordinary availability");
    }
    assert!(control(&mut app, "ui.menu.invoke", json!({"id": "file.clearRecent"})).is_err());
    assert_eq!(app.ui.recent_files.len(), 1);
    assert!(control(&mut app, "ui.menu.invoke", json!({"id": "window.document.1"})).is_err());
    let ctx = app.ctx().clone();
    assert!(crate::menus::invoke(&mut app, &ctx, "window.document.1", json!({})).is_err());
    for id in ["window.nextDocument", "window.previousDocument"] {
        assert!(!crate::menus::allows(&app, &CommandRef::new(id)), "{id} is blocked by the shortcut gate");
        assert!(crate::menus::invoke(&mut app, &ctx, id, json!({})).is_err(), "{id} is blocked through direct invocation");
    }
    assert_eq!(app.session.active_index(), Some(0));
    assert!(perspective_crop_ui::quad(&app).is_some());

    perspective_crop_ui::cancel(&mut app);
    assert_eq!(states(&mut app), idle);
    control(&mut app, "ui.menu.invoke", json!({"id": "window.document.1"})).unwrap();
    assert_eq!(app.session.active_index(), Some(1));
}

#[test]
fn cycling_documents_remains_available_without_a_complete_quad() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    for name in ["First", "Second"] {
        app.run("file.new", json!({"name": name, "width": 200, "height": 150})).unwrap();
    }
    app.sync_views();
    app.session.set_active(0);
    app.ui.tool = Tool::PerspectiveCrop;
    pointer(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 });
    pointer(&mut app, ToolEvent::Up { x: 20.0, y: 20.0 });
    assert!(perspective_crop_ui::pending(&app) && perspective_crop_ui::quad(&app).is_none());

    let ctx = app.ctx().clone();
    for (id, active) in [("window.nextDocument", 1), ("window.previousDocument", 0)] {
        assert!(crate::menus::allows(&app, &CommandRef::new(id)));
        crate::menus::invoke(&mut app, &ctx, id, json!({})).unwrap();
        assert_eq!(app.session.active_index(), Some(active));
    }
}
