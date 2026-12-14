//! Window › Gradients and the other registered panels' items that were greyed are enabled, and checked while their
//! panel shows (#17721).

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

/// The issue's six, then the other registered panels that were greyed for the same reason.
const PANELS: [&str; 10] =
    ["gradients", "patterns", "styles", "shapes", "toolPresets", "cloneSource", "glyphs", "characterStyles", "paragraphStyles", "timeline"];

fn app(doc: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    if doc {
        app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
        app.sync_views();
    }
    app
}

/// The Window menu's items as `ui.menu.list` reports them.
fn window_items(app: &mut PhotocraftApp) -> Vec<Value> {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.list", json!({}));
    let Reply::Done(listed) = crate::control::handle(app, &ctx, &req) else { panic!("ui.menu.list: expected an immediate reply") };
    listed["result"].as_array().unwrap().iter().filter(|it| it["path"] == json!(["Window"])).cloned().collect()
}

fn item(app: &mut PhotocraftApp, panel: &str) -> Value {
    let id = format!("window.panel.{panel}");
    window_items(app).into_iter().find(|it| it["id"] == id.as_str()).unwrap_or_else(|| panic!("{id} is in the Window menu"))
}

#[test]
fn panel_items_are_enabled_and_checked_while_their_panel_shows() {
    for doc in [false, true] {
        let mut a = app(doc);
        for panel in PANELS {
            let it = item(&mut a, panel);
            assert_eq!(it["enabled"], true, "{panel}, document {doc}: {it}");
            assert_eq!(it["checked"], crate::panel_docking::window_menu_checked(&a, panel), "{panel}, document {doc}: {it}");
        }
    }
}

#[test]
fn choosing_a_panel_item_shows_it_when_hidden_and_hides_it_when_shown() {
    let mut a = app(true);
    for panel in PANELS {
        let id = format!("window.panel.{panel}");
        crate::panel_docking::show_panel(&mut a, panel, Some(false)).unwrap();
        assert_eq!(item(&mut a, panel)["checked"], false, "{panel} starts hidden");
        let ctx = a.ctx().clone();
        crate::menus::invoke(&mut a, &ctx, &id, json!({})).unwrap();
        assert!(crate::panel_docking::is_front(&a, panel), "{panel} shows");
        assert_eq!(item(&mut a, panel)["checked"], true, "{panel}: checked while it shows");
        crate::menus::invoke(&mut a, &ctx, &id, json!({})).unwrap();
        assert!(!crate::panel_docking::is_shown(&a, panel), "{panel} hides");
        assert_eq!(item(&mut a, panel)["checked"], false, "{panel}: unchecked once hidden");
    }
}
