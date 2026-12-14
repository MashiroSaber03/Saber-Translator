//! #19813: the Window menu ticks a panel only while it is the active tab of its group. A panel behind another tab is
//! not ticked, choosing its entry brings it to the front, and a closed panel stays unticked. A column collapsed to
//! icons keeps ticking the panel whose flyout is open.

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

/// The app with a new document, in the default workspace.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.sync_views();
    app
}

fn invoke(app: &mut PhotocraftApp, id: &str, params: Value) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, params).unwrap_or_else(|e| panic!("{id}: {e}"));
}

/// Whether the Window menu ticks `panel`, as `ui.menu.list` reports it.
fn ticked(app: &mut PhotocraftApp, panel: &str) -> bool {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.list", json!({}));
    let Reply::Done(listed) = crate::control::handle(app, &ctx, &req) else { panic!("ui.menu.list: expected an immediate reply") };
    let id = format!("window.panel.{panel}");
    let items = listed["result"].as_array().unwrap();
    let item = items.iter().find(|it| it["path"] == json!(["Window"]) && it["id"] == id.as_str()).unwrap_or_else(|| panic!("{id} is in the Window menu"));
    item["checked"] == json!(true)
}

fn behind_another_tab(app: &PhotocraftApp, panel: &str) -> bool {
    crate::panel_docking::is_shown(app, panel) && !crate::panel_docking::is_front(app, panel)
}

#[test]
fn only_the_front_tab_of_a_group_is_ticked() {
    let mut a = app();
    for (front, behind) in [("color", ["swatches", "gradients"]), ("layers", ["channels", "paths"])] {
        assert!(crate::panel_docking::is_front(&a, front), "{front} fronts its group in the default workspace");
        assert!(ticked(&mut a, front), "{front} is ticked");
        for panel in behind {
            assert!(behind_another_tab(&a, panel), "{panel} sits behind {front} in the default workspace");
            assert!(!ticked(&mut a, panel), "{panel}, behind another tab, is not ticked");
        }
    }
}

#[test]
fn choosing_a_background_tab_brings_it_to_the_front_and_moves_the_tick() {
    let mut a = app();
    assert!(behind_another_tab(&a, "swatches"));
    invoke(&mut a, "window.panel.swatches", json!({}));
    assert!(crate::panel_docking::is_front(&a, "swatches"), "Swatches comes to the front");
    assert!(ticked(&mut a, "swatches"), "Swatches is ticked");
    assert!(behind_another_tab(&a, "color"));
    assert!(!ticked(&mut a, "color"), "Color, now behind Swatches, is not ticked");

    crate::panel_docking::show_panel(&mut a, "swatches", Some(false)).unwrap();
    assert!(!crate::panel_docking::is_shown(&a, "swatches"));
    assert!(!ticked(&mut a, "swatches"), "a closed panel is not ticked");
}

#[test]
fn measurement_log_notes_and_modifier_keys_follow_the_same_rule() {
    // Their Window rows are read by their own modules' checks, not the panel rows' one.
    let mut a = app();
    let panels = [crate::analysis::MEASUREMENT_LOG, crate::analysis::NOTES, "modifierKeys"];
    for panel in panels {
        crate::panel_docking::show_panel(&mut a, panel, Some(true)).unwrap();
    }
    for panel in &panels[1..] {
        invoke(&mut a, "window.panel.move", json!({"panel": panel, "anchor": panels[0]}));
    }
    let front: Vec<&str> = panels.iter().copied().filter(|panel| crate::panel_docking::is_front(&a, panel)).collect();
    assert_eq!(front.len(), 1, "the three share a group, one in front: {front:?}");
    for panel in panels {
        if panel == front[0] {
            assert!(ticked(&mut a, panel), "{panel} is ticked");
        } else {
            assert!(behind_another_tab(&a, panel), "{panel} sits behind {}", front[0]);
            assert!(!ticked(&mut a, panel), "{panel}, behind another tab, is not ticked");
        }
    }
}

#[test]
fn a_column_collapsed_to_icons_ticks_the_panel_whose_flyout_is_open() {
    let mut a = app();
    invoke(&mut a, "window.panel.iconic", json!({"panel": "color", "iconic": true}));
    assert!(a.ui.docking.layout().opens_in_flyout(&"color".to_owned()), "Color's column shows icons");
    assert!(!ticked(&mut a, "color"), "no flyout is open");
    invoke(&mut a, "window.panel.color", json!({}));
    assert_eq!(a.ui.flyout.as_deref(), Some("color"), "choosing Color opens its flyout");
    assert!(ticked(&mut a, "color"), "Color is ticked while its flyout is open");
}
