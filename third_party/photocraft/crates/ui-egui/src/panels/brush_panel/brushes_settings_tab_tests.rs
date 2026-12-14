//! Brush Settings and Brushes share one tab group in the default workspace, and the button right of the Brushes
//! panel's Size field switches to Brush Settings (#17659).

use craft::behavior::dock::{Action, DockPlacement};
use craft::draw::ui::brush_presets::BrushPick;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::panel_docking::{self, is_front, is_shown, probe, show_panel};

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), Default::default())
}

fn invoke(app: &mut PhotocraftApp, id: &str, params: serde_json::Value) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, params).unwrap();
}

#[test]
fn default_workspace_puts_brush_settings_with_brushes() {
    let mut app = app();
    // Brushes starts as an icon in the Essentials column: shown, not front until its flyout opens.
    assert!(is_shown(&app, "brushes"), "Brushes starts in the default workspace");
    assert!(!is_shown(&app, "brushSettings"), "Brush Settings starts closed");

    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    assert_eq!(probe::group_of(&app, "brushes"), vec!["brushes".to_owned(), "brushSettings".to_owned()], "they share one tab group");
    assert!(is_front(&app, "brushSettings") && !is_front(&app, "brushes"), "opening Settings brings it to the front");
}

#[test]
fn window_menu_brings_the_matching_tab_forward() {
    let mut app = app();
    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    assert!(is_front(&app, "brushSettings"));

    invoke(&mut app, "window.panel.brushes", json!({}));
    assert!(is_front(&app, "brushes") && !is_front(&app, "brushSettings"), "Window › Brushes brings Brushes forward");

    invoke(&mut app, "window.panel.brushSettings", json!({}));
    assert!(is_front(&app, "brushSettings") && !is_front(&app, "brushes"), "Window › Brush Settings brings Settings forward");
}

#[test]
fn open_settings_pick_switches_to_brush_settings() {
    let mut app = app();
    invoke(&mut app, "window.panel.brushes", json!({}));
    assert!(is_front(&app, "brushes"));

    super::run_picks(&mut app, vec![BrushPick::OpenSettings], &[]);
    assert!(is_shown(&app, "brushSettings") && is_front(&app, "brushSettings"), "OpenSettings opens Brush Settings in front");
    assert_eq!(probe::group_of(&app, "brushes"), vec!["brushes".to_owned(), "brushSettings".to_owned()]);

    invoke(&mut app, "window.panel.brushes", json!({}));
    assert!(is_front(&app, "brushes"));
    super::run_picks(&mut app, vec![BrushPick::OpenSettings], &[]);
    assert!(is_front(&app, "brushSettings") && !is_front(&app, "brushes"), "OpenSettings switches the shared group to Settings");
}

#[test]
fn a_custom_layout_keeps_the_panels_apart() {
    let mut app = app();
    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    panel_docking::apply(&mut app, vec![Action::move_beside("brushSettings".to_owned(), "layers".to_owned(), DockPlacement::tab(None))]).unwrap();
    assert!(probe::group_of(&app, "layers").contains(&"brushSettings".to_owned()), "Settings can leave the Brushes group");
    assert!(!probe::group_of(&app, "brushes").contains(&"brushSettings".to_owned()));
    assert!(is_shown(&app, "brushes"));
}

/// The button right of the Brushes panel's Size field switches the shared group to Brush Settings. The click runs in
/// the dock pass, as on screen: Brushes is an icon of the Essentials column, so Brush Settings must take its flyout.
#[test]
fn the_button_right_of_size_switches_to_brush_settings() {
    use crate::app::framework::BuildApp;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    let mut app = app();
    invoke(&mut app, "window.panel.brushes", json!({}));
    assert_eq!(app.ui.flyout.as_deref(), Some("brushes"), "Brushes opens in its flyout");
    assert!(!is_shown(&app, "brushSettings"));
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 60.0).build_app(
        |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            crate::panel_docking::show(app, ui, false);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let size = h.query_all(egui_kittest::kittest::by().label("Size")).next().expect("the Size field").rect();
    let button = h.get_by_label("Brush Settings…");
    assert!(button.rect().min.x >= size.max.x - 1.0, "the button is right of Size: {size:?} / {:?}", button.rect());
    button.click();
    h.run_steps(4);
    let app = h.state();
    assert_eq!(probe::group_of(app, "brushes"), vec!["brushes".to_owned(), "brushSettings".to_owned()], "in the Brushes group");
    assert_eq!(app.ui.flyout.as_deref(), Some("brushSettings"), "the flyout switches to Brush Settings");
    assert!(is_front(app, "brushSettings") && !is_front(app, "brushes"), "Brush Settings is in front");
}

/// F5 on Brush Settings in its flyout closes the panel; a locked workspace refuses the close, so the toggle then closes
/// only the flyout and keeps the panel in the Brushes group.
#[test]
fn f5_under_a_locked_workspace_closes_only_the_flyout() {
    let mut app = app();
    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    assert_eq!(app.ui.flyout.as_deref(), Some("brushSettings"), "Brush Settings opens in the icon column's flyout");

    app.workspaces.set.locked = true;
    invoke(&mut app, "window.panel.brushSettings", json!({}));
    assert_eq!(app.ui.flyout, None, "the flyout closes");
    assert!(is_shown(&app, "brushSettings"), "the locked workspace keeps the panel");

    app.workspaces.set.locked = false;
    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    invoke(&mut app, "window.panel.brushSettings", json!({}));
    assert!(app.ui.flyout.is_none() && !is_shown(&app, "brushSettings"), "unlocked, F5 closes the panel");
}

/// A flyout id left over after the column expanded does not make F5 under a lock look like a flyout toggle: Brush
/// Settings is an expanded tab, so the refused close is reported and the panel stays shown.
#[test]
fn f5_under_a_lock_reports_the_refused_close_of_an_expanded_tab() {
    let mut app = app();
    show_panel(&mut app, "brushSettings", Some(true)).unwrap();
    invoke(&mut app, "window.panel.iconic", json!({"panel": "brushSettings", "iconic": false}));
    assert_eq!(app.ui.flyout.as_deref(), Some("brushSettings"), "the flyout id waits for the next dock pass");
    assert!(is_front(&app, "brushSettings"), "Brush Settings is the expanded column's front tab");

    app.workspaces.set.locked = true;
    let ctx = app.ctx().clone();
    let toggled = crate::menus::invoke(&mut app, &ctx, "window.panel.brushSettings", json!({}));
    assert!(toggled.is_err(), "the locked workspace refuses the close: {toggled:?}");
    assert!(is_front(&app, "brushSettings"), "Brush Settings still shows");
}

/// Docked in a short group, Brush Settings keeps its New, Reset and Update buttons inside the group's room: the pane
/// scrolls instead.
#[test]
fn a_short_group_keeps_the_brush_settings_buttons_in_view() {
    use crate::app::framework::BuildApp;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    const ROOM: f32 = 260.0;
    let app = app();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(560.0, ROOM)).build_app(
        |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            (crate::panels::registry::entry("brushSettings").expect("the Brush Settings panel").body)(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let room = h.ctx.content_rect();
    for label in ["Create new brush from these settings", "Reset the brush to the defaults", "Update the current brush with these settings"] {
        let button = h.get_by_label(label).rect();
        assert!(button.width() > 0.0 && button.max.y <= room.max.y + 1.0, "{label} shows in the {ROOM}-point room: {button:?} / {room:?}");
    }
}
