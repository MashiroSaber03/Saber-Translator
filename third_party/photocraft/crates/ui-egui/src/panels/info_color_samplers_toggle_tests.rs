use craft::ui::menu::PanelRow;
use craft::ui::runtime::commands::{CommandRef, CommandState};
use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, PointerButton, Pos2, Shape};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::sampler_rows;
use crate::canvas::testing::to_screen;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::{panel_docking, region_versions, registry};
use crate::{PhotocraftApp, Services};

const MENU_LABEL: &str = "Color Samplers";
const POINT: [f64; 2] = [25.5, 18.5];
type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), Services::default())
}

fn add_document(app: &mut PhotocraftApp) {
    app.run("file.new", json!({"width": 64, "height": 48, "background": "white"})).unwrap();
}

fn add_sampler(app: &mut PhotocraftApp) {
    app.run("view.colorSamplers.add", json!({"x": POINT[0], "y": POINT[1]})).unwrap();
}

fn command(app: &PhotocraftApp) -> CommandRef {
    let info = registry::entry("info").unwrap();
    let rows = (info.rows)(app);
    let [PanelRow::Command(command)] = rows.as_slice() else { panic!("one Info command") };
    command.clone()
}

fn menu_state(app: &PhotocraftApp) -> CommandState {
    let info = registry::entry("info").unwrap();
    let command = command(app);
    (info.states)(app, info.id).iter().find(|(cmd, _)| cmd == &command).unwrap().1.clone()
}

fn fire(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    let command = command(app);
    assert!(registry::run_fired(app, &ctx, &command));
}

#[test]
fn color_samplers_toggle_is_session_wide_and_requires_points_in_the_active_document() {
    let mut app = app();
    let state = |enabled, checked| CommandState::new().enabled(enabled).checked(checked);
    assert_eq!(menu_state(&app), state(false, true));
    fire(&mut app);
    add_document(&mut app);
    assert_eq!(menu_state(&app), state(false, true));

    add_sampler(&mut app);
    assert_eq!(menu_state(&app), state(true, true));
    assert_eq!(sampler_rows(&mut app).len(), 1);
    let info_version = region_versions::panel(&app, "info");
    let canvas_version = region_versions::canvas(&app);
    let active = app.session.active().unwrap();
    let (revision, history) = (active.revision, active.history.past_len());
    fire(&mut app);
    assert_ne!(region_versions::panel(&app, "info"), info_version, "the Info body is invalidated");
    assert_ne!(region_versions::canvas(&app), canvas_version, "the canvas body is invalidated");
    let active = app.session.active().unwrap();
    assert_eq!((active.revision, active.history.past_len()), (revision, history));
    assert_eq!(menu_state(&app), state(true, false));
    assert!(sampler_rows(&mut app).is_empty());
    assert_eq!(crate::analysis::sampler_at(&app, POINT), Some(0), "the sampler tools can still find the stored point");

    add_document(&mut app);
    assert_eq!(menu_state(&app), state(false, true), "empty documents show the disabled item checked");
    fire(&mut app);
    add_sampler(&mut app);
    assert_eq!(menu_state(&app), state(true, false));
    assert!(sampler_rows(&mut app).is_empty());
    fire(&mut app);
    assert_eq!(sampler_rows(&mut app).len(), 1);
    assert!(app.session.set_active(0));
    assert_eq!(menu_state(&app), state(true, true));
    assert_eq!(sampler_rows(&mut app).len(), 1);
}

fn click(h: &mut AppHarness, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    h.run_steps(4);
}

fn open_menu(h: &mut AppHarness) {
    let info = h.get_by_role_and_label(Role::TabPanel, "Info");
    let at = info.get_by_role_and_label(Role::Button, "Panel Menu").rect().center();
    click(h, at);
}

fn sampler_mark(shape: &Shape, at: Pos2) -> bool {
    match shape {
        Shape::Circle(circle) => circle.center.distance(at) < 0.5 && circle.stroke.width > 0.0,
        Shape::Vec(shapes) => shapes.iter().any(|shape| sampler_mark(shape, at)),
        Shape::PaintChunk(shapes) => shapes.iter().any(|shape| sampler_mark(&shape.shape, at)),
        _ => false,
    }
}

fn shows_marker(h: &AppHarness) -> bool {
    // The engine stores the pixel centre, but the shared ColorSamplers collection uses the pixel index to paint.
    let at = to_screen(h.state(), POINT.map(f64::floor));
    h.output().shapes.iter().any(|clipped| clipped.clip_rect.contains(at) && sampler_mark(&clipped.shape, at))
}

#[test]
fn the_info_flyout_hides_and_restores_the_readout_and_canvas_marker_without_history() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut app = app();
    add_document(&mut app);
    add_sampler(&mut app);
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    let mut h = app_harness(app);

    assert!(shows_marker(&h));
    assert_eq!(sampler_rows(h.state_mut()).len(), 1);
    let stored = h.state_mut().run("view.colorSamplers.list", json!({})).unwrap();
    let active = h.state().session.active().unwrap();
    let (revision, history) = (active.revision, active.history.past_len());

    open_menu(&mut h);
    let row = h.get_by_role_and_label(Role::MenuItemCheckBox, MENU_LABEL);
    assert_eq!(row.accesskit_node().toggled(), Some(Toggled::True));
    assert!(!row.accesskit_node().is_disabled());
    let at = row.rect().center();
    click(&mut h, at);

    assert!(!shows_marker(&h));
    assert!(sampler_rows(h.state_mut()).is_empty());
    assert_eq!(h.state_mut().run("view.colorSamplers.list", json!({})).unwrap(), stored);
    let active = h.state().session.active().unwrap();
    assert_eq!((active.revision, active.history.past_len()), (revision, history));

    open_menu(&mut h);
    let row = h.get_by_role_and_label(Role::MenuItemCheckBox, MENU_LABEL);
    assert_eq!(row.accesskit_node().toggled(), Some(Toggled::False));
    let at = row.rect().center();
    click(&mut h, at);
    assert!(shows_marker(&h));
    assert_eq!(sampler_rows(h.state_mut()).len(), 1);

    h.state_mut().ui.view.extras = false;
    h.run_steps(4);
    assert!(!shows_marker(&h));
    assert_eq!(sampler_rows(h.state_mut()).len(), 1, "View > Extras only hides the canvas marker");
}
