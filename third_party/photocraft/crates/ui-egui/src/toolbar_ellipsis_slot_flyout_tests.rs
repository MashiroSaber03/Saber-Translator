//! #17831: without Extra Tools the toolbar's "•••" cell is a flyout slot like the others. A press held past the slots'
//! flyout hold, or a right click, opens a flyout of the one "Edit Toolbar…" row, checked, to the right of the rail; the
//! row opens Customize Toolbar (#14616). The release that ends the hold, a release away from the flyout and Escape run
//! nothing, and the current tool stays. A plain click selects the Edit Toolbar pseudo-tool instead (#17833,
//! `toolbar_ellipsis_click_pseudo_tool_tests`).

use egui::accesskit::{Role, Toggled};
use egui::{Event, Key, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use crate::PhotocraftApp;
use crate::panels::toolbar::toolbar;
use crate::state::Tool;
use crate::theme;

const EDIT: &str = "Edit Toolbar…";
/// A rail one tool column wide, as the docked toolbar is.
const COLUMN: f32 = 48.0;
/// A rail as wide as the window, as the other toolbar tests draw it.
const WIDE: f32 = 400.0;
/// A pass's time step: a press and release in consecutive passes is a click, well under any flyout hold.
const STEP: f32 = 0.05;
/// Passes a held press runs: more than the hold that opens any tool slot's flyout.
const HELD_STEPS: usize = 16;

/// The toolbar of an app without Extra Tools whose current tool is Move, drawn `rail` wide at the left of a window
/// tall enough for every slot. The first pass installs the theme and fonts.
fn harness(rail: f32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.ui.tool = Tool::Move;
    let mut ready = false;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 1800.0)).with_step_dt(STEP).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            if !ready {
                egui_extras::install_image_loaders(ui.ctx());
                theme::install_fonts(ui.ctx());
                theme::apply(ui.ctx(), &theme::AppTheme::pro());
                ready = true;
                return;
            }
            ui.allocate_ui(vec2(rail, ui.available_height()), |ui| {
                ui.set_max_width(rail);
                toolbar(app, ui);
            });
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The "•••" cell: the rail button named Edit Toolbar, and its rect's right edge.
fn cell(h: &Harness<'static, Box<PhotocraftApp>>) -> (Pos2, f32) {
    let node = h.query_all_by_role(Role::Button).find(|n| n.accesskit_node().label().as_deref() == Some(EDIT));
    let rect = node.expect("the rail shows the Edit Toolbar cell").rect();
    (rect.center(), rect.max.x)
}

fn pointer(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, button: PointerButton, pressed: bool) {
    h.event(Event::PointerButton { pos: at, button, pressed, modifiers: Default::default() });
    h.run_steps(1);
}

/// A press on `at` held past the flyout hold, not yet released.
fn hold(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    pointer(h, at, PointerButton::Primary, true);
    h.run_steps(HELD_STEPS);
}

fn click(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, button: PointerButton) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    pointer(h, at, button, true);
    pointer(h, at, button, false);
    h.run_steps(4);
}

/// The open flyout's rows: their names, check states and rects' left edges.
fn rows(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<(String, Option<Toggled>, Pos2, f32)> {
    h.query_all_by_role(Role::MenuItem)
        .chain(h.query_all_by_role(Role::MenuItemCheckBox))
        .map(|row| (row.accesskit_node().label().unwrap_or_default(), row.accesskit_node().toggled(), row.rect().center(), row.rect().min.x))
        .collect()
}

/// Whether the Customize Toolbar dialog is open (the harness draws only the toolbar, the dialog host is not drawn).
fn customize_open(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.state().framework.dialogs.is_open::<crate::prefs_ui::CustomizeToolbarDialog>()
}

#[test]
fn a_hold_opens_one_checked_edit_toolbar_row_to_the_right() {
    let mut h = harness(COLUMN);
    let (at, right) = cell(&h);
    hold(&mut h, at);
    assert!(!rows(&h).is_empty(), "a held press opens the flyout");
    pointer(&mut h, at, PointerButton::Primary, false);
    h.run_steps(4);
    let open = rows(&h);
    assert_eq!(open.len(), 1, "it stays open after the release, with one row");
    let (name, check, _, left) = &open[0];
    assert_eq!(name, EDIT, "the row is Edit Toolbar…");
    assert_eq!(*check, Some(Toggled::True), "checked, though Move is current");
    assert!(*left >= right - 0.5, "the flyout opens to the right of the rail: row at {left}, cell ends at {right}");
    assert!(!customize_open(&h), "the release ending the hold opens no Customize Toolbar");
    assert_eq!(h.state().ui.tool, Tool::Move, "and the current tool stays");
}

#[test]
fn a_right_click_opens_the_flyout_and_its_row_opens_customize_toolbar() {
    let mut h = harness(WIDE);
    let (at, _) = cell(&h);
    click(&mut h, at, PointerButton::Secondary);
    let open = rows(&h);
    assert_eq!(open.iter().map(|row| row.0.as_str()).collect::<Vec<_>>(), [EDIT], "a right click opens the flyout at once");
    assert!(!customize_open(&h), "and opens no Customize Toolbar");

    click(&mut h, open[0].2, PointerButton::Primary);
    assert!(customize_open(&h), "the row opens Customize Toolbar (#14616)");
    assert!(rows(&h).is_empty(), "and closes the flyout");
    assert_eq!(h.state().ui.tool, Tool::Move, "the current tool stays");
}

#[test]
fn a_hold_drag_released_on_the_row_opens_customize_toolbar() {
    let mut h = harness(WIDE);
    let (at, _) = cell(&h);
    hold(&mut h, at);
    let row = rows(&h).first().map(|row| row.2).expect("the hold opens the flyout");
    h.event(Event::PointerMoved(row));
    h.run_steps(2);
    pointer(&mut h, row, PointerButton::Primary, false);
    h.run_steps(4);
    assert!(customize_open(&h), "releasing on the row opens Customize Toolbar");
    assert!(rows(&h).is_empty(), "and closes the flyout");
    assert_eq!(h.state().ui.tool, Tool::Move, "the current tool stays");
}

#[test]
fn a_release_away_or_escape_closes_the_flyout_and_runs_nothing() {
    let mut h = harness(WIDE);
    let (at, _) = cell(&h);
    hold(&mut h, at);
    assert!(!rows(&h).is_empty(), "the hold opens the flyout");
    let away = Pos2::new(390.0, 1700.0);
    h.event(Event::PointerMoved(away));
    h.run_steps(2);
    pointer(&mut h, away, PointerButton::Primary, false);
    h.run_steps(4);
    assert!(rows(&h).is_empty(), "releasing away from the flyout closes it");
    assert!(!customize_open(&h), "and opens no Customize Toolbar");

    click(&mut h, at, PointerButton::Secondary);
    assert!(!rows(&h).is_empty(), "a right click opens it again");
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(rows(&h).is_empty(), "Escape closes it");
    assert!(!customize_open(&h), "and opens no Customize Toolbar");
    assert_eq!(h.state().ui.tool, Tool::Move, "the current tool stays");
}
