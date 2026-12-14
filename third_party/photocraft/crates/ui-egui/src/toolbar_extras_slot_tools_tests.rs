//! #14620: the toolbar's "…" cell reaches the Extra Tools of Edit › Toolbar. While there are extra tools it is the
//! Extra Tools slot: it shows the edit icon until the current tool is an extra tool, then that tool, pressed; a click
//! or a right click selects the extra tool used last (the first when none was), and the right click also opens a
//! flyout of "Edit Toolbar…" and then every extra tool. Without extra tools it stays the Edit Toolbar button. The
//! button and the flyout's "Edit Toolbar…" row open Customize Toolbar, as Edit › Toolbar… does (#14616).

use egui::accesskit::{Role, Toggled};
use egui::{Event, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::toolbar::{extra_tools, toolbar};
use crate::state::Tool;
use crate::theme;

const EDIT: &str = "Edit Toolbar…";

/// The toolbar of an app whose Extra Tools are `extras` (one group each) and whose current tool is Brush, drawn in a
/// window tall enough for every slot. The first pass installs the theme and fonts.
fn harness(extras: &[&str]) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    if !extras.is_empty() {
        let groups: Vec<Vec<&str>> = extras.iter().map(|tool| vec![*tool]).collect();
        app.run("edit.toolbar", json!({ "extras": groups })).expect("edit.toolbar stores the extras");
    }
    app.ui.tool = Tool::Brush;
    let mut ready = false;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 1800.0)).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            if !ready {
                egui_extras::install_image_loaders(ui.ctx());
                theme::install_fonts(ui.ctx());
                theme::apply(ui.ctx(), &theme::AppTheme::pro());
                ready = true;
                return;
            }
            toolbar(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The rail button named `label`: the Extra Tools cell while it shows the edit icon (or a tool only that cell holds).
fn button(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> (Pos2, Option<Toggled>) {
    let node = h.query_all_by_role(Role::Button).find(|n| n.accesskit_node().label().as_deref() == Some(label));
    let node = node.unwrap_or_else(|| panic!("a rail button is named {label}"));
    (node.rect().center(), node.accesskit_node().toggled())
}

fn press(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, button: PointerButton) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button, pressed, modifiers: Default::default() });
        h.run_steps(1);
    }
    h.run_steps(4);
}

/// Whether the Customize Toolbar dialog is open (the harness draws only the toolbar, the dialog host is not drawn).
fn customize_open(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.state().framework.dialogs.is_open::<crate::prefs_ui::CustomizeToolbarDialog>()
}

/// The open flyout's rows, top to bottom: their names and centres.
fn rows(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<(String, Pos2)> {
    let mut rows: Vec<(String, Pos2)> = h
        .query_all_by_role(Role::MenuItem)
        .chain(h.query_all_by_role(Role::MenuItemCheckBox))
        .map(|row| (row.accesskit_node().label().unwrap_or_default(), row.rect().center()))
        .collect();
    rows.sort_by(|a, b| a.1.y.total_cmp(&b.1.y));
    rows
}

fn row(h: &Harness<'static, Box<PhotocraftApp>>, name: &str) -> Pos2 {
    rows(h).into_iter().find(|(row, _)| row == name).map(|(_, at)| at).unwrap_or_else(|| panic!("the flyout lists {name}"))
}

#[test]
fn the_cell_shows_the_current_extra_tool_pressed() {
    let mut h = harness(&["Frame", "Count"]);
    assert_eq!(extra_tools(&h.state().session.prefs().toolbar), [Tool::Frame, Tool::Count], "the extras as stored");
    assert_eq!(button(&h, EDIT).1, Some(Toggled::False), "the edit icon, not pressed, while Brush is current");
    // K picks Frame, which only the Extra Tools cell holds.
    h.state_mut().ui.tool = Tool::Frame;
    h.run_steps(3);
    assert_eq!(button(&h, "Frame Tool").1, Some(Toggled::True), "the cell shows Frame, pressed");
    assert!(h.query_all_by_role(Role::Button).all(|n| n.accesskit_node().label().as_deref() != Some(EDIT)), "no edit icon while Frame is current");
    h.state_mut().ui.tool = Tool::Brush;
    h.run_steps(3);
    assert_eq!(button(&h, EDIT).1, Some(Toggled::False), "back to the edit icon");
}

#[test]
fn a_click_selects_the_extra_tool_used_last() {
    let mut h = harness(&["Frame", "Count"]);
    let (at, _) = button(&h, EDIT);
    press(&mut h, at, PointerButton::Primary);
    assert_eq!(h.state().ui.tool, Tool::Frame, "the first extra tool when none was used yet");
    assert!(!customize_open(&h), "the click does not open Customize Toolbar");
    assert!(rows(&h).is_empty(), "a click opens no flyout");

    h.state_mut().ui.tool = Tool::Brush;
    h.state_mut().ui.group_tools = vec![Tool::Brush, Tool::Count, Tool::Frame];
    h.run_steps(3);
    let (at, _) = button(&h, EDIT);
    press(&mut h, at, PointerButton::Primary);
    assert_eq!(h.state().ui.tool, Tool::Count, "the extra tool used last");
}

#[test]
fn a_right_click_selects_and_lists_edit_toolbar_then_every_extra_tool() {
    let mut h = harness(&["Frame", "Count"]);
    let (at, _) = button(&h, EDIT);
    press(&mut h, at, PointerButton::Secondary);
    assert_eq!(h.state().ui.tool, Tool::Frame, "the right click also selects the cell's tool");
    let names: Vec<String> = rows(&h).into_iter().map(|(name, _)| name).collect();
    assert_eq!(names, [EDIT, "Frame Tool", "Count Tool"], "Edit Toolbar…, then the extras in order");

    let count = row(&h, "Count Tool");
    press(&mut h, count, PointerButton::Primary);
    assert_eq!(h.state().ui.tool, Tool::Count, "a tool row selects its tool");
    assert!(rows(&h).is_empty(), "and closes the flyout");

    let (at, _) = button(&h, "Count Tool");
    press(&mut h, at, PointerButton::Secondary);
    assert_eq!(h.state().ui.tool, Tool::Count, "the current extra tool stays");
    let edit = row(&h, EDIT);
    press(&mut h, edit, PointerButton::Primary);
    assert!(customize_open(&h), "Edit Toolbar… opens Customize Toolbar");
    assert_eq!(h.state().ui.tool, Tool::Count, "and selects nothing");
}
