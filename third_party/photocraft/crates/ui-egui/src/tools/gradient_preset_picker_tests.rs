//! #12199: the arrow right of the Gradient tool's gradient preview opens the gradient preset picker (the Gradients
//! panel's presets, Basics first); a double click selects a preset for the tool and closes it, Escape or a press
//! outside closes it and selects nothing, and the preview itself still opens the Gradient Editor.

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::PresetsExt;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;
use craft::ui::patterns::presets::PresetView;

const ARROW: &str = "Gradient presets";
const BASICS: [&str; 3] = ["Foreground to Background", "Foreground to Transparent", "Black, White"];

type H = Harness<'static, Box<PhotocraftApp>>;

fn bar(classic: bool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = classic;
    let ctx = app.ctx().clone();
    let mut h = Harness::builder()
        .with_size(vec2(1600.0, 900.0))
        .with_step_dt(1.0 / 60.0)
        .with_context(ctx)
        .build_ui_state(|ui, app| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

fn open(h: &mut H) {
    h.get_by_label(ARROW).click();
    h.run_steps(3);
}

/// Whether a node labelled `label` is shown.
fn shown(h: &H, label: &str) -> bool {
    h.query_by_label(label).is_some()
}

fn press(h: &mut H, at: Pos2, pressed: bool) {
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.run_steps(1);
}

fn double_click(h: &mut H, label: &str) {
    let at = h.get_by_label(label).rect().center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    for _ in 0..2 {
        press(h, at, true);
        press(h, at, false);
    }
    h.run_steps(3);
}

fn tool_gradient(h: &H) -> String {
    h.state().session.presets().gradient.name.clone()
}

fn steps(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

#[test]
fn the_arrow_opens_the_presets_basics_first_in_both_modes() {
    for classic in [false, true] {
        let mut h = bar(classic);
        assert!(!shown(&h, "Black, White"), "classic={classic}: closed at first");
        open(&mut h);
        for name in BASICS {
            assert!(shown(&h, name), "classic={classic}: {name} is listed");
        }
        let basics = h.query_all_by_label("Basics").next().expect("the Basics folder").rect().top();
        let blues = h.query_all_by_label("Blues").next().map(|node| node.rect().top());
        assert!(blues.is_none_or(|blues| basics < blues), "classic={classic}: Basics comes first");
        assert_eq!(h.get_by_label(ARROW).accesskit_node().data().is_expanded(), Some(true), "classic={classic}: the arrow reads expanded");
    }
}

#[test]
fn a_double_click_selects_the_preset_closes_and_adds_no_history_state() {
    let mut h = bar(false);
    let before = steps(&h);
    assert_ne!(tool_gradient(&h), "Black, White");
    open(&mut h);
    double_click(&mut h, "Black, White");
    assert_eq!(tool_gradient(&h), "Black, White", "the tool draws the picked gradient");
    assert_eq!(h.state().ui.presets_ui.selected.get("gradients").map(String::as_str), Some("Black, White"), "the panel's selection follows");
    assert!(!shown(&h, "Foreground to Transparent"), "the picker closed");
    assert_eq!(steps(&h), before, "no history state");
}

#[test]
fn escape_and_a_press_outside_close_without_changing_the_gradient() {
    let mut h = bar(false);
    let gradient = tool_gradient(&h);
    open(&mut h);
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(!shown(&h, "Black, White"), "Escape closed it");
    open(&mut h);
    assert!(shown(&h, "Black, White"), "it opens again");
    let outside = Pos2::new(1500.0, 850.0);
    h.event(Event::PointerMoved(outside));
    press(&mut h, outside, true);
    press(&mut h, outside, false);
    h.run_steps(2);
    assert!(!shown(&h, "Black, White"), "a press outside closed it");
    assert_eq!(tool_gradient(&h), gradient, "the gradient is unchanged");
}

#[test]
fn a_second_click_on_the_arrow_closes_the_picker() {
    let mut h = bar(false);
    open(&mut h);
    assert!(shown(&h, "Black, White"));
    let at = h.get_by_label(ARROW).rect().center();
    h.event(Event::PointerMoved(at));
    press(&mut h, at, true);
    press(&mut h, at, false);
    h.run_steps(3);
    assert!(!shown(&h, "Black, White"), "the arrow closes the open picker rather than opening it again");
}

#[test]
fn the_preview_still_opens_the_gradient_editor() {
    let mut h = bar(false);
    assert!(!crate::panel_docking::is_shown(h.state(), "gradientEditor"));
    h.get_by_label("Gradient picker").click();
    h.run_steps(3);
    assert!(crate::panel_docking::is_shown(h.state(), "gradientEditor"), "the editor opened");
    assert!(!shown(&h, "Black, White"), "the presets did not open");
}

/// Opens the gear and clicks its row labelled `label` when it is enabled (Escape otherwise); whether it was enabled. A
/// missing row fails the test.
fn gear_row(h: &mut H, label: &str) -> bool {
    h.get_by_label("Gradient Options").click();
    h.run_steps(3);
    let row = h.query_all_by_label(label).find(|node| node.accesskit_node().role() == Role::MenuItem || node.accesskit_node().role() == Role::MenuItemRadio);
    let row = row.unwrap_or_else(|| panic!("the gear menu has no row labelled {label:?}"));
    let enabled = !row.accesskit_node().is_disabled();
    if enabled {
        row.click();
    } else {
        h.key_press(egui::Key::Escape);
    }
    h.run_steps(3);
    enabled
}

#[test]
fn the_gear_switches_the_view_and_greys_rename_and_delete_with_nothing_selected() {
    let mut h = bar(false);
    open(&mut h);
    assert!(!gear_row(&mut h, "Rename…"), "Rename is greyed with no gradient selected");
    if !shown(&h, "Black, White") {
        open(&mut h);
    }
    assert!(!gear_row(&mut h, "Delete"), "Delete is greyed with no gradient selected");
    if !shown(&h, "Black, White") {
        open(&mut h);
    }
    assert!(gear_row(&mut h, "List View"));
    assert_eq!(h.state().ui.presets_ui.browsers.get("gradientPicker").map(|state| state.view), Some(PresetView::List), "the picker lists the presets");
    assert_ne!(h.state().ui.presets_ui.browsers.get("gradients").map(|state| state.view), Some(PresetView::List), "the panel keeps its own view");
}

#[test]
fn the_new_button_adds_a_gradient_preset() {
    let mut h = bar(false);
    let count = |h: &H| h.state().session.presets().gradients.iter().map(|group| group.items.len()).sum::<usize>();
    let before = count(&h);
    open(&mut h);
    h.get_by_label("New Gradient…").click();
    h.run_steps(3);
    assert_eq!(count(&h), before + 1, "one gradient more");
    assert!(h.state().ui.presets_ui.selected.contains_key("gradients"), "the new gradient is selected");
}

/// The tool's picker sets the tool's gradient only: a selected shape layer keeps its fill and no history state is added
/// (the Gradients panel's click fills the shape).
#[test]
fn a_pick_leaves_a_selected_shape_layer_alone() {
    let mut h = bar(false);
    h.state_mut().run("shape.create", json!({"rect": [8, 8, 40, 30], "fill": "#336699"})).unwrap();
    h.run_steps(2);
    let before = steps(&h);
    let doc = |h: &H| format!("{:?}", h.state().session.active().unwrap().doc.layers.last().map(|layer| &layer.content));
    let shape = doc(&h);
    open(&mut h);
    double_click(&mut h, "Black, White");
    assert_eq!(tool_gradient(&h), "Black, White");
    assert_eq!(doc(&h), shape, "the shape keeps its fill");
    assert_eq!(steps(&h), before, "no history state");
}

/// The arrow works by keyboard: Enter on the focused arrow opens the picker, Escape closes it.
#[test]
fn enter_on_the_focused_arrow_opens_the_picker() {
    let mut h = bar(false);
    h.get_by_label(ARROW).focus();
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert!(shown(&h, "Black, White"), "Enter opened it");
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(!shown(&h, "Black, White"), "Escape closed it");
}
