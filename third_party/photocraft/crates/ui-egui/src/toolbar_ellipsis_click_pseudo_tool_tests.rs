//! #17833: with Extra Tools empty, a plain click on the toolbar's "…" button opens nothing and makes an Edit Toolbar
//! pseudo-tool current, as in the reference application. The button is drawn pressed while it is current, the options
//! bar shows only the tool icon and a note that the tool has no options, and the canvas does nothing with it.

use egui::accesskit::{Role, Toggled};
use egui::{Event, Key, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::options_bar::options_bar;
use crate::panels::toolbar::toolbar;
use crate::state::Tool;
use crate::theme;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const EDIT: &str = "Edit Toolbar…";
const NOTE: &str = "This tool has no options.";

/// `show` drawn for an app whose current tool is `tool`, in a window tall enough for every toolbar slot. The first
/// pass installs the theme and fonts.
fn panel(tool: Tool, show: fn(&mut PhotocraftApp, &mut egui::Ui)) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.ui.tool = tool;
    let mut ready = false;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1200.0, 1800.0)).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            if !ready {
                egui_extras::install_image_loaders(ui.ctx());
                theme::install_fonts(ui.ctx());
                theme::apply(ui.ctx(), &theme::AppTheme::pro());
                ready = true;
                return;
            }
            show(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The toolbar's button named `label`: where it is and whether it is pressed.
fn button(h: &AppHarness, label: &str) -> (Pos2, Option<Toggled>) {
    let node = h.query_all_by_role(Role::Button).find(|n| n.accesskit_node().label().as_deref() == Some(label));
    let node = node.unwrap_or_else(|| panic!("a rail button is named {label}"));
    (node.rect().center(), node.accesskit_node().toggled())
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

#[test]
fn a_click_on_the_ellipsis_makes_the_edit_toolbar_tool_current_and_opens_nothing() {
    let mut h = panel(Tool::Brush, toolbar);
    assert_ne!(button(&h, EDIT).1, Some(Toggled::True), "not pressed while Brush is current");
    let (at, _) = button(&h, EDIT);
    click(&mut h, at);
    assert_eq!(h.state().ui.tool, Tool::EditToolbar, "the click makes the pseudo-tool current");
    assert_eq!(serde_json::to_value(h.state().ui.tool).ok(), Some(json!("EditToolbar")), "ui.inspect reports it as the tool");
    assert!(!h.state().framework.dialogs.is_open::<crate::prefs_ui::CustomizeToolbarDialog>(), "no Customize Toolbar dialog opens");
    assert_eq!(h.query_all_by_role(Role::MenuItem).count() + h.query_all_by_role(Role::MenuItemCheckBox).count(), 0, "and no flyout");
    assert_eq!(button(&h, EDIT).1, Some(Toggled::True), "the button is drawn pressed");
}

#[test]
fn another_tool_ends_it_and_a_second_click_selects_it_again() {
    let mut h = panel(Tool::Brush, toolbar);
    let (edit, _) = button(&h, EDIT);
    click(&mut h, edit);
    assert_eq!(h.state().ui.tool, Tool::EditToolbar);
    let (mover, _) = button(&h, "Move Tool");
    click(&mut h, mover);
    assert_eq!(h.state().ui.tool, Tool::Move, "a slot's tool ends the pseudo-tool");
    assert_ne!(button(&h, EDIT).1, Some(Toggled::True), "and the button is no longer pressed");
    click(&mut h, edit);
    assert_eq!(h.state().ui.tool, Tool::EditToolbar, "a second click selects it again");
}

#[test]
fn it_is_no_tool_of_the_edit_toolbar_list_and_has_no_letter() {
    assert!(!Tool::ALL.contains(&Tool::EditToolbar), "no slot, Customize Toolbar row or shortcut page lists it (they all list `Tool::ALL`)");
    assert_eq!(crate::tool_shortcuts::default(Tool::EditToolbar), None, "it has no shortcut letter");
}

/// The options bar's value controls: everything a tool's options are made of.
fn option_controls(h: &AppHarness) -> usize {
    [Role::ComboBox, Role::SpinButton, Role::Slider, Role::CheckBox, Role::TextInput, Role::RadioButton]
        .into_iter()
        .map(|role| h.query_all_by_role(role).count())
        .sum()
}

#[test]
fn the_options_bar_shows_the_tool_icon_and_a_no_options_note() {
    let h = panel(Tool::EditToolbar, options_bar);
    assert!(h.query_by_label(NOTE).is_some(), "the bar says the tool has no options");
    assert!(h.query_all_by_role(Role::Button).any(|n| n.accesskit_node().label().as_deref() == Some("Edit Toolbar")), "the tool icon names the tool");
    let brush = panel(Tool::Brush, options_bar);
    assert!(option_controls(&brush) > 0, "a tool with options shows value controls");
    assert_eq!(option_controls(&h), 0, "the pseudo-tool shows none");
    assert!(brush.query_by_label(NOTE).is_none(), "and other tools no note");
}

/// The whole app with a 400×300 document, the pointer and keys going through its frame hook.
fn app(tool: Tool) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = tool;
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_context(ctx).with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    v.clear_pending();
    h.run_steps(2);
    h
}

fn screen(h: &AppHarness, x: f64, y: f64) -> Pos2 {
    crate::canvas::testing::to_screen(h.state(), [x, y])
}

fn history_len(h: &AppHarness) -> usize {
    h.state().session.active().expect("a document").history.past_len()
}

/// A click at (100, 100), then a drag from there to (200, 200) with `modifiers`.
fn click_and_drag(h: &mut AppHarness, modifiers: Modifiers) {
    let (from, to) = (screen(h, 100.0, 100.0), screen(h, 200.0, 200.0));
    for (press, release) in [(from, from), (from, to)] {
        h.event(Event::PointerMoved(press));
        h.run_steps(1);
        h.event(Event::PointerButton { pos: press, button: PointerButton::Primary, pressed: true, modifiers });
        h.run_steps(1);
        h.event(Event::PointerMoved(Pos2::new((press.x + release.x) / 2.0, (press.y + release.y) / 2.0)));
        h.run_steps(1);
        h.event(Event::PointerMoved(release));
        h.run_steps(1);
        h.event(Event::PointerButton { pos: release, button: PointerButton::Primary, pressed: false, modifiers });
        h.run_steps(3);
    }
}

#[test]
fn the_canvas_does_nothing_with_it_under_an_arrow_cursor() {
    // A painting tool's click and drag do add history states, so the gestures reach the canvas.
    let mut brush = app(Tool::Brush);
    let before = history_len(&brush);
    click_and_drag(&mut brush, Modifiers::NONE);
    assert!(history_len(&brush) > before, "Brush paints with the same gestures");

    let mut h = app(Tool::EditToolbar);
    let before = history_len(&h);
    let layers = h.state().session.active().map(|st| st.doc.layers.len());
    for modifiers in [Modifiers::NONE, Modifiers::COMMAND, Modifiers::ALT, Modifiers::SHIFT] {
        click_and_drag(&mut h, modifiers);
    }
    // The keys a tool reads (a nudge, a commit); keys every tool shares keep their meaning.
    for key in [Key::ArrowRight, Key::ArrowDown, Key::Enter] {
        h.key_press(key);
        h.run_steps(2);
    }
    assert_eq!(history_len(&h), before, "no click, drag or key adds a history state");
    assert_eq!(h.state().session.active().map(|st| st.doc.layers.len()), layers, "nor a layer");
    assert_eq!(h.state().ui.tool, Tool::EditToolbar, "and the pseudo-tool stays current");

    let at = screen(&h, 150.0, 150.0);
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    assert_eq!(h.output().platform_output.cursor_icon, egui::CursorIcon::Default, "the cursor over the canvas is the arrow");
}

/// A tool preset made while the pseudo-tool is current stores its id; choosing that preset with another tool current
/// makes the pseudo-tool current again.
#[test]
fn a_tool_preset_of_the_edit_toolbar_tool_reads_back() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("tool.presets.new", json!({"name": "Toolbar", "tool": Tool::EditToolbar.id(), "options": {"toolOptions": {}}})).expect("the preset is stored");
    app.ui.tool = Tool::Brush;
    crate::preset_panels::tool_presets::select(&mut app, "Toolbar");
    assert_eq!(app.ui.tool, Tool::EditToolbar, "choosing the preset selects the pseudo-tool");
}
