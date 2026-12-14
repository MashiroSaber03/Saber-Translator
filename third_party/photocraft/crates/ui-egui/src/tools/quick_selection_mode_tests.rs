//! #12925: the Quick Selection options bar's New / Add / Subtract buttons, as measured in the
//! reference application: the bar's mode (or the ⇧ / ⌥ / ⇧⌥ keys) combines each stroke with the
//! selection; in New mode a click inside the selection deselects ("Deselect") and a drag inside
//! moves the outline ("Move Selection"), a stroke outside replaces it, and the mode stays New;
//! the first stroke on an empty image switches the bar to Add and it stays there.

use craft::behavior::{CursorBadge, geometry::SelectionOperation};
use craft::keymap::Mods;
use egui::Modifiers;
use egui::accesskit::{Role, Toggled};
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::{QuickSelectionMode, Tool};
use crate::tool_feedback::selection_op;

const RED: [f64; 2] = [200.0, 180.0];
const BLUE: [f64; 2] = [560.0, 300.0];

/// An 800 x 600 document with an opaque red block (80,80–320,280) and a blue disc (centre
/// 560,300, radius 120) on one layer, nothing selected, Quick Selection.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.rect", json!({"x": 440, "y": 180, "width": 240, "height": 240, "ellipse": true})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#0000ff"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::QuickSelection;
    app
}

fn click(app: &mut PhotocraftApp, p: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: p[0], y: p[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: p[0], y: p[1] }, mods);
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, mods);
}

fn selected(app: &PhotocraftApp, p: [f64; 2]) -> bool {
    app.session.active().and_then(|st| st.doc.selection.as_ref()).is_some_and(|s| s.sample_channel(p[0] as i32, p[1] as i32, 0) >= 0.5)
}

fn any_selection(app: &PhotocraftApp) -> bool {
    app.session.active().and_then(|st| st.doc.selection.as_ref()).is_some_and(|s| !s.content_bounds().is_empty())
}

fn last_step(app: &PhotocraftApp) -> Option<String> {
    app.session.active()?.history.entries().last().map(ToString::to_string)
}

fn last_cmd(app: &PhotocraftApp) -> Option<(String, serde_json::Value)> {
    app.session.journal.last().cloned()
}

fn alpha_at(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().pixel(x, y)[3]
}

/// The red block selected exactly: a New-mode click inside it deselects, as one "Deselect" step.
#[test]
fn click_inside_the_selection_deselects_in_new_mode() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    click(&mut app, RED, Modifiers::NONE);
    assert!(!any_selection(&app), "the click deselects");
    assert_eq!(last_step(&app).as_deref(), Some("Deselect"));
}

/// A New-mode drag inside the selection moves the outline as one "Move Selection" step and
/// leaves the pixels alone.
#[test]
fn drag_inside_the_selection_moves_the_outline_in_new_mode() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    drag(&mut app, RED, [250.0, 220.0], Modifiers::NONE);
    assert_eq!(last_step(&app).as_deref(), Some("Move Selection"));
    assert!(selected(&app, [340.0, 300.0]) && !selected(&app, [100.0, 100.0]), "the outline moved by +50,+40");
    assert_eq!(alpha_at(&app, 100, 100), 1.0, "the pixels stay");
    assert_eq!(alpha_at(&app, 340, 300), 0.0);
}

/// A New-mode drag inside the selection that comes back to its press point is a move by zero,
/// not a click: the selection stays.
#[test]
fn a_drag_back_to_the_press_point_keeps_the_selection() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    tool_event(&mut app, ToolEvent::Down { x: RED[0], y: RED[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Move { x: RED[0] + 30.0, y: RED[1] + 20.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Move { x: RED[0], y: RED[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: RED[0], y: RED[1] }, Modifiers::NONE);
    assert!(selected(&app, RED), "the selection stays");
    assert_ne!(last_step(&app).as_deref(), Some("Deselect"));
}

/// A New-mode drag near the canvas edge moves the outline partly off the canvas, the way a
/// marquee drag does; it is not held inside the canvas.
#[test]
fn a_drag_inside_moves_the_outline_past_the_canvas_edge() {
    let mut app = app();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 100})).unwrap();
    drag(&mut app, [50.0, 50.0], [25.0, 25.0], Modifiers::NONE);
    assert_eq!(last_step(&app).as_deref(), Some("Move Selection"));
    assert!(!selected(&app, [80.0, 80.0]), "the outline moved up and left");
    assert!(selected(&app, [50.0, 50.0]));
}

/// A New-mode stroke outside the selection replaces it: `select.quick` runs as "replace" and
/// the old selection is gone.
#[test]
fn stroke_outside_the_selection_replaces_it_in_new_mode() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    click(&mut app, BLUE, Modifiers::NONE);
    assert!(!app.ui.status_error, "{}", app.ui.status);
    let (id, p) = last_cmd(&app).unwrap();
    assert_eq!((id.as_str(), p["mode"].as_str()), ("select.quick", Some("replace")));
    assert!(selected(&app, BLUE) && !selected(&app, RED), "the stroke replaced the selection");
}

/// (bar mode, modifiers, anything selected) → the operation the stroke and the cursor badge
/// share. ⇧ adds and ⌥ and ⇧⌥ subtract in every mode; with nothing selected, ⌥ and a Subtract
/// bar have nothing to combine with, so they select like New. There is no Intersect here.
#[test]
fn the_bar_mode_and_keys_give_the_same_operation_and_badge() {
    use SelectionOperation::{Add, New, Subtract};
    let shift = Mods { shift: true, ..Mods::NONE };
    let alt = Mods { alt: true, ..Mods::NONE };
    let both = Mods { shift: true, alt: true, ..Mods::NONE };
    let rows = [
        // The bar's own mode with no key held.
        (0, Mods::NONE, true, New),
        (1, Mods::NONE, true, Add),
        (2, Mods::NONE, true, Subtract),
        // The keys override every bar mode the same way.
        (0, shift, true, Add),
        (1, shift, true, Add),
        (2, shift, true, Add),
        (0, alt, true, Subtract),
        (1, alt, true, Subtract),
        (2, alt, true, Subtract),
        (0, both, true, Subtract),
        (1, both, true, Subtract),
        (2, both, true, Subtract),
        // Nothing selected: ⌥ and a Subtract bar select like New.
        (0, alt, false, New),
        (1, alt, false, New),
        (2, alt, false, New),
        (2, Mods::NONE, false, New),
        (0, both, false, New),
    ];
    for (bar, mods, sel, op) in rows {
        assert_eq!(selection_op(Tool::QuickSelection, bar, mods, sel), op, "bar={bar} {mods:?} selected={sel}");
    }
    assert_eq!(selection_op(Tool::QuickSelection, 1, shift, true).badge(), Some(CursorBadge::Add));
    assert_eq!(selection_op(Tool::QuickSelection, 0, alt, true).badge(), Some(CursorBadge::Subtract));
    assert_eq!(selection_op(Tool::QuickSelection, 2, both, true).badge(), Some(CursorBadge::Subtract));
    assert_eq!(selection_op(Tool::QuickSelection, 0, Mods::NONE, true).badge(), None, "New carries no badge");
}

/// The keys reach the command whatever the selection: ⇧ adds to it, ⌥ subtracts from it.
#[test]
fn shift_adds_and_alt_subtracts_reach_the_command() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    click(&mut app, BLUE, Modifiers::SHIFT);
    assert!(!app.ui.status_error, "{}", app.ui.status);
    assert_eq!(last_cmd(&app).unwrap().1["mode"].as_str(), Some("add"), "⇧ adds");
    assert!(selected(&app, BLUE) && selected(&app, RED), "the add keeps the old selection");
    click(&mut app, RED, Modifiers::ALT);
    assert_eq!(last_cmd(&app).unwrap().1["mode"].as_str(), Some("subtract"), "⌥ subtracts");
    assert!(selected(&app, BLUE) && !selected(&app, RED), "the stroke leaves the rest");
}

/// With nothing selected, an ⌥-click selects like New instead of subtracting from nothing.
#[test]
fn alt_click_with_no_selection_selects() {
    let mut app = app();
    click(&mut app, BLUE, Modifiers::ALT);
    assert!(!app.ui.status_error, "{}", app.ui.status);
    assert!(selected(&app, BLUE), "the ⌥-click selects");
}

/// The options bar of Quick Selection, rendered through the real host on the app's own context.
fn quick_bar(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1600.0, 300.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            crate::panels::options_bar(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(6);
    h
}

fn mode_checked(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> bool {
    h.get_by_role_and_label(Role::RadioButton, label).accesskit_node().toggled() == Some(Toggled::True)
}

fn mode_left(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> f32 {
    h.get_by_role_and_label(Role::RadioButton, label).rect().left()
}

/// The bar shows New, Add and Subtract in this order, without Intersect, after the tool preset
/// picker and before Sample All Layers; New is the one pressed in.
#[test]
fn the_bar_shows_new_add_and_subtract_after_the_preset_picker() {
    let mut h = quick_bar(app());
    for label in ["New selection", "Add to selection", "Subtract from selection"] {
        assert!(h.query_all_by_role(Role::RadioButton).any(|n| n.accesskit_node().label().as_deref() == Some(label)), "{label}");
    }
    assert!(!h.query_all_by_role(Role::RadioButton).any(|n| n.accesskit_node().label().as_deref() == Some("Intersect with selection")), "no Intersect here");
    assert!(mode_left(&h, "New selection") < mode_left(&h, "Add to selection"), "New before Add");
    assert!(mode_left(&h, "Add to selection") < mode_left(&h, "Subtract from selection"), "Add before Subtract");
    let picker =
        h.query_all_by_role(Role::Group).find(|n| n.accesskit_node().label().as_deref() == Some("Brush Preset")).expect("the tool preset picker").rect();
    assert!(picker.right() <= mode_left(&h, "New selection"), "the segments follow the preset picker");
    let sample_all = h.get_by_role_and_label(Role::CheckBox, "Sample All Layers").rect();
    assert!(mode_left(&h, "Subtract from selection") < sample_all.left(), "the segments come before Sample All Layers");
    assert_eq!(
        ["New selection", "Add to selection", "Subtract from selection"].map(|label| mode_checked(&h, label)),
        [true, false, false],
        "New is the mode pressed in"
    );

    // A pick in the segments sets the tool's own mode.
    h.get_by_role_and_label(Role::RadioButton, "Subtract from selection").click();
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.quick_selection_mode, QuickSelectionMode::Subtract);
    assert!(mode_checked(&h, "Subtract from selection") && !mode_checked(&h, "New selection"), "Subtract is pressed in");
}

/// Reset Tool sets the bar back to New.
#[test]
fn reset_tool_sets_new() {
    let mut app = app();
    let ctx = app.ctx().clone();
    app.ui.tool_options.quick_selection_mode = QuickSelectionMode::Subtract;
    crate::menus::invoke(&mut app, &ctx, "tool.reset", json!({})).unwrap();
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "Reset Tool sets New");
}

/// A pick in the segments sets the mode, the bar reads it back, and it survives showing other
/// tools' bars and coming back.
#[test]
fn a_pick_in_the_bar_sets_the_mode_and_it_survives_the_tool_change() {
    let mut h = quick_bar(app());
    h.get_by_role_and_label(Role::RadioButton, "Add to selection").click();
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.quick_selection_mode, QuickSelectionMode::Add, "a pick reads back as Add");
    assert!(mode_checked(&h, "Add to selection") && !mode_checked(&h, "New selection"), "Add is pressed in");
    h.state_mut().ui.tool = Tool::MagicWand;
    h.run_steps(2);
    h.state_mut().ui.tool = Tool::QuickSelection;
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.quick_selection_mode, QuickSelectionMode::Add, "the mode survives showing the wand's bar");
    assert!(mode_checked(&h, "Add to selection"), "and the bar shows it again");
}

/// Mode New with no selection: the first stroke selects and switches the bar to Add; after a
/// Deselect the bar stays Add.
#[test]
fn the_first_stroke_in_new_mode_switches_the_bar_to_add_and_deselect_keeps_it() {
    let mut app = app();
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "New to start");
    click(&mut app, BLUE, Modifiers::NONE);
    assert!(selected(&app, BLUE), "the first stroke selects");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::Add, "and switches the bar to Add");
    app.run("select.deselect", json!({})).unwrap();
    assert!(!any_selection(&app));
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::Add, "the bar stays Add after Deselect");
}

/// The New-mode gestures keep the bar New: the stroke that replaces, the click that deselects
/// and the drag that moves the outline.
#[test]
fn the_new_mode_gestures_keep_the_bar_new() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    click(&mut app, BLUE, Modifiers::NONE);
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "the outside stroke stays New");
    assert!(selected(&app, BLUE), "and it selected the blue region");
    click(&mut app, BLUE, Modifiers::NONE);
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "the click inside stays New");
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    drag(&mut app, RED, [250.0, 220.0], Modifiers::NONE);
    assert_eq!(last_step(&app).as_deref(), Some("Move Selection"), "the drag moved the outline");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "the drag inside stays New");
}

/// With no selection, a Subtract-mode click selects like New, and the bar keeps Subtract.
#[test]
fn a_subtract_mode_click_with_no_selection_selects_like_new() {
    let mut app = app();
    app.ui.tool_options.quick_selection_mode = QuickSelectionMode::Subtract;
    click(&mut app, BLUE, Modifiers::NONE);
    assert!(!app.ui.status_error, "{}", app.ui.status);
    assert!(selected(&app, BLUE), "the click selects like New");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::Subtract, "the bar keeps Subtract");
}

/// With no selection, an ⌥-click selects and the bar keeps its mode.
#[test]
fn an_alt_click_with_no_selection_keeps_the_bar() {
    let mut app = app();
    click(&mut app, BLUE, Modifiers::ALT);
    assert!(selected(&app, BLUE), "the ⌥-click selects");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "the bar stays New");
}

/// Neighbour: the bar on Add still subtracts while ⌥ is held, and keeps Add.
#[test]
fn alt_still_subtracts_with_the_bar_on_add() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    app.ui.tool_options.quick_selection_mode = QuickSelectionMode::Add;
    click(&mut app, RED, Modifiers::ALT);
    assert_eq!(last_cmd(&app).unwrap().1["mode"].as_str(), Some("subtract"), "⌥ subtracts in Add mode");
    assert!(!selected(&app, RED), "the ⌥ stroke removes the red block");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::Add, "the bar stays Add");
}

/// Neighbour (the issue's not-measured case): a drag that starts inside the selection and ends
/// outside keeps today's Add stroke, not a moved outline or a replace.
#[test]
fn a_drag_from_inside_to_outside_keeps_todays_add_stroke() {
    let mut app = app();
    app.run("select.rect", json!({"x": 80, "y": 80, "width": 240, "height": 200})).unwrap();
    drag(&mut app, RED, [450.0, 300.0], Modifiers::NONE);
    let (id, p) = last_cmd(&app).unwrap();
    assert_eq!((id.as_str(), p["mode"].as_str()), ("select.quick", Some("add")), "today's Add stroke");
    assert_ne!(last_step(&app).as_deref(), Some("Move Selection"), "the outline does not move");
}

/// Neighbours: the other selection tools keep the shared options-bar mode (#1106 table), and
/// Quick Selection's own mode is not their field: resetting it does not reset the Object
/// Selection bar's options, and the Object Selection bar keeps its Intersect.
#[test]
fn the_other_selection_tools_keep_their_bars() {
    use SelectionOperation::{Add, Intersect, New, Subtract};
    // Object Selection (and the marquees, lassos and the wand) still combine through the shared bar.
    assert_eq!(selection_op(Tool::ObjectSelection, 3, Mods::NONE, true), Intersect);
    assert_eq!(selection_op(Tool::ObjectSelection, 0, Mods { shift: true, alt: true, ..Mods::NONE }, true), Intersect);
    assert_eq!(selection_op(Tool::MagicWand, 2, Mods::NONE, true), Subtract);
    assert_eq!(selection_op(Tool::Lasso, 2, Mods::NONE, false), Subtract, "a wand/lasso bar Subtract is kept with nothing selected (#1106)");
    assert_eq!(selection_op(Tool::RectMarquee, 0, Mods::NONE, true), New);
    assert_eq!(selection_op(Tool::RectMarquee, 1, Mods { shift: true, ..Mods::NONE }, false), Add);

    let mut app = app();
    app.ui.tool = Tool::ObjectSelection;
    app.ui.set_selection_mode(2);
    app.ui.tool_options.object_finder = false;
    app.ui.tool = Tool::QuickSelection;
    app.ui.tool_options.quick_selection_mode = QuickSelectionMode::Add;
    let ctx = app.ctx().clone();
    click(&mut app, BLUE, Modifiers::NONE);
    assert_eq!(app.ui.tool_options.selection_mode(Tool::ObjectSelection), 2, "a Quick Selection stroke never moves the other tools' modes");
    app.ui.tool = Tool::QuickSelection;
    crate::menus::invoke(&mut app, &ctx, "tool.reset", json!({})).unwrap();
    assert!(!app.ui.tool_options.object_finder, "Object Finder is not Quick Selection's to reset");
    assert_eq!(app.ui.tool_options.quick_selection_mode, QuickSelectionMode::New, "its own mode resets");
    // The reset lists stay apart: the quick mode belongs to Quick Selection only.
    assert!(crate::tool_reset::option_keys(Tool::QuickSelection).contains(&"quick_selection_mode"));
    assert!(!crate::tool_reset::option_keys(Tool::ObjectSelection).contains(&"quick_selection_mode"));
    assert!(!crate::tool_reset::option_keys(Tool::QuickSelection).contains(&"object_finder"));
}
