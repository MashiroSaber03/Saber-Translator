//! #16848: the Selection Brush's options bar. Add and Subtract (no New, no Intersect), Subtract greyed
//! without a selection and back to Add once the selection is gone, Opacity 1-100 % composited once
//! per stroke, a brush picker with Size and Hardness alone, Reset Tool, a restart, and the control
//! channel's `selectionBrush`. Reference values measured on an 800 x 600 document.

use egui::accesskit::Role;
use egui::{Event, Modifiers, Rect, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// The desktop shell on an 800 x 600 white document with the Selection Brush picked.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
        app.ui.tool = Tool::SelectionBrush;
        app
    });
    h.run_steps(8);
    h
}

/// The same document without a window, the Selection Brush's brush swapped in as a frame does.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.sync_views();
    app
}

fn drag(app: &mut PhotocraftApp, from: (f64, f64), to: (f64, f64), mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: from.0, y: from.1, pressure: 1.0 }, mods);
    if from != to {
        tool_event(app, ToolEvent::Move { x: to.0, y: to.1, pressure: 1.0 }, mods);
    }
    tool_event(app, ToolEvent::Up { x: to.0, y: to.1 }, mods);
    app.sync_views();
}

fn at(app: &PhotocraftApp, x: i32, y: i32) -> i32 {
    app.session.active().unwrap().doc.selection.as_ref().map_or(0, |m| (m.sample_channel(x, y, 0) * 255.0).round() as i32)
}

/// The `mode` the last `select.brush` ran with.
fn last_mode(app: &PhotocraftApp) -> Value {
    let (id, p) = app.session.journal.last().expect("a command ran");
    assert_eq!(id, "select.brush");
    p["mode"].clone()
}

fn control(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = crate::control::ControlRequest::new(method, params);
    match crate::control::handle(app, &ctx, &req) {
        crate::control::Reply::Done(v) => v,
        _ => panic!("{method} answers at once"),
    }
}

fn inspect(app: &mut PhotocraftApp) -> Value {
    control(app, "ui.inspect", json!({}))["result"]["selectionBrush"].clone()
}

/// The topmost node named `name` (the options bar sits above the panels), its rect and whether it is
/// disabled.
fn named(h: &Harness<'_, Box<PhotocraftApp>>, name: &str) -> Option<(Rect, bool)> {
    h.query_all_by_label(name).map(|n| (n.rect(), n.accesskit_node().is_disabled())).min_by(|a, b| a.0.top().total_cmp(&b.0.top()))
}

fn click(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str) {
    let (rect, _) = named(h, name).unwrap_or_else(|| panic!("{name} shows"));
    let at = rect.center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Types `text` into the topmost spin field whose name starts with `name`, then Tab.
fn type_into(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str, text: &str) {
    let field = h
        .get_all_by_role(Role::SpinButton)
        .filter(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with(name)))
        .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
        .unwrap_or_else(|| panic!("the {name} field"))
        .rect();
    let at = field.center();
    h.event(Event::PointerMoved(at));
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
}

fn alerts(app: &PhotocraftApp) -> usize {
    app.framework.dialogs.open_dialogs().len()
}

fn close_alerts(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    while alerts(h.state()) > 0 {
        h.get_by_label("OK").click();
        h.run_steps(4);
    }
}

#[test]
fn the_bar_shows_add_subtract_opacity_and_the_brush_field_in_that_order() {
    let mut h = harness();
    let (add, add_off) = named(&h, "Add").expect("Add");
    let (subtract, subtract_off) = named(&h, "Subtract").expect("Subtract");
    let (opacity, _) = named(&h, "Opacity").expect("Opacity");
    let (brush, _) = named(&h, "Brush Preset").expect("the brush field");
    assert!(add.left() < subtract.left() && subtract.left() < opacity.left() && opacity.left() < brush.left(), "left to right");
    assert!(!add_off, "Add can be chosen");
    assert!(subtract_off, "Subtract is greyed without a selection");
    for absent in ["New selection", "Intersect with selection"] {
        assert!(named(&h, absent).is_none_or(|(r, _)| r.top() > add.bottom()), "no {absent} on the bar");
    }
    h.state_mut().run("select.all", json!({})).unwrap();
    h.run_steps(3);
    assert!(!named(&h, "Subtract").unwrap().1, "a selection enables Subtract");
}

#[test]
fn subtract_needs_a_selection_and_the_bar_returns_to_add_when_it_is_gone() {
    let mut h = harness();
    click(&mut h, "Subtract");
    assert!(!h.state().ui.tool_options.selection_brush_subtract, "a click on the greyed Subtract does nothing");

    h.state_mut().run("select.all", json!({})).unwrap();
    h.run_steps(3);
    click(&mut h, "Subtract");
    assert!(h.state().ui.tool_options.selection_brush_subtract, "with a selection Subtract is chosen");
    h.state_mut().run("select.deselect", json!({})).unwrap();
    h.run_steps(3);
    assert!(!h.state().ui.tool_options.selection_brush_subtract, "Deselect puts the bar back on Add");
    h.state_mut().run("select.all", json!({})).unwrap();
    h.run_steps(3);
    assert!(!crate::retouch_ui::selection_brush_subtracts(h.state()), "a new selection doesn't bring Subtract back");

    // A Subtract stroke that takes the whole selection away.
    let app = h.state_mut();
    app.run("select.deselect", json!({})).unwrap();
    app.run("select.brush", json!({"points": [[400, 300]], "size": 50})).unwrap();
    app.ui.tool_options.selection_brush_subtract = true;
    app.session.tools.brush.size = 300.0;
    drag(app, (400.0, 300.0), (400.0, 300.0), Modifiers::NONE);
    assert_eq!(last_mode(app), "subtract");
    assert!(app.session.active().unwrap().doc.selection.is_none(), "nothing is left selected");
    assert!(!app.ui.tool_options.selection_brush_subtract, "the bar is back on Add");
}

/// Steps run back to back with no frame between them (an action's Deselect then Select All) still
/// put the bar back on Add once the selection is gone.
#[test]
fn deselect_then_select_all_without_a_frame_leaves_the_bar_on_add() {
    let mut app = app();
    app.run("select.all", json!({})).unwrap();
    app.ui.tool_options.selection_brush_subtract = true;
    app.run("select.deselect", json!({})).unwrap();
    app.run("select.all", json!({})).unwrap();
    assert!(!app.ui.tool_options.selection_brush_subtract, "the bar is back on Add");
}

#[test]
fn subtract_sends_subtract_and_alt_does_the_other_without_changing_the_bar() {
    let mut app = app();
    app.run("select.all", json!({})).unwrap();
    app.session.tools.brush.size = 100.0;
    drag(&mut app, (100.0, 100.0), (100.0, 100.0), Modifiers::ALT);
    assert_eq!(last_mode(&app), "subtract", "Alt on Add subtracts");
    assert!(!app.ui.tool_options.selection_brush_subtract, "Alt leaves the bar on Add");

    app.run("select.all", json!({})).unwrap();
    app.ui.tool_options.selection_brush_subtract = true;
    drag(&mut app, (400.0, 300.0), (400.0, 300.0), Modifiers::NONE);
    assert_eq!(last_mode(&app), "subtract");
    assert_eq!(at(&app, 400, 300), 0, "the dab is taken out");
    drag(&mut app, (600.0, 300.0), (600.0, 300.0), Modifiers::ALT);
    assert_eq!(last_mode(&app), "add", "Alt on Subtract adds");
    assert!(app.ui.tool_options.selection_brush_subtract, "Alt leaves the bar on Subtract");
    let badge = |app: &PhotocraftApp, mods| crate::canvas::cursor_policy::quick_selection_badge(app, mods);
    assert_eq!(badge(&app, craft::keymap::Mods::NONE), Some(craft::behavior::CursorBadge::Subtract), "the ring shows the bar's Subtract");
    assert_eq!(badge(&app, craft::keymap::Mods::ALT), Some(craft::behavior::CursorBadge::Add), "and Alt's Add");
}

#[test]
fn opacity_takes_whole_percents_and_clamps_with_a_message() {
    let mut h = harness();
    type_into(&mut h, "Opacity", "50");
    assert_eq!(h.state().session.tools.brush.opacity, 0.5);
    assert_eq!(alerts(h.state()), 0, "a value in range opens no alert");
    for (typed, want) in [("150", 1.0), ("0", 0.01)] {
        type_into(&mut h, "Opacity", typed);
        assert_eq!(h.state().session.tools.brush.opacity, want, "{typed}: the nearest end");
        assert_eq!(alerts(h.state()), 1, "{typed}: the user is told");
        close_alerts(&mut h);
    }
}

#[test]
fn the_picker_holds_size_and_hardness_alone_and_clamps_them_with_a_message() {
    let mut h = harness();
    click(&mut h, "Brush Preset");
    let fields: Vec<String> = h.get_all_by_role(Role::SpinButton).filter_map(|n| n.accesskit_node().label()).collect();
    assert!(fields.iter().any(|l| l.starts_with("Size")) && fields.iter().any(|l| l.starts_with("Hardness")), "{fields:?}");
    for absent in ["Angle", "Roundness", "Spacing"] {
        assert!(!fields.iter().any(|l| l.starts_with(absent)), "no {absent}: {fields:?}");
    }
    assert!(h.query_by_label("Search").is_none(), "no preset list or search row");
    for (field, typed, want) in [("Size", "6000", 5000.0), ("Size", "0", 1.0), ("Hardness", "150", 1.0)] {
        type_into(&mut h, field, typed);
        let b = &h.state().session.tools.brush;
        let got = if field == "Size" { b.size } else { b.hardness };
        assert_eq!(got, want, "{field} {typed}: the nearest end");
        assert_eq!(alerts(h.state()), 1, "{field} {typed}: the user is told");
        close_alerts(&mut h);
    }
}

#[test]
fn opacity_50_composites_once_per_stroke() {
    let mut app = app();
    let r = control(&mut app, "ui.set", json!({"selectionBrush": {"opacity": 50, "hardness": 100, "size": 100}}));
    assert_eq!(r["ok"], true, "{r}");
    drag(&mut app, (200.0, 500.0), (200.0, 500.0), Modifiers::NONE);
    assert!((at(&app, 200, 500) - 128).abs() <= 2, "first click: {}", at(&app, 200, 500));
    drag(&mut app, (200.0, 500.0), (200.0, 500.0), Modifiers::NONE);
    assert!((at(&app, 200, 500) - 192).abs() <= 2, "second click: {}", at(&app, 200, 500));
    drag(&mut app, (190.0, 500.0), (210.0, 500.0), Modifiers::NONE);
    assert!((at(&app, 200, 500) - 224).abs() <= 2, "a drag over it: {}", at(&app, 200, 500));
}

#[test]
fn reset_tool_and_reset_all_tools_restore_the_defaults() {
    for command in ["tool.reset", "tool.resetAll"] {
        let mut app = app();
        app.run("select.all", json!({})).unwrap();
        let r = control(&mut app, "ui.set", json!({"selectionBrush": {"mode": "subtract", "opacity": 50, "size": 100, "hardness": 30}}));
        assert_eq!(r["ok"], true, "{r}");
        let ctx = app.ctx().clone();
        crate::menus::invoke(&mut app, &ctx, command, json!({"confirmed": true})).unwrap();
        crate::paint_mouse::sync_tool_brush(&mut app);
        assert_eq!(
            inspect(&mut app),
            json!({"mode": "add", "subtractEnabled": true, "opacity": 100.0, "size": 200.0, "hardness": 100.0, "overlayColor": "magenta"}),
            "{command}"
        );
    }
}

#[test]
fn its_brush_is_kept_across_a_restart() {
    let mut app = app();
    assert_eq!(control(&mut app, "ui.set", json!({"selectionBrush": {"opacity": 40, "size": 120, "hardness": 60}}))["ok"], true);
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let ctx = app.ctx().clone();
    crate::tool_memory::persist(&mut app, &ctx);
    let mut restored = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let saved = app.session.prefs().clone();
    restored.session.prefs.edit(|p| (p.tool_options, p.tool_brushes) = (saved.tool_options.clone(), saved.tool_brushes.clone()));
    crate::tool_memory::restore(&mut restored);
    restored.run("file.new", json!({"width": 80, "height": 60})).unwrap();
    restored.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(&mut restored);
    let s = inspect(&mut restored);
    assert_eq!((s["opacity"].as_f64(), s["size"].as_f64(), s["hardness"].as_f64()), (Some(40.0), Some(120.0), Some(60.0)));
}

#[test]
fn ui_set_and_ui_inspect_reach_every_option() {
    let mut app = app();
    assert_eq!(
        inspect(&mut app),
        json!({"mode": "add", "subtractEnabled": false, "opacity": 100.0, "size": 200.0, "hardness": 100.0, "overlayColor": "magenta"}),
        "the defaults"
    );
    // Refusals change nothing.
    for bad in [
        json!({"mode": "subtract"}),
        json!({"mode": "new"}),
        json!({"opacity": 0}),
        json!({"opacity": 101}),
        json!({"size": 5001}),
        json!({"hardness": -1}),
        json!({"angle": 10}),
        json!(7),
    ] {
        let r = control(&mut app, "ui.set", json!({"selectionBrush": bad}));
        assert_eq!(r["ok"], false, "{bad}: {r}");
    }
    assert_eq!(inspect(&mut app)["opacity"], 100.0, "a refused call changes nothing");

    app.run("select.all", json!({})).unwrap();
    let r = control(&mut app, "ui.set", json!({"selectionBrush": {"mode": "subtract", "opacity": 35, "size": 80, "hardness": 20}}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(
        inspect(&mut app),
        json!({"mode": "subtract", "subtractEnabled": true, "opacity": 35.0, "size": 80.0, "hardness": 20.0, "overlayColor": "magenta"})
    );
    drag(&mut app, (400.0, 300.0), (400.0, 300.0), Modifiers::NONE);
    let (_, p) = app.session.journal.last().unwrap();
    assert_eq!((p["mode"].as_str(), p["opacity"].as_f64(), p["size"].as_f64(), p["hardness"].as_f64()), (Some("subtract"), Some(35.0), Some(80.0), Some(20.0)));

    // Set while another tool's brush is live: the Selection Brush's own brush takes it.
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let brush_tool = (*app.session.tools.brush).clone();
    assert_eq!(control(&mut app, "ui.set", json!({"selectionBrush": {"opacity": 60, "size": 150}}))["ok"], true);
    assert_eq!(*app.session.tools.brush, brush_tool, "the Brush tool's brush is left alone");
    assert_eq!((inspect(&mut app)["opacity"].as_f64(), inspect(&mut app)["size"].as_f64()), (Some(60.0), Some(150.0)));
    app.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    assert_eq!((app.session.tools.brush.opacity, app.session.tools.brush.size), (0.6, 150.0), "picking the tool brings them");
}
