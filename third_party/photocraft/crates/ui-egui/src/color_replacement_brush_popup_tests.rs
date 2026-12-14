//! #11931: the Color Replacement tool's options-bar brush picker and its canvas right-click open the compact brush
//! popup, as in the reference application: Size, Hardness, Spacing, the tip widget, Angle, Roundness and the "Size:"
//! and "Tolerance:" pen selects, with no preset list, search field, gear menu or "+" button. Typed values out of range
//! take the closest value with the range alert; the Brush tool keeps its preset picker.

use crate::app::framework::BuildApp as _;
use egui::accesskit::Role;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::bg_eraser_popup::size_control;
use crate::state::Tool;

/// Where the picker opens: on the canvas by a right-click, or from the options bar's field.
#[derive(Clone, Copy, Debug)]
enum Opened {
    Canvas,
    Field,
}

/// An app with `tool` picked and reset (its measured brush and options), showing the canvas, the bar's picker field
/// and the dialogs.
fn harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, crate::tools::tool_reset::RESET, json!({})).unwrap();
    app.sync_views();
    let mut h = Harness::builder().with_size(vec2(1200.0, 900.0)).with_step_dt(1.0 / 60.0).with_context(app.ctx().clone()).build_app(
        |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            egui::CentralPanel::default().show(ui, |ui| {
                ui.horizontal(|ui| crate::brush_picker::show_field(ui, app, true));
                crate::canvas::testing::document_area(app, ui);
            });
            crate::dialogs::run(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// Opens the picker the way `how` says.
fn open(h: &mut Harness<'static, Box<PhotocraftApp>>, how: Opened) {
    match how {
        Opened::Canvas => {
            let c = h.state().last_canvas_rect.center();
            crate::brush_picker::open(h.state_mut(), [c.x, c.y]);
        }
        Opened::Field => {
            h.get_all_by_role(Role::ComboBox).next().expect("the closed brush field").click();
        }
    }
    h.run_steps(4);
}

fn opened(tool: Tool, how: Opened) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(tool);
    open(&mut h, how);
    h
}

/// The top edge of the visible control named `label`.
fn top(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> f32 {
    h.query_all_by_label(label).find(|n| !n.accesskit_node().is_hidden()).unwrap_or_else(|| panic!("{label} shows")).rect().min.y
}

/// The number the spin field named `label` shows.
fn number(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> f64 {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .and_then(|n| n.accesskit_node().numeric_value())
        .unwrap_or_else(|| panic!("the {label} field"))
}

/// Types `text` into the spin field named `label`, then Tab.
fn type_into(h: &mut Harness<'static, Box<PhotocraftApp>>, label: &str, text: &str) {
    let field = h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some(label));
    field.unwrap_or_else(|| panic!("the {label} field")).click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
}

fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().framework.dialogs.open_dialogs().len()
}

#[test]
fn both_ways_open_the_compact_popup_in_the_measured_order_with_its_defaults() {
    for how in [Opened::Canvas, Opened::Field] {
        let h = opened(Tool::ColorReplacement, how);
        let order = ["Hardness", "Spacing", "Angle", "Roundness", "Size:", "Tolerance:"];
        for pair in order.windows(2) {
            assert!(top(&h, pair[0]) < top(&h, pair[1]), "{how:?}: {} above {}", pair[0], pair[1]);
        }
        for (label, want) in [("Size", 13.0), ("Hardness", 100.0), ("Spacing", 25.0), ("Angle", 0.0), ("Roundness", 100.0)] {
            assert_eq!(number(&h, label), want, "{how:?}: {label}");
        }
        let app = h.state();
        assert_eq!(size_control(&app.session.tools.brush), crate::bg_eraser_popup::PEN_PRESSURE, "{how:?}: \"Size:\" is on Pen Pressure");
        assert!(!app.session.tools.brush.pressure_size, "{how:?}: the bar's pressure override stays off");
        assert_eq!(app.ui.tool_options.cr_tolerance_control, crate::bg_eraser_popup::OFF, "{how:?}: \"Tolerance:\" is Off");
        // One triangle: "Size:" is on Pen Pressure and "Tolerance:" is Off.
        let warnings: Vec<_> = h.query_all_by_label(crate::bg_eraser_popup::PRESSURE_WARNING).collect();
        assert_eq!(warnings.len(), 1, "{how:?}: one tablet warning");
        let size_select = top(&h, "Size:");
        assert!((warnings[0].rect().min.y - size_select).abs() < 24.0, "{how:?}: the warning sits next to \"Size:\"");
    }
}

#[test]
fn the_compact_popup_has_no_presets_search_gear_or_plus() {
    for how in [Opened::Canvas, Opened::Field] {
        let h = opened(Tool::ColorReplacement, how);
        assert!(h.query_all_by_label("Spacing").next().is_some(), "{how:?}: the popup is open");
        assert!(h.query_by_label("Brush Preset Options").is_none(), "{how:?}: no gear");
        assert!(h.query_by_label("New Brush Preset").is_none(), "{how:?}: no +");
        assert!(h.query_by_label("Brush Settings…").is_none(), "{how:?}: no settings button");
        assert_eq!(h.query_all_by_role(Role::TextInput).filter(|n| !n.accesskit_node().is_hidden()).count(), 0, "{how:?}: no search field");
        assert_eq!(h.query_all_by_role(Role::ListBox).count(), 0, "{how:?}: no preset list");
    }
}

/// Reads one field of the brush.
type BrushField = fn(&photocraft_engine::BrushSettings) -> f32;

#[test]
fn values_typed_out_of_range_take_the_closest_with_the_alert() {
    let cases: [(&str, &str, BrushField, f32); 4] = [
        ("Size", "9999", |b| b.size, 5000.0),
        ("Hardness", "150", |b| b.hardness, 1.0),
        ("Spacing", "0", |b| b.spacing, 0.01),
        ("Spacing", "2000", |b| b.spacing, 10.0),
    ];
    for how in [Opened::Canvas, Opened::Field] {
        for (label, typed, read, want) in cases {
            let mut h = opened(Tool::ColorReplacement, how);
            type_into(&mut h, label, typed);
            assert!((read(&h.state().session.tools.brush) - want).abs() < 1e-4, "{how:?} {label} {typed}: the closest value");
            assert_eq!(alerts(&h), 1, "{how:?} {label} {typed}: one range alert");
        }
    }
}

#[test]
fn a_spacing_in_range_opens_no_alert() {
    let mut h = opened(Tool::ColorReplacement, Opened::Canvas);
    type_into(&mut h, "Spacing", "40");
    assert!((h.state().session.tools.brush.spacing - 0.4).abs() < 1e-4);
    assert_eq!(alerts(&h), 0);
}

#[test]
fn the_tolerance_control_is_stored_with_the_tool_and_size_with_its_brush() {
    let mut h = opened(Tool::ColorReplacement, Opened::Canvas);
    let eraser_tolerance = h.state().ui.tool_options.bg_tolerance_control.clone();
    h.get_by_label("Tolerance:").click();
    h.run_steps(3);
    h.get_by_label("Stylus Wheel").click();
    h.run_steps(3);
    assert_eq!(h.state().ui.tool_options.cr_tolerance_control, crate::bg_eraser_popup::STYLUS_WHEEL);
    assert_eq!(h.state().ui.tool_options.bg_tolerance_control, eraser_tolerance, "the Background Eraser keeps its own");
    h.get_by_label("Size:").click();
    h.run_steps(3);
    h.get_by_label("Off").click();
    h.run_steps(3);
    assert_eq!(size_control(&h.state().session.tools.brush), crate::bg_eraser_popup::OFF, "\"Size:\" Off is the brush's");
    // The tool's brush and options travel with it: another tool and back keeps them.
    h.state_mut().ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(h.state_mut());
    h.state_mut().ui.tool = Tool::ColorReplacement;
    crate::paint_mouse::sync_tool_brush(h.state_mut());
    assert_eq!(size_control(&h.state().session.tools.brush), crate::bg_eraser_popup::OFF, "the Color Replacement brush keeps \"Size:\" Off");
    assert_eq!(h.state().ui.tool_options.cr_tolerance_control, crate::bg_eraser_popup::STYLUS_WHEEL);
    // Reset Tool gives the measured defaults back.
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, crate::tools::tool_reset::RESET, json!({})).unwrap();
    assert_eq!(h.state().ui.tool_options.cr_tolerance_control, crate::bg_eraser_popup::OFF);
    assert_eq!(size_control(&h.state().session.tools.brush), crate::bg_eraser_popup::PEN_PRESSURE);
}

#[test]
fn the_angle_field_is_the_brushs_angle() {
    let mut h = harness(Tool::ColorReplacement);
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 35}})).unwrap();
    h.run_steps(2);
    open(&mut h, Opened::Canvas);
    assert_eq!(number(&h, "Angle"), 35.0, "the popup shows the brush's angle");
    type_into(&mut h, "Angle", "-20");
    assert_eq!(h.state().session.tools.brush.angle, -20.0, "the popup edits the brush's angle");
    type_into(&mut h, "Roundness", "40");
    assert!((h.state().session.tools.brush.roundness - 0.4).abs() < 1e-4, "and its roundness");
}

#[test]
fn escape_closes_the_canvas_popup_and_opening_it_paints_nothing() {
    let mut h = harness(Tool::ColorReplacement);
    let history = h.state().session.active().unwrap().history.past_len();
    open(&mut h, Opened::Canvas);
    assert!(h.state().ui.brush_picker.is_some());
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(h.state().ui.brush_picker.is_none(), "Escape closes it");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history, "no stroke and no edit");
}

#[test]
fn the_brush_tool_keeps_its_preset_picker() {
    for how in [Opened::Canvas, Opened::Field] {
        let h = opened(Tool::Brush, how);
        assert!(h.query_by_label("Brush Preset Options").is_some(), "{how:?}: the gear");
        assert!(h.query_by_label("Tolerance:").is_none(), "{how:?}: no compact rows");
        assert!(h.query_by_label("Roundness").is_none(), "{how:?}");
    }
}
