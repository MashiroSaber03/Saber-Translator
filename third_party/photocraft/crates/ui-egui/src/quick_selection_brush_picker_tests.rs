//! #12928: with Quick Selection, the options-bar brush chip opens the compact tip editor of the reference application
//! (Size, Hardness, Spacing, the angle/roundness widget, Angle, Roundness and the "Size:" pen control) with no preset
//! list, no search field and no "Tolerance:" select. The Background Eraser keeps its popup with Tolerance, the painting
//! tools the Brush Preset picker.

use crate::app::framework::BuildApp as _;
use egui::accesskit::Role;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::bg_eraser_popup::{OFF, PEN_PRESSURE, size_control};
use crate::state::Tool;

/// Where the picker opens: from the options bar's chip, or on the canvas.
#[derive(Clone, Copy, Debug)]
enum Opened {
    Field,
    Canvas,
}

/// An app with `tool` picked, showing the bar's picker field and the canvas.
fn harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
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

fn open(h: &mut Harness<'static, Box<PhotocraftApp>>, how: Opened) {
    match how {
        Opened::Field => h.get_all_by_role(Role::ComboBox).next().expect("the closed brush field").click(),
        Opened::Canvas => {
            let c = h.state().last_canvas_rect.center();
            crate::brush_picker::open(h.state_mut(), [c.x, c.y]);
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

fn shows(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> bool {
    h.query_all_by_label(label).any(|n| !n.accesskit_node().is_hidden())
}

/// The number the spin field named `label` shows.
fn number(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> Option<f64> {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some(label)).and_then(|n| n.accesskit_node().numeric_value())
}

#[test]
fn the_chip_opens_the_compact_tip_editor_without_tolerance() {
    for how in [Opened::Field, Opened::Canvas] {
        let h = opened(Tool::QuickSelection, how);
        let order = ["Hardness", "Spacing", "Angle", "Roundness", "Size:"];
        for pair in order.windows(2) {
            assert!(top(&h, pair[0]) < top(&h, pair[1]), "{how:?}: {} above {}", pair[0], pair[1]);
        }
        for (label, want) in [("Hardness", 100.0), ("Spacing", 25.0), ("Angle", 0.0), ("Roundness", 100.0)] {
            assert_eq!(number(&h, label), Some(want), "{how:?}: {label}");
        }
        assert_eq!(size_control(&h.state().session.tools.brush), OFF, "{how:?}: \"Size:\" is Off");
        assert!(!shows(&h, "Tolerance:"), "{how:?}: no Tolerance select");
        assert!(h.query_by_label("Brush Preset Options").is_none(), "{how:?}: no gear");
        assert_eq!(h.query_all_by_role(Role::TextInput).filter(|n| !n.accesskit_node().is_hidden()).count(), 0, "{how:?}: no search field");
        assert_eq!(h.query_all_by_role(Role::ListBox).count(), 0, "{how:?}: no preset list");
    }
}

#[test]
fn the_size_pen_control_offers_off_pen_pressure_and_stylus_wheel() {
    let mut h = opened(Tool::QuickSelection, Opened::Field);
    h.get_by_label("Size:").click();
    h.run_steps(3);
    for entry in ["Off", "Pen Pressure", "Stylus Wheel"] {
        assert!(shows(&h, entry), "{entry} is offered");
    }
    h.get_by_label("Pen Pressure").click();
    h.run_steps(3);
    assert_eq!(size_control(&h.state().session.tools.brush), PEN_PRESSURE, "Pen Pressure is the brush's size control");
}

#[test]
fn a_typed_spacing_is_one_brush_edit() {
    let mut h = opened(Tool::QuickSelection, Opened::Field);
    let journal = h.state().session.journal.len();
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some("Spacing")).expect("the Spacing field").click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text("40".into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!((h.state().session.tools.brush.spacing - 0.4).abs() < 1e-4, "the typed Spacing applies");
    let ids: Vec<&str> = h.state().session.journal[journal..].iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["tools.setBrush"], "one brush edit");
}

#[test]
fn the_background_eraser_and_the_brush_keep_their_pickers() {
    let h = opened(Tool::BackgroundEraser, Opened::Canvas);
    assert!(shows(&h, "Tolerance:"), "the Background Eraser's popup keeps Tolerance");
    let h = opened(Tool::Brush, Opened::Field);
    assert!(!shows(&h, "Spacing"), "the Brush keeps the Brush Preset picker");
    assert!(h.query_by_label("Brush Preset Options").is_some(), "with its gear");
}
