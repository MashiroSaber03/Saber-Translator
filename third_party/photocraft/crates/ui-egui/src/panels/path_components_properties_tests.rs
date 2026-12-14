//! #13296: with path components selected (Path Selection), Properties' Transform shows W/H/X/Y of their box, and an
//! edit moves or scales only them, in one History step; with none selected it shows the active layer as before.

use egui::accesskit::Role;
use egui::{Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::Path;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const SAVED: &str = "Path 1";

/// The issue's document: 800 x 600, a pixel layer 100,100-300,250 (active), and the saved path "Path 1" (a square
/// 100,300-300,500 and a triangle 400,300 / 600,300 / 500,500) shown in the Paths panel, with Path Selection.
fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Pixels"})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
    app.run("edit.fill", json!({"color": "#2050c0"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    let square = json!({"closed": true, "knots": [[100, 300], [300, 300], [300, 500], [100, 500]]});
    let triangle = json!({"closed": true, "knots": [[400, 300], [600, 300], [500, 500]]});
    app.run("path.set", json!({"name": SAVED, "path": {"subpaths": [square, triangle]}})).unwrap();
    app.ui.selected_path = Some(SAVED.into());
    app.ui.tool = Tool::PathSelection;
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(800.0, 1600.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::properties::panel(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// A Path Selection click at `at` (document pixels).
fn click(h: &mut H, at: [f64; 2]) {
    tool_event(h.state_mut(), ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(h.state_mut(), ToolEvent::Up { x: at[0], y: at[1] }, Modifiers::NONE);
    h.run_steps(4);
}

/// The Transform field whose name is `label` (or starts with it), its value in px.
fn field(h: &H, label: &str) -> f64 {
    let names: Vec<String> = h.query_all_by_role(Role::SpinButton).filter_map(|n| n.accesskit_node().label().map(|l| l.to_string())).collect();
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l == label || l.starts_with(&format!("{label} "))))
        .and_then(|n| n.accesskit_node().numeric_value())
        .unwrap_or_else(|| panic!("no field {label}: {names:?}"))
}

fn type_into(h: &mut H, label: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l == label || l.starts_with(&format!("{label} "))))
        .unwrap_or_else(|| panic!("no field {label}"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
}

fn saved(h: &H) -> Path {
    h.state().session.active().unwrap().doc.paths.iter().find(|p| p.name == SAVED).unwrap().path.clone()
}

fn steps(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

#[test]
fn without_a_selected_component_transform_shows_the_active_layer() {
    let h = harness();
    assert_eq!((field(&h, "Width"), field(&h, "Height"), field(&h, "X position"), field(&h, "Y position")), (200.0, 150.0, 100.0, 100.0));
}

#[test]
fn a_selected_component_shows_its_box() {
    let mut h = harness();
    click(&mut h, [100.0, 400.0]);
    assert_eq!((field(&h, "Width"), field(&h, "Height"), field(&h, "X position"), field(&h, "Y position")), (200.0, 200.0, 100.0, 300.0), "the square's box");
}

#[test]
fn editing_the_fields_moves_or_scales_only_the_selected_component_in_one_step() {
    let mut h = harness();
    click(&mut h, [100.0, 400.0]);
    let (before_path, before_steps) = (saved(&h), steps(&h));
    let layer = h.state().session.active().unwrap().active_layer;
    type_into(&mut h, "X position", "150");
    assert_eq!(steps(&h), before_steps + 1, "one History step");
    let moved = saved(&h);
    assert_eq!(moved.subpaths[0].knots[0].anchor.x, 150.0, "the square moved to X 150");
    assert_eq!(moved.subpaths[1], before_path.subpaths[1], "the triangle stays");
    assert_eq!(h.state().session.active().unwrap().active_layer, layer, "the active layer stays");
    h.state_mut().ui.properties_linked = false;
    type_into(&mut h, "Width", "100");
    let scaled = saved(&h);
    let xs: Vec<f64> = scaled.subpaths[0].knots.iter().map(|k| k.anchor.x).collect();
    assert_eq!((xs.iter().copied().fold(f64::MAX, f64::min), xs.iter().copied().fold(f64::MIN, f64::max)), (150.0, 250.0), "W 100 from X 150");
    assert_eq!(scaled.subpaths[1], before_path.subpaths[1], "the triangle stays");
    assert_eq!((field(&h, "Width"), field(&h, "X position")), (100.0, 150.0), "the fields show the new box");
}

#[test]
fn a_typed_width_of_zero_keeps_at_least_one_pixel() {
    let mut h = harness();
    click(&mut h, [100.0, 400.0]);
    h.state_mut().ui.properties_linked = false;
    type_into(&mut h, "Width", "0");
    let xs: Vec<f64> = saved(&h).subpaths[0].knots.iter().map(|k| k.anchor.x).collect();
    let span = xs.iter().copied().fold(f64::MIN, f64::max) - xs.iter().copied().fold(f64::MAX, f64::min);
    assert!(span >= 1.0, "the square keeps a width: {span}");
    assert!(field(&h, "Width") >= 1.0, "the field shows the kept width");
}

/// A pixel layer whose vector mask is the square and the triangle, the mask targeted, with Path Selection.
fn masked_harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Masked"})).unwrap();
    let square = json!({"closed": true, "knots": [[100, 300], [300, 300], [300, 500], [100, 500]]});
    let triangle = json!({"closed": true, "knots": [[400, 300], [600, 300], [500, 500]]});
    app.run("layer.vectorMask.add", json!({"path": {"subpaths": [square, triangle]}})).unwrap();
    app.ui.vector_mask_target = true;
    app.ui.tool = Tool::PathSelection;
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(800.0, 1600.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::properties::panel(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

fn mask_path(h: &H) -> Path {
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().vector_mask.as_ref().unwrap().path.clone()
}

#[test]
fn a_selected_component_of_the_targeted_vector_mask_shows_and_edits_its_box() {
    let mut h = masked_harness();
    click(&mut h, [100.0, 400.0]);
    assert_eq!((field(&h, "X position"), field(&h, "Width")), (100.0, 200.0), "the square's box, above the mask's sections");
    let before = mask_path(&h);
    type_into(&mut h, "X position", "150");
    let moved = mask_path(&h);
    assert_eq!(moved.subpaths[0].knots[0].anchor.x, 150.0, "the square moved in the mask");
    assert_eq!(moved.subpaths[1], before.subpaths[1], "the triangle stays");
}
