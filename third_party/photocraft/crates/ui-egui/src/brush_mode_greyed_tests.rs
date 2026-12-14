//! #11815: the Brush and Pencil Mode list greys what the active layer and document can't paint
//! with, as in the reference application: Behind and Clear on the Background, 14 entries in
//! 32-bit RGB, all but Threshold and Dissolve in Indexed, all but Threshold, Dissolve, Darken and
//! Lighten in Bitmap; there the first entry reads Threshold. Clicks, the wheel and ⇧−/⇧+ skip the
//! greyed entries, and `ui.inspect` reports them.

use craft::ui::patterns::blend_keys::BlendStep;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::BlendMode;
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::blend_keys::{fired, test_fired};
use crate::brush_mode_menu::{Item, PaintModes, choices, enabled};
use crate::state::Tool;

fn app(new: serde_json::Value, layer: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", new).unwrap();
    if layer {
        app.run("layer.new.layer", json!({})).unwrap();
    }
    app.ui.tool = Tool::Brush;
    app
}

/// The labels of the greyed options-bar choices, in list order.
fn greyed(app: &PhotocraftApp) -> Vec<&'static str> {
    let modes = PaintModes::of(app);
    choices().into_iter().filter(|(c, _)| modes.disabled.contains(c)).map(|(_, l)| l).collect()
}

#[test]
fn behind_and_clear_are_greyed_on_the_background_only() {
    let mut a = app(json!({"width": 40, "height": 30}), false);
    assert_eq!(greyed(&a), ["Behind", "Clear"]);
    a.run("layer.new.layer", json!({})).unwrap();
    assert!(greyed(&a).is_empty(), "a normal layer can take every mode");
}

#[test]
fn rgb_32_greys_the_fourteen_measured_entries() {
    let a = app(json!({"width": 40, "height": 30, "depth": 32}), true);
    assert_eq!(
        greyed(&a),
        [
            "Behind",
            "Clear",
            "Color Burn",
            "Linear Burn",
            "Screen",
            "Color Dodge",
            "Overlay",
            "Soft Light",
            "Hard Light",
            "Vivid Light",
            "Linear Light",
            "Pin Light",
            "Hard Mix",
            "Exclusion"
        ]
    );
}

#[test]
fn other_documents_keep_every_entry() {
    for (mode, depth) in [("rgb", 8), ("rgb", 16), ("cmyk", 8), ("lab", 8), ("grayscale", 8), ("grayscale", 16)] {
        let a = app(json!({"width": 40, "height": 30, "mode": mode, "depth": depth}), true);
        assert!(greyed(&a).is_empty(), "{mode} {depth}: {:?}", greyed(&a));
        assert!(!PaintModes::of(&a).threshold);
    }
}

#[test]
fn indexed_and_bitmap_keep_threshold_and_a_few_modes() {
    let enabled_labels = |a: &PhotocraftApp| {
        let modes = PaintModes::of(a);
        choices().into_iter().filter(|(c, _)| !modes.disabled.contains(c)).map(|(_, l)| l).collect::<Vec<_>>()
    };
    let mut a = app(json!({"width": 40, "height": 30}), false);
    a.run("image.mode.indexedColor", json!({})).unwrap();
    assert!(PaintModes::of(&a).threshold);
    assert_eq!(enabled_labels(&a), ["Normal", "Dissolve"], "Normal is the Threshold row");

    let mut a = app(json!({"width": 40, "height": 30}), false);
    a.run("image.mode.grayscale", json!({})).unwrap();
    a.run("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    assert!(PaintModes::of(&a).threshold);
    assert_eq!(enabled_labels(&a), ["Normal", "Dissolve", "Darken", "Lighten"]);
}

#[test]
fn the_canvas_menu_and_inspect_share_the_rule() {
    let a = app(json!({"width": 40, "height": 30, "depth": 32}), true);
    assert!(!enabled(&a, Item::Blend(BlendMode::Screen)) && enabled(&a, Item::Blend(BlendMode::Multiply)));
    // Other tools' lists are unchanged.
    let mut g = app(json!({"width": 40, "height": 30, "depth": 32}), true);
    g.ui.tool = Tool::Gradient;
    assert!(enabled(&g, Item::Blend(BlendMode::Screen)));
}

/// One ⇧+ (`Next`) or ⇧− (`Previous`) press.
fn press(a: &mut PhotocraftApp, step: BlendStep) {
    assert!(fired(a, &test_fired(step.into())), "{step:?} is taken");
}

#[test]
fn shift_plus_and_minus_skip_greyed_modes() {
    let mut a = app(json!({"width": 40, "height": 30}), false);
    a.run("tools.setBrush", json!({"brush": {"mode": "Dissolve"}})).unwrap();
    press(&mut a, BlendStep::Next);
    assert_eq!(a.session.tools.brush.mode, BlendMode::Darken, "Clear is skipped on the Background");
    assert!(!a.ui.tool_options.brush_clear);
    press(&mut a, BlendStep::Previous);
    assert_eq!(a.session.tools.brush.mode, BlendMode::Dissolve);
}

#[test]
fn shift_plus_and_minus_step_on_from_a_greyed_current_mode() {
    // Screen stays chosen after the document turns 32-bit, where it is greyed: the keys go to its
    // nearest neighbours that can paint, not to the ends of the list.
    let mut a = app(json!({"width": 40, "height": 30, "depth": 32}), true);
    a.run("tools.setBrush", json!({"brush": {"mode": "Screen"}})).unwrap();
    press(&mut a, BlendStep::Next);
    assert_eq!(a.session.tools.brush.mode, BlendMode::LinearDodge);
    a.run("tools.setBrush", json!({"brush": {"mode": "Screen"}})).unwrap();
    press(&mut a, BlendStep::Previous);
    assert_eq!(a.session.tools.brush.mode, BlendMode::Lighten);
}

fn bar(a: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1800.0, 900.0)).with_step_dt(1.0 / 60.0).build_app(|ui, app| crate::panels::options_bar(app, ui), a);
    h.run_steps(4);
    h
}

/// The options bar's Mode dropdown.
fn mode<'h>(h: &'h Harness<'static, Box<PhotocraftApp>>) -> egui_kittest::Node<'h> {
    h.get_by_role_and_label(Role::ComboBox, "Mode")
}

#[test]
fn the_open_list_greys_rows_and_ignores_clicks_on_them() {
    let mut h = bar(app(json!({"width": 40, "height": 30}), false));
    mode(&h).click();
    h.run_steps(3);
    assert!(h.get_by_label("Clear").accesskit_node().is_disabled());
    assert!(h.get_by_label("Behind").accesskit_node().is_disabled());
    assert!(!h.get_by_label("Multiply").accesskit_node().is_disabled());
    h.get_by_label("Clear").click();
    h.run_steps(3);
    assert!(!h.state().ui.tool_options.brush_clear, "a greyed row can't be picked");
}

#[test]
fn the_wheel_over_the_dropdown_skips_greyed_rows() {
    let mut a = app(json!({"width": 40, "height": 30}), false);
    a.run("tools.setBrush", json!({"brush": {"mode": "Dissolve"}})).unwrap();
    let mut h = bar(a);
    let at = mode(&h).rect().center();
    h.hover_at(at);
    h.run_steps(1);
    h.event(egui::Event::MouseWheel {
        source: egui::MouseWheelSource::Unknown,
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, -1.0),
        modifiers: egui::Modifiers::NONE,
        phase: egui::TouchPhase::Move,
    });
    h.run_steps(6);
    assert_eq!(h.state().session.tools.brush.mode, BlendMode::Darken);
    assert!(!h.state().ui.tool_options.brush_clear && !h.state().session.tools.brush.behind);
}

#[test]
fn indexed_names_the_first_entry_threshold() {
    let mut a = app(json!({"width": 40, "height": 30}), false);
    a.run("image.mode.indexedColor", json!({})).unwrap();
    let h = bar(a);
    assert_eq!(mode(&h).accesskit_node().value().as_deref(), Some("Threshold"));
}
