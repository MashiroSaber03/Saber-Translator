//! #18145: in Fixed Size, Width and Height each have their own unit. A unit picked on Width converts Width alone,
//! Height keeps its own; each unit stays across style switches and sessions, and settings saved with one shared
//! unit still load.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp;
use crate::state::{Tool, ToolOptions};

type H = Harness<'static, Box<PhotocraftApp>>;

/// The options bar of the Rectangular Marquee in Fixed Size `width` x `height` px on a 72 ppi document.
fn harness(width: f32, height: f32) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 200, "resolution": 72})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::RectMarquee;
    let o = &mut app.ui.tool_options;
    (o.marquee_style, o.marquee_width, o.marquee_height) = ("fixedSize".into(), width, height);
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1400.0, 360.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                crate::panels::options_bar(app, ui);
            }
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// The values the Fixed Size fields show, Width first: the bar's last two number fields (Feather comes before them).
fn shown(h: &H) -> Vec<f64> {
    let values: Vec<f64> = h.query_all_by_role(Role::SpinButton).filter_map(|n| n.accesskit_node().numeric_value()).collect();
    values[values.len().saturating_sub(2)..].to_vec()
}

/// Picks `unit` from the units menu of the field that shows `value`.
fn pick(h: &mut H, value: f64, unit: &str) {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().numeric_value() == Some(value)).unwrap().click_secondary();
    h.run_steps(3);
    h.get_by_label(unit).click();
    h.run_steps(4);
}

#[test]
fn a_unit_picked_on_width_converts_width_alone() {
    let mut h = harness(100.0, 64.0);
    assert_eq!(shown(&h), [100.0, 64.0]);
    pick(&mut h, 100.0, "Inches");
    let values = shown(&h);
    assert!((values[0] - 100.0 / 72.0).abs() < 1e-3, "100 px at 72 ppi shows as 1.3889 in, got {values:?}");
    assert_eq!(values[1], 64.0, "Height stays in pixels");
    let o = &h.state().ui.tool_options;
    assert_eq!((o.marquee_width, o.marquee_height), (100.0, 64.0), "a unit pick keeps the size in pixels");

    // Height's own pick leaves Width in inches.
    pick(&mut h, 64.0, "Millimeters");
    let values = shown(&h);
    assert!((values[0] - 100.0 / 72.0).abs() < 1e-3 && (values[1] - 64.0 / 72.0 * 25.4).abs() < 1e-2, "{values:?}");
}

#[test]
fn each_unit_stays_across_style_switches_and_sessions() {
    let mut h = harness(100.0, 64.0);
    pick(&mut h, 100.0, "Inches");
    let o = &mut h.state_mut().ui.tool_options;
    o.marquee_style = "normal".into();
    h.run_steps(2);
    let o = &mut h.state_mut().ui.tool_options;
    o.marquee_style = "fixedSize".into();
    h.run_steps(2);
    let o = h.state().ui.tool_options.clone();
    assert_eq!((o.marquee_unit.as_str(), o.marquee_height_unit()), ("inches", "pixels"));

    let saved: ToolOptions = serde_json::from_value(serde_json::to_value(&o).unwrap()).unwrap();
    assert_eq!((saved.marquee_unit.as_str(), saved.marquee_height_unit()), ("inches", "pixels"), "a new session keeps both units");
}

#[test]
fn settings_saved_with_one_unit_load_it_for_both_fields() {
    let mut old = serde_json::to_value(ToolOptions::default()).unwrap();
    let fields = old.as_object_mut().unwrap();
    fields.remove("marquee_height_unit");
    fields.insert("marquee_unit".into(), json!("mm"));
    let loaded: ToolOptions = serde_json::from_value(old).unwrap();
    assert_eq!((loaded.marquee_unit.as_str(), loaded.marquee_height_unit()), ("mm", "mm"));
}
