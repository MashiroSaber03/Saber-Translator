use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::prefs::{GuidesGridAndSlices, SavedPrefsExt, gridline_range};
use serde_json::{Value, json};

use super::{apply_window, open_preferences};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

fn window(unit: &str, spacing: f64) -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut session = photocraft_engine::Session::new();
        session
            .execute(
                "prefs.set",
                json!({"values": {
                    "interface.language": "en",
                    "guidesGridAndSlices.gridUnit": unit,
                    "guidesGridAndSlices.gridlineEvery": spacing,
                }}),
            )
            .unwrap();
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), session, crate::Services::default());
        open_preferences(&mut app, "guidesGridAndSlices");
        app
    });
    h.run_steps(4);
    h
}

fn pick_unit(h: &mut H, name: &str) {
    h.query_all_by_role(Role::ComboBox)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':').eq_ignore_ascii_case("Grid unit")))
        .expect("Grid unit dropdown")
        .click();
    h.run_steps(2);
    h.get_by_label(name).click();
    h.run_steps(4);
}

fn field<'a>(h: &'a H, label: &str) -> egui_kittest::Node<'a> {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':').eq_ignore_ascii_case(label)))
        .unwrap_or_else(|| panic!("missing number field {label}"))
}

fn shown(h: &H, label: &str) -> String {
    field(h, label).accesskit_node().value().unwrap_or_default()
}

fn type_number(h: &mut H, label: &str, text: &str) {
    field(h, label).click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(4);
}

fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

fn dismiss_alert(h: &mut H) {
    h.get_by_role_and_label(Role::AlertDialog, "Preferences").get_by_label("OK").click();
    h.run_steps(4);
}

#[test]
fn the_grid_unit_converts_physical_spacing_and_clamps_without_an_alert() {
    let mut h = window("cm", 2.0);
    pick_unit(&mut h, "Inches");
    assert_eq!(shown(&h, "Gridline every"), "0.7874");
    pick_unit(&mut h, "Millimeters");
    assert_eq!(shown(&h, "Gridline every"), "20");
    pick_unit(&mut h, "Points");
    assert_eq!(shown(&h, "Gridline every"), "56.7");
    apply_window(h.state_mut()).unwrap();
    let grid = &h.state().session.prefs().guides_grid_and_slices;
    assert!((grid.gridline_every - 2.0 / 2.54 * 72.0).abs() < 0.000_001);
    assert_eq!(h.state().session.prefs().get("guidesGridAndSlices.gridUnit"), Some(json!("points")));

    let mut h = window("inches", 0.0625);
    pick_unit(&mut h, "Millimeters");
    assert_eq!(shown(&h, "Gridline every"), "10");
    assert!(alerts(&h).is_empty());
    pick_unit(&mut h, "Points");
    assert_eq!(shown(&h, "Gridline every"), "28.3");
    pick_unit(&mut h, "Pixels");
    assert_eq!(shown(&h, "Gridline every"), "28.346");
    pick_unit(&mut h, "Percent");
    assert_eq!(shown(&h, "Gridline every"), "28.35");
    h.get_by_label("Cancel").click();
    h.run_steps(4);
    assert_eq!(h.state().session.prefs().guides_grid_and_slices.gridline_every, 0.0625);
}

#[test]
fn typing_out_of_range_grid_values_clamps_and_names_the_limits() {
    let mut h = window("inches", 2.0);
    type_number(&mut h, "Gridline every", "0.02");
    let message = "A number between 0.06250 and 1000.00000 is required. Closest value inserted.";
    assert_eq!(alerts(&h), [message]);
    dismiss_alert(&mut h);
    assert_eq!(shown(&h, "Gridline every"), "0.0625");

    let subdivision_range = "An integer between 1 and 100 is required. Closest value inserted.";
    type_number(&mut h, "Subdivisions", "4.6");
    assert_eq!(alerts(&h), [subdivision_range]);
    dismiss_alert(&mut h);
    assert_eq!(shown(&h, "Subdivisions"), "5");

    type_number(&mut h, "Subdivisions", "100");
    assert!(alerts(&h).is_empty());
    assert_eq!(shown(&h, "Subdivisions"), "100");
    type_number(&mut h, "Subdivisions", "0");
    assert_eq!(alerts(&h), [subdivision_range]);
    dismiss_alert(&mut h);
    assert_eq!(shown(&h, "Subdivisions"), "1");
    apply_window(h.state_mut()).unwrap();
    let grid = &h.state().session.prefs().guides_grid_and_slices;
    assert_eq!(grid.gridline_every, 0.0625);
    assert_eq!(grid.subdivisions, 1);

    pick_unit(&mut h, "Pixels");
    assert_eq!(shown(&h, "Gridline every"), "1");
    pick_unit(&mut h, "Percent");
    assert_eq!(shown(&h, "Gridline every"), "1");
    assert!(alerts(&h).is_empty(), "only typed out-of-range values alert");
}

#[test]
fn prefs_set_checks_grid_spacing_against_the_final_unit_atomically() {
    const SPACING: &str = "guidesGridAndSlices.gridlineEvery";
    let mut session = photocraft_engine::Session::new();
    session
        .execute(
            "prefs.set",
            json!({"values": {
                "guidesGridAndSlices.gridUnit": "mm",
                "guidesGridAndSlices.gridlineEvery": 50000.0,
            }}),
        )
        .unwrap();
    let saved = session.prefs().guides_grid_and_slices.clone();

    assert!(session.execute("prefs.set", json!({"path": SPACING, "value": 1})).is_err());
    assert!(session.execute("prefs.set", json!({"path": SPACING, "value": "40"})).is_err());
    assert!(session.execute("prefs.set", json!({"path": "guidesGridAndSlices.gridUnit", "value": "pixels"})).is_err());
    assert!(session.execute("prefs.set", json!({"path": "guidesGridAndSlices", "value": {"gridUnit": "pixels", "gridlineEvery": 1001}})).is_err());
    assert_eq!(session.prefs().guides_grid_and_slices, saved, "a rejected update leaves both settings intact");

    let prefs = session.execute("prefs.set", json!({"path": "", "value": {"guidesGridAndSlices": {"gridUnit": "inches", "gridlineEvery": 0.0625}}})).unwrap();
    assert!(prefs.is_object());
    assert_eq!(session.execute("prefs.get", json!({"path": SPACING})).unwrap(), Value::from(0.0625));
}

#[test]
fn resetting_one_grid_setting_keeps_spacing_valid_for_the_resulting_unit() {
    const SPACING: &str = "guidesGridAndSlices.gridlineEvery";
    const UNIT: &str = "guidesGridAndSlices.gridUnit";
    let mut session = photocraft_engine::Session::new();
    session.load_prefs_json(r#"{"guidesGridAndSlices":{"gridUnit":"mm","gridlineEvery":3.5}}"#).unwrap();
    session.execute("prefs.set", json!({"path": "guidesGridAndSlices.subdivisions", "value": 5})).unwrap();
    assert_eq!(session.execute("prefs.get", json!({"path": SPACING})).unwrap(), 3.5, "unrelated edits preserve legacy spacing");
    assert_eq!(session.execute("prefs.reset", json!({"path": SPACING})).unwrap(), 10.0);
    assert_eq!(session.execute("prefs.get", json!({"path": UNIT})).unwrap(), "mm");

    session.execute("prefs.set", json!({"path": SPACING, "value": 50_000})).unwrap();
    let default_unit = GuidesGridAndSlices::default().grid_unit;
    assert_eq!(session.execute("prefs.reset", json!({"path": UNIT})).unwrap(), default_unit.name());
    assert_eq!(session.execute("prefs.get", json!({"path": SPACING})).unwrap(), gridline_range(default_unit).1);
}
