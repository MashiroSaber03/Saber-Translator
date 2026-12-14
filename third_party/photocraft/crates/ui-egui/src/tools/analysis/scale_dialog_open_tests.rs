use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog};
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::app::framework::BuildApp;
use crate::{PhotocraftApp, Services};

const COMMAND: &str = "image.analysis.setMeasurementScale";
type H = Harness<'static, Box<PhotocraftApp>>;

fn open(scale: Option<Value>) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    if let Some(scale) = scale {
        app.run(COMMAND, scale).unwrap();
    }
    let mut h = Harness::builder().with_size(egui::vec2(1000.0, 700.0)).build_app(|ui, app| crate::dialogs::run(app, ui), app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    h.run_steps(6);
    h
}

fn fields(h: &H) -> &DialogFields {
    h.state().framework.dialogs.get::<HostedParamDialog>().expect("Measurement Scale dialog is open").fields()
}

fn pixel_length_has_focus(h: &H) -> bool {
    h.query_all_by_role(Role::SpinButton).any(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Pixel Length") && n.is_focused())
}

#[test]
fn fresh_scales_open_on_custom_and_typing_replaces_the_selected_pixel_length() {
    let mut h = open(None);
    let f = fields(&h);
    assert_eq!((f.text("preset"), f.number("pixelLength"), f.number("logicalLength"), f.text("units")), (Some("custom"), Some(1.0), Some(1.0), Some("pixels")));
    for (role, label) in [(Role::SpinButton, "Pixel Length"), (Role::SpinButton, "Logical Length"), (Role::TextInput, "Logical Units")] {
        let field = h.query_all_by_role(role).find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == label));
        assert!(!field.unwrap_or_else(|| panic!("missing field {label}")).accesskit_node().is_disabled(), "{label} is editable");
    }
    assert!(pixel_length_has_focus(&h), "the first key goes to Pixel Length");
    h.event(egui::Event::Text("7".into()));
    h.run_steps(2);
    h.key_press(egui::Key::Tab);
    h.run_steps(2);
    assert_eq!(fields(&h).number("pixelLength"), Some(7.0), "typing replaces the entire opening value");
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    let scale = &h.state().session.active().unwrap().doc.measurement.scale;
    assert_eq!((scale.pixel_length, scale.logical_length, scale.units.as_str()), (7.0, 1.0, "pixels"));
}

#[test]
fn the_presets_list_offers_custom_and_omits_default() {
    let mut h = open(None);
    h.get_by_role(Role::ComboBox).click();
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::ListBoxOption, "Custom").is_some());
    assert!(h.query_by_role_and_label(Role::ListBoxOption, "Default").is_none());
}

#[test]
fn an_existing_scale_opens_editable_and_ok_keeps_it_without_a_history_step() {
    let mut h = open(Some(json!({"pixelLength": 125.0, "logicalLength": 3.5, "units": "cm"})));
    let f = fields(&h);
    assert_eq!((f.text("preset"), f.number("pixelLength"), f.number("logicalLength"), f.text("units")), (Some("custom"), Some(125.0), Some(3.5), Some("cm")));
    assert!(pixel_length_has_focus(&h));
    let steps = h.state().session.active().unwrap().history.past_len();
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert!(!h.state().dialog_open());
    let st = h.state().session.active().unwrap();
    let scale = &st.doc.measurement.scale;
    assert_eq!((scale.pixel_length, scale.logical_length, scale.units.as_str()), (125.0, 3.5, "cm"));
    assert_eq!(st.history.past_len(), steps);
    h.state_mut().run(COMMAND, json!({"preset": "default"})).unwrap();
    assert!(h.state().session.active().unwrap().doc.measurement.scale.is_default());
}
