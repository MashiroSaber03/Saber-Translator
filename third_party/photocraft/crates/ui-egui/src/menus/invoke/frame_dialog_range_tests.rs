//! #17324: the Add Frame to Layer dialog of Convert to Frame takes 4 to 32000 px for Width and Height (a
//! value outside is clamped when the field is left) and reads `in`, `cm` and `%` (of the layer's
//! own width or height) at the document's resolution.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, Services};

const CMD: &str = "layer.frame.convert";

type H = Harness<'static, Box<PhotocraftApp>>;

/// A 600 x 400 px, 72 ppi document with an 80 x 60 shape layer at (200, 60), and the dialog open.
fn dialog() -> (H, craft::ui::dialog::DialogId, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 600, "height": 400})).unwrap();
    let layer = app.run("shape.create", json!({"kind": "rect", "rect": [200, 60, 80, 60], "fill": "#e07020"})).unwrap()["layer"].as_u64().unwrap();
    let reply = super::frame_convert_dialog(&mut app, CMD).unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(1200.0, 900.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let id = h
        .state()
        .framework
        .dialogs
        .open_dialogs()
        .into_iter()
        .map(|d| d.id)
        .find(|id| reply["dialog"] == json!(id.value().to_string()))
        .expect("the dialog is open");
    (h, id, layer)
}

fn number(h: &H, id: craft::ui::dialog::DialogId, key: &str) -> Option<f64> {
    h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).and_then(|d| d.fields().number(key))
}

/// Types `text` into the number field labelled `name` and leaves it with Tab.
fn type_and_tab(h: &mut H, name: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref().is_some_and(|l| l.trim_end_matches(':') == name))
        .unwrap_or_else(|| panic!("the {name} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
}

#[test]
fn opens_at_the_layers_size() {
    let (h, id, layer) = dialog();
    assert_eq!((number(&h, id, "width"), number(&h, id, "height")), (Some(80.0), Some(60.0)));
    let fields = h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().clone();
    assert!(
        matches!(fields.get("layer"), Some(craft::ui::patterns::form_dialogs::FieldValue::Json(v)) if *v == json!(layer)),
        "the layer is the dialog's target"
    );
}

#[test]
fn width_and_height_clamp_to_4_to_32000() {
    // (field, key, typed, kept)
    for (name, key, typed, kept) in
        [("Width", "width", "999999", 32_000.0), ("Width", "width", "0", 4.0), ("Height", "height", "-5", 4.0), ("Height", "height", "640", 640.0)]
    {
        let (mut h, id, _) = dialog();
        type_and_tab(&mut h, name, typed);
        assert_eq!(number(&h, id, key), Some(kept), "{name} {typed}");
    }
}

#[test]
fn units_convert_at_the_document_resolution_and_percent_of_the_layer() {
    // 72 ppi: 2 in = 144 px, 3 cm = 85.04 px; 50 % of the 80 px wide layer is 40 px and of its
    // 60 px height 30 px.
    for (name, key, typed, kept) in
        [("Width", "width", "2 in", 144.0), ("Height", "height", "3 cm", 3.0 / 2.54 * 72.0), ("Width", "width", "50%", 40.0), ("Height", "height", "50%", 30.0)]
    {
        let (mut h, id, _) = dialog();
        type_and_tab(&mut h, name, typed);
        let got = number(&h, id, key).unwrap();
        assert!((got - kept).abs() < 1e-6, "{name} {typed}: {got}, not {kept}");
    }
}

#[test]
fn ok_converts_the_layer_at_the_typed_size() {
    let (mut h, id, layer) = dialog();
    type_and_tab(&mut h, "Width", "2 in");
    let result = h.state_mut().framework.dialogs.get_by_id::<HostedParamDialog>(id).map(|d| d.fields().clone()).unwrap();
    let params = crate::dialogs::filter_dialog::command_params(CMD, &result);
    assert_eq!(params["width"], json!(144.0));
    h.state_mut().run(CMD, params).unwrap();
    let st = h.state().session.active().unwrap();
    let frame = st.doc.layer(photocraft_doc::LayerId(layer)).unwrap().frame.as_ref().unwrap().transform.m;
    assert_eq!((frame[0], frame[3]), (144.0, 60.0));
}
