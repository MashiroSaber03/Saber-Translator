//! #14488: the rows of Image › Apply Image. Scale and Offset show only for Add and Subtract (OK sends Scale 1 and
//! Offset 0 while they are hidden), Opacity is a whole percent with "%" and an arrow that opens a 0-100 slider, and
//! Preserve Transparency is greyed for a Background target and a single-channel target, enabled on a normal layer.

use crate::PhotocraftApp;
use craft::ui::dialog::DialogId;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::channel_cmds::ChannelTarget;
use serde_json::{Value, json};

const APPLY: &str = "image.applyImage";

type H = Harness<'static, Box<PhotocraftApp>>;

fn run(app: &mut PhotocraftApp, id: &str, params: Value) {
    app.run(id, params).unwrap_or_else(|e| panic!("{id}: {e}"));
}

/// An RGB document with a Background and a layer "Top" above it; `layer` is the active one.
fn document(layer: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    run(&mut app, "file.new", json!({"width": 64, "height": 48, "background": "#c86432", "name": "target"}));
    run(&mut app, "layer.new.layer", json!({"name": "Top"}));
    run(&mut app, "layer.select", json!({"name": layer}));
    app.sync_views();
    app
}

/// The Apply Image dialog open over `app`.
fn dialog(app: Box<PhotocraftApp>) -> (H, DialogId) {
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_context(ctx.clone()).with_size(egui::vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |_| app);
    h.run_steps(3);
    let reply = crate::menus::invoke(h.state_mut(), &ctx, APPLY, json!({})).unwrap();
    let want = reply["dialog"].as_str().expect("the reply names a dialog").to_owned();
    let id = h.state().framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|id| id.value().to_string() == want).expect("the dialog is open");
    h.run_steps(4);
    (h, id)
}

fn fields(h: &H, id: DialogId) -> Value {
    h.state().framework.dialogs.open_dialogs().into_iter().find(|open| open.id == id).and_then(|open| open.fields).expect("an open dialog")
}

fn set(h: &mut H, id: DialogId, key: &str, value: Value) {
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).unwrap_or_else(|e| panic!("{key}: {e}"));
    h.run_steps(3);
}

/// What OK sends: the fields without the dialog's own `__` keys.
fn sent(h: &H, id: DialogId) -> serde_json::Map<String, Value> {
    let Value::Object(map) = fields(h, id) else { panic!("the fields are an object") };
    map.into_iter().filter(|(k, _)| !k.starts_with("__")).collect()
}

/// The dialog's number field `label`: the Layers panel to the right has an Opacity field of its own.
fn spin<'a>(h: &'a H, label: &'a str) -> egui_kittest::Node<'a> {
    h.get_all_by_role_and_label(Role::SpinButton, label)
        .min_by(|a, b| a.rect().left().total_cmp(&b.rect().left()))
        .unwrap_or_else(|| panic!("no {label} field"))
}

fn shown(h: &H, label: &str) -> bool {
    h.query_by_role_and_label(Role::SpinButton, label).is_some()
}

fn preserve_disabled(h: &H) -> bool {
    h.get_by_role_and_label(Role::CheckBox, "Preserve Transparency").accesskit_node().is_disabled()
}

#[test]
fn scale_and_offset_show_only_for_add_and_subtract() {
    let (mut h, d) = dialog(document("Top"));
    assert_eq!(fields(&h, d)["blending"], "multiply");
    assert!(!shown(&h, "Scale") && !shown(&h, "Offset"), "hidden for the default Multiply");
    for (mode, visible) in [("add", true), ("normal", false), ("subtract", true), ("screen", false), ("difference", false)] {
        set(&mut h, d, "blending", json!(mode));
        assert_eq!(shown(&h, "Scale"), visible, "Scale with {mode}");
        assert_eq!(shown(&h, "Offset"), visible, "Offset with {mode}");
    }
}

#[test]
fn hidden_scale_and_offset_send_one_and_zero() {
    let (mut h, d) = dialog(document("Top"));
    let sent_now = sent(&h, d);
    assert_eq!(sent_now["scale"].as_f64(), Some(1.0));
    assert_eq!(sent_now["offset"].as_i64(), Some(0));
    set(&mut h, d, "blending", json!("add"));
    set(&mut h, d, "scale", json!(2.0));
    set(&mut h, d, "offset", json!(10));
    let with_add = sent(&h, d);
    assert_eq!(with_add["scale"].as_f64(), Some(2.0), "Add sends the Scale it shows");
    assert_eq!(with_add["offset"].as_i64(), Some(10));
    set(&mut h, d, "blending", json!("normal"));
    let with_normal = sent(&h, d);
    assert_eq!(with_normal["scale"].as_f64(), Some(1.0), "hidden Scale sends 1: {with_normal:?}");
    assert_eq!(with_normal["offset"].as_i64(), Some(0), "hidden Offset sends 0: {with_normal:?}");
}

#[test]
fn ok_sends_the_same_keys_and_values() {
    let (mut h, d) = dialog(document("Top"));
    set(&mut h, d, "blending", json!("normal"));
    set(&mut h, d, "opacity", json!(50));
    let params = sent(&h, d);
    let keys: Vec<&str> = params.keys().map(String::as_str).collect();
    for key in ["sourceLayer", "sourceChannel", "sourceInvert", "blending", "opacity", "scale", "offset", "preserveTransparency"] {
        assert!(keys.contains(&key), "{key} is sent: {keys:?}");
    }
    assert_eq!(params["blending"], "normal");
    assert_eq!(params["opacity"].as_f64(), Some(50.0));
    assert_eq!(params["preserveTransparency"], false);
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, d).unwrap();
    let st = h.state().session.active().unwrap();
    assert_eq!(st.history.undo_label(), Some("Apply Image"));
}

#[test]
fn opacity_is_a_whole_percent_with_a_slider_arrow() {
    let (mut h, d) = dialog(document("Top"));
    let field = spin(&h, "Opacity");
    assert_eq!(field.accesskit_node().numeric_value(), Some(100.0));
    let field_y = field.rect().center().y;
    assert!(h.query_all_by_label("%").any(|n| (n.rect().center().y - field_y).abs() < 4.0), "a % after the Opacity field");
    // The panels have sliders of their own: the arrow adds one, from 0 to 100.
    let before = h.query_all_by_role(Role::Slider).count();
    let arrow = h.get_all_by_role_and_label(Role::Button, "Slider").min_by(|a, b| a.rect().left().total_cmp(&b.rect().left())).expect("the Opacity arrow");
    assert!((arrow.rect().center().y - field_y).abs() < 4.0, "the arrow sits beside the Opacity field");
    arrow.click();
    h.run_steps(4);
    assert_eq!(h.query_all_by_role(Role::Slider).count(), before + 1, "the arrow opens a slider");
    let percent = |n: &egui_kittest::Node<'_>| n.accesskit_node().min_numeric_value() == Some(0.0) && n.accesskit_node().max_numeric_value() == Some(100.0);
    assert!(h.query_all_by_role(Role::Slider).any(|n| percent(&n)), "a 0-100 slider");
    assert_eq!(fields(&h, d)["opacity"], json!(100), "a whole percent");
}

#[test]
fn preserve_transparency_is_greyed_for_the_background() {
    let (h, _) = dialog(document("Background"));
    assert!(preserve_disabled(&h), "greyed with the Background targeted");
}

#[test]
fn preserve_transparency_is_enabled_on_a_layer() {
    let (h, _) = dialog(document("Top"));
    assert!(!preserve_disabled(&h), "enabled on a normal layer");
}

#[test]
fn preserve_transparency_is_greyed_for_a_single_channel() {
    let mut app = document("Top");
    app.session.active_mut().unwrap().channel_view.target = ChannelTarget::Color(0);
    let (h, _) = dialog(app);
    assert!(preserve_disabled(&h), "greyed with only Red targeted");
}

#[test]
fn rows_keep_the_measured_order() {
    let (mut h, d) = dialog(document("Top"));
    set(&mut h, d, "blending", json!("add"));
    let top = |role: Role, label: &str| h.get_by_role_and_label(role, label).rect().top();
    let order = [
        top(Role::ComboBox, "Layer"),
        top(Role::ComboBox, "Channel"),
        top(Role::CheckBox, "Invert"),
        top(Role::ComboBox, "Blending"),
        spin(&h, "Opacity").rect().top(),
        top(Role::SpinButton, "Scale"),
        top(Role::SpinButton, "Offset"),
        top(Role::CheckBox, "Preserve Transparency"),
        top(Role::CheckBox, "Mask…"),
    ];
    assert!(order.windows(2).all(|w| w[0] < w[1]), "rows top to bottom: {order:?}");
}
