//! #14602: the Duplicate Layer dialog's rows. "Duplicate:" names the active layer (empty with several layers
//! selected); "As:" opens focused with the copy's name, and is shown greyed and empty with several layers; the
//! Destination rows follow their heading, with Name always shown and taking input only for Document = New.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::new_layer_ui::testing::{set, top};

type H = Harness<'static, Box<PhotocraftApp>>;

/// A document with the layers Ink and Paint, Paint active; `both` selects Ink too.
fn dialog(both: bool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    if both {
        app.run("layer.select", json!({"name": "Ink", "mode": "add"})).unwrap();
    }
    super::duplicate_layer_ui::open(&mut app).unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(900.0, 700.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// The read-only text of the "Duplicate:" row: the value of its label node that is not the caption.
fn duplicating(h: &H) -> String {
    h.query_all_by_role(Role::Label)
        .filter(|n| n.accesskit_node().label().as_deref() == Some("Duplicate"))
        .filter_map(|n| n.accesskit_node().value().map(|v| v.to_string()))
        .find(|v| v != "Duplicate")
        .unwrap_or_default()
}

fn field<'a>(h: &'a H, label: &'a str) -> egui_kittest::Node<'a> {
    h.get_by_role_and_label(Role::TextInput, label)
}

#[test]
fn one_layer_shows_its_name_and_the_copys_name_focused() {
    let h = dialog(false);
    assert!(h.query_all_by_role(Role::Label).any(|n| n.accesskit_node().label().as_deref() == Some("Duplicate")), "the Duplicate: row");
    assert_eq!(duplicating(&h), "Paint", "Duplicate: names the active layer");
    let r#as = field(&h, "As");
    assert!(r#as.is_focused(), "As: has the focus");
    assert_eq!(r#as.accesskit_node().value().as_deref(), Some("Paint copy"));
    assert!(!r#as.accesskit_node().is_disabled());
}

#[test]
fn several_layers_leave_duplicate_empty_and_as_greyed_and_empty() {
    let h = dialog(true);
    assert!(h.query_all_by_role(Role::Label).any(|n| n.accesskit_node().label().as_deref() == Some("Duplicate")), "the Duplicate: row");
    assert_eq!(duplicating(&h), "", "Duplicate: is empty with several layers");
    let r#as = field(&h, "As");
    assert!(r#as.accesskit_node().is_disabled(), "As: is greyed");
    assert_eq!(r#as.accesskit_node().value().as_deref(), Some(""), "and empty");
}

#[test]
fn the_destination_name_is_always_shown_and_takes_input_only_for_new() {
    let mut h = dialog(false);
    let heading = h.get_by_role_and_label(Role::Heading, "Destination").rect();
    let document = h.get_by_role_and_label(Role::ComboBox, "Document").rect();
    let name = field(&h, "Name").rect();
    assert!(heading.bottom() <= document.top() && document.bottom() <= name.top(), "Destination heads Document, then Name");
    assert!(field(&h, "Name").accesskit_node().is_disabled(), "Name is shown greyed for the source document");
    let id = top(h.state());
    set(h.state_mut(), id, "document", json!("new")).unwrap();
    h.run_steps(3);
    assert!(!field(&h, "Name").accesskit_node().is_disabled(), "Name takes input for Document = New");
}
