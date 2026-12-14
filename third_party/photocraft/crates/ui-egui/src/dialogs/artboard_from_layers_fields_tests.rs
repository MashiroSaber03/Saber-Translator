use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::ArtboardBackground;
use photocraft_geom::Rect;
use serde_json::json;

use crate::{PhotocraftApp, Services};

const COMMAND: &str = "layer.new.artboardFromLayers";

fn app_with_selected_layer() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 100, "height": 80})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 10, "y": 5, "width": 20, "height": 30})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app
}

#[test]
fn new_artboard_from_layers_focuses_the_name_and_makes_a_white_artboard() {
    let mut app = app_with_selected_layer();
    let spec = photocraft_engine::commands::find(COMMAND).unwrap();
    let params = super::params(&mut app, COMMAND, spec.params);
    let keys: Vec<_> = params.iter().map(|p| p.key.as_str()).collect();
    // The separate Preset field (#14575) belongs between Name and Width.
    assert!(matches!(keys.as_slice(), ["name", "width", "height"] | ["name", "preset", "width", "height"]), "unexpected fields: {keys:?}");

    let id = super::open(&mut app, COMMAND).unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(1200.0, 900.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::Dialog, "New Artboard from Layers").is_some());
    let fields = h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields();
    assert_eq!(fields.text("name"), Some("Artboard 1"));
    assert_eq!((fields.int("width"), fields.int("height")), (Some(20), Some(30)));
    assert!(!fields.contains("background") && !fields.contains("color"));

    h.event(egui::Event::Text("Print layout".into()));
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    let boards = h.state().session.active().unwrap().doc.artboards();
    assert_eq!(boards.len(), 1);
    let (_, name, board) = boards[0];
    assert_eq!(name, "Print layout");
    assert_eq!(board.rect, Rect::new(10, 5, 30, 35));
    assert_eq!(board.background, ArtboardBackground::White);
}

#[test]
fn artboard_from_layers_command_accepts_a_custom_background() {
    let mut app = app_with_selected_layer();
    app.session.execute(COMMAND, json!({"background": "custom", "color": "#00ff00"})).unwrap();
    let boards = app.session.active().unwrap().doc.artboards();
    assert_eq!(boards.len(), 1);
    assert_eq!(boards[0].2.background.rgba(), Some([0.0, 1.0, 0.0, 1.0]));
}
