use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

const COMMAND: &str = "image.analysis.selectDataPoints";

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _) = ControlRequest::new(method, params);
    let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else { panic!("{method} replies immediately") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

#[test]
fn data_points_submenu_has_only_a_checked_custom_item_and_opens_the_dialog() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();

    let menu = call(&mut app, "ui.menu.list", json!({}));
    let rows = menu.as_array().unwrap();
    let titled_path = json!(["Image", "Analysis", "Select Data Points"]);
    let data_points: Vec<_> = rows.iter().filter(|row| row["path"] == titled_path || row["id"] == COMMAND).collect();
    assert_eq!(data_points.len(), 1, "one entry and no separator: {data_points:?}");
    let custom = data_points[0];
    assert_eq!(custom["path"], titled_path);
    assert_eq!(custom["id"], COMMAND);
    assert_eq!(custom["label"], "Custom…");
    assert_eq!(custom["checked"], true);
    assert_eq!(custom["enabled"], true);
    assert_eq!(custom["shortcut"], Value::Null);

    let opened = call(&mut app, "ui.menu.invoke", json!({"id": custom["id"]}));
    assert_eq!(opened["dialog"], "dataPoints");
    assert!(app.dialog_open());
}

#[test]
fn data_points_submenu_keeps_the_engine_command_available_to_scripts() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let selected = call(&mut app, "engine.execute", json!({"id": COMMAND, "params": {"selection": ["area"], "ruler": [], "count": []}}));
    assert_eq!(selected["dataPoints"]["selection"], json!(["area"]));
    assert!(!app.dialog_open());
}
