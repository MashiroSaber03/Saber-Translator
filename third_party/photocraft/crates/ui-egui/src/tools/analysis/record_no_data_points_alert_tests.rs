//! #17407: Image › Analysis › Record Measurements with no data point enabled for the source shows the warning with
//! OK and Set Data Points…; the latter opens Select Data Points with the current set, whose OK only stores the set.

use craft::ui::dialog::{DialogId, StandardPrompt};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::json;

use super::NoDataPoints;
use crate::PhotocraftApp;

const RECORD: &str = "image.analysis.recordMeasurements";

fn app() -> (Box<PhotocraftApp>, egui::Context) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
    app.run("image.analysis.selectDataPoints", json!({"selection": [], "ruler": ["length", "angle"], "count": []})).unwrap();
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 100, "height": 50})).unwrap();
    let ctx = app.ctx().clone();
    (app, ctx)
}

fn rows(app: &mut PhotocraftApp) -> usize {
    app.run("measurementLog.list", json!({})).unwrap()["rows"].as_array().map_or(0, Vec::len)
}

/// The open alert: its id, and its message, paragraphs and buttons as shown.
fn alert(app: &PhotocraftApp) -> Option<(DialogId, String, Vec<String>, Vec<String>)> {
    let id = crate::dialogs::alerts::prompt_tagged::<NoDataPoints>(app)?;
    let prompt = app.framework.dialogs.get::<StandardPrompt>()?;
    let host = app.framework.host();
    let buttons = prompt.shown_buttons(host).into_iter().map(|(_, label)| label).collect();
    Some((id, prompt.shown_message(host), prompt.shown_paragraphs(host), buttons))
}

#[test]
fn record_measurements_shows_the_warning_with_ok_and_set_data_points() {
    let (mut app, ctx) = app();
    assert!(crate::menus::invoke(&mut app, &ctx, RECORD, json!({})).is_err());
    let (id, message, paragraphs, buttons) = alert(&app).expect("the warning is open");
    assert_eq!(message, "There are no measurement data points currently enabled for the Selection.");
    assert_eq!(paragraphs, ["Data points must be set before measurements can be recorded."]);
    assert_eq!(buttons, ["OK", "Set Data Points…"]);
    assert_eq!(rows(&mut app), 0, "nothing is recorded");

    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(alert(&app).is_none(), "OK closes it");
    assert!(app.framework.dialogs.get::<HostedParamDialog>().is_none(), "OK opens nothing");
}

#[test]
fn set_data_points_opens_select_data_points_whose_ok_only_stores_the_set() {
    let (mut app, ctx) = app();
    let _ = crate::menus::invoke(&mut app, &ctx, RECORD, json!({}));
    let (id, ..) = alert(&app).unwrap();
    app.framework.dialogs.set_json_field(&ctx, id, "choice", json!("alternate")).unwrap();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(alert(&app).is_none());

    let dialog = app.framework.dialogs.get::<HostedParamDialog>().map(craft::ui::dialog::StackDialog::id).expect("Select Data Points is open");
    // The current set: Ruler Length is ticked, Selection Area is not.
    let fields = serde_json::to_value(app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog).unwrap().fields()).unwrap();
    assert_eq!(fields["length"], json!(true), "{fields}");
    assert_ne!(fields["area"], json!(true), "{fields}");

    crate::dialogs::confirm(&mut app, &ctx, dialog).unwrap();
    assert_eq!(rows(&mut app), 0, "its OK records nothing");
    assert!(alert(&app).is_none(), "its OK does not record, so it does not warn again");
    let points = app.run("image.analysis.selectDataPoints", json!({})).unwrap();
    assert_eq!(points["dataPoints"]["ruler"], json!(["length", "angle"]), "its OK stores the set it shows: {points}");

    app.run("image.analysis.selectDataPoints", json!({"selection": ["area"], "ruler": [], "count": []})).unwrap();
    // Now Record Measurements records, as "Measurement 1".
    crate::menus::invoke(&mut app, &ctx, RECORD, json!({})).unwrap();
    assert_eq!(rows(&mut app), 1);
    assert!(alert(&app).is_none());
}
