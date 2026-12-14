use craft::color_ui::ui::InfoMeasure;
use serde_json::json;

use super::{readings, sampler_rows};
use crate::PhotocraftApp;
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "resolution": 72})).unwrap();
    app
}

fn unit(app: &mut PhotocraftApp, value: &str) {
    app.run("prefs.set", json!({"path": "unitsAndRulers.rulers", "value": value})).unwrap();
}

#[test]
fn pointer_coordinates_use_the_info_panels_precision_in_each_ruler_unit() {
    let mut app = app();
    app.hover_doc = Some([49.5, 51.5]);
    let cases = [
        ("pixels", ["49", "51"]),
        ("inches", ["0.681", "0.708"]),
        ("cm", ["1.73", "1.80"]),
        ("mm", ["17.3", "18.0"]),
        ("points", ["49.0", "51.0"]),
        ("picas", ["4.08", "4.25"]),
        ("percent", ["12.3%", "17.0%"]),
    ];
    let mut actual = Vec::new();
    for (name, _) in cases {
        unit(&mut app, name);
        actual.push(readings(&mut app, &[]).position.unwrap().map(|label| label.as_str().to_owned()));
    }
    assert_eq!(actual, cases.map(|(_, coordinates)| coordinates));
}

#[test]
fn a_sampler_and_the_ruler_show_coordinates_in_the_same_units_as_the_pointer() {
    let mut app = app();
    unit(&mut app, "percent");
    app.hover_doc = Some([49.5, 51.5]);
    let pointer = readings(&mut app, &[]).position.unwrap();
    app.run("view.colorSamplers.add", json!({"x": 49, "y": 51})).unwrap();
    assert_eq!(sampler_rows(&mut app)[0].1, pointer);

    app.ui.tool = Tool::Ruler;
    app.run("image.analysis.rulerTool", json!({"start": [49, 51], "end": [69, 51]})).unwrap();
    let ruler = readings(&mut app, &[]);
    assert_eq!(ruler.position, Some(pointer));
    assert_eq!(ruler.extent.unwrap().map(|label| label.as_str().to_owned()), ["5", "0"]);
    let Some(InfoMeasure::Line { length, .. }) = ruler.measure else { panic!("the ruler length is displayed") };
    assert_eq!(length.as_str(), "5.00");
}
