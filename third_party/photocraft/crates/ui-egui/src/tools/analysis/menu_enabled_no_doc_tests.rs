use crate::state::Tool;
use crate::{PhotocraftApp, Services};
use serde_json::json;

const DATA_POINTS: &str = "image.analysis.selectDataPoints";
const RULER: &str = "image.analysis.rulerTool";
const COUNT: &str = "image.analysis.countTool";
const SCALE: &str = "image.analysis.setMeasurementScale";
const RECORD: &str = "image.analysis.recordMeasurements";
const MARKER: &str = "image.analysis.placeScaleMarker";

#[test]
fn analysis_menu_can_select_tools_without_a_document() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    let ctx = app.ctx().clone();

    for (id, tool) in [(RULER, Tool::Ruler), (COUNT, Tool::Count)] {
        assert!(crate::menus::is_enabled(&app, id), "{id} can select a tool before opening a document");
        crate::menus::invoke(&mut app, &ctx, id, json!({})).unwrap();
        assert_eq!(app.ui.tool, tool);
        assert!(!app.session.is_enabled(id), "the headless command still requires a document");
    }
    for id in [DATA_POINTS, SCALE, RECORD, MARKER] {
        assert!(!crate::menus::is_enabled(&app, id), "{id} is disabled without a document");
    }
    assert!(crate::menus::invoke(&mut app, &ctx, DATA_POINTS, json!({})).is_err());
    assert!(app.session.is_enabled(DATA_POINTS), "headless session measurement settings remain available");

    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    for id in [RULER, COUNT, DATA_POINTS, SCALE, RECORD, MARKER] {
        assert!(crate::menus::is_enabled(&app, id), "{id} is enabled with a document");
    }
}
