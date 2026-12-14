//! #17407: Record Measurements with no data point enabled for the source it records refuses with the reference
//! application's alert text, records nothing and does not use up a label number. Ruler and Count get the same check,
//! naming their tool.

use super::*;

const RECORD: &str = "image.analysis.recordMeasurements";
const POINTS: &str = "image.analysis.selectDataPoints";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 120, "background": "white"})).unwrap();
    s
}

fn log_len(s: &mut Session) -> usize {
    s.execute("measurementLog.list", json!({})).unwrap()["rows"].as_array().map_or(0, Vec::len)
}

fn message(e: &EngineError) -> String {
    e.to_string()
}

#[test]
fn a_selection_with_only_ruler_points_on_warns_and_records_nothing() {
    let mut s = session();
    s.execute(POINTS, json!({"selection": [], "ruler": ["length", "angle"], "count": []})).unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 100, "height": 50})).unwrap();

    let e = s.execute(RECORD, json!({})).unwrap_err();
    assert_eq!(
        message(&e),
        "There are no measurement data points currently enabled for the Selection.\nData points must be set before measurements can be recorded."
    );
    assert!(message(&e).starts_with(NO_DATA_POINTS));
    assert_eq!(log_len(&mut s), 0, "no empty row");

    // The label number was not used up: after setting a point, the first row is "Measurement 1".
    s.execute(POINTS, json!({"selection": ["label", "area"]})).unwrap();
    let r = s.execute(RECORD, json!({})).unwrap();
    assert_eq!(r["rows"][0]["values"]["label"], json!("Measurement 1"), "{r}");
    assert_eq!(log_len(&mut s), 1);
}

#[test]
fn ruler_and_count_get_the_same_check_with_their_tool_name() {
    let mut s = session();
    s.execute(POINTS, json!({"selection": ["area"], "ruler": [], "count": []})).unwrap();
    s.execute("image.analysis.rulerTool", json!({"start": [10, 50], "end": [40, 10]})).unwrap();
    let e = s.execute(RECORD, json!({"source": "ruler"})).unwrap_err();
    assert_eq!(message(&e), format!("{NO_DATA_POINTS}Ruler Tool.\n{NO_DATA_POINTS_DETAIL}"));

    s.execute("count.add", json!({"x": 20, "y": 20})).unwrap();
    let e = s.execute(RECORD, json!({"source": "count"})).unwrap_err();
    assert_eq!(message(&e), format!("{NO_DATA_POINTS}Count Tool.\n{NO_DATA_POINTS_DETAIL}"));
    assert_eq!(log_len(&mut s), 0);

    // With a point on, each source records as before.
    s.execute(POINTS, json!({"ruler": ["length"], "count": ["count"]})).unwrap();
    assert!(s.execute(RECORD, json!({"source": "ruler"})).is_ok());
    assert!(s.execute(RECORD, json!({"source": "count"})).is_ok());
    assert_eq!(log_len(&mut s), 2);
}

#[test]
fn a_source_that_has_points_records_whatever_the_other_sources_hold() {
    let mut s = session();
    s.execute(POINTS, json!({"selection": ["area"], "ruler": [], "count": []})).unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 100, "height": 50})).unwrap();
    let r = s.execute(RECORD, json!({})).unwrap();
    assert_eq!(r["rows"][0]["values"]["area"], json!(5000.0), "{r}");
}
