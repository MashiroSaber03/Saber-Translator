use super::*;

const POINTS: &str = "image.analysis.selectDataPoints";
const RECORD: &str = "image.analysis.recordMeasurements";

#[test]
fn data_points_defaults_select_each_key_once_in_measurement_log_order() {
    let reply = crate::session().execute(POINTS, json!({})).unwrap();
    let expected = COLUMNS.iter().map(|&(key, _)| key).collect::<Vec<_>>();
    assert_eq!(reply["selected"], json!(expected));
    for source in ["selection", "ruler", "count"] {
        assert_eq!(reply["dataPoints"][source], reply["available"][source]);
        assert!(reply["dataPoints"][source].as_array().unwrap().contains(&json!("count")));
    }
}

#[test]
fn data_points_legacy_lists_combine_shared_keys_and_patches_toggle_them_globally() {
    let mut s = crate::session();
    let applied = s.execute(POINTS, json!({"selection": ["label", "area"], "ruler": ["length"], "count": ["count"]})).unwrap();
    assert_eq!(applied["selected"], json!(["label", "count", "area", "length"]));
    assert_eq!(applied["dataPoints"]["selection"], json!(["label", "count", "area"]));
    assert_eq!(applied["dataPoints"]["ruler"], json!(["label", "count", "length"]));
    assert_eq!(applied["dataPoints"]["count"], json!(["label", "count"]));

    let changed = s.execute(POINTS, json!({"count": {"count": false}, "ruler": {"label": false}})).unwrap();
    assert_eq!(changed["selected"], json!(["area", "length"]));
    assert!(s.execute(POINTS, json!({"selection": {"area": false}, "ruler": ["area"]})).is_err());
    assert_eq!(s.execute(POINTS, json!({})).unwrap(), changed, "an invalid source update leaves the set intact");
}

#[test]
fn record_measurements_uses_the_same_common_choices_for_every_source() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 64, "background": "white"})).unwrap();
    s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
    s.execute("image.analysis.rulerTool", json!({"start": [10, 50], "end": [40, 10]})).unwrap();
    s.execute("count.add", json!({"x": 20, "y": 20})).unwrap();
    s.execute(POINTS, json!({"selection": ["label", "area"], "ruler": ["length"], "count": ["count"]})).unwrap();

    for (source, measurement) in [("selection", "area"), ("ruler", "length"), ("count", "count")] {
        let result = s.execute(RECORD, json!({"source": source})).unwrap();
        let values = &result["rows"][0]["values"];
        assert!(values["label"].is_string(), "{source}: {values}");
        assert!(values[measurement].is_number(), "{source}: {values}");
        assert!(values["document"].is_null(), "{source}: unchecked Common fields are omitted");
    }
}
