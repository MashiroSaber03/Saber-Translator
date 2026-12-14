use crate::EngineError;
use serde_json::json;

#[test]
fn select_data_points_rejects_an_empty_result_without_changing_the_previous_set() {
    const COMMAND: &str = "image.analysis.selectDataPoints";
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    let partial = json!({"selection": [], "ruler": ["length"], "count": []});
    let result = session.execute(COMMAND, partial.clone()).unwrap();
    assert_eq!(result["dataPoints"], partial);

    for params in [json!({"selection": [], "ruler": [], "count": []}), json!({"ruler": {"length": false}})] {
        assert!(matches!(session.execute(COMMAND, params.clone()), Err(EngineError::BadParams { .. })), "{params} would empty the set");
        assert_eq!(session.execute(COMMAND, json!({})).unwrap()["dataPoints"], partial);
    }
}
