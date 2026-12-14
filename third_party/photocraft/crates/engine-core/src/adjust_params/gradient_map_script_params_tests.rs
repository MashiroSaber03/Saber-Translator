use super::*;

#[test]
fn gradient_map_script_unknown_method_uses_classic() {
    let mut params = json!({"source": {"stops": [[-2, "#102030"], [2, "#ffcc33"]], "midpoints": [0.3], "smoothness": 0.8, "method": "classic"}});
    let classic = from_params("gradientMap", &params, None, ColorMode::Rgb).unwrap();
    params["source"].as_object_mut().unwrap().remove("method");
    assert_eq!(from_params("gradientMap", &params, None, ColorMode::Rgb).unwrap(), classic);
    for method in [json!("bogus"), json!(""), json!(42), Value::Null] {
        params["source"]["method"] = method;
        assert_eq!(from_params("gradientMap", &params, None, ColorMode::Rgb).unwrap(), classic);
    }
    params["source"]["method"] = json!("LINEAR");
    let linear = from_params("gradientMap", &params, None, ColorMode::Rgb).unwrap();
    assert_ne!(linear, classic);
    assert_eq!(to_params(&linear)["source"]["method"], "linear");
}

#[test]
fn gradient_map_script_accepts_the_existing_maximum_stop_count() {
    let stops = (0..64).map(|i| json!([f64::from(i) / 63.0, "#00ff00"])).collect::<Vec<_>>();
    for params in [json!({"stops": stops}), json!({"source": {"stops": stops}})] {
        let actual = from_params("gradientMap", &params, None, ColorMode::Rgb).unwrap();
        assert_eq!(to_params(&actual)["stops"].as_array().unwrap().len(), 64);
    }
}
