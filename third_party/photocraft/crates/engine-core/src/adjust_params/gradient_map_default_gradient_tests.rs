//! The destructive Gradient Map captures the swatches from which it opens (#14686).

use photocraft_doc::LayerContent;

use super::*;
use crate::Session;
use crate::actions_cmds::{Action, ActionStep, ActionsExt};
use crate::jobs::Started;

const COMMAND: &str = "image.adjustments.gradientMap";

fn gray_fixture(s: &mut Session) {
    s.execute("file.new", json!({"width": 2, "height": 1, "depth": 8, "mode": "rgb"})).unwrap();
    s.edit("Gray samples", |doc, active| {
        let rect = doc.bounds();
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let format = surface.format();
        let pixels: Vec<_> = [16_u8, 240]
            .into_iter()
            .flat_map(|gray| {
                let v = f32::from(gray) / 255.0;
                photocraft_raster::from_rgba(&format, [v, v, v, 1.0])
            })
            .collect();
        surface.write_region(rect, &pixels);
        Ok(())
    })
    .unwrap();
}

fn colors(s: &mut Session, foreground: &str, background: &str) {
    s.execute("tools.setColors", json!({"foreground": foreground, "background": background})).unwrap();
}

fn sample(s: &mut Session, x: i32) -> [u8; 3] {
    let point = s.execute("document.sampleColor", json!({"x": x, "y": 0})).unwrap();
    std::array::from_fn(|c| (255.0 * point[c].as_f64().unwrap()).round() as u8)
}

fn measured_samples(s: &mut Session) {
    for (x, expected) in [(0, [9, 164, 0]), (1, [246, 252, 0])] {
        let actual = sample(s, x);
        assert!(actual.into_iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1), "pixel {x}: {actual:?}, expected {expected:?}");
    }
}

fn expected_source() -> Value {
    json!({"stops": [[0, "#00a000"], [1, "#ffff00"]], "midpoints": [0.5], "smoothness": 1.0, "method": "classic"})
}

#[test]
fn omitted_gradient_maps_the_two_measured_gray_pixels() {
    let mut s = crate::session();
    gray_fixture(&mut s);
    colors(&mut s, "#00a000", "#ffff00");
    s.execute(COMMAND, json!({})).unwrap();
    measured_samples(&mut s);
}

#[test]
fn the_start_route_records_the_resolved_source_and_replays_it_with_other_swatches() {
    let mut s = crate::session();
    gray_fixture(&mut s);
    colors(&mut s, "#00a000", "#ffff00");
    s.execute("actions.record", json!({"name": "Gradient swatches"})).unwrap();
    if let Started::Job(job) = s.start(COMMAND, Value::Null).unwrap() {
        s.wait_job(job).unwrap();
    }
    s.execute("actions.stop", json!({})).unwrap();
    let steps = s.execute("actions.get", json!({"action": "Gradient swatches"})).unwrap()["steps"].clone();
    assert_eq!(steps, json!([[COMMAND, {"source": expected_source()}]]));

    gray_fixture(&mut s);
    colors(&mut s, "#0000ff", "#ff0000");
    let played = s.execute("actions.play", json!({"action": "Gradient swatches"})).unwrap();
    assert!(played.get("failed").is_none(), "{played}");
    measured_samples(&mut s);
}

#[test]
fn the_smart_filter_rerenders_its_captured_source_and_keeps_legacy_plain_stops() {
    let mut s = crate::session();
    gray_fixture(&mut s);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    colors(&mut s, "#00a000", "#ffff00");
    if let Started::Job(job) = s.start(COMMAND, json!({})).unwrap() {
        s.wait_job(job).unwrap();
    }
    let st = s.active().unwrap();
    let LayerContent::Smart(smart) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else { panic!("a smart object") };
    let filter = &smart.smart_filters[0];
    assert_eq!(filter.command, COMMAND);
    assert_eq!(filter.params, json!({"source": expected_source()}));
    let captured = filter.params.clone();
    measured_samples(&mut s);

    colors(&mut s, "#0000ff", "#ff0000");
    s.execute("layer.smartFilter.setParams", json!({"index": 0, "params": captured})).unwrap();
    measured_samples(&mut s);
    // The actual Smart Filter adjustment editor replaces its complete settings.
    s.execute("layer.smartFilter.setParams", json!({"index": 0, "replace": true, "params": {"stops": [[0, "#ffffff"], [1, "#000000"]]}})).unwrap();
    assert!(sample(&mut s, 0)[0] > sample(&mut s, 1)[0], "legacy explicit stops still render");
    s.execute("layer.smartFilter.setParams", json!({"index": 0, "replace": true, "params": {}})).unwrap();
    assert_eq!(sample(&mut s, 0), [16; 3], "legacy empty filter keeps the original plain ramp");
}

#[test]
fn legacy_omission_and_explicit_null_keep_the_plain_ramp() {
    let mut s = crate::session();
    gray_fixture(&mut s);
    colors(&mut s, "#ff0000", "#0000ff");
    s.actions_mut().list.push(Action::new("Legacy Gradient Map", vec![ActionStep::new(COMMAND, json!({}))])).unwrap();
    let played = s.execute("actions.play", json!({"action": "Legacy Gradient Map"})).unwrap();
    assert!(played.get("failed").is_none(), "{played}");
    assert_eq!(sample(&mut s, 0), [16; 3]);
    s.execute(COMMAND, json!({"source": null})).unwrap();
    assert_eq!(sample(&mut s, 1), [240; 3]);
}

#[test]
fn explicit_gradients_and_the_adjustment_layer_default_keep_their_own_ramps() {
    let mut s = crate::session();
    gray_fixture(&mut s);
    colors(&mut s, "#ff0000", "#0000ff");
    let explicit = json!([[0, "#00ffff"], [1, "#00ffff"]]);
    s.execute(COMMAND, json!({"stops": explicit})).unwrap();
    assert_eq!(sample(&mut s, 0), [0, 255, 255]);
    s.execute(COMMAND, json!({"source": null, "stops": explicit})).unwrap();
    assert_eq!(sample(&mut s, 0), [0, 255, 255]);
    s.execute(COMMAND, json!({"source": {"stops": [[0, "#ffff00"], [1, "#ffff00"]], "smoothness": 0.2, "method": "linear"}})).unwrap();
    assert_eq!(sample(&mut s, 1), [255, 255, 0]);
    s.execute("layer.newAdjustmentLayer.gradientMap", json!({})).unwrap();
    let st = s.active().unwrap();
    let LayerContent::Adjustment(Adjustment::GradientMap { stops, source, .. }) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else {
        panic!("a Gradient Map adjustment layer")
    };
    assert_eq!(stops, &[(0.0, [0.0; 3]), (1.0, [1.0; 3])]);
    assert!(source.is_none());
}

#[test]
fn mask_swatches_do_not_replace_the_persistent_pixel_pair() {
    let mut s = crate::session();
    colors(&mut s, "#00a000", "#ffff00");
    s.tools.quick_mask(true);
    assert_eq!(gradient_map_default_source(gradient_map_swatches(&s.tools)), expected_source());
    s.tools.target_mask(true);
    assert_eq!(gradient_map_default_source(gradient_map_swatches(&s.tools)), expected_source());
}
