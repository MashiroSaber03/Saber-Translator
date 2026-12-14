//! #17328: Frame from Layers changes the clipping frame's size, never its content's placement.
use super::*;
use photocraft_geom::Rect;

fn fixture(depth: u32) -> (Session, LayerId, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width":600,"height":400,"depth":depth,"background":"white"})).unwrap();
    let (red, blue, empty) = s
        .edit("fixture", |doc, _| {
            let fmt = doc.pixel_format();
            let mut red = Layer::raster("Red", fmt);
            red.surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 130), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
            let mut blue = Layer::raster("Blue", fmt);
            blue.surface_mut().unwrap().fill_rect(Rect::new(300, 200, 420, 260), &photocraft_raster::from_rgba(&fmt, [0.0, 0.0, 1.0, 1.0]));
            let empty = Layer::raster("Empty", fmt);
            let ids = (red.id, blue.id, empty.id);
            doc.layers.extend([red, blue, empty]);
            Ok(ids)
        })
        .unwrap();
    s.execute("layer.select", json!({"layer":blue.0})).unwrap();
    (s, red, blue, empty)
}

fn frame<'a>(s: &'a Session, result: &Value) -> &'a Layer {
    s.active().unwrap().doc.layer(LayerId(result["layer"].as_u64().unwrap())).unwrap()
}

fn assert_pixel(s: &Session, x: i32, y: i32, expected: [f32; 4]) {
    let rendered = photocraft_compose::render(&s.active().unwrap().doc, Rect::new(x, y, x + 1, y + 1));
    for (got, want) in rendered.px.first().unwrap().iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "pixel ({x},{y}): {:?}", rendered.px);
    }
}

#[test]
fn edited_frame_clips_without_scaling_pixels_and_undoes_as_one_edit() {
    for depth in [8, 16, 32] {
        let (mut s, red, _, _) = fixture(depth);
        s.execute("layer.select", json!({"layer":red.0})).unwrap();
        let before = s.active().unwrap().history.past_len();
        let result = s.execute("layer.new.frameFromLayers", json!({"width":200,"height":40})).unwrap();
        assert_eq!(frame(&s, &result).frame.as_ref().unwrap().transform.m, [200.0, 0.0, 0.0, 40.0, 0.0, 70.0]);
        assert_eq!(s.active().unwrap().history.past_len(), before + 1);
        assert_pixel(&s, 100, 60, [1.0; 4]);
        assert_pixel(&s, 100, 90, [1.0, 0.0, 0.0, 1.0]);
        assert_pixel(&s, 20, 90, [1.0; 4]);
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), before);
        assert!(s.active().unwrap().doc.layer(red).is_some());
        assert_pixel(&s, 100, 60, [1.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn defaults_use_named_layer_union_background_and_existing_empty_policy_without_editing() {
    let (mut s, red, blue, empty) = fixture(8);
    let before = s.active().unwrap().history.past_len();
    let background = s.active().unwrap().doc.background().unwrap().id;
    for (p, expected) in [
        (json!({"layer":{"name":"Red"}}), Rect::new(50, 50, 150, 130)),
        (json!({"layer":background.0}), Rect::new(0, 0, 600, 400)),
        (json!({"layer":empty.0}), Rect::new(0, 0, 1920, 1080)),
    ] {
        let (name, bounds) = from_layers_defaults(&s, &p).unwrap();
        assert_eq!(name, "Frame 1");
        assert_eq!(bounds, expected);
        assert_eq!(s.active().unwrap().selected_layers(), &[blue]);
        assert_eq!(s.active().unwrap().history.past_len(), before);
    }
    s.execute("layer.select", json!({"layer":red.0})).unwrap();
    s.execute("layer.select", json!({"layer":blue.0,"mode":"add"})).unwrap();
    assert_eq!(from_layers_defaults(&s, &json!({})).unwrap().1, Rect::new(50, 50, 420, 260));
    let result = s.execute("layer.new.frameFromLayers", json!({})).unwrap();
    assert_eq!(result["frame"], json!([50, 50, 370, 210]));
}

#[test]
fn resized_union_keeps_its_centre_and_pixel_selection() {
    let (mut s, red, blue, _) = fixture(8);
    s.execute("layer.select", json!({"layer":red.0})).unwrap();
    s.execute("layer.select", json!({"layer":blue.0,"mode":"add"})).unwrap();
    let result = s.execute("layer.new.frameFromLayers", json!({"width":200,"height":100})).unwrap();
    assert_eq!(frame(&s, &result).frame.as_ref().unwrap().transform.m, [200.0, 0.0, 0.0, 100.0, 135.0, 105.0]);
    assert!(s.undo());
    s.execute("layer.select", json!({"layer":red.0})).unwrap();
    s.execute("layer.select", json!({"layer":blue.0,"mode":"add"})).unwrap();
    s.execute("select.rect", json!({"x":20,"y":30,"width":40,"height":50})).unwrap();
    let selection = s.active().unwrap().doc.selection.clone();
    // Preserve the original command's transform-frame policy for this unmeasured case:
    // a raster layer follows its pixel selection, rather than the full layer union.
    let st = s.active().unwrap();
    let legacy_bounds =
        st.selected_layers().iter().map(|id| crate::transform_cmds::transform_frame(&st.doc, st.doc.layer(*id).unwrap())).reduce(|a, b| a.union(&b)).unwrap();
    let result = s.execute("layer.new.frameFromLayers", json!({"width":200,"height":100})).unwrap();
    let transform = frame(&s, &result).frame.as_ref().unwrap().transform.m;
    assert_eq!(transform[0], 200.0);
    assert_eq!(transform[3], 100.0);
    assert_eq!(transform[4] + transform[0] / 2.0, (f64::from(legacy_bounds.x0) + f64::from(legacy_bounds.x1)) / 2.0);
    assert_eq!(transform[5] + transform[3] / 2.0, (f64::from(legacy_bounds.y0) + f64::from(legacy_bounds.y1)) / 2.0);
    assert_eq!(s.active().unwrap().doc.selection, selection);
}

#[test]
fn explicit_named_replay_sizes_only_that_layer_and_preserves_explicit_name() {
    let (mut s, _, blue, _) = fixture(8);
    let result = s.execute("layer.new.frameFromLayers", json!({"layer":{"name":"Red"},"name":"Hero","width":200})).unwrap();
    let f = frame(&s, &result);
    assert_eq!(f.name, "Hero");
    assert_eq!(f.frame.as_ref().unwrap().transform.m, [200.0, 0.0, 0.0, 80.0, 0.0, 50.0]);
    assert_eq!(f.children().unwrap().first().unwrap().name, "Red");
    assert!(s.active().unwrap().doc.layer(blue).is_some());
}

#[test]
fn special_background_and_empty_sources_can_resize_without_changing_their_old_defaults() {
    for empty in [false, true] {
        let (mut s, _, _, id) = fixture(8);
        let id = if empty { id } else { s.active().unwrap().doc.background().unwrap().id };
        let bounds = from_layers_defaults(&s, &json!({"layer":id.0})).unwrap().1;
        let result = s.execute("layer.new.frameFromLayers", json!({"layer":id.0,"width":100,"height":80})).unwrap();
        assert_eq!(
            frame(&s, &result).frame.as_ref().unwrap().transform.m,
            [100.0, 0.0, 0.0, 80.0, f64::from(bounds.width() - 100) / 2.0, f64::from(bounds.height() - 80) / 2.0]
        );
    }
}

#[test]
fn bad_sizes_and_named_targets_fail_before_grouping_or_changing_selection() {
    let (mut s, _, blue, _) = fixture(8);
    let history = s.active().unwrap().history.entries();
    let ids: Vec<_> = s.active().unwrap().doc.layers.iter().map(|layer| layer.id).collect();
    for bad_size in [json!(0), json!(-1), json!(300001), json!(1e300), Value::Null, json!("wide")] {
        for key in ["width", "height"] {
            let mut p = json!({"layer":"Red"});
            p[key] = bad_size.clone();
            assert!(s.execute("layer.new.frameFromLayers", p).is_err());
        }
    }
    assert!(from_layers_defaults(&s, &json!({"layer":"Missing"})).is_err());
    assert!(from_layers_defaults(&s, &json!({"layer":u64::MAX})).is_err());
    assert_eq!(s.active().unwrap().history.entries(), history);
    assert_eq!(s.active().unwrap().selected_layers(), &[blue]);
    assert_eq!(s.active().unwrap().doc.layers.iter().map(|layer| layer.id).collect::<Vec<_>>(), ids);
}

/// Synthetic bounds exercise only geometry, without allocating an image across the source span.
#[test]
fn requested_size_validates_the_final_frame_instead_of_the_source_span() {
    let bounds = Rect::new(0, 0, 300_100, 80);
    let f = from_layers_geometry(bounds, &json!({"width":200,"height":40})).unwrap();
    assert_eq!(f.transform.m, [200.0, 0.0, 0.0, 40.0, 149_950.0, 20.0]);
    assert!(f.valid());
    assert!(from_layers_geometry(bounds, &json!({})).is_err(), "the legacy source-size limit remains");
    assert!(from_layers_geometry(bounds, &json!({"height":40})).is_err(), "an omitted width still exceeds the final-frame limit");
    for invalid in [json!(0), json!(300001), json!("wide"), Value::Null] {
        assert!(from_layers_geometry(bounds, &json!({"width":invalid,"height":40})).is_err());
    }
    assert!(from_layers_geometry(Rect::new(700_000, 0, 700_080, 80), &json!({"width":40,"height":40})).is_err(), "final coordinate guards remain");
}
