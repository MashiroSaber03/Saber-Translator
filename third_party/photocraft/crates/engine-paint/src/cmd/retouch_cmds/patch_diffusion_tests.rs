use super::{Document, EngineError, LayerId, Session, json, patch_preview};

fn fixture() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 32, "depth": 16, "mode": "rgb"})).unwrap();
    s.edit("Paint patch fixture", |doc, active| {
        let bounds = doc.bounds();
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let format = surface.format();
        let mut data = Vec::new();
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                let color = if (21..27).contains(&x) && (12..18).contains(&y) {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    let texture = ((x + y) % 3) as f32 * 0.04;
                    [0.2 + x as f32 * 0.004, 0.4 + y as f32 * 0.008, 0.5 + texture, 1.0]
                };
                data.extend(photocraft_raster::from_rgba(&format, color));
            }
        }
        surface.write_region(bounds, &data);
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 18, "y": 8, "width": 14, "height": 14})).unwrap();
    s
}

fn pixels(doc: &Document, layer: LayerId) -> Vec<f32> {
    doc.layer(layer).unwrap().surface().unwrap().read_region(doc.bounds())
}

#[test]
fn normal_patch_diffusion_preserves_the_existing_preview_and_committed_pixels() {
    for mode in ["source", "destination"] {
        let mut omitted = None;
        for diffusion in [None, Some(json!(1)), Some(json!(5)), Some(json!(7)), Some(json!(5.0))] {
            let mut s = fixture();
            let st = s.active().unwrap();
            let layer = st.active_layer.unwrap();
            let before = pixels(&st.doc, layer);
            let history = st.history.past_len();
            let revision = st.revision;
            let mut p = json!({"offset": [21, 0], "mode": mode});
            if let Some(value) = &diffusion {
                p["diffusion"] = value.clone();
            }

            let (preview, _) = patch_preview(&s, &p, u64::MAX, 1).unwrap();
            let st = s.active().unwrap();
            assert_eq!(st.history.past_len(), history);
            assert_eq!(st.revision, revision);
            assert!(pixels(&st.doc, layer) == before, "preview leaves the original pixels in place");

            s.execute("paint.patch", p).unwrap();
            let st = s.active().unwrap();
            let committed = pixels(&st.doc, layer);
            assert_eq!(st.history.past_len(), history + 1);
            assert!(committed != before, "{mode} actually patches the fixture");
            assert!(pixels(&preview, layer) == committed, "{mode} diffusion {diffusion:?}: exact preview matches the command");
            if let Some(expected) = &omitted {
                assert!(&committed == expected, "{mode} diffusion {diffusion:?}: pixels match the omitted value");
            } else {
                omitted = Some(committed);
            }
        }
    }
}

#[test]
fn invalid_explicit_diffusion_is_refused_before_patch_or_preview_changes_the_document() {
    let mut s = fixture();
    let st = s.active().unwrap();
    let layer = st.active_layer.unwrap();
    let before = pixels(&st.doc, layer);
    let history = st.history.past_len();
    let revision = st.revision;
    for invalid in [json!(null), json!(true), json!("5"), json!([5]), json!({}), json!(-1), json!(0), json!(8), json!(1.5)] {
        let p = json!({"offset": [21, 0], "diffusion": invalid});
        assert!(matches!(patch_preview(&s, &p, u64::MAX, 1), Err(EngineError::BadParams { msg, .. }) if msg.contains("`diffusion`")), "{p}");
        assert!(matches!(s.execute("paint.patch", p.clone()), Err(EngineError::BadParams { msg, .. }) if msg.contains("`diffusion`")), "{p}");
        let st = s.active().unwrap();
        assert_eq!(st.history.past_len(), history, "{p}");
        assert_eq!(st.revision, revision, "{p}");
        assert!(pixels(&st.doc, layer) == before, "{p}: no pixels changed");
    }
}
