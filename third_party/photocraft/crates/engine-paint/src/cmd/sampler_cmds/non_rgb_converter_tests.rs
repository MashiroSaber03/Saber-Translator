//! #17871: non-RGB sampler operations must not resolve an unused working-CMYK profile.

use super::*;

#[test]
fn non_rgb_readouts_never_call_the_working_profile_factory() {
    for (mode, depth) in [("cmyk", 8), ("cmyk", 16), ("cmyk", 32), ("grayscale", 8), ("lab", 8)] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 2, "height": 2, "mode": mode, "depth": depth})).unwrap();
        let mut calls = 0;
        let result = working_for_rgb(&session, |_| {
            calls += 1;
            CmykConverter::coated().clone()
        });
        assert!(result.is_none(), "{mode}, depth {depth}: keep the existing conversion path");
        assert_eq!(calls, 0, "{mode}, depth {depth}: no custom ICC read/parse");
    }
}

#[test]
fn no_document_does_not_resolve_the_working_profile() {
    let session = crate::session();
    let mut calls = 0;
    assert!(
        working_for_rgb(&session, |_| {
            calls += 1;
            CmykConverter::coated().clone()
        })
        .is_none()
    );
    assert_eq!(calls, 0);
}

#[test]
fn rgb_readouts_build_one_working_converter_at_every_depth() {
    for depth in [8, 16, 32] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 2, "height": 2, "depth": depth})).unwrap();
        let mut calls = 0;
        assert!(
            working_for_rgb(&session, |_| {
                calls += 1;
                CmykConverter::coated().clone()
            })
            .is_some()
        );
        assert_eq!(calls, 1, "RGB, depth {depth}");
    }
}

#[test]
fn native_sampler_commands_keep_document_inks_with_an_unreadable_working_profile() {
    for depth in [8, 16, 32] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 2, "height": 2, "mode": "cmyk", "depth": depth})).unwrap();
        session
            .edit("native inks", |doc, active| {
                doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 2, 2), &[0.1, 0.2, 0.3, 0.4, 1.0]);
                Ok(())
            })
            .unwrap();
        // A profile selected earlier can disappear before the next sampler read.
        use crate::color_cmds::ColorExt;
        session.color_mut().settings.working_cmyk = "sampler-unused-working-profile.icc".into();
        assert_eq!(add(&mut session, &json!({"x":0,"y":0})).unwrap()["point"]["cmyk"], json!([10, 20, 30, 40]));
        assert_eq!(move_point(&mut session, &json!({"index":0,"x":1,"y":1})).unwrap()["point"]["cmyk"], json!([10, 20, 30, 40]));
        assert_eq!(list(&mut session, &json!({})).unwrap()["samplers"][0]["cmyk"], json!([10, 20, 30, 40]));
    }
}
