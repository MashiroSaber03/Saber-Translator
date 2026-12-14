//! #17871: RGB pointer and sampler cells follow the working CMYK used by the picker.
//! The bundled default profile still differs from the issue's measured reference inks.

use craft::cms::convert::CmykConverter;
use photocraft_engine::color_cmds::ColorExt;
use serde_json::json;

use super::*;

fn app(color: &str, mode: &str, depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 8, "height": 8, "background": color, "mode": mode, "depth": depth})).unwrap();
    app.hover_doc = Some([3.5, 3.5]);
    app
}

fn picker(app: &PhotocraftApp, rgb: [u8; 3]) -> [u8; 4] {
    let converter = CmykConverter::new(app.session.color().working(photocraft_doc::ColorMode::Cmyk)).unwrap();
    converter.from_srgb(rgb.map(|v| f32::from(v) / 255.0)).map(|v| (v.clamp(0.0, 1.0) * 100.0).round() as u8)
}

#[test]
fn rgb_pointer_and_sampler_commands_follow_the_pickers_working_profile() {
    for (color, rgb) in [("#dc1e1e", [220, 30, 30]), ("#0000ff", [0, 0, 255]), ("#1ea01e", [30, 160, 30])] {
        for depth in [8, 16, 32] {
            let mut app = app(color, "rgb", depth);
            let default = picker(&app, rgb);
            app.run("edit.colorSettings", json!({"workingCmyk": "coated-fogra39"})).unwrap();
            let expected = picker(&app, rgb);
            assert_ne!(expected, default, "the selected profile has a visible effect for {color}");
            assert_eq!(readings(&mut app, &[]).color.unwrap().cmyk, expected, "pointer, depth {depth}");
            let added = app.run("view.colorSamplers.add", json!({"x": 3, "y": 3})).unwrap();
            assert_eq!(added["point"]["cmyk"], json!(expected));
            let moved = app.run("view.colorSamplers.move", json!({"index": 0, "x": 4, "y": 4})).unwrap();
            assert_eq!(moved["point"]["cmyk"], json!(expected));
            let listed = app.run("view.colorSamplers.list", json!({})).unwrap();
            assert_eq!(listed["samplers"][0]["cmyk"], json!(expected));
        }
    }
}

#[test]
fn changing_only_the_working_profile_refreshes_cached_sampler_cells() {
    let mut app = app("#0000ff", "rgb", 8);
    app.run("view.colorSamplers.add", json!({"x": 3, "y": 3})).unwrap();
    let before = sampler_readouts(&mut app);
    let revision = app.session.active().unwrap().revision;
    app.run("edit.colorSettings", json!({"workingCmyk": "coated-fogra39"})).unwrap();
    assert_eq!(app.session.active().unwrap().revision, revision, "working settings do not edit document pixels");
    let after = sampler_readouts(&mut app);
    assert!(!std::sync::Arc::ptr_eq(&before, &after));
    assert_ne!(before[0]["cmyk"], after[0]["cmyk"]);
    assert_eq!(after[0]["cmyk"], json!(picker(&app, [0, 0, 255])));
    assert!(std::sync::Arc::ptr_eq(&after, &sampler_readouts(&mut app)), "unchanged frames reuse the sample");
    app.run("edit.colorSettings", json!({"workingCmyk": "coated-cmyk"})).unwrap();
    assert_eq!(sampler_readouts(&mut app)[0]["cmyk"], before[0]["cmyk"]);
}

#[test]
fn native_cmyk_inks_do_not_change_with_the_working_profile() {
    for depth in [8, 16, 32] {
        let mut app = app("white", "cmyk", depth);
        app.session
            .edit("inks", |doc, active| {
                doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 8), &[0.1, 0.2, 0.3, 0.4, 1.0]);
                Ok(())
            })
            .unwrap();
        app.run("view.colorSamplers.add", json!({"x": 3, "y": 3})).unwrap();
        let before = sampler_readouts(&mut app);
        let pointer = readings(&mut app, &[]).color.unwrap().cmyk;
        app.run("edit.colorSettings", json!({"workingCmyk": "coated-fogra39"})).unwrap();
        assert_eq!(readings(&mut app, &[]).color.unwrap().cmyk, pointer);
        assert_eq!(sampler_readouts(&mut app)[0]["cmyk"], before[0]["cmyk"]);
        assert_eq!(pointer, [10, 20, 30, 40]);
    }
}

#[test]
fn other_document_modes_keep_their_existing_conversion() {
    for mode in ["grayscale", "lab"] {
        let mut app = app("#dc1e1e", mode, 8);
        let before = readings(&mut app, &[]).color.unwrap().cmyk;
        app.run("view.colorSamplers.add", json!({"x": 3, "y": 3})).unwrap();
        let samples = sampler_readouts(&mut app);
        app.run("edit.colorSettings", json!({"workingCmyk": "coated-fogra39"})).unwrap();
        assert_eq!(readings(&mut app, &[]).color.unwrap().cmyk, before);
        assert_eq!(sampler_readouts(&mut app)[0]["cmyk"], samples[0]["cmyk"]);
    }
}
