//! The Color Picker reads a targeted Multichannel spot's working Gray tone (#19722).

use super::PhotocraftApp;
use crate::canvas::testing::{clear_of_dialogs, click, frame};
use crate::color_picker_ui::{open_for_target, rgb_hex, testing::current};
use photocraft_doc::{AlphaChannel, Color, ColorMode, Document, Layer, PixelFormat, SampleType};
use photocraft_geom::{Rect, Size};
use photocraft_raster::Surface;
use serde_json::json;

/// A neutral grey within one level of the measured one: the exact Gray working-space curve is not
/// measured, and our Dot Gain 20% profile lands the midtone one level lighter (#969696).
fn assert_near_gray(hex: &str, expected: &str) {
    let levels =
        |hex: &str| -> Vec<i32> { (0..3).map(|i| i32::from_str_radix(&hex.trim_start_matches('#')[2 * i..2 * i + 2], 16).expect("a hex colour")).collect() };
    let (got, want) = (levels(hex), levels(expected));
    assert!(got.iter().all(|&level| level == got[0]), "{hex} is a neutral grey");
    assert!((got[0] - want[0]).abs() <= 1, "{hex} is within one level of {expected}");
}

#[test]
fn the_color_picker_samples_the_first_or_targeted_multichannel_ink_as_gray() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "mode": "rgb", "depth": 8, "background": "transparent"})).expect("make the RGB source");
    app.run("shape.create", json!({"kind": "rect", "rect": [0, 0, 100, 100], "fill": "#ff8000"})).expect("make the orange patch");
    app.run("shape.create", json!({"kind": "rect", "rect": [100, 0, 100, 100], "fill": "#00ffff"})).expect("make the cyan patch");
    app.run("image.mode.multichannel", json!({})).expect("convert the RGB image to spot inks");
    let state = app.session.active().expect("the Multichannel document");
    let magenta = &state.doc.channels[1];
    assert_eq!(magenta.name, "Magenta");
    assert_eq!(magenta.surface.pixel(50, 25)[0], 127.0 / 255.0, "source Green 128 is stored as Magenta ink 127");

    for (target, samples) in [
        (json!("composite"), vec![([50.0, 25.0], "#ffffff", 0.0), ([150.0, 25.0], "#000000", 100.0)]),
        (json!(1), vec![([50.0, 25.0], "#959595", 100.0 * 127.0 / 255.0)]),
    ] {
        app.run("channel.target", json!({"channel": target})).expect("target the visible inks");
        let id = open_for_target(&mut app, "foreground", "Foreground Color", [0.0; 3]).expect("open the Color Picker");
        frame(&mut app);
        for (point, expected, percent) in samples {
            clear_of_dialogs(&mut app, point);
            click(&mut app, point, egui::Modifiers::NONE);
            let color = current(&app, id).expect("the sampled color");
            let model = color.model.expect("the sampled tone retains its Gray value");
            assert_eq!(model.model, "gray");
            assert!((model.values[0] - percent).abs() < 0.01);
            assert_near_gray(&rgb_hex(color.color), expected);
        }
        crate::dialogs::testing::cancel(&mut app, id).expect("close the Color Picker");
    }
}

#[test]
fn the_color_picker_keeps_composite_sampling_when_multichannel_has_process_pixels() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let mut doc = Document::new("Process and spot", Size::new(80, 60), ColorMode::Multichannel, SampleType::U8);
    let mut process = Layer::raster("Process pixels", doc.pixel_format());
    process.surface_mut().expect("the raster layer").fill_rect(Rect::new(0, 0, 40, 40), &[1.0, 0.0, 1.0, 1.0]);
    doc.layers.push(process);
    let format = PixelFormat::new(ColorMode::Grayscale, SampleType::U8, false);
    let spot = Surface::with_default(format, &[1.0]);
    doc.channels.push(AlphaChannel { spot: Some((Color::BLACK, 0.0)), ..AlphaChannel::new("Spot ink", spot) });
    assert!(!doc.is_multichannel_inks_only(), "the document has process pixels as well as spot ink");
    app.session.add_document(doc, None);

    for target in [json!("composite"), json!(0)] {
        app.run("channel.target", json!({"channel": target})).expect("select the combined or spot target");
        let id = open_for_target(&mut app, "foreground", "Foreground Color", [0.0; 3]).expect("open the Color Picker");
        frame(&mut app);
        clear_of_dialogs(&mut app, [20.0, 20.0]);
        click(&mut app, [20.0, 20.0], egui::Modifiers::NONE);
        let color = current(&app, id).expect("the ordinary process pixel sample");
        assert_eq!(rgb_hex(color.color), "#ff00ff");
        assert!(color.model.is_none(), "the ordinary composite sample has no Gray metadata");
        crate::dialogs::testing::cancel(&mut app, id).expect("close the Color Picker");
    }
}

#[test]
fn the_color_picker_keeps_composite_color_in_an_rgb_document() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "transparent"})).expect("make the RGB source");
    app.run("shape.create", json!({"kind": "rect", "rect": [0, 0, 40, 40], "fill": "#ff8000"})).expect("make the orange patch");
    let id = open_for_target(&mut app, "foreground", "Foreground Color", [0.0; 3]).expect("open the Color Picker");
    frame(&mut app);
    clear_of_dialogs(&mut app, [20.0, 20.0]);
    click(&mut app, [20.0, 20.0], egui::Modifiers::NONE);
    let color = current(&app, id).expect("the sampled color");
    assert_eq!(rgb_hex(color.color), "#ff8000");
    assert!(color.model.is_none(), "the ordinary RGB sample has no Gray metadata");
}
