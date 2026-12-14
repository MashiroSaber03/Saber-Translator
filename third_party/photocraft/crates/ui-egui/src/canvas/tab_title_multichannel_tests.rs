//! #19854: a Multichannel document's tab names its first active ink, "(Cyan/8)", not the mode;
//! Quick Mask keeps "(Quick Mask/8)".

use serde_json::json;

use crate::PhotocraftApp;

use super::tab_title_at;

fn multichannel(from: &str, depth: u8) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 100, "name": "oracle", "depth": depth})).unwrap();
    if from != "rgb" {
        app.run(&format!("image.mode.{from}"), json!({})).unwrap();
    }
    app.run("image.mode.multichannel", json!({})).unwrap();
    app
}

fn title(app: &PhotocraftApp) -> String {
    tab_title_at(app, 0, 100.0)
}

fn quick_mask(app: &mut PhotocraftApp, on: bool) {
    app.run("select.editInQuickMaskMode", json!({"on": on})).unwrap();
}

#[test]
fn the_tab_names_the_first_ink_after_the_conversion() {
    for (from, depth) in [("rgb", 8), ("rgb", 16), ("cmyk", 8)] {
        let app = multichannel(from, depth);
        assert_eq!(title(&app), format!("oracle @ 100% (Cyan/{depth})"), "{from} {depth}");
    }
}

#[test]
fn an_alpha_channel_behind_the_inks_does_not_change_the_name() {
    let mut app = multichannel("rgb", 8);
    app.run("channel.new", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Cyan/8)");
}

#[test]
fn a_single_targeted_ink_is_named() {
    let mut app = multichannel("rgb", 8);
    app.run("channel.target", json!({"channel": 1})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Magenta/8)");
}

#[test]
fn quick_mask_keeps_its_title() {
    for depth in [8, 16] {
        let mut app = multichannel("rgb", depth);
        quick_mask(&mut app, true);
        assert_eq!(title(&app), format!("oracle @ 100% (Quick Mask/{depth})"));
        quick_mask(&mut app, false);
        assert_eq!(title(&app), format!("oracle @ 100% (Cyan/{depth})"), "leaving Quick Mask names the ink again");
    }
}

#[test]
fn other_modes_keep_their_titles() {
    for (command, label) in [("image.mode.grayscale", "Gray"), ("image.mode.cmyk", "CMYK"), ("image.mode.lab", "Lab")] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 200, "height": 100, "name": "oracle", "depth": 8})).unwrap();
        app.run(command, json!({})).unwrap();
        assert_eq!(title(&app), format!("oracle @ 100% ({label}/8)"), "{command}");
    }
}
