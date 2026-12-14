//! #17607: an Indexed document's tab reads "(Index)" and a Bitmap document's "(Bitmap)", with no
//! bit depth; the other colour modes keep "(RGB/8)" and so on.

use serde_json::json;

use crate::PhotocraftApp;

use super::tab_title_at;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 40, "height": 30, "name": "oracle"})).unwrap();
    app
}

/// The document tab's title; the tab's modified mark is not part of the text.
fn title(app: &PhotocraftApp) -> String {
    tab_title_at(app, 0, 100.0)
}

fn indexed(app: &mut PhotocraftApp) {
    app.run("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false})).unwrap();
}

#[test]
fn an_indexed_document_names_its_mode_without_a_bit_depth() {
    let mut app = app();
    assert_eq!(title(&app), "oracle @ 100% (RGB/8)");

    indexed(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Index)");
}

#[test]
fn a_bitmap_document_names_its_mode_without_a_bit_depth() {
    let mut app = app();
    app.run("image.mode.grayscale", json!({})).unwrap();
    app.run("image.mode.bitmap", json!({"method": "threshold"})).unwrap();

    assert_eq!(title(&app), "oracle @ 100% (Bitmap)");
}

/// The measured label is the mode alone; a tab that also shows the active layer keeps it in front
/// (the conversion itself flattens the document back to its Background layer).
#[test]
fn the_layer_name_stays_in_front_of_the_indexed_label() {
    let mut app = app();
    indexed(&mut app);
    app.run("layer.new.layer", json!({})).unwrap();

    assert_eq!(title(&app), "oracle @ 100% (Layer 1, Index)");
}

#[test]
fn the_other_colour_modes_keep_their_bit_depth() {
    let mut app = app();
    app.run("image.mode.grayscale", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Gray/8)");

    app.run("image.mode.cmyk", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (CMYK/8)");

    app.run("image.mode.lab", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (Lab/8)");
}
