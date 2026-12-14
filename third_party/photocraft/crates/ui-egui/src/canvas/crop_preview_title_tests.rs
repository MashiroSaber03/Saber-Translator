//! #17662: while a crop is pending in default mode the document tab names the Crop Preview layer
//! in place of the active layer, at depth 8 whatever the document's depth. Classic Mode, the
//! untouched default frame and the title after commit or cancel name the active layer and the
//! real depth.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

use super::tab_title_at;

/// A 32 × 32 document named "oracle" at `depth` bits with a layer "Quads" over its Background, and
/// the Crop tool picked with its untouched default frame.
fn app(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 32, "name": "oracle", "depth": depth})).unwrap();
    app.run("layer.new.layer", json!({"name": "Quads"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::Crop;
    app
}

fn title(app: &PhotocraftApp) -> String {
    tab_title_at(app, 0, 100.0)
}

/// Draws a crop frame from (4, 4) to (28, 28): a pending crop.
fn draw_crop(app: &mut PhotocraftApp) {
    tool_event(app, ToolEvent::Down { x: 4.0, y: 4.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 16.0, y: 16.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: 28.0, y: 28.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 28.0, y: 28.0 }, Modifiers::NONE);
    assert!(crate::crop_ui::pending(app), "the drag draws a pending frame");
}

#[test]
fn a_pending_crop_names_crop_preview_at_depth_8_for_every_depth() {
    for depth in [8, 16, 32] {
        let mut app = app(depth);
        assert_eq!(title(&app), format!("oracle @ 100% (Quads, RGB/{depth})"), "the untouched default frame keeps the title");

        draw_crop(&mut app);
        assert_eq!(title(&app), "oracle @ 100% (Crop Preview, RGB/8)", "{depth}-bit document");
    }
}

#[test]
fn a_lab_16_bit_crop_reads_8_bits_and_commits_at_16() {
    let mut app = app(16);
    app.run("image.mode.lab", json!({})).unwrap();
    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Crop Preview, Lab/8)");

    assert!(crate::crop_ui::apply(&mut app), "the crop commits");
    assert_eq!(title(&app), "oracle @ 100% (Quads, Lab/16)", "the committed document keeps its depth");
}

#[test]
fn cancel_brings_the_active_layer_and_depth_back() {
    let mut app = app(16);
    draw_crop(&mut app);
    crate::crop_ui::discard(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Quads, RGB/16)");
}

#[test]
fn a_background_only_document_names_crop_preview_too() {
    let mut app = app(16);
    app.run("layer.delete", json!({})).unwrap();
    assert_eq!(title(&app), "oracle @ 100% (RGB/16)");

    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Crop Preview, RGB/8)");
}

#[test]
fn classic_mode_keeps_the_active_layer_and_depth() {
    let mut app = app(16);
    app.ui.tool_options.crop.shield.classic_mode = true;
    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Quads, RGB/16)");
}

/// Only the document being cropped changes; CMYK was not measured and keeps today's title.
#[test]
fn other_tabs_and_unmeasured_modes_keep_their_title() {
    let mut app = app(16);
    app.run("file.new", json!({"width": 32, "height": 32, "name": "other", "depth": 16})).unwrap();
    app.sync_views();
    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Quads, RGB/16)", "the tab of the document not being cropped");

    let mut app = self::app(8);
    app.run("image.mode.cmyk", json!({})).unwrap();
    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Quads, CMYK/8)");
}

/// Two colour channels targeted together were not measured: the title keeps the active layer and depth.
#[test]
fn two_targeted_colour_channels_keep_the_title() {
    let mut app = app(16);
    app.run("channel.target", json!({"channel": {"color": "red", "colors": [0, 1]}})).unwrap();
    draw_crop(&mut app);
    assert_eq!(title(&app), "oracle @ 100% (Quads, RGB/16)");
}
