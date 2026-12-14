//! A frame row shows two cells: the frame's own picture (grey, a white rect where its content sits) and the content
//! at the frame's aspect, with the content's badge (#20356).

use craft::layers::ui::thumbs::{LayerThumb, ThumbContents};
use craft::layers::ui::tree::{LayerInfo, LayerPart, LayerTree, ThumbBadge};
use craft::ui::primitives::textures::{ThumbRender, ThumbRequest, ThumbSource};
use egui::ColorImage;
use photocraft_doc::LayerId;
use serde_json::json;

use super::{PhotoLayers, PhotoThumbs};
use crate::PhotocraftApp;

/// An 800 x 500 document with a frame at 50..250 x 50..150, filled with a red layer when `filled`.
fn setup(filled: bool) -> (Box<PhotocraftApp>, LayerId) {
    setup_at(filled, 50)
}

/// The same with the frame's left edge at `x`.
fn setup_at(filled: bool, x: i64) -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 500})).unwrap();
    let content = filled.then(|| {
        let id = app.run("layer.new.layer", json!({"name": "Red"})).unwrap()["layer"].as_u64().unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
        id
    });
    let frame = app.run("layer.new.frame", json!({"x": x, "y": 50, "width": 200, "height": 100})).unwrap()["layer"].as_u64().unwrap();
    if let Some(content) = content {
        app.run("layer.frame.setContent", json!({"layer": frame, "content": content})).unwrap();
    }
    (app, LayerId(frame))
}

fn row(app: &PhotocraftApp, layer: LayerId) -> LayerInfo {
    let st = app.session.active().expect("open document");
    PhotoLayers::new(app, st, &Default::default(), false, None).info(&layer)
}

fn picture(app: &PhotocraftApp, key: &LayerThumb<LayerId>) -> ColorImage {
    let st = app.session.active().expect("open document");
    match PhotoThumbs::new(app, &st.doc).render(key, &ThumbRequest::for_cell(64.0, 1.0)) {
        ThumbRender::Ready(image) => image,
        _ => panic!("{key:?} renders a picture"),
    }
}

/// The pixel at fractions `(fx, fy)` of `image`.
fn at(image: &ColorImage, fx: f32, fy: f32) -> [u8; 4] {
    let [w, h] = image.size;
    let (x, y) = (((w as f32 * fx) as usize).min(w - 1), ((h as f32 * fy) as usize).min(h - 1));
    image.pixels[y * w + x].to_array()
}

#[test]
fn a_frame_row_has_no_cell_for_its_own_shape_and_carries_its_contents_badge() {
    for filled in [false, true] {
        let (app, frame) = setup(filled);
        let info = row(&app, frame);
        assert!(info.masks.iter().all(|m| m.part != LayerPart::VectorMask), "filled {filled}: the frame's shape has no third cell: {:?}", info.masks);
        let expected = filled.then_some(ThumbBadge::SmartObject);
        assert_eq!(info.thumb_badge, expected, "filled {filled}: the content cell carries the content's badge");
    }
}

#[test]
fn the_frame_cell_is_grey_with_a_white_rect_where_its_content_sits() {
    let (app, frame) = setup(true);
    let cell = picture(&app, &LayerThumb::pixels(frame, ThumbContents::EntireDocument));
    let grey = at(&cell, 0.9, 0.9);
    assert!(grey[0] == grey[1] && grey[1] == grey[2] && (100..=160).contains(&grey[0]), "outside the frame: mid grey, {grey:?}");
    assert_eq!(at(&cell, 0.19, 0.2), [255, 255, 255, 255], "the frame's place is white");

    let (app, empty) = setup(false);
    let cell = picture(&app, &LayerThumb::pixels(empty, ThumbContents::EntireDocument));
    assert_eq!(at(&cell, 0.19, 0.2), grey, "an empty frame has no white rect");
}

#[test]
fn the_content_cell_shows_the_content_at_the_frames_aspect() {
    let (app, frame) = setup(true);
    let cell = picture(&app, &LayerThumb::frame_content(frame, ThumbContents::EntireDocument));
    let [w, h] = cell.size;
    let aspect = w as f32 / h as f32;
    assert!((aspect - 2.0).abs() < 0.2, "the 200 x 100 frame's aspect, not the document's: {w} x {h}");
    let px = at(&cell, 0.5, 0.5);
    assert!(px[0] > 200 && px[1] < 60 && px[2] < 60, "the red content fills the cell: {px:?}");
}

#[test]
fn a_frame_running_past_the_canvas_keeps_its_aspect_in_the_content_cell() {
    let (app, frame) = setup_at(true, -100);
    let cell = picture(&app, &LayerThumb::frame_content(frame, ThumbContents::EntireDocument));
    let [w, h] = cell.size;
    let aspect = w as f32 / h as f32;
    assert!((aspect - 2.0).abs() < 0.2, "the whole 200 x 100 frame, not its part on the canvas: {w} x {h}");
}
