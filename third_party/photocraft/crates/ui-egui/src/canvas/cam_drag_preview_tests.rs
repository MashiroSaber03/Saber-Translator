//! Content-Aware Move drag (#12195): the source stays, a copy of the selected pixels follows the
//! outline, and a readout beside the pointer shows the offset. The filled result stays on the
//! Transform On Drop box. Release still runs `paint.contentAwareMove`.

use photocraft_doc::Document;
use serde_json::json;

use super::{drag_doc, step};
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;

fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("paint.pencil", json!({"points": [[55, 55]], "size": 6, "hardness": 100, "color": "#0000ff"})).unwrap();
    app.run("select.rect", json!({"x": 40, "y": 40, "width": 40, "height": 40})).unwrap();
    app.ui.tool = tool;
    // Off, the release commits the move at once.
    app.ui.tool_options.cam_transform_on_drop = false;
    app
}

fn blue(doc: &Document, x: i32, y: i32) -> bool {
    doc.layers[0].surface().unwrap().rgba(x, y)[0] < 0.5
}

fn doc(app: &PhotocraftApp) -> std::sync::Arc<Document> {
    app.session.active().unwrap().doc.clone()
}

fn press(app: &mut PhotocraftApp) {
    tool_event(app, ToolEvent::Down { x: 50.0, y: 50.0, pressure: 1.0 }, egui::Modifiers::NONE);
}

/// The readout rows a drag to (`x`, `y`) shows, `None` without one.
fn readout(app: &mut PhotocraftApp, x: f64, y: f64) -> Option<Vec<(String, String)>> {
    let response = tool_event_response(app, ToolEvent::Move { x, y, pressure: 1.0 }, egui::Modifiers::NONE);
    Some(response.readout?.rows.into_iter().map(|(label, value)| (label.as_str().to_owned(), value)).collect())
}

fn row(label: &str, value: &str) -> (String, String) {
    (label.to_owned(), value.to_owned())
}

#[test]
fn the_readout_shows_each_direction_and_its_distance() {
    let mut app = app(Tool::ContentAwareMove);
    press(&mut app);
    assert_eq!(readout(&mut app, 150.0, 100.0), Some(vec![row("→", "100 px"), row("↓", "50 px")]));
    assert_eq!(readout(&mut app, 38.0, 20.0), Some(vec![row("←", "12 px"), row("↑", "30 px")]), "left and up turn the arrows");
}

#[test]
fn a_patch_drag_shows_no_offset_readout() {
    let mut app = app(Tool::Patch);
    press(&mut app);
    assert_eq!(readout(&mut app, 150.0, 100.0), None);
}

#[test]
fn a_drag_keeps_the_source_and_shows_a_copy_at_the_offset_until_release() {
    let mut app = app(Tool::ContentAwareMove);
    press(&mut app);
    tool_event(&mut app, ToolEvent::Move { x: 150.0, y: 100.0, pressure: 1.0 }, egui::Modifiers::NONE);
    assert!(step(&mut app, 0.0).is_none() && app.cam_preview.is_none(), "a drag does not fill the source");
    assert!(blue(&doc(&app), 55, 55) && !blue(&doc(&app), 155, 105), "the document stays as it is");

    let (shown, _) = drag_doc(&mut app).expect("the canvas shows the copy");
    assert!(blue(&shown, 155, 105), "the copy is at the offset");
    assert!(blue(&shown, 55, 55), "the source stays");
    assert_eq!(crate::canvas::tools::selection::shown_offset(&app), Some((100, 50)), "the outline follows the copy");

    // A further move moves the copy along.
    tool_event(&mut app, ToolEvent::Move { x: 190.0, y: 80.0, pressure: 1.0 }, egui::Modifiers::NONE);
    let (shown, _) = drag_doc(&mut app).expect("the copy follows");
    assert!(blue(&shown, 195, 85) && !blue(&shown, 155, 105), "the copy left its last place");

    tool_event(&mut app, ToolEvent::Up { x: 190.0, y: 80.0 }, egui::Modifiers::NONE);
    assert!(drag_doc(&mut app).is_none() && app.cam_drag.is_none(), "the copy is gone on release");
    assert_eq!(crate::canvas::tools::selection::shown_offset(&app), None);
    assert!(blue(&doc(&app), 195, 85) && !blue(&doc(&app), 55, 55), "release still moves the pixels");
    let (id, p) = app.session.journal.last().unwrap();
    assert_eq!(id, "paint.contentAwareMove");
    assert_eq!(p["offset"], json!([140, 30]));
}

#[test]
fn the_copy_is_only_the_selected_pixels() {
    let mut app = app(Tool::ContentAwareMove);
    // A blue dot just outside the selection stays where it is.
    app.run("paint.pencil", json!({"points": [[90, 55]], "size": 6, "hardness": 100, "color": "#0000ff"})).unwrap();
    app.run("select.rect", json!({"x": 40, "y": 40, "width": 40, "height": 40})).unwrap();
    press(&mut app);
    tool_event(&mut app, ToolEvent::Move { x: 150.0, y: 50.0, pressure: 1.0 }, egui::Modifiers::NONE);
    let (shown, _) = drag_doc(&mut app).expect("the canvas shows the copy");
    assert!(blue(&shown, 155, 55), "the selected dot is copied");
    assert!(!blue(&shown, 190, 55), "the dot outside the selection is not");
}

/// The copy follows the target release edits: one the user changes mid-drag (here to the red channel alone) is shown
/// at the same offset, and only the targeted colour channels change, as the move itself keeps to them.
#[test]
fn a_target_changed_mid_drag_reshapes_the_copy_to_the_targeted_channels() {
    let mut app = app(Tool::ContentAwareMove);
    press(&mut app);
    tool_event(&mut app, ToolEvent::Move { x: 150.0, y: 100.0, pressure: 1.0 }, egui::Modifiers::NONE);
    let (shown, _) = drag_doc(&mut app).expect("the canvas shows the copy");
    assert!(blue(&shown, 155, 105), "all channels: the blue copy");

    app.run("channel.target", json!({"colors": [0]})).unwrap();
    let (shown, _) = drag_doc(&mut app).expect("the copy for the new target");
    let px = shown.layers[0].surface().unwrap().rgba(155, 105);
    assert!(px[0] < 0.5, "red takes the copy's red: {px:?}");
    assert!(px[1] > 0.5 && px[2] > 0.5, "green and blue keep the white below: {px:?}");
}

#[test]
fn rgba_drag_copy_matches_the_converted_backdrop_at_each_depth() {
    use photocraft_doc::{ColorMode, Layer, SampleType, Size};
    use photocraft_geom::Rect;

    // The offset lands partly outside the canvas and crosses x=256. Its last pixel is in
    // an untouched tile and the adjacent source pixel is transparent.
    let source = Rect::new(0, 0, 4, 1);
    let offset = [254, 1];
    let destination = Rect::new(254, 1, 257, 2);
    let pixels = [[0.8, 0.2, 0.4, 0.5], [0.6, 0.4, 0.1, 0.0], [0.9, 0.6, 0.2, 0.75], [0.2, 0.3, 0.4, 1.0]];

    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        let mut doc = Document::new("copy", Size::new(257, 4), ColorMode::Rgb, depth);
        doc.layers.push(Layer::raster("Pixels", doc.pixel_format()));
        let layer = doc.layers[0].id;
        let surface = doc.layers[0].surface_mut().unwrap();
        let format = surface.format();
        assert!(format.alpha, "{depth:?}");
        let red = if depth == SampleType::F32 { 1.5 } else { 0.125 };
        surface.write_pixel(254, 1, &[red, 0.625, 0.25, 0.75]);
        surface.write_pixel(255, 1, &[0.125, 0.625, 0.25, 0.25]);

        let mut backdrop = [[0.0; 4]; 3];
        surface.read_rgba_into(destination, &mut backdrop);
        let mut expected = surface.clone();
        for (index, (s, d)) in pixels.into_iter().zip(backdrop).enumerate().filter(|(_, (s, _))| s[3] > 0.0) {
            let alpha = s[3] + d[3] * (1.0 - s[3]);
            let channel = |i: usize| (s[i] * s[3] + d[i] * d[3] * (1.0 - s[3])) / alpha;
            expected.write_pixel(destination.x0 + index as i32, 1, &[channel(0), channel(1), channel(2), alpha]);
        }

        let (shown, changed) = super::with_copy(&doc, layer, &json!({}), None, source, &pixels, offset).unwrap();
        assert_eq!(changed, destination);
        let samples = shown.layers[0].surface().unwrap().read_region(doc.bounds());
        assert_eq!(samples, expected.read_region(doc.bounds()), "{depth:?}");
    }
}
