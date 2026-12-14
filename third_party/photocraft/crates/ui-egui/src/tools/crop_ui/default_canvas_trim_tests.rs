use photocraft_doc::LayerContent;
use photocraft_engine::EngineError;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

use super as crop;

fn scene(delete_pixels: bool, bitmap: bool) -> Result<Box<PhotocraftApp>, String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    if bitmap {
        app.run("file.new", json!({"width": 48, "height": 32, "mode": "grayscale", "background": "white"}))?;
        app.run("image.mode.bitmap", json!({"method": "threshold"}))?;
    } else {
        app.run("file.new", json!({"width": 48, "height": 32, "background": "transparent"}))?;
        app.run("layer.new.layer", json!({"name": "Overhang"}))?;
    }
    app.session
        .edit("Set up off-canvas pixels", |doc, active| {
            let content = (*active).and_then(|id| doc.layer_mut(id)).map(|layer| &mut layer.content);
            let Some(LayerContent::Raster(surface)) = content else {
                return Err(EngineError::Other("missing test raster layer".into()));
            };
            let pixel = photocraft_raster::from_rgba(&surface.format(), [0.0, 0.0, 0.0, 1.0]);
            surface.fill_rect(Rect::new(-4, 4, 12, 16), &pixel);
            Ok(())
        })
        .map_err(|error| error.to_string())?;
    app.sync_views();
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.delete_pixels = delete_pixels;
    crate::canvas::testing::frame(&mut app);
    assert!(crop::is_default_frame(&app));
    assert!(!crop::pending(&app));
    Ok(app)
}

fn pixels_and_history(app: &PhotocraftApp) -> Result<(Rect, usize), String> {
    let st = app.session.active().ok_or("missing test document")?;
    let layer = st.active_layer.and_then(|id| st.doc.layer(id)).ok_or("missing test layer")?;
    let surface = layer.surface().ok_or("missing test raster")?;
    Ok((surface.content_bounds(), st.history.past_len()))
}

#[test]
fn confirming_the_untouched_canvas_trims_off_canvas_pixels_and_is_undoable() -> Result<(), String> {
    let mut app = scene(true, false)?;
    let size = app.session.active().ok_or("missing test document")?.doc.size;
    let (bounds, steps) = pixels_and_history(&app)?;
    assert_eq!(bounds, Rect::new(-4, 4, 12, 16));
    assert!(crop::bar::commits_shown(&app));

    crop::bar::committed(&mut app, true);
    assert_eq!(pixels_and_history(&app)?, (Rect::new(0, 4, 12, 16), steps + 1));
    assert_eq!(app.session.active().ok_or("missing test document")?.doc.size, size);
    assert!(!crop::pending(&app));

    app.run("edit.undo", json!({}))?;
    assert_eq!(pixels_and_history(&app)?, (bounds, steps));
    Ok(())
}

#[test]
fn confirming_the_default_bitmap_crop_trims_even_with_delete_preference_off() -> Result<(), String> {
    let mut app = scene(false, true)?;
    assert!(crop::delete_forced(&app));
    assert!(!app.ui.tool_options.crop.delete_pixels);
    let canvas = app.session.active().ok_or("missing test document")?.doc.bounds();
    let (bounds, steps) = pixels_and_history(&app)?;
    assert_eq!(bounds.x0, -4);
    assert!(crop::bar::commits_shown(&app));

    crop::bar::committed(&mut app, true);
    let (trimmed, after_steps) = pixels_and_history(&app)?;
    assert_eq!(trimmed.x0, 0);
    assert!(canvas.contains_rect(&trimmed));
    assert_eq!(after_steps, steps + 1);
    assert!(!app.ui.tool_options.crop.delete_pixels);

    app.run("edit.undo", json!({}))?;
    assert_eq!(pixels_and_history(&app)?, (bounds, steps));
    Ok(())
}

#[test]
fn declining_a_default_trim_and_leaving_the_tool_preserve_pixels_and_history() -> Result<(), String> {
    let mut off = scene(false, false)?;
    let before = pixels_and_history(&off)?;
    assert!(!crop::bar::commits_shown(&off));
    crop::bar::committed(&mut off, true);
    assert_eq!(pixels_and_history(&off)?, before);

    let mut cancel = scene(true, false)?;
    let before = pixels_and_history(&cancel)?;
    crop::bar::committed(&mut cancel, false);
    assert_eq!(pixels_and_history(&cancel)?, before);
    assert!(!crop::pending(&cancel));

    let mut leave = scene(true, false)?;
    let before = pixels_and_history(&leave)?;
    leave.ui.tool = Tool::Move;
    crop::each_pass(&mut leave);
    assert_eq!(pixels_and_history(&leave)?, before);
    Ok(())
}

#[test]
fn a_default_frame_cannot_be_applied_to_another_document() -> Result<(), String> {
    let app = scene(true, false)?;
    let doc = app.session.active().ok_or("missing test document")?.doc.id;
    let session = app.canvas_tools.crop.tool.session();
    assert!(crop::frame_on_document(session, doc).is_some());
    assert!(crop::frame_on_document(session, photocraft_doc::DocId(doc.0 + 1)).is_none());
    assert!(session.frame().is_some());
    Ok(())
}
