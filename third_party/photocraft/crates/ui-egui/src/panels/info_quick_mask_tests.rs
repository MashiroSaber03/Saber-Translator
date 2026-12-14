//! #17797: in Quick Mask the Info panel's first readout is one K row (the mask under the pointer);
//! out of Quick Mask the readouts stay RGB / CMYK as today.

use serde_json::json;

use super::{FirstColorReadout, first_color_readout, quick_mask_k, readings};
use crate::PhotocraftApp;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
    app
}

fn enter_quick_mask(app: &mut PhotocraftApp) {
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert!(app.session.active().unwrap().doc.quick_mask.is_some());
}

fn leave_quick_mask(app: &mut PhotocraftApp) {
    app.run("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    assert!(app.session.active().unwrap().doc.quick_mask.is_none());
}

/// Paint the Quick Mask so the centre is mid-gray and a corner stays white (empty mask / selected).
fn paint_quick_mask_center(app: &mut PhotocraftApp, value: f32) {
    app.session
        .edit("paint quick mask", |doc, _| {
            let mask = doc.quick_mask.as_mut().expect("Quick Mask");
            mask.surface.fill_rect(photocraft_geom::Rect::new(8, 8, 24, 24), &[value]);
            Ok(())
        })
        .unwrap();
}

#[test]
fn in_quick_mask_the_first_readout_is_the_mask_channel_as_k() {
    let mut app = app();
    enter_quick_mask(&mut app);
    // Empty Quick Mask is white (selected): K = 255 under the pointer.
    app.hover_doc = Some([4.5, 4.5]);
    let color = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, color), Some(FirstColorReadout::K(255)));
    assert_eq!(quick_mask_k(&app, (4, 4)), Some(255));

    paint_quick_mask_center(&mut app, 0.5);
    app.hover_doc = Some([16.5, 16.5]);
    let color = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, color), Some(FirstColorReadout::K(128)));
    assert_eq!(quick_mask_k(&app, (16, 16)), Some(128));

    // Off the canvas the first readout is empty, as out of Quick Mask.
    app.hover_doc = None;
    let color = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, color), None);
}

#[test]
fn out_of_quick_mask_the_first_readout_stays_rgb() {
    let mut app = app();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.hover_doc = Some([8.5, 8.5]);
    let outside = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, outside), Some(FirstColorReadout::Rgb([255, 0, 0])));
    assert_eq!(quick_mask_k(&app, (8, 8)), None);

    enter_quick_mask(&mut app);
    paint_quick_mask_center(&mut app, 0.0);
    app.hover_doc = Some([16.5, 16.5]);
    let color = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, color), Some(FirstColorReadout::K(0)));

    leave_quick_mask(&mut app);
    app.hover_doc = Some([8.5, 8.5]);
    let again = readings(&mut app, &[]).color;
    assert_eq!(first_color_readout(&app, again), Some(FirstColorReadout::Rgb([255, 0, 0])));
    assert_eq!(again.map(|c| c.rgb), Some([255, 0, 0]), "RGB under the pointer is unchanged");
}
