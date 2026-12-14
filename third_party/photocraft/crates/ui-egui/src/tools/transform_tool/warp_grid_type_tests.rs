//! #12499: no warp grid over type. The grid reports its mesh events whenever it is shown, so a
//! pass that shows it hands them back; over type nothing is shown and nothing comes back.

use serde_json::json;

use super::*;

/// Whether one pass of [`show_warp`] over `app`'s open Warp shows the grid.
fn shows_grid(app: &PhotocraftApp) -> bool {
    let (Some(t), Some(pv)) = (app.ui.transform.as_ref(), app.transform_preview.as_ref()) else { panic!("Warp is open") };
    let w = t.session.warp().expect("the Warp phase");
    let mut out = Shown::default();
    let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
        let rect = ui.max_rect();
        show_warp(t, pv, w, ui, rect, &mut out);
    });
    // The pass's font atlas upload is not for a renderer here.
    output.textures_delta.clear();
    out.mesh.is_some()
}

/// A 64 × 64 document whose active layer is a pixel layer with a red square, or a type layer.
fn app_with(type_layer: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.sync_views();
    if type_layer {
        app.run("type.create", json!({"x": 10, "y": 40, "text": "Hello"})).unwrap();
    } else {
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(8, 8, 24, 24), &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
    }
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "edit.transform.warp", json!({})).unwrap();
    app
}

#[test]
fn no_warp_grid_is_shown_over_type() {
    assert!(shows_grid(&app_with(false)), "a pixel layer shows its grid");
    assert!(!shows_grid(&app_with(true)), "type shows none");
}
