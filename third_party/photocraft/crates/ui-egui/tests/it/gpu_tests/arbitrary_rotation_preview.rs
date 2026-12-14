//! #1436: a size-changing Arbitrary rotation preview must remain visible on the real GPU canvas.
//! Synthetic blue pixels are measured outside the dialog, so its controls cannot pass the test.
//!
//! Rotate Canvas itself has no Preview, as in the reference application (#14462): the menu's dialog
//! leaves the canvas as it is until OK. The size-changing preview the canvas still places is opened
//! with its Preview box through `filter_dialog::open_previewing`.

use egui::accesskit::Toggled;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_ui_egui::PhotocraftApp;
use photocraft_ui_egui::control::{ControlRequest, Reply, handle};
use serde_json::{Value, json};
use std::sync::Arc;

type Harness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

fn harness() -> Option<Harness> {
    let built = std::panic::catch_unwind(|| {
        egui_kittest::Harness::builder()
            .with_size(egui::vec2(1280.0, 800.0))
            .with_pixels_per_point(1.0)
            .with_max_steps(64)
            .wgpu_setup(photocraft_ui_egui::gpu_canvas::wgpu_setup())
            .build_eframe(|cc| {
                PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
                let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
                if let Some(rs) = cc.wgpu_render_state.as_ref() {
                    app.set_wgpu(rs.clone());
                }
                app
            })
    });
    match built {
        Ok(h) => Some(h),
        Err(_) => {
            eprintln!("skipping: no GPU adapter");
            None
        }
    }
}

fn request(h: &mut Harness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (req, _rx) = ControlRequest::new(method, params);
    let Reply::Done(value) = handle(h.state_mut(), &ctx, &req) else { panic!("{method} did not finish") };
    assert_eq!(value["ok"], true, "{method}: {value}");
    value["result"].clone()
}

fn control(h: &mut Harness, method: &str, params: Value) -> Value {
    let result = request(h, method, params);
    h.run_steps(4);
    result
}

fn setup(h: &mut Harness, width: u32, height: u32, zoom: f32, center: [f32; 2]) {
    // Settle once after the document is filled and positioned. The fixture does not
    // need a canvas frame for the old tab, the empty editor or the temporary white fill.
    while h.state().session.active().is_some() {
        request(h, "engine.execute", json!({"command":"file.close","params":{"discard":true}}));
    }
    request(h, "engine.execute", json!({"command":"prefs.set","params":{"path":"interface.language","value":"en"}}));
    request(h, "engine.execute", json!({"command":"file.new","params":{"width":width,"height":height,"background":"white"}}));
    request(h, "engine.execute", json!({"command":"edit.fill","params":{"color":"#2266dd"}}));
    control(h, "ui.set", json!({"zoom":zoom,"center":center}));
    assert!(h.state().perf.gpu, "the fixture must use the GPU canvas");
}

/// Opens the dialog through the menu and returns the id the reply gave, in the protocol's own form.
fn open(h: &mut Harness) -> Value {
    control(h, "ui.menu.invoke", json!({"id":"image.rotation.arbitrary"}))["dialog"].clone()
}

/// Opens the dialog with a Preview box, which the menu's has not (#14462), and returns its id in the protocol's form.
fn open_previewing(h: &mut Harness) -> Value {
    let id = photocraft_ui_egui::filter_dialog::open_previewing(h.state_mut(), "image.rotation.arbitrary").expect("the dialog opens");
    h.run_steps(4);
    json!(id.value().to_string())
}

fn angle(h: &mut Harness, id: &Value, value: f64) {
    control(h, "ui.dialog.set", json!({"dialog":id,"field":"angle","value":value}));
}

/// Whether the Preview check box is on.
fn preview_on(h: &Harness) -> bool {
    h.get_by_label("Preview").accesskit_node().toggled() == Some(Toggled::True)
}

/// Count blue canvas pixels and their vertical extent, excluding the open dialog's actual rectangle.
fn blue(h: &mut Harness, name: &str) -> (usize, u32, u32) {
    h.run_steps(3);
    let rect = h.state().last_canvas_rect.shrink(3.0);
    // The window that draws the dialog's OK button; the canvas itself lives in a non-background layer.
    let modals: Vec<_> = h
        .query_by_label("OK")
        .and_then(|ok| h.ctx.layer_id_at(ok.rect().center()))
        .and_then(|layer| h.ctx.memory(|m| m.area_rect(layer.id)))
        .map(|r| r.expand(4.0))
        .into_iter()
        .collect();
    let img = h.render().expect("render");
    if let Some(dir) = std::env::var_os("PHOTOCRAFT_ROTATION_EVIDENCE_DIR") {
        std::fs::create_dir_all(&dir).expect("evidence directory");
        img.save(std::path::Path::new(&dir).join(format!("{name}.png"))).expect("save UI frame");
    }
    let (mut count, mut top, mut bottom) = (0, u32::MAX, 0);
    for y in rect.top().max(0.0) as u32..(rect.bottom() as u32).min(img.height()) {
        for x in rect.left().max(0.0) as u32..(rect.right() as u32).min(img.width()) {
            if modals.iter().any(|r| r.contains(egui::pos2(x as f32, y as f32))) {
                continue;
            }
            let p = img.get_pixel(x, y).0;
            if p[0] < 80 && (60..160).contains(&p[1]) && p[2] > 170 {
                count += 1;
                top = top.min(y);
                bottom = bottom.max(y);
            }
        }
    }
    (count, top, bottom)
}

#[test]
fn size_changing_rotation_preview_is_visible_and_preserves_the_panned_center() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    // The canvas places a size-changing preview by its size alone (`canvas/gpu_picture.rs`: `growth` and
    // `preview_bounds` from `preview_size`): 45° grows both sides, 90° grows one and shrinks the other, and the large
    // document runs the reduced proxy. -45° gives 45°'s size, so it repeated the same placement; the direction of
    // the rotation itself is the engine's (its `image.rotation.arbitrary` tests with `"direction": "ccw"`).
    for (width, height, zoom, center, degrees, factor) in
        [(400, 240, 1.0, [160.0, 90.0], 45.0, 1), (400, 240, 1.0, [160.0, 90.0], 90.0, 1), (3000, 1800, 0.12, [1350.0, 825.0], 45.0, 2)]
    {
        setup(&mut h, width, height, zoom, center);
        assert_eq!(photocraft_ui_egui::proxy::factor(&h.state().session.active().unwrap().doc), factor);
        let id = open_previewing(&mut h);
        angle(&mut h, &id, degrees);
        h.get_by_label("Preview").click();
        h.run_steps(4);
        assert!(!preview_on(&h));
        let (original, original_top, original_bottom) = blue(&mut h, &format!("{width}x{height}-{degrees}-off"));
        assert!(original > 5_000, "Preview off shows the original image");
        h.get_by_label("Preview").click();
        h.run_steps(4);
        assert!(preview_on(&h));
        let (count, top, bottom) = blue(&mut h, &format!("{width}x{height}-{degrees}-on"));
        assert!(count > 5_000, "{width}x{height}, {degrees}°, factor {factor}: rotated blue pixels disappeared ({count} remain)");
        assert!(bottom - top > original_bottom - original_top, "{degrees}°: the rotated preview should be taller");
        let rect = photocraft_ui_egui::canvas::active_view(h.state()).expect("a shown view").rect;
        let expected_y = rect.center().y + (height as f32 / 2.0 - center[1]) * zoom;
        let actual_y = (top + bottom) as f32 / 2.0;
        assert!((actual_y - expected_y).abs() < 3.0, "{degrees}°: preview moved the panned image center from {expected_y} to {actual_y}");
        h.get_by_label("Cancel").click();
        h.run_steps(4);
    }
}

#[test]
fn the_dialog_has_no_preview_and_cancel_keeps_the_document_while_ok_applies_rotation() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    setup(&mut h, 400, 240, 1.0, [200.0, 120.0]);
    let st = h.state().session.active().unwrap();
    let (doc, revision, history) = (st.doc.clone(), st.revision, st.history.entries());
    let id = open(&mut h);
    assert!(h.query_by_label("Preview").is_none(), "Rotate Canvas has no Preview box");
    assert!(blue(&mut h, "control-zero").0 > 5_000);
    // A 45° turn would grow the canvas to 453 x 453; while the dialog is open the canvas keeps the document as it is.
    angle(&mut h, &id, 45.0);
    let (count, top, bottom) = blue(&mut h, "control-45-open");
    assert!(count > 5_000, "the unrotated image stays visible ({count})");
    let rect = photocraft_ui_egui::canvas::active_view(h.state()).expect("a shown view").rect;
    assert!(((top + bottom) as f32 / 2.0 - rect.center().y).abs() < 3.0, "the image stays centred");
    assert!(bottom - top <= 242, "no rotated preview grows the image: {top}..{bottom}");
    h.get_by_label("Cancel").click();
    h.run_steps(4);
    let st = h.state().session.active().unwrap();
    assert!(Arc::ptr_eq(&st.doc, &doc), "Cancel must keep the committed document");
    assert_eq!(st.revision, revision);
    assert_eq!(st.history.entries(), history);
    assert!(blue(&mut h, "control-cancel").0 > 5_000);

    let id = open(&mut h);
    angle(&mut h, &id, 45.0);
    h.get_by_label("OK").click();
    h.run_steps(4);
    assert!(h.query_by_label("OK").is_none(), "OK closed the dialog");
    let st = h.state().session.active().unwrap();
    assert_eq!((st.doc.size.width, st.doc.size.height), (453, 453));
    assert_eq!(st.history.entries().len(), history.len() + 1);
    assert!(st.revision > revision);
    // The view the app keeps is centred on the rotated canvas; the canvas shows it moved by under half a device pixel
    // so the pixels land on device pixels (`pixel_aligned`), so the kept view is read, not the shown one.
    let index = h.state().session.active_index().expect("an active document");
    assert_eq!(h.state().ui.views[index].center[0], 226.5);
    assert!(blue(&mut h, "control-ok").0 > 5_000, "the applied rotation must be visible");
}
