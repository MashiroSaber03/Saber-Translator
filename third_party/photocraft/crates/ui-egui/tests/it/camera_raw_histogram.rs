//! Camera Raw through the real app shell and its existing agent entry point.
use egui_kittest::Harness;
use photocraft_ui_egui::{PhotocraftApp, camera_raw_ui, control, theme::AppTheme};
use serde_json::{Value, json};

/// The open dialog's description as the agent entry point reports it.
fn described(h: &Harness<'_, Box<PhotocraftApp>>) -> Value {
    control::inspect(h.state(), &h.ctx)["cameraRaw"].clone()
}

/// Runs the app's frames until the develop of the settings in force has landed, and returns the dialog's
/// description. The develop waits on the framework's queue until a request finishes it, as the agent entry
/// point's `waitPreview` does.
fn settled(h: &mut Harness<'_, Box<PhotocraftApp>>, previous_revision: u64) -> Value {
    for _ in 0..2000 {
        craft::ui::runtime::pending::finish_jobs(&h.ctx, std::time::Duration::from_secs(30));
        h.run_steps(1);
        let now = described(h);
        let advanced = now["previewRevision"].as_u64().is_some_and(|revision| revision > previous_revision);
        if advanced && now["previewPending"] == false && !now["histogram"].is_null() {
            return now;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the Camera Raw preview never finished");
}

fn request(h: &mut Harness<'_, Box<PhotocraftApp>>, params: Value) {
    let ctx = h.ctx.clone();
    camera_raw_ui::menu(h.state_mut(), &ctx, "filter.cameraRaw", &params).unwrap().unwrap();
}

#[test]
fn histogram_matches_visible_preview_at_all_supported_depths_and_cancel_commit_are_reversible() {
    let mut h = Harness::builder().with_step_dt(1.0 / 60.0).with_size(egui::vec2(1200.0, 800.0)).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, AppTheme::pro());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
    });
    for mode in ["rgb", "grayscale"] {
        for depth in [8, 16, 32] {
            let app = h.state_mut();
            app.run("file.new", json!({"width": 16, "height": 8, "mode": mode, "depth": depth})).unwrap();
            app.run("layer.new.layer", json!({})).unwrap();
            app.run("edit.fill", json!({"color": "#808080"})).unwrap();
            h.run_steps(1);
            let original = h.state().session.active().unwrap().doc.clone();
            let steps = h.state().session.active().unwrap().history.past_len();
            request(&mut h, json!({}));
            let initial = settled(&mut h, 0);
            assert_eq!(initial["histogram"]["samples"], 128);
            request(&mut h, json!({"ui": {"set": {"exposure": 1.0}}}));
            let changed = settled(&mut h, initial["previewRevision"].as_u64().unwrap());
            assert_ne!(changed["histogram"]["red"], initial["histogram"]["red"], "{mode}/{depth}: exposure must change the histogram");
            assert_eq!(h.state().session.active().unwrap().history.past_len(), steps);
            request(&mut h, json!({"ui": {"cancel": true}}));
            assert!(std::sync::Arc::ptr_eq(&h.state().session.active().unwrap().doc, &original), "Cancel leaves the document alone");
            request(&mut h, json!({"ui": {"set": {"exposure": 1.0}, "commit": true}}));
            assert_eq!(h.state().session.active().unwrap().history.past_len(), steps + 1, "OK adds one step");
            h.state_mut().run("edit.undo", json!({})).unwrap();
            assert!(std::sync::Arc::ptr_eq(&h.state().session.active().unwrap().doc, &original));
            h.state_mut().run("edit.redo", json!({})).unwrap();
            request(&mut h, json!({}));
            let committed = settled(&mut h, 0);
            assert_eq!(committed["histogram"]["red"], changed["histogram"]["red"], "{mode}/{depth}: graph and committed pixels disagree");
            request(&mut h, json!({"ui": {"cancel": true}}));
            assert!(described(&h).is_null(), "{mode}/{depth}: Camera Raw must close");
            h.state_mut().run("file.close", json!({"discard": true})).unwrap();
            assert!(h.state().session.active().is_none(), "{mode}/{depth}: the next case needs a fresh document");
        }
    }
}
