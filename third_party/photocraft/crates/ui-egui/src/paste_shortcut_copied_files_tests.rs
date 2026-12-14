//! #21741: with a file copied in Explorer the clipboard holds only a file list, neither text nor an
//! image. egui-winit then answers Ctrl+V with an empty paste event and no key press; that is still
//! the paste shortcut, so Edit › Paste runs and reads the files.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use crate::{PhotocraftApp, Services};

#[test]
fn an_empty_paste_event_is_the_paste_shortcut() {
    let reads = Arc::new(AtomicUsize::new(0));
    let counted = reads.clone();
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(move |cc| {
        // The pixels the app reads from the copied files.
        let services = Services {
            clipboard_get_image: Some(Box::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
                Ok(Some((5, 3, [0u8, 0, 255, 255].repeat(15))))
            })),
            ..Default::default()
        };
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), services)
    });
    h.state_mut().run("file.new", json!({"width": 32, "height": 24})).unwrap();
    h.run_steps(4);
    let layers = h.state().session.active().unwrap().doc.layers.len();

    let mac = cfg!(target_os = "macos");
    h.event(egui::Event::ModifiersChanged(Modifiers { ctrl: !mac, mac_cmd: mac, command: true, ..Modifiers::NONE }));
    h.event(egui::Event::Paste(String::new()));
    h.run_steps(4);
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);

    assert_eq!(h.state().session.active().unwrap().doc.layers.len(), layers + 1, "the paste adds a layer");
    assert_eq!(reads.load(Ordering::SeqCst), 1, "one paste event reads the clipboard once");
}
