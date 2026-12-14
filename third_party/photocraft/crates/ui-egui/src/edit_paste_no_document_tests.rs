//! Ordinary Paste needs a document, while the two clipboard-based File entries stay available.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use craft::ui::patterns::form_dialogs::HostedNewDocument;
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use serde_json::{Value, json};

use crate::control::{ControlRequest, Reply, handle};
use crate::{PhotocraftApp, Services};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn services(reads: Arc<AtomicUsize>) -> Services {
    Services {
        clipboard_get_image: Some(Box::new(move || {
            reads.fetch_add(1, Ordering::SeqCst);
            Ok(Some((5, 3, [0u8, 0, 255, 255].repeat(15))))
        })),
        ..Default::default()
    }
}

fn run_control(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(app, &ctx, &request) else { panic!("{method} must reply immediately") };
    reply
}

fn shortcut(h: &mut AppHarness) {
    let mac = cfg!(target_os = "macos");
    h.key_press_modifiers(Modifiers { ctrl: !mac, mac_cmd: mac, command: true, ..Modifiers::NONE }, Key::V);
    h.run_steps(4);
}

#[test]
fn no_document_disables_paste_and_its_shortcut_stays_quiet() {
    let reads = Arc::new(AtomicUsize::new(0));
    let clipboard_reads = reads.clone();
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), services(clipboard_reads.clone()))
    });
    h.run_steps(4);

    let paste = crate::menus::menu_rows(h.state()).into_iter().find(|row| row.command.id == "edit.paste").unwrap();
    assert!(!paste.enabled);
    assert!(crate::menus::is_enabled(h.state(), "file.newFromClipboard"));
    let status = (h.state().ui.status.clone(), h.state().ui.status_error);
    shortcut(&mut h);
    assert!(h.state().session.documents().is_empty());
    assert_eq!((h.state().ui.status.clone(), h.state().ui.status_error), status);
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    let inspect = run_control(h.state_mut(), "ui.inspect", json!({}));
    assert!(inspect["result"]["dialogs"].as_array().unwrap().is_empty());

    for (method, params) in [("engine.execute", json!({"command":"edit.paste"})), ("ui.menu.invoke", json!({"id":"edit.paste"}))] {
        let reply = run_control(h.state_mut(), method, params);
        assert_eq!(reply["ok"], false, "{reply}");
        assert_eq!(reply["error"], photocraft_engine::EngineError::NoDocument.to_string(), "{reply}");
    }
    assert!(h.state().session.documents().is_empty());
    assert_eq!(reads.load(Ordering::SeqCst), 0, "refused automation never reads the OS clipboard");

    // Positive shortcut control in the same harness.
    h.state_mut().run("file.new", json!({"width": 32, "height": 24})).unwrap();
    h.run_steps(4);
    let layers = h.state().session.active().unwrap().doc.layers.len();
    shortcut(&mut h);
    assert_eq!(h.state().session.active().unwrap().doc.layers.len(), layers + 1);
    assert_eq!(reads.load(Ordering::SeqCst), 1);
}

#[test]
fn clipboard_file_commands_still_work_without_an_open_document() {
    let mut from_clipboard = PhotocraftApp::new(photocraft_engine::Session::new(), services(Arc::new(AtomicUsize::new(0))));
    let ctx = from_clipboard.ctx().clone();
    crate::menus::invoke(&mut from_clipboard, &ctx, "file.newFromClipboard", json!({})).unwrap();
    let doc = &from_clipboard.session.active().unwrap().doc;
    assert_eq!((doc.size.width, doc.size.height), (5, 3));

    let mut from_preset = PhotocraftApp::new(photocraft_engine::Session::new(), services(Arc::new(AtomicUsize::new(0))));
    let ctx = from_preset.ctx().clone();
    let dialog = crate::new_doc_ui::open(&mut from_preset);
    let new = from_preset.framework.dialogs.get_by_id::<HostedNewDocument>(dialog).unwrap();
    assert_eq!((new.options().size.width, new.options().size.height), (5, 3));
    from_preset.framework.dialogs.confirm::<HostedNewDocument>(&ctx);
    crate::new_doc_ui::take(&mut from_preset, &ctx);
    let doc = &from_preset.session.active().unwrap().doc;
    assert_eq!((doc.size.width, doc.size.height), (5, 3));
}
