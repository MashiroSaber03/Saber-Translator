//! #18179: locally linked smart objects exclude missing files, including after a live link scan.

use std::path::PathBuf;

use craft::layers::ui::filter::{FilterBy, SmartKind};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use photocraft_engine::link_watch::LinkWatchExt;
use serde_json::json;

use super::tests::{filter, listed_app};
use crate::PhotocraftApp;

struct Fixture {
    _directory: tempfile::TempDir,
    found: PathBuf,
    missing: PathBuf,
    missing_layer: LayerId,
    app: Box<PhotocraftApp>,
}

fn fixture() -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let found = directory.path().join("local.png");
    let missing = directory.path().join("missing.png");
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 8, "height": 8, "background": "#ff0000"})).unwrap();
    s.execute("file.saveACopy", json!({"path": found.to_string_lossy(), "layers": false})).unwrap();
    std::fs::copy(&found, &missing).unwrap();

    let mut s = Session::new();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Pixel"})).unwrap();
    for (command, path, name) in [("file.placeEmbedded", &found, "Embedded"), ("file.placeLinked", &found, "Local"), ("file.placeLinked", &missing, "Missing")]
    {
        s.execute(command, json!({"path": path.to_string_lossy()})).unwrap();
        let layer = s.active().unwrap().active_layer.unwrap();
        s.execute("layer.setProps", json!({"layer": layer.0, "name": name})).unwrap();
    }
    let missing_layer = s.active().unwrap().active_layer.unwrap();
    std::fs::remove_file(&missing).unwrap();
    s.execute("layer.smartObjects.updateChanged", json!({})).unwrap();
    let app = PhotocraftApp::new(s, crate::Services::default());
    Fixture { _directory: directory, found, missing, missing_layer, app }
}

fn smart(app: &mut PhotocraftApp, kinds: &[SmartKind]) -> Vec<String> {
    app.ui.layer_filter = filter(FilterBy::SmartObject, |f| f.smart = kinds.to_vec());
    listed_app(app)
}

#[test]
fn linked_and_missing_are_disjoint_and_combined_as_a_union() {
    let mut f = fixture();
    assert_eq!(smart(&mut f.app, &[SmartKind::Linked]), ["Local"]);
    assert_eq!(smart(&mut f.app, &[SmartKind::Missing]), ["Missing"]);
    assert_eq!(smart(&mut f.app, &[SmartKind::Linked, SmartKind::Missing]), ["Missing", "Local"]);
    assert_eq!(smart(&mut f.app, &[SmartKind::Embedded]), ["Embedded"]);
    assert_eq!(smart(&mut f.app, &[]), ["Missing", "Local", "Embedded", "Pixel", "Background"]);
}

#[test]
fn a_restored_file_rejoins_linked_locally_after_the_automatic_scan() {
    let mut f = fixture();
    assert_eq!(smart(&mut f.app, &[SmartKind::Linked]), ["Local"]);
    let before = f.app.session.missing_links_revision();
    std::fs::copy(&f.found, &f.missing).unwrap();
    f.app.session.start_link_scan();
    let started = std::time::Instant::now();
    loop {
        if let Some(result) = f.app.session.poll_link_scan() {
            result.unwrap();
            break;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "the link scan never finished");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_ne!(f.app.session.missing_links_revision(), before, "the panel's model invalidates when missing links change");
    assert_eq!(listed_app(&f.app), ["Missing", "Local"]);
    assert!(smart(&mut f.app, &[SmartKind::Missing]).is_empty());
}

#[test]
fn relinking_a_missing_layer_lists_it_locally_at_once() {
    let mut f = fixture();
    assert_eq!(smart(&mut f.app, &[SmartKind::Linked]), ["Local"]);
    f.app.run("layer.smartObjects.relinkToFile", json!({"layer": f.missing_layer.0, "path": f.found.to_string_lossy()})).unwrap();
    assert_eq!(listed_app(&f.app), ["Missing", "Local"]);
    assert!(smart(&mut f.app, &[SmartKind::Missing]).is_empty());
}

#[test]
fn the_linked_button_and_ui_set_list_the_same_found_links() {
    let f = fixture();
    let app = f.app;
    // Draw the actual Layers panel in its own room, independent of workspace dock sizes and tab visibility.
    PhotocraftApp::setup_context(app.ctx(), Default::default());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(600.0, 800.0))
        .with_max_steps(64)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::layers::layers(app, ui), app);
    h.state_mut().ui.layer_filter = filter(FilterBy::SmartObject, |_| {});
    h.run_steps(8);
    h.get_by_label("Filter for smart objects linked locally").click();
    h.run_steps(4);
    assert_eq!(h.state().ui.layer_filter.smart, [SmartKind::Linked]);
    assert_eq!(listed_app(h.state()), ["Local"]);

    h.state_mut().ui.layer_filter = filter(FilterBy::SmartObject, |_| {});
    let ctx = h.ctx.clone();
    let (request, _reply) = crate::control::ControlRequest::new("ui.set", json!({"layerFilter": {"by": "smartObject", "smart": ["linked"]}}));
    let crate::control::Reply::Done(reply) = crate::control::handle(h.state_mut(), &ctx, &request) else {
        panic!("ui.set must reply synchronously");
    };
    assert!(reply.get("error").is_none(), "{reply}");
    h.run_steps(4);
    assert_eq!(h.state().ui.layer_filter.smart, [SmartKind::Linked]);
    assert_eq!(listed_app(h.state()), ["Local"]);
}
