//! Layer > Smart Objects menu rows (#11401).

use craft::menu::Row;
use photocraft_doc::{BlendMode, LayerContent, SmartFilter, SmartSource};
use serde_json::json;

use crate::PhotocraftApp;
use crate::menus::menu_rows;

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

fn submenu(app: &PhotocraftApp) -> Vec<Row> {
    menu_rows(app).into_iter().filter(|r| r.path == ["Layer", "Smart Objects"]).collect()
}

fn smart_object_app() -> Box<PhotocraftApp> {
    let mut app = app();
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("setup", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(2, 2, 10, 10), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app
}

#[test]
fn embed_all_linked_is_disabled_without_a_linked_smart_object_and_enabled_with_one() {
    let mut app = smart_object_app();
    app.sync_views();
    let enabled = |app: &PhotocraftApp, id: &str| submenu(app).iter().find(|r| r.command.id == id).unwrap().enabled;
    assert!(!enabled(&app, "layer.smartObjects.embedAllLinked"));
    let path = std::env::temp_dir().join(format!("pc-so-menu-{}.pcraft", std::process::id()));
    app.run("layer.smartObjects.convertToLinked", json!({"path": path.to_str().unwrap()})).unwrap();
    app.sync_views();
    assert!(enabled(&app, "layer.smartObjects.embedAllLinked"));
    assert!(enabled(&app, "layer.smartObjects.convertToEmbedded"));
    std::fs::remove_file(&path).ok();
}

#[test]
fn embed_linked_reports_an_unapplied_filter_and_keeps_clean_embeds_quiet() {
    const FILTER_NAME: &str = "Retained fixture filter";
    let dir = tempfile::tempdir().unwrap();
    let ctx = egui::Context::default();
    for retain_filter in [false, true] {
        let mut app = smart_object_app();
        let path = dir.path().join(if retain_filter { "with-filter.pcraft" } else { "clean.pcraft" });
        app.run("layer.smartObjects.convertToLinked", json!({ "path": path.to_str().unwrap() })).unwrap();
        let id = app.session.active().unwrap().active_layer.unwrap();
        if retain_filter {
            app.session
                .edit("retain an unsupported filter", |doc, _| {
                    let Some(LayerContent::Smart(sm)) = doc.layer_mut(id).map(|layer| &mut layer.content) else {
                        return Err(photocraft_engine::EngineError::NoLayer(id));
                    };
                    sm.smart_filters.push(SmartFilter {
                        command: "filter.fixtureUnsupported".into(),
                        params: json!({ "name": FILTER_NAME }),
                        blend: BlendMode::Normal,
                        opacity: 1.0,
                        visible: true,
                    });
                    Ok(())
                })
                .unwrap();
        }
        let notices_before = app.ui.notices.len();
        let history_before = app.session.active().unwrap().history.past_len();

        let reply = crate::menus::invoke(&mut app, &ctx, "layer.smartObjects.convertToEmbedded", json!({})).unwrap();
        let st = app.session.active().unwrap();
        assert_eq!(st.history.past_len(), history_before + 1);
        assert!(matches!(&st.doc.layer(id).unwrap().content, LayerContent::Smart(sm) if matches!(sm.source, SmartSource::Embedded { .. })));

        let warnings = reply["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), if retain_filter { 1 } else { 0 });
        assert_eq!(app.ui.notices.len(), notices_before + warnings.len());
        if retain_filter {
            let warning = warnings[0].as_str().unwrap();
            assert!(warning.contains(FILTER_NAME) && warning.contains("not applied"));
            assert_eq!(app.ui.notices[notices_before].lines, [warning.to_owned()]);
            assert!(app.ui.status.contains(warning));
        }
    }
}
