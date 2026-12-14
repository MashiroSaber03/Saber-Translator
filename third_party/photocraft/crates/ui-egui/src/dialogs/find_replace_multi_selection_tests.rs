//! The window with several selected layers and Search All Layers off (#18272).
use super::*;
use crate::Services;
use photocraft_doc::LayerContent;
use photocraft_engine::Session;

fn text(app: &PhotocraftApp, layer: LayerId) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(layer).unwrap().content else { panic!("expected a type layer") };
    &text.text
}

fn selection(app: &PhotocraftApp) -> (Option<LayerId>, Vec<LayerId>) {
    let st = app.session.active().unwrap();
    (st.active_layer, st.selected_layers().to_vec())
}

/// Bottom to top: type layers "one cat", "two cat", "three cat"; the first and the last selected.
fn app() -> (Box<PhotocraftApp>, [LayerId; 3]) {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let mut add = |text: &str, y: u32| LayerId(app.run("type.create", json!({"text": text, "x": 10, "y": y})).unwrap()["layer"].as_u64().unwrap());
    let layers = [add("one cat", 30), add("two cat", 80), add("three cat", 130)];
    app.run("layer.select", json!({"layer": layers[2].0, "mode": "replace"})).unwrap();
    app.run("layer.select", json!({"layer": layers[0].0, "mode": "add"})).unwrap();
    (app, layers)
}

#[test]
fn find_next_and_change_all_cover_the_selected_layers_and_the_selection_comes_back() {
    let (mut app, [one, two, three]) = app();
    let before = selection(&app);
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    set_field(&mut app, "allLayers", json!(false)).unwrap();

    assert_eq!(command(&mut app, "find").unwrap()["found"]["layer"], one.0);
    assert_eq!(command(&mut app, "find").unwrap()["found"]["layer"], three.0);
    let end = command(&mut app, "find").unwrap();
    assert!(end["found"].is_null() && end["endMessage"].is_object(), "{end}");
    end_ok(&mut app).unwrap();
    assert_eq!(selection(&app), before, "closing after the end message brings the selection back");

    open(&mut app).unwrap();
    let r = command(&mut app, "changeAll").unwrap();
    assert_eq!(r["count"], 2, "{r}");
    assert_eq!((text(&app, one), text(&app, two), text(&app, three)), ("one dog", "two cat", "three dog"));
}
