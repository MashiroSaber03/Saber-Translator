//! Hidden layers keep their normal Layers row ink.

use craft::layers::ui::tree::{LayerInfo, LayerTree};
use photocraft_doc::LayerId;
use serde_json::json;

use super::PhotoLayers;
use crate::PhotocraftApp;

fn row(app: &PhotocraftApp, layer: LayerId) -> LayerInfo {
    let st = app.session.active().expect("open document");
    PhotoLayers::new(app, st, &Default::default(), false, None).info(&layer)
}

#[test]
fn hidden_layer_names_keep_normal_ink_including_under_a_hidden_group() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    let leaf = app.run("layer.new.layer", json!({"name": "Artwork"})).unwrap();
    let leaf = LayerId(leaf["layer"].as_u64().expect("new layer id"));

    let shown = row(&app, leaf);
    assert!(shown.visible);
    assert!(!shown.dimmed);

    app.run("layer.hideLayers", json!({"layer": leaf.0})).unwrap();
    let hidden = row(&app, leaf);
    assert_eq!(hidden.name, shown.name);
    assert!(!hidden.visible);
    assert!(!hidden.dimmed, "a hidden layer keeps the same row ink");

    app.run("layer.showLayers", json!({"layer": leaf.0})).unwrap();
    let group = app.run("layer.new.groupFromLayers", json!({"layer": leaf.0, "name": "Folder"})).unwrap();
    let group = LayerId(group["layer"].as_u64().expect("new group id"));
    app.run("layer.hideLayers", json!({"layer": group.0})).unwrap();
    let st = app.session.active().expect("open document");
    assert_eq!(st.doc.layers.index().parent(leaf), Some(group));
    assert!(!row(&app, group).visible, "the parent is hidden");
    let child = row(&app, leaf);
    assert!(child.visible, "the child keeps its own eye state");
    assert_eq!(child.name, shown.name);
    assert!(!child.dimmed, "a hidden parent does not change the child's row ink");
}
