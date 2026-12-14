//! The reference application's History names for a layer row's rename, colour and hide (#17364),
//! on a pixel layer and on a group.

use photocraft_engine::Session;
use serde_json::{Value, json};

fn session() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 40, "height": 30})).unwrap();
    s
}

fn active(s: &Session) -> u64 {
    s.active().unwrap().active_layer.unwrap().0
}

/// The name of the one history state `cmd` with `params` adds.
fn step(s: &mut Session, cmd: &str, params: Value) -> String {
    let before = s.active().unwrap().history.entries().len();
    s.execute(cmd, params.clone()).unwrap_or_else(|e| panic!("{cmd} {params}: {e}"));
    let after = s.active().unwrap().history.entries();
    assert_eq!(after.len(), before + 1, "{cmd} {params} adds one state: {after:?}");
    after[before].clone()
}

#[test]
fn a_layer_row_takes_the_reference_history_names() {
    let mut s = session();
    s.execute("layer.new.layer", json!({"name": "Ink"})).unwrap();
    let id = active(&s);
    assert_eq!(step(&mut s, "layer.renameLayer", json!({"layer": id, "name": "Sky"})), "Name Change");
    assert_eq!(step(&mut s, "layer.setLabelColor", json!({"layer": id, "color": "red"})), "Color Change");
    assert_eq!(step(&mut s, "layer.hideLayers", json!({"layer": id})), "Layer Visibility");
    // Showing a layer again is not measured against the reference; it keeps its name.
    assert_eq!(step(&mut s, "layer.showLayers", json!({"layer": id})), "Show Layer");
}

#[test]
fn a_group_row_takes_the_same_history_names() {
    let mut s = session();
    s.execute("layer.new.layer", json!({"name": "Ink"})).unwrap();
    s.execute("layer.new.group", json!({"name": "Set"})).unwrap();
    let group = active(&s);
    assert_eq!(step(&mut s, "layer.renameLayer", json!({"layer": group, "name": "Set 2"})), "Name Change");
    assert_eq!(step(&mut s, "layer.setLabelColor", json!({"layer": group, "color": "blue"})), "Color Change");
    assert_eq!(step(&mut s, "layer.hideLayers", json!({"layer": group})), "Layer Visibility");
}
