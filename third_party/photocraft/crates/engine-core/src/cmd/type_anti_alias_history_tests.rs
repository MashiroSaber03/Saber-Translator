//! #17959: each Type › Anti-Alias method adds one History state named after the method, as the
//! reference application names it ("Anti Alias Crisp"), instead of one shared name for all seven.

use serde_json::json;

use crate::Session;

/// A document with one type layer, and that layer's id.
fn session() -> (Session, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 200})).unwrap();
    let layer = s.execute("type.create", json!({"text": "Ab", "x": 40, "y": 120})).unwrap()["layer"].as_u64().unwrap();
    (s, layer)
}

#[test]
fn each_method_names_its_own_history_state() {
    let (mut s, layer) = session();
    // New text is Smooth, so every command here changes the method.
    for (cmd, name) in [
        ("type.antiAlias.none", "Anti Alias None"),
        ("type.antiAlias.sharp", "Anti Alias Sharp"),
        ("type.antiAlias.crisp", "Anti Alias Crisp"),
        ("type.antiAlias.strong", "Anti Alias Strong"),
        ("type.antiAlias.smooth", "Anti Alias Smooth"),
        ("type.antiAlias.windowsLcd", "Anti Alias Windows LCD"),
        ("type.antiAlias.windows", "Anti Alias Windows"),
    ] {
        let before = s.active().unwrap().history.entries().len();
        s.execute(cmd, json!({"layer": layer})).unwrap();
        assert_eq!(s.active().unwrap().history.entries()[before..], [name], "{cmd}");
    }
}
