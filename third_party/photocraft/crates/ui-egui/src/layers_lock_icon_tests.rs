//! The Layers panel's lock indicator in PhotoCraft (#20351): the rows hand craft-layers Lock All apart from the
//! partial lock sets (the Background's too), and the row's description says fully or partly locked. How the filled
//! and the outlined lock paint is craft-layers' `panel_lock` test.

use craft::layers::ui::tree::LayerTree;
use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, harness, layer_id};

/// "Pixels" (Lock image pixels) and "All" (Lock All, active) over the Background.
fn locked() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Pixels"})).unwrap();
    s.execute("layer.lockLayers", json!({"pixels": true})).unwrap();
    s.execute("layer.new.layer", json!({"name": "All"})).unwrap();
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    s
}

/// The row's (any lock, Lock All) as PhotoCraft hands them to the panel.
fn locks(h: &H, name: &str) -> (bool, bool) {
    let app = h.state();
    let st = app.session.active().unwrap();
    let info = crate::panels::layers_tree::PhotoLayers::new(app, st, &app.ui.layer_filter, false, None).info(&layer_id(app, name));
    (info.locks.any(), info.locks.all)
}

fn description(h: &H, row: &str) -> String {
    h.get_by_role_and_label(Role::TreeItem, row).accesskit_node().description().unwrap_or_default().to_owned()
}

/// Lock All is the full lock; Lock image pixels and the Background's own locks are partial: the panel shows them the
/// outlined lock, and the descriptions say which.
#[test]
fn lock_all_reads_fully_locked_and_partial_locks_partly_locked() {
    let h = harness(locked());
    assert_eq!(locks(&h, "All"), (true, true));
    for row in ["Pixels", "Background"] {
        assert_eq!(locks(&h, row), (true, false), "{row} is partly locked");
    }
    assert!(description(&h, "All").contains("fully locked"), "{}", description(&h, "All"));
    for row in ["Pixels", "Background"] {
        let text = description(&h, row);
        assert!(text.contains("partly locked") && !text.contains("fully"), "{row}: {text}");
    }
}
