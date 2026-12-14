//! #17516: with several layers selected, the preview of a Gradient mode drag sits in the slot the
//! committed Gradient fill layer takes on release (above the topmost selected layer), so it
//! doesn't jump.

use super::*;
use crate::canvas::ToolEvent;

fn names(doc: &Document, preview: &str) -> Vec<String> {
    doc.layers.iter().map(|l| if l.id == PREVIEW_LAYER { preview.to_string() } else { l.name.clone() }).collect()
}

#[test]
fn the_preview_with_two_selected_layers_takes_the_slot_of_the_committed_layer() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
    app.run("layer.new.layer", json!({"name": "Lower"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Upper"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    app.run("layer.select", json!({"layer": "Upper"})).unwrap();
    app.run("layer.select", json!({"layer": "Lower", "mode": "add"})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_style = "linear".into();
    let none = egui::Modifiers::NONE;

    crate::canvas::tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, none);
    crate::canvas::tool_event(&mut app, ToolEvent::Move { x: 180.0, y: 100.0, pressure: 1.0 }, none);
    let (shown, _) = display_doc(&mut app, 0, None).expect("a preview while drawing");
    let preview = names(&shown, "Gradient Fill 1");
    assert_eq!(preview, ["Background", "Lower", "Upper", "Gradient Fill 1", "Top"], "the preview goes above the topmost selected layer");

    crate::canvas::tool_event(&mut app, ToolEvent::Up { x: 180.0, y: 100.0 }, none);
    let committed = names(&app.session.active().unwrap().doc, "");
    assert_eq!(committed, preview, "the committed layer takes the preview's slot");
}
