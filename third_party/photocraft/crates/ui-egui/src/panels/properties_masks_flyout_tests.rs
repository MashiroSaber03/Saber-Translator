use craft::ui::menu::PanelRow;
use craft::ui::runtime::commands::{CommandRef, CommandState};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::registry;

fn with_mask() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 24, "height": 16})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 2, "width": 8, "height": 8})).unwrap();
    app.run("layer.layerMask.revealSelection", json!({})).unwrap();
    app.ui.mask_target = true;
    app
}

#[test]
fn properties_lists_and_enables_only_the_targeted_pixel_mask_commands() {
    let mut app = with_mask();
    let panel = registry::entry("properties").unwrap();
    let rows = (panel.rows)(&app);
    let ids: Vec<_> = rows
        .iter()
        .map(|row| match row {
            PanelRow::Command(command) => Some(command.id.as_str()),
            PanelRow::Separator => None,
            _ => panic!("unexpected Properties row"),
        })
        .collect();
    assert_eq!(
        ids,
        [
            Some("layersPanel:maskOptions"),
            None,
            Some("layersPanel:loadMask:add"),
            Some("layersPanel:loadMask:subtract"),
            Some("layersPanel:loadMask:intersect"),
        ],
    );
    let states = (panel.states)(&app, panel.id);
    for ((command, state), label) in
        states.iter().zip(["Mask Options…", "Add Mask to Selection", "Subtract Mask from Selection", "Intersect Mask with Selection"])
    {
        assert!(ids.contains(&Some(command.id.as_str())));
        assert_eq!(*state, CommandState::new().title(label));
    }
    assert_eq!(states.len(), 4);

    app.ui.vector_mask_target = true;
    assert!((panel.rows)(&app).is_empty(), "the vector mask keeps the ordinary dock menu");
    app.ui.vector_mask_target = false;
    app.ui.mask_target = false;
    assert!((panel.rows)(&app).is_empty(), "layer contents keep the ordinary dock menu");
}

#[test]
fn properties_mask_options_opens_the_existing_layer_mask_dialog() {
    let mut app = with_mask();
    let ctx = app.ctx().clone();
    assert!(registry::run_fired(&mut app, &ctx, &CommandRef::new("layersPanel:maskOptions")));
    assert_eq!(crate::dialogs::params::captured(&app, "channel.options")["channel"], json!("mask"));
}

#[test]
fn properties_mask_selection_rows_use_the_existing_channel_operations() {
    for (operation, expected) in [("add", [true, true, true]), ("subtract", [false, false, true]), ("intersect", [false, true, false])] {
        let mut app = with_mask();
        app.run("select.rect", json!({"x": 8, "y": 2, "width": 8, "height": 8})).unwrap();
        let ctx = app.ctx().clone();
        let command = CommandRef::new(format!("layersPanel:loadMask:{operation}"));
        assert!(registry::run_fired(&mut app, &ctx, &command));
        let doc = &app.session.active().unwrap().doc;
        let selection = doc.selection.as_ref().unwrap();
        assert_eq!([5, 9, 13].map(|x| selection.pixel(x, 5)[0] > 0.5), expected, "{operation}");
    }
}
