use serde_json::json;

use super::{Item, checked, choose, context_enabled, context_items, entries, items, labels};
use crate::{PhotocraftApp, state::Tool};
use photocraft_doc::BlendMode;

fn gradient(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white", "depth": depth})).unwrap();
    app.ui.tool = Tool::Gradient;
    app
}

#[test]
fn gradient_canvas_menu_groups_modes_without_checking_the_choice() {
    let mut app = gradient(8);
    app.run("layer.new.layer", json!({})).unwrap();
    let rows = context_items(Tool::Gradient, true);
    let groups: Vec<String> =
        rows.split(|row| *row == Item::Separator).map(|group| group.iter().filter_map(|row| row.label()).collect::<Vec<_>>().join(", ")).collect();
    assert_eq!(
        groups,
        [
            "Normal, Dissolve, Behind",
            "Darken, Multiply, Color Burn, Linear Burn, Darker Color",
            "Lighten, Screen, Color Dodge, Linear Dodge (Add), Lighter Color",
            "Overlay, Soft Light, Hard Light, Vivid Light, Linear Light, Pin Light, Hard Mix",
            "Difference, Exclusion, Subtract, Divide",
            "Hue, Saturation, Color, Luminosity",
        ]
    );
    assert!(!items(Tool::Gradient).contains(&Item::Behind), "keyboard cycling keeps its original rows");
    for classic in [false, true] {
        app.ui.tool_options.gradient_classic = classic;
        let before = app.session.active().unwrap().history.past_len();
        choose(&mut app, Item::Blend(BlendMode::Lighten));
        assert_eq!(app.ui.tool_options.gradient_blend_mode, BlendMode::Lighten);
        let shown = entries(&app, Tool::Gradient, false);
        assert_eq!(
            shown.iter().filter_map(|entry| entry.value().map(String::as_str)).collect::<Vec<_>>(),
            rows.iter().filter_map(|row| row.label()).collect::<Vec<_>>()
        );
        assert_eq!(checked(&app, Tool::Gradient, false), None);
        choose(&mut app, Item::Behind);
        assert!(app.ui.tool_options.gradient_behind);
        assert_eq!(app.ui.tool_options.gradient_blend_mode, BlendMode::Normal);
        assert_eq!(checked(&app, Tool::Gradient, false), None);
        assert_eq!(app.session.active().unwrap().history.past_len(), before);
    }
}

#[test]
fn only_behind_is_greyed_on_the_measured_layer_types() {
    let mut app = gradient(8);
    assert!(!context_enabled(&app, Item::Behind), "Background");
    for locks in [json!({}), json!({"all": true}), json!({"transparency": true})] {
        app.run("layer.new.layer", json!({})).unwrap();
        app.run("layer.setProps", json!({"locks": locks})).unwrap();
        let locked = locks["all"] == true || locks["transparency"] == true;
        assert_eq!(context_enabled(&app, Item::Behind), !locked);
        assert!(BlendMode::LAYER_MODES.iter().all(|mode| context_enabled(&app, Item::Blend(*mode))));
    }
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("layer.setProps", json!({"visible": false})).unwrap();
    assert!(context_enabled(&app, Item::Behind), "a hidden pixel layer");
    app.run("layer.newFillLayer.solidColor", json!({"color": "#c82828"})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert!(!context_enabled(&app, Item::Behind), "a Solid Color fill layer");

    app.run("layer.new.group", json!({})).unwrap();
    assert!(context_enabled(&app, Item::Behind), "a group");
    app.run("type.create", json!({"text": "Test", "x": 4, "y": 14})).unwrap();
    assert!(context_enabled(&app, Item::Behind), "a type layer");
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    assert!(context_enabled(&app, Item::Behind), "a Smart Object");
}

#[test]
fn unmeasured_depths_and_mask_targets_keep_the_previous_menu() {
    let mut sixteen = gradient(16);
    sixteen.run("layer.new.layer", json!({})).unwrap();
    let entries_have_behind =
        |app: &PhotocraftApp| entries(app, Tool::Gradient, false).iter().any(|entry| entry.value().is_some_and(|value| value == "Behind"));
    assert!(!entries_have_behind(&sixteen));
    assert!(!labels(&sixteen, Tool::Gradient).contains(&"Behind"), "automation lists only the drawn rows");
    assert_eq!(checked(&sixteen, Tool::Gradient, false), Some(Item::Blend(BlendMode::Normal)));

    let mut mask = gradient(8);
    mask.run("layer.new.layer", json!({})).unwrap();
    mask.run("layer.layerMask.revealAll", json!({})).unwrap();
    mask.run("channel.target", json!({"channel": "mask"})).unwrap();
    assert!(!entries_have_behind(&mask));
    assert!(!labels(&mask, Tool::Gradient).contains(&"Behind"), "automation lists only the drawn rows");
    assert_eq!(checked(&mask, Tool::Gradient, false), Some(Item::Blend(BlendMode::Normal)));
}
