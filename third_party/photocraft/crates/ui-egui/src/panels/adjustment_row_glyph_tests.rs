//! An adjustment layer's Layers panel row shows its own adjustment's glyph, not one shared by every
//! adjustment (#9038).

use std::collections::HashSet;

use craft::behavior::IconId;
use craft::imaging::ui::adjust::AdjustmentKind;
use craft::layers::ui::tree::LayerTree;
use craft::ui::primitives::IconSpec;
use photocraft_doc::{Adjustment, Layer, LayerContent};
use serde_json::json;

use crate::PhotocraftApp;

#[test]
fn every_new_adjustment_layer_row_shows_its_own_glyph() {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let mut layers = Vec::new();
    for spec in photocraft_engine::command_specs().iter().filter(|c| c.id.starts_with("layer.newAdjustmentLayer.")) {
        s.execute(spec.id, json!({})).unwrap();
        layers.push((spec.id, s.active().unwrap().active_layer().unwrap()));
    }
    assert!(layers.len() > 10, "the sweep found {} adjustment commands", layers.len());
    let mystery = Layer::new("Mystery", LayerContent::Adjustment(Adjustment::Unsupported { psd_key: "xyzw".into(), raw: vec![1, 2, 3].into() }));
    let mystery_id = mystery.id;
    s.edit("unsupported fixture", |doc, _| {
        doc.layers.push(mystery);
        Ok(())
    })
    .unwrap();
    let app = PhotocraftApp::new(s, crate::Services::default());
    let tree = super::layers_tree::PhotoLayers::new(&app, app.session.active().unwrap(), &Default::default(), false, None);
    let mut seen = HashSet::new();
    for (command, id) in layers {
        let icon = tree.info(&id).icon.unwrap_or_else(|| panic!("{command}: the row shows the generic glyph"));
        assert!(seen.insert(icon.name().to_owned()), "{command} shares {} with another adjustment", icon.name());
    }
    assert!(tree.info(&mystery_id).icon.is_none(), "an adjustment kept as imported keeps the generic glyph");
}

#[test]
fn footer_menu_keeps_adjustments_and_fills_grouped_with_their_icons() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let app = PhotocraftApp::new(session, crate::Services::default());
    let tree = super::layers_tree::PhotoLayers::new(&app, app.session.active().unwrap(), &Default::default(), false, None);
    let footer = tree.footer();
    let commands: Vec<_> = photocraft_engine::command_specs().iter().filter_map(|spec| spec.id.strip_prefix("layer.newAdjustmentLayer.")).collect();
    assert_eq!(commands.len(), AdjustmentKind::ALL.len());
    let (adjustments, rest) = footer.adjustment_menu.split_at(commands.len());
    let (separator, fills) = rest.split_first().expect("divider before the fills");
    for (entry, key) in adjustments.iter().zip(commands) {
        let kind = AdjustmentKind::ALL.into_iter().find(|kind| kind.key() == key).expect("catalog kind for each command");
        assert_eq!(entry.value().unwrap(), &format!("layer.newAdjustmentLayer.{key}"));
        assert_eq!(entry.icon_spec(), Some(&IconSpec::svg(kind.icon())));
    }
    assert!(separator.is_separator());
    let expected_fills = [("solidColor", "circle_filled"), ("gradient", "gradient"), ("pattern", "grid")];
    assert_eq!(fills.len(), expected_fills.len());
    for (entry, (key, icon)) in fills.iter().zip(expected_fills) {
        assert_eq!(entry.value().unwrap(), &format!("layer.newFillLayer.{key}"));
        assert_eq!(entry.icon_spec(), Some(&IconSpec::svg(IconId::new(icon))));
    }
}
