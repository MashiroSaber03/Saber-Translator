//! The shared Layer Style selector receives grouped entries and stable blend-mode keys.
use super::{blend_modes, tests::app_with_layer};
use photocraft_color::BlendMode;

#[test]
fn separates_the_five_blend_groups_and_keeps_the_layers_paint_net_mode() {
    let mut app = app_with_layer(32);
    let state = app.session.active_mut().unwrap();
    let id = state.active_layer.unwrap();
    let mut layer = state.doc.layer(id).unwrap().clone();
    let own = BlendMode::PAINT_NET_MODES[0];
    layer.blend = own;
    let entries = blend_modes(&layer);
    let groups: Vec<_> = entries.windows(2).filter(|pair| pair[0].is_separator()).filter_map(|pair| pair[1].value().map(String::as_str)).collect();
    assert_eq!(groups, ["Darken", "Lighten", "Overlay", "Difference", "Hue"]);
    assert_eq!(entries.iter().filter(|entry| entry.is_separator()).count(), groups.len());
    let keys: Vec<_> = entries.iter().filter_map(|entry| entry.value().map(String::as_str)).collect();
    let expected: Vec<_> = BlendMode::LAYER_MODES.into_iter().chain([own]).map(BlendMode::label).collect();
    assert_eq!(keys, expected);
}
