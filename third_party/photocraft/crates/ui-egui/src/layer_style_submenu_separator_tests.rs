//! Layer > Layer Style keeps Blending Options in its own group (#14863).

use crate::menu_catalog::CATALOG;

#[test]
fn blending_options_is_separated_from_the_first_effect() {
    let ids: Vec<&str> = CATALOG.iter().filter(|r| r.0 == ["Layer", "Layer Style"]).map(|r| r.3).collect();
    let blending = ids.iter().position(|id| *id == "layer.layerStyle.blendingOptions").unwrap();
    let bevel = ids.iter().position(|id| *id == "layer.layerStyle.bevelEmboss").unwrap();
    assert!(blending < bevel, "Blending Options stays above the effects");
    let between = &ids[blending + 1..bevel];
    assert!(!between.is_empty(), "Blending Options opens its own group");
    assert!(between.iter().all(|id| *id == "---"), "only a separator follows Blending Options: {between:?}");
}
