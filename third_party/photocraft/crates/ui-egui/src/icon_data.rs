//! The icons the framework's catalog lacks, embedded; sources and licences are listed in `ATTRIBUTION.md`.

use craft::ui::primitives::AppIcons;

/// PhotoCraft's own icon set, registered by `icons::register`. The documents draw with
/// `stroke-width="2"`.
pub static PHOTOCRAFT_ICONS: AppIcons = AppIcons::new("photocraft", Some(2.0), ICONS);

/// Every icon of the set: name and SVG document.
pub static ICONS: &[(&str, &[u8])] = &[
    ("arrange-consolidate-all-to-tabs", include_bytes!("../../../assets/icons/arrange-consolidate-all-to-tabs.svg")),
    ("arrange-four-up", include_bytes!("../../../assets/icons/arrange-four-up.svg")),
    ("arrange-six-up", include_bytes!("../../../assets/icons/arrange-six-up.svg")),
    ("arrange-three-up-horizontal", include_bytes!("../../../assets/icons/arrange-three-up-horizontal.svg")),
    ("arrange-three-up-stacked", include_bytes!("../../../assets/icons/arrange-three-up-stacked.svg")),
    ("arrange-three-up-vertical", include_bytes!("../../../assets/icons/arrange-three-up-vertical.svg")),
    ("arrange-tile-all-horizontally", include_bytes!("../../../assets/icons/arrange-tile-all-horizontally.svg")),
    ("arrange-tile-all-vertically", include_bytes!("../../../assets/icons/arrange-tile-all-vertically.svg")),
    ("arrange-two-up-horizontal", include_bytes!("../../../assets/icons/arrange-two-up-horizontal.svg")),
    ("arrange-two-up-vertical", include_bytes!("../../../assets/icons/arrange-two-up-vertical.svg")),
    ("arrow-left-right", include_bytes!("../../../assets/icons/arrow-left-right.svg")),
    ("circle-dashed", include_bytes!("../../../assets/icons/circle-dashed.svg")),
    ("ellipsis", include_bytes!("../../../assets/icons/ellipsis.svg")),
    ("fg-bg-colors", include_bytes!("../../../assets/icons/fg-bg-colors.svg")),
    ("file-plus", include_bytes!("../../../assets/icons/file-plus.svg")),
    ("folder-plus", include_bytes!("../../../assets/icons/folder-plus.svg")),
    ("gradient-tool", include_bytes!("../../../assets/icons/gradient-tool.svg")),
    ("grid-2x2", include_bytes!("../../../assets/icons/grid-2x2.svg")),
    ("history-brush", include_bytes!("../../../assets/icons/history-brush.svg")),
    ("house", include_bytes!("../../../assets/icons/house.svg")),
    ("image-plus", include_bytes!("../../../assets/icons/image-plus.svg")),
    ("lasso-polygon", include_bytes!("../../../assets/icons/lasso-polygon.svg")),
    ("link-2", include_bytes!("../../../assets/icons/link-2.svg")),
    ("message-square", include_bytes!("../../../assets/icons/message-square.svg")),
    ("panel-left", include_bytes!("../../../assets/icons/panel-left.svg")),
    ("path-op-combine", include_bytes!("../../../assets/icons/path-op-combine.svg")),
    ("path-op-exclude", include_bytes!("../../../assets/icons/path-op-exclude.svg")),
    ("path-op-intersect", include_bytes!("../../../assets/icons/path-op-intersect.svg")),
    ("path-op-merge", include_bytes!("../../../assets/icons/path-op-merge.svg")),
    ("path-op-new-layer", include_bytes!("../../../assets/icons/path-op-new-layer.svg")),
    ("path-op-subtract", include_bytes!("../../../assets/icons/path-op-subtract.svg")),
    ("pipette", include_bytes!("../../../assets/icons/pipette.svg")),
    ("quick-mask-masked-areas", include_bytes!("../../../assets/icons/quick-mask-masked-areas.svg")),
    ("quick-mask-off", include_bytes!("../../../assets/icons/quick-mask-off.svg")),
    ("quick-mask-selected-areas", include_bytes!("../../../assets/icons/quick-mask-selected-areas.svg")),
    ("rectangle-horizontal", include_bytes!("../../../assets/icons/rectangle-horizontal.svg")),
    ("rectangle-vertical", include_bytes!("../../../assets/icons/rectangle-vertical.svg")),
    ("redo-2", include_bytes!("../../../assets/icons/redo-2.svg")),
    ("selection-brush", include_bytes!("../../../assets/icons/selection-brush.svg")),
    ("share", include_bytes!("../../../assets/icons/share.svg")),
    ("spirit-level", include_bytes!("../../../assets/icons/spirit-level.svg")),
    ("square-dashed", include_bytes!("../../../assets/icons/square-dashed.svg")),
    ("square-dashed-mouse-pointer", include_bytes!("../../../assets/icons/square-dashed-mouse-pointer.svg")),
    ("triangle-alert", include_bytes!("../../../assets/icons/triangle-alert.svg")),
    ("type", include_bytes!("../../../assets/icons/type.svg")),
    ("type-vertical", include_bytes!("../../../assets/icons/type-vertical.svg")),
    ("vector-shape", include_bytes!("../../../assets/icons/vector-shape.svg")),
    ("x", include_bytes!("../../../assets/icons/x.svg")),
];
