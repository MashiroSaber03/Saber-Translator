//! The Layers panel's right-click menu entries in Photoshop's order. Items are command ids from the
//! menu catalog; the panel greys unavailable ones with the main menus' enablement and runs them as
//! menu invocations, so dialogs open like in the menu bar.

use photocraft_doc::text::TextShape;
use photocraft_doc::{ColorMode, LabelColor, Layer, LayerContent};

use super::layers_tree::{COLLAPSE_ALL, EFFECTS_TOGGLE, LAYER_CLEANUP, RENAME};

/// One entry: label, command id. `None` = separator.
pub type Entry = Option<(&'static str, &'static str)>;

/// English action key; each menu translates it using its existing display context.
pub(crate) fn mask_toggle_label(enabled: bool) -> &'static str {
    if enabled { "Disable Layer Mask" } else { "Enable Layer Mask" }
}

/// The command behind "Add Layer Mask" (the panel button and this menu). Like Photoshop, an active
/// selection becomes the mask; ⌥ inverts it (Hide Selection, or Hide All without a selection).
pub fn add_mask_command(has_selection: bool, alt: bool) -> &'static str {
    match (has_selection, alt) {
        (true, false) => "layer.layerMask.revealSelection",
        (true, true) => "layer.layerMask.hideSelection",
        (false, false) => "layer.layerMask.revealAll",
        (false, true) => "layer.layerMask.hideAll",
    }
}

/// What the Layers panel "Add a mask" button does for `layer` (#2075). Like Photoshop it never
/// replaces a mask: a layer without a layer mask gets one ([`add_mask_command`]); a layer that
/// already has one gets a vector mask instead (⌥: Hide All); a layer with both (or a shape layer,
/// whose path is already its vector mask, with a layer mask) gets nothing (`None`).
pub fn mask_button_command(layer: Option<&Layer>, has_selection: bool, alt: bool) -> Option<&'static str> {
    let l = layer?;
    if l.mask.is_none() {
        Some(add_mask_command(has_selection, alt))
    } else if l.vector_mask.is_none() && !matches!(l.content, LayerContent::Shape(_)) {
        Some(if alt { "layer.vectorMask.hideAll" } else { "layer.vectorMask.revealAll" })
    } else {
        None
    }
}

/// Commands that act on the active layer only and have no sensible meaning for a selection: Blending
/// Options (one dialog), Copy Layer Style (copy from which layer?) and the per-layer mask items.
/// With several layers selected they would hit whichever layer is active, not the one that was
/// right-clicked, so the menu greys them. Adding a mask, Paste/Clear Layer Style, Rasterize and
/// Export As (one file per layer, #3629) run on every selected layer instead.
pub fn single_layer_only(id: &str) -> bool {
    let adds_mask = matches!(id, "layer.layerMask.revealAll" | "layer.layerMask.hideAll" | "layer.layerMask.revealSelection" | "layer.layerMask.hideSelection");
    matches!(id, "layer.layerStyle.blendingOptions" | "layer.layerStyle.copyLayerStyle") || (id.starts_with("layer.layerMask.") && !adds_mask)
}

/// Entries the row menu leaves out while their command is off instead of greying them: the reference shows Paste
/// Shape Attributes only once shape attributes were copied (#18487).
pub(crate) fn hidden_while_off(id: &str) -> bool {
    id == "layer.pasteShapeAttributes"
}

/// Entries a single layer's name menu keeps, greyed, while their command is off, where every other entry that cannot run
/// is left out (#18482): the reference lists Mask All Objects on the Background row as well (#18483).
pub(crate) fn listed_while_off(id: &str) -> bool {
    id == "layer.maskAllObjects"
}

/// The untranslated label of a layer row that names one layer or several: Duplicate, Delete and
/// Rasterize act on every selected layer, so with several selected (`multi`) they read in the
/// plural, as in Photoshop. `None` for other commands. Shared by this menu and the canvas tools'
/// layer menu (#12358).
pub(crate) fn layer_count_label(command: &str, multi: bool) -> Option<&'static str> {
    let (one, several) = match command {
        "layer.duplicate" => ("Duplicate Layer…", "Duplicate Layers…"),
        "layer.delete" => ("Delete Layer", "Delete Layers"),
        "layer.rasterize.layer" => ("Rasterize Layer", "Rasterize Layers"),
        _ => return None,
    };
    Some(if multi { several } else { one })
}

/// The context menu entries for a layer's row: [`entries`], led on the Background's row
/// (`background`, [`photocraft_doc::Document::is_background`]) by Layer from Background… and a
/// separator, the Layer › New entry (#16764), except for Bitmap and Multichannel's short menus
/// (#18165). A multi-selection keeps the plain entries. The base of a clip group
/// (`clip_base`, [`photocraft_engine::layer_multi_cmds::merges_clipping_mask`]) reads Merge Clipping Mask in place of
/// Merge Down (#18481).
///
/// A plain group's row, and a selection of several layers with a plain group among them
/// (`selection_has_group`), get the group menus instead ([`group_row_menu`]).
pub fn row_entries(l: &Layer, multi: bool, has_selection: bool, background: bool, clip_base: bool, mode: ColorMode, selection_has_group: bool) -> Vec<Entry> {
    // #18165 measured these single Background rows only; other rows and multi-selections
    // retain the ordinary menu, including the existing command routing.
    if short_background_menu(mode, background, multi) {
        let mut v = Vec::new();
        if mode == ColorMode::Bitmap {
            v.push(Some((tl!("Quick Export as PNG"), "layer.quickExportAsPng")));
            v.push(Some((tl!("Export As…"), "layer.exportAs")));
            v.push(None);
        }
        v.push(Some((tl!("Artboard from Layers…"), "layer.new.artboardFromLayers")));
        return v;
    }
    if group_row_menu(l, multi, selection_has_group) {
        return if multi { multi_group_entries() } else { group_entries(l) };
    }
    let mut v: Vec<Entry> = Vec::new();
    if background && !multi {
        v.push(Some((tl!("Layer from Background…"), "layer.new.layerFromBackground")));
        v.push(None);
    }
    v.extend(entries(l, multi, has_selection));
    if clip_base
        && !multi
        && let Some(merge) = v.iter_mut().flatten().find(|e| e.1 == "layer.mergeDown")
    {
        *merge = (tl!("Merge Clipping Mask"), "layer.mergeLayers");
    }
    v
}

/// A group of layers: not an artboard or a frame, which keep the layer menu.
pub(crate) fn plain_group(l: &Layer) -> bool {
    l.is_group() && l.artboard().is_none() && l.frame.is_none()
}

/// Whether the row menu is one of the group menus: the right-clicked plain group's own, or, with several layers
/// selected (`multi`), the menu of a selection with a plain group in it (`selection_has_group`). A selection
/// without a group keeps the layer menu (#17357 measured selections with a group only).
pub(crate) fn group_row_menu(l: &Layer, multi: bool, selection_has_group: bool) -> bool {
    if multi { selection_has_group } else { plain_group(l) }
}

/// A plain group's row menu in the reference's order (#17355), trimmed to its state (#17356): entries that do
/// not apply are left out, not greyed. An empty group has nothing to export, merge, lock or copy as CSS; a
/// locked one (Lock All) cannot be deleted, styled or converted; a hidden one is not merged and offers Show
/// Group; a mask and effects each add their block. Rename Group… is the panel's own entry.
fn group_entries(l: &Layer) -> Vec<Entry> {
    let empty = l.children().is_none_or(<[Layer]>::is_empty);
    let locked = l.locks.all;
    let hidden = !l.visible;
    // Layer Cleanup is greyed on every group the reference was measured with; PhotoCraft has no such command.
    let mut v: Vec<Entry> = vec![Some((tl!("Layer Cleanup"), LAYER_CLEANUP)), None];
    v.push(Some((tl!("New Layer…"), "layer.new.layer")));
    v.push(Some((tl!("New Group…"), "layer.new.group")));
    v.push(Some((tl!("Duplicate Group…"), "layer.duplicate")));
    if !locked {
        v.push(Some((tl!("Delete Group"), "layer.delete")));
    }
    v.push(Some((tl!("Ungroup Layers"), "layer.ungroupLayers")));
    v.push(None);
    if !empty {
        v.push(Some((tl!("Quick Export as PNG"), "layer.quickExportAsPng")));
        v.push(Some((tl!("Export As…"), "layer.exportAs")));
        v.push(None);
    }
    if !empty && !hidden {
        v.push(Some((tl!("Merge Group"), "layer.mergeGroup")));
    }
    if !hidden {
        v.push(Some((tl!("Merge Visible"), "layer.mergeVisible")));
    }
    v.push(Some((tl!("Flatten Image"), "layer.flattenImage")));
    v.push(None);
    if !empty {
        v.push(Some((tl!("Lock Group"), "layer.lockLayers")));
    }
    v.push(Some((tl!("Rename Group…"), RENAME)));
    // Hide Layers shows the targeted layers when they are all hidden already, so one command serves both.
    v.push(Some((if hidden { tl!("Show Group") } else { tl!("Hide Group") }, "layer.hideLayers")));
    v.push(None);
    if !locked {
        v.push(Some((tl!("Blending Options…"), "layer.layerStyle.blendingOptions")));
        v.push(None);
    }
    v.push(Some((tl!("New Group from Layers…"), "layer.new.groupFromLayers")));
    v.push(Some((tl!("Collapse All Groups"), COLLAPSE_ALL)));
    v.push(None);
    v.push(Some((tl!("New Artboard"), "layer.new.artboard")));
    v.push(Some((tl!("Artboard from Group"), "layer.new.artboardFromGroup")));
    v.push(Some((tl!("Artboard from Layers…"), "layer.new.artboardFromLayers")));
    v.push(None);
    if !locked {
        v.push(Some((tl!("Convert to Smart Object"), "layer.smartObjects.convertToSmartObject")));
    }
    v.push(Some((tl!("Update All Modified Content"), "layer.smartObjects.updateAllModifiedContent")));
    v.push(None);
    if let Some(mask) = &l.mask {
        v.push(Some((tl!(mask_toggle_label(mask.enabled)), "layer.layerMask.enabled")));
        v.push(None);
    }
    if !l.effects.items.is_empty() {
        v.push(Some((tl!("Copy Layer Style"), "layer.layerStyle.copyLayerStyle")));
        v.push(Some((tl!("Clear Layer Style"), "layer.layerStyle.clear")));
        v.push(None);
    }
    // The reference's Copy SVG follows; PhotoCraft has no Copy SVG command yet.
    if !empty && !hidden {
        v.push(Some((tl!("Copy CSS"), "layer.copyCSS")));
    }
    v
}

/// The row menu of a selection of several layers with a group among them, in the reference's order (#17357).
/// Ungroup Layers is listed whatever else is selected. Rename Layer… is the panel's own entry.
fn multi_group_entries() -> Vec<Entry> {
    vec![
        Some((tl!("Layer Cleanup"), LAYER_CLEANUP)),
        None,
        Some((tl!("New Layer…"), "layer.new.layer")),
        Some((tl!("New Group…"), "layer.new.group")),
        Some((tl!("Duplicate Layers…"), "layer.duplicate")),
        Some((tl!("Delete Layers"), "layer.delete")),
        Some((tl!("Ungroup Layers"), "layer.ungroupLayers")),
        None,
        Some((tl!("Quick Export as PNG"), "layer.quickExportAsPng")),
        Some((tl!("Export As…"), "layer.exportAs")),
        None,
        Some((tl!("Merge Layers"), "layer.mergeLayers")),
        Some((tl!("Merge Visible"), "layer.mergeVisible")),
        Some((tl!("Flatten Image"), "layer.flattenImage")),
        None,
        Some((tl!("Link Layers"), "layer.linkLayers")),
        Some((tl!("Lock Layers…"), "layer.lockLayers")),
        Some((tl!("Rename Layer…"), RENAME)),
        Some((tl!("Hide Layers"), "layer.hideLayers")),
        None,
        Some((tl!("New Group from Layers…"), "layer.new.groupFromLayers")),
        Some((tl!("Collapse All Groups"), COLLAPSE_ALL)),
        Some((tl!("Frame from Layers…"), "layer.new.frameFromLayers")),
        None,
        Some((tl!("New Artboard"), "layer.new.artboard")),
        Some((tl!("Artboard from Layers…"), "layer.new.artboardFromLayers")),
        None,
        Some((tl!("Convert to Smart Object"), "layer.smartObjects.convertToSmartObject")),
        Some((tl!("Update All Modified Content"), "layer.smartObjects.updateAllModifiedContent")),
    ]
}

/// The measured short row menu excludes the host's Rename and Label Color additions too.
pub(crate) fn short_background_menu(mode: ColorMode, background: bool, multi: bool) -> bool {
    background && !multi && matches!(mode, ColorMode::Bitmap | ColorMode::Multichannel)
}

/// Frame, artboard and video rows were not measured for the common entries (#18483); they keep today's menu.
fn keeps_today_common_menu(l: &Layer) -> bool {
    l.artboard().is_some() || l.frame.is_some() || l.video.is_some()
}

/// Mask All Objects closes the smart object block of pixel, smart object, adjustment and Background rows, set off from
/// Rasterize Layer (#18483).
fn mask_all_objects(v: &mut Vec<Entry>, offered: bool) {
    if offered {
        v.push(Some((tl!("Mask All Objects"), "layer.maskAllObjects")));
        v.push(None);
    }
}

/// The context menu entries for a layer (Photoshop 2026 order, trimmed to the layer kind).
pub fn entries(l: &Layer, multi: bool, has_selection: bool) -> Vec<Entry> {
    // #18483: single rows (except frames, artboards and video) gain New Layer/Group, Collapse All
    // Groups, New Artboard, Lock/Hide and (on some kinds) Mask All Objects.
    let common = !multi && !keeps_today_common_menu(l);
    let mut v: Vec<Entry> = vec![Some((tl!("Blending Options…"), "layer.layerStyle.blendingOptions"))];
    v.push(None);
    if common {
        v.push(Some((tl!("New Layer…"), "layer.new.layer")));
        v.push(Some((tl!("New Group…"), "layer.new.group")));
    }
    for id in ["layer.duplicate", "layer.delete"] {
        if let Some(label) = layer_count_label(id, multi) {
            v.push(Some((tl!(label), id)));
        }
    }
    // Groups the clicked layer, or the whole selection when several layers are selected, after
    // Photoshop's New Group dialog.
    v.push(Some((tl!("Group from Layers…"), "layer.new.groupFromLayers")));
    if common {
        v.push(Some((tl!("Collapse All Groups"), COLLAPSE_ALL)));
    }
    v.push(None);
    v.push(Some((tl!("Quick Export as PNG"), "layer.quickExportAsPng")));
    v.push(Some((tl!("Export As…"), "layer.exportAs")));
    v.push(None);
    if multi {
        v.push(Some((tl!("Merge Layers"), "layer.mergeLayers")));
    } else if matches!(l.content, LayerContent::Group(_)) {
        // Photoshop's Merge Group: a group merges itself, not into the layer below (#3832).
        v.push(Some((tl!("Merge Group"), "layer.mergeGroup")));
    } else {
        v.push(Some((tl!("Merge Down"), "layer.mergeDown")));
    }
    v.push(Some((tl!("Merge Visible"), "layer.mergeVisible")));
    v.push(Some((tl!("Flatten Image"), "layer.flattenImage")));
    v.push(None);
    // Lock Layers…, Rename Layer… and Hide (Show) Layers form one block below the merge block, as in the group menu
    // (#18483); other rows get Rename with the link items from the panel (#17254).
    if common {
        v.push(Some((tl!("Lock Layers…"), "layer.lockLayers")));
        v.push(Some((tl!("Rename Layer…"), RENAME)));
        v.push(Some((if l.visible { tl!("Hide Layers") } else { tl!("Show Layers") }, if l.visible { "layer.hideLayers" } else { "layer.showLayers" })));
        v.push(None);
    }
    // A group's row leads the artboard block with New Artboard and Artboard from Group (#14566); the
    // right-click selected the row, so both act on the clicked group. Other measured single rows
    // get New Artboard… before Artboard from Layers… (#18483). Artboards, frames, video and a
    // multi-selection keep the block as it was.
    if !multi && l.is_group() && l.artboard().is_none() && l.frame.is_none() && l.video.is_none() {
        v.push(Some((tl!("New Artboard"), "layer.new.artboard")));
        v.push(Some((tl!("Artboard from Group"), "layer.new.artboardFromGroup")));
    } else if common && !l.is_group() {
        v.push(Some((tl!("New Artboard…"), "layer.new.artboard")));
    }
    v.push(Some((tl!("Artboard from Layers…"), "layer.new.artboardFromLayers")));
    // One frame entry, as in the reference (#17327): type and shape rows convert to a frame,
    // other rows make one from the layers.
    if !multi && matches!(l.content, LayerContent::Shape(_) | LayerContent::Text(_)) {
        // No dialog from the row, so no ellipsis; the catalogs have the "…" form only.
        v.push(Some((tl!("Convert to Frame…").trim_end_matches('…'), "layer.frame.convert")));
    } else {
        v.push(Some((tl!("Frame from Layers…"), "layer.new.frameFromLayers")));
    }
    v.push(None);
    v.push(Some((tl!("Convert to Smart Object"), "layer.smartObjects.convertToSmartObject")));
    if multi {
        // One item for the whole selection, whatever the clicked layer is: Rasterize acts on every
        // selected layer. Edit Contents and Convert to Layers work on one layer, so they are not
        // offered here.
        let id = "layer.rasterize.layer";
        if let Some(label) = layer_count_label(id, multi) {
            v.push(Some((label, id)));
        }
    } else {
        match &l.content {
            LayerContent::Text(_) => {}
            LayerContent::Shape(_) => v.push(Some(("Rasterize Layer", "layer.rasterize.shape"))),
            LayerContent::Smart(_) => {
                // After Convert to Smart Object: New Smart Object via Copy, then the edit/replace
                // block, Export Contents…, Convert to Linked…, Convert to Layers (#18485).
                v.push(Some((tl!("New Smart Object via Copy"), "layer.smartObjects.newSmartObjectViaCopy")));
                v.push(Some((tl!("Edit Contents"), "layer.smartObjects.editContents")));
                v.push(Some((tl!("Reset Transform"), "layer.smartObjects.resetTransform")));
                v.push(Some((tl!("Replace Contents…"), "layer.smartObjects.replaceContents")));
                v.push(Some((tl!("Relink to File…"), "layer.smartObjects.relinkToFile")));
                v.push(Some((tl!("Export Contents…"), "layer.smartObjects.exportContents")));
                v.push(Some((tl!("Convert to Linked…"), "layer.smartObjects.convertToLinked")));
                v.push(Some((tl!("Convert to Layers"), "layer.smartObjects.convertToLayers")));
                mask_all_objects(&mut v, common);
                v.push(Some(("Rasterize Layer", "layer.rasterize.smartObject")));
            }
            LayerContent::Fill(_) => v.push(Some(("Rasterize Layer", "layer.rasterize.fillContent"))),
            content => {
                mask_all_objects(&mut v, common && matches!(content, LayerContent::Raster(_) | LayerContent::Adjustment(_)));
                v.push(Some(("Rasterize Layer", "layer.rasterize.layer")));
            }
        }
    }
    // Photoshop offers it under Rasterize Layer for a layer with a style (it bakes the effects).
    if multi || (!matches!(l.content, LayerContent::Text(_)) && !l.effects.items.is_empty()) {
        v.push(Some(("Rasterize Layer Style", "layer.rasterize.layerStyle")));
    }
    // The shape attributes block (#18487): one shape layer copies and pastes, a selection only pastes (it is off,
    // and left out, unless every selected layer is a shape layer). Paste is left out until something was copied
    // ([`hidden_while_off`]).
    if let LayerContent::Shape(_) = l.content {
        v.push(None);
        if !multi {
            v.push(Some((tl!("Copy Shape Attributes"), "layer.copyShapeAttributes")));
        }
        v.push(Some((tl!("Paste Shape Attributes"), "layer.pasteShapeAttributes")));
    }
    v.push(None);
    // A selection has no single mask to toggle, apply or delete, so its menu offers Add Layer Mask only.
    if let Some(mask) = l.mask.as_ref().filter(|_| !multi) {
        v.push(Some((tl!(mask_toggle_label(mask.enabled)), "layer.layerMask.enabled")));
        v.push(Some((tl!("Apply Layer Mask"), "layer.layerMask.apply")));
        v.push(Some((tl!("Delete Layer Mask"), "layer.layerMask.delete")));
    } else {
        v.push(Some((tl!("Add Layer Mask"), add_mask_command(has_selection, false))));
    }
    v.push(Some((
        if l.clipped { tl!("Release Clipping Mask") } else { tl!("Create Clipping Mask") },
        if l.clipped { "layer.releaseClippingMask" } else { "layer.createClippingMask" },
    )));
    if !multi && let LayerContent::Text(text) = &l.content {
        v.push(None);
        match text.shape {
            TextShape::Point => v.push(Some(("Convert to Paragraph Text", "type.convertToParagraphText"))),
            TextShape::Box { .. } => v.push(Some(("Convert to Point Text", "type.convertToPointText"))),
            TextShape::Path { .. } | TextShape::Area { .. } => {}
        }
        v.push(Some(("Warp Text…", "type.warpText")));
        v.push(None);
        v.push(Some((tl!("Create Work Path"), "type.createWorkPath")));
        v.push(Some((tl!("Convert to Shape"), "type.convertToShape")));
        v.push(None);
        v.push(Some(("Rasterize Type", "layer.rasterize.type")));
        if !l.effects.items.is_empty() {
            v.push(Some(("Rasterize Layer Style", "layer.rasterize.layerStyle")));
        }
    }
    v.push(None);
    v.push(Some((tl!("Link Layers"), "layer.linkLayers")));
    v.push(Some((tl!("Select Linked Layers"), "layer.selectLinkedLayers")));
    v.push(None);
    v.push(Some((tl!("Copy Layer Style"), "layer.layerStyle.copyLayerStyle")));
    v.push(Some((tl!("Paste Layer Style"), "layer.layerStyle.pasteLayerStyle")));
    v.push(Some((tl!("Clear Layer Style"), "layer.layerStyle.clear")));
    v
}

/// The layer style menu of a layer's `fx` badge and its effect rows ("Effects" or one effect) (#2846, #18488), in
/// Photoshop's order. It acts on that layer, like Layer ▸ Layer Style; `effects_on` says which way the first entry
/// turns the layer's effects.
pub fn effects_entries(effects_on: bool) -> Vec<Entry> {
    let toggle = if effects_on { tl!("Disable Layer Effects") } else { tl!("Enable Layer Effects") };
    vec![
        Some((toggle, EFFECTS_TOGGLE)),
        None,
        Some((tl!("Blending Options…"), "layer.layerStyle.blendingOptions")),
        None,
        Some((tl!("Bevel & Emboss…"), "layer.layerStyle.bevelEmboss")),
        Some((tl!("Stroke…"), "layer.layerStyle.stroke")),
        Some((tl!("Inner Shadow…"), "layer.layerStyle.innerShadow")),
        Some((tl!("Inner Glow…"), "layer.layerStyle.innerGlow")),
        Some((tl!("Satin…"), "layer.layerStyle.satin")),
        Some((tl!("Color Overlay…"), "layer.layerStyle.colorOverlay")),
        Some((tl!("Gradient Overlay…"), "layer.layerStyle.gradientOverlay")),
        Some((tl!("Pattern Overlay…"), "layer.layerStyle.patternOverlay")),
        Some((tl!("Outer Glow…"), "layer.layerStyle.outerGlow")),
        Some((tl!("Drop Shadow…"), "layer.layerStyle.dropShadow")),
        None,
        Some((tl!("Copy Layer Style"), "layer.layerStyle.copyLayerStyle")),
        Some((tl!("Paste Layer Style"), "layer.layerStyle.pasteLayerStyle")),
        Some((tl!("Clear Layer Style"), "layer.layerStyle.clear")),
        None,
        Some((tl!("Global Light…"), "layer.layerStyle.globalLight")),
        Some((tl!("Create Layer"), "layer.layerStyle.createLayer")),
        Some((tl!("Hide All Effects"), "layer.layerStyle.hideAllEffects")),
        Some((tl!("Scale Effects…"), "layer.layerStyle.scaleEffects")),
    ]
}

pub(crate) fn color_name(color: LabelColor) -> &'static str {
    crate::i18n::tr_ctx(crate::i18n::current(), "layerLabel", color.label())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "layer_menu_artboard_group_tests.rs"]
mod layer_menu_artboard_group_tests;

#[cfg(test)]
#[path = "layer_menu_frame_entry_tests.rs"]
mod layer_menu_frame_entry_tests;

#[cfg(test)]
#[path = "background_row_menu_tests.rs"]
mod background_row_menu_tests;

#[cfg(test)]
#[path = "background_row_menu_special_modes_tests.rs"]
mod background_row_menu_special_modes_tests;

#[cfg(test)]
#[path = "layers_group_row_menu_tests.rs"]
mod layers_group_row_menu_tests;

#[cfg(test)]
#[path = "layers_group_menu_state_tests.rs"]
mod layers_group_menu_state_tests;

#[cfg(test)]
#[path = "layers_multi_row_menu_tests.rs"]
mod layers_multi_row_menu_tests;

#[cfg(test)]
#[path = "layers_row_menu_copy_shape_attributes_tests.rs"]
mod layers_row_menu_copy_shape_attributes_tests;

#[cfg(test)]
#[path = "layers_row_menu_common_entries_tests.rs"]
mod layers_row_menu_common_entries_tests;

#[cfg(test)]
#[path = "layers_row_menu_smart_object_entries_tests.rs"]
mod layers_row_menu_smart_object_entries_tests;

#[cfg(test)]
#[path = "layer_menu_order_tests.rs"]
mod layer_menu_order_tests;
