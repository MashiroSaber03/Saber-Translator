//! Photoshop refuses to paint on or move a hidden layer (#571): the painting and retouching
//! tools, the Paint Bucket, the Gradient and the Move tool stop with "the target layer is hidden"
//! instead of changing pixels nobody can see. A layer inside a hidden group is hidden too. An
//! alpha channel or Quick Mask target has no layer. An Eraser stroke checks an ordinary alpha
//! channel's own visibility instead.

use photocraft_doc::{Document, LayerContent, LayerId};
use serde_json::Value;

use crate::Session;
use crate::channel_cmds::{ChannelTarget, Target, target_of};
use crate::doc_state::DocState;

/// Photoshop's alert text.
pub const HIDDEN: &str = "Could not complete your request because the target layer is hidden.";

/// The Art History Brush's own alert text (#12638).
pub const ART_HISTORY_HIDDEN: &str = "Could not use the art history brush because the target layer is hidden.";
/// The Art History Brush's 16-bit alert. In the cases [`art_history_bits16_first`] names it replaces the
/// hidden, Lock All and group alerts (#18505).
pub const ART_HISTORY_BITS16: &str =
    "Could not use the art history brush because it does not work with 16 bit per channel images (convert image to 8 bit per channel to edit).";

/// The Background Eraser's layer alert (#18095).
pub const BACKGROUND_ERASER_HIDDEN: &str = "Could not use the background eraser because the target layer is hidden.";

/// The Eraser cannot edit an ordinary alpha channel with its eye turned off (#17707).
pub const ERASER_ALPHA_HIDDEN: &str = "Could not use the eraser because the target channel is hidden.";

/// The gradient's alerts for a pixel layer's mask it can't draw into (#18637): the layer is hidden, or it has Lock All
/// (its own or a group's). Measured with the Gradient tool in Gradient mode.
pub const GRADIENT_MASK_HIDDEN: &str = "Could not use the gradient tool because the target layer mask is hidden.";
pub const GRADIENT_MASK_LOCKED: &str = "Could not use the gradient tool because the layer is locked.";

/// The Color Replacement tool's alerts for a target it can't recolour (#17782): a pixel layer's
/// mask, an adjustment layer (its mask or its content), a group's mask, an alpha channel or the
/// Quick Mask.
pub const COLOR_REPLACEMENT_MASK: &str = "Could not use the Color Replacement tool because it only works in full color modes.";
pub const COLOR_REPLACEMENT_ADJUSTMENT: &str = "Could not use the Color Replacement tool because the target is an adjustment layer.";
pub const COLOR_REPLACEMENT_GROUP: &str = "Could not use the Color Replacement tool because the target is a group.";
pub const COLOR_REPLACEMENT_ALPHA: &str = "Could not use the Color Replacement tool because it does not work with alpha channels.";
/// Its alert for some but not all colour channels targeted (#17783); one channel alone gets
/// [`COLOR_REPLACEMENT_MASK`].
pub const COLOR_REPLACEMENT_COMPOSITE: &str = "Could not use the Color Replacement tool because the target channels do not cover the composite.";

/// Commands that paint on, or move, the target layer.
const GATED: &[&str] = &[
    "paint.stroke",
    "paint.pencil",
    "paint.mixerBrush",
    "paint.colorReplacement",
    "paint.bucket",
    "paint.gradient",
    "paint.magicEraser",
    "paint.backgroundEraser",
    "paint.cloneStamp",
    "paint.healingBrush",
    "paint.spotHealing",
    "paint.patch",
    "paint.dodge",
    "paint.burn",
    "paint.sponge",
    "paint.blur",
    "paint.sharpen",
    "paint.smudge",
    "paint.historyBrush",
    "paint.artHistoryBrush",
    "layer.translate",
];

/// Whether the Art History Brush answers a layer's pixels with its 16-bit alert (`ART_HISTORY_BITS16`) in place
/// of the layer's own alert (#18505). Only the cases measured in the reference application: an RGB, 16-bit document
/// with more than one layer, and a top-level target that is a pixel layer, hidden with no pixel lock, or shown with
/// Lock All, or an empty shown group. Other modes, Smart Object, type and shape layers, nested layers and other
/// lock combinations keep their own alerts (not measured).
pub fn art_history_bits16_first(doc: &Document, id: LayerId) -> bool {
    use photocraft_color::{ColorMode, SampleType};
    let (Some(layer), Some(path)) = (doc.layer(id), doc.path_of(id)) else { return false };
    if doc.depth != SampleType::U16 || doc.mode != ColorMode::Rgb || doc.layer_count() < 2 || path.len() != 1 {
        return false;
    }
    let locks = doc.effective_locks(id);
    match &layer.content {
        LayerContent::Group(g) => g.children.is_empty() && layer.visible,
        LayerContent::Raster(_) if !layer.visible => !(locks.all || locks.pixels || locks.transparency),
        LayerContent::Raster(_) => locks.all,
        _ => false,
    }
}

/// Is the layer shown: it and every group around it visible.
fn shown(doc: &Document, id: LayerId) -> bool {
    doc.path_of(id).is_some_and(|path| (1..=path.len()).all(|n| path.get(..n).and_then(|p| doc.layer_at(p)).is_some_and(|l| l.visible)))
}

/// Whether the current target is an ordinary alpha channel whose own eye is off.
/// The canvas uses this separately from the general hidden-layer probe, which is shared by painting tools.
pub fn hidden_alpha_target(s: &Session) -> bool {
    let Some(st) = s.active() else { return false };
    let ChannelTarget::Alpha(index) = st.channel_view.target else { return false };
    hidden_alpha(st, index)
}

fn hidden_alpha(st: &DocState, index: usize) -> bool {
    st.doc.channels.get(index).is_some_and(|channel| channel.spot.is_none() && !st.channel_view.alpha_shown(index))
}

/// Why command `id` with `params` must not run: a hidden layer, a hidden ordinary alpha channel
/// the Eraser targets, or a Color Replacement target it can't recolour ([`color_replacement_target`]).
pub fn refusal(s: &Session, id: &str, params: &Value) -> Option<&'static str> {
    if !GATED.contains(&id) {
        return None;
    }
    let params = crate::channel_cmds::inject_target(s, id, params.clone());
    // The Color Replacement tool's target refusals come first: a hidden layer's mask gets them (#17782),
    // and so do an alpha channel and the Quick Mask, which other commands may paint.
    // Admission returns them, so a refused stroke leaves a floating selection floating, with no History step.
    if id == "paint.colorReplacement"
        && let Some(why) = color_replacement_target(s, &params)
    {
        return Some(why);
    }
    if id == "paint.gradient"
        && let Some(why) = gradient_mask_refusal(s, &params)
    {
        return Some(why);
    }
    let target = target_of(&params);
    if let Target::Alpha(index) = target {
        let eraser = matches!(id, "paint.stroke" | "paint.pencil")
            && params.get("erase").and_then(Value::as_bool) == Some(true)
            && !params.get("mode").and_then(Value::as_str).is_some_and(|mode| mode.eq_ignore_ascii_case("clear"));
        return (eraser && s.active().is_some_and(|st| hidden_alpha(st, index))).then_some(ERASER_ALPHA_HIDDEN);
    }
    if target == Target::QuickMask {
        return None;
    }
    let st = s.active()?;
    if id == "layer.translate" && matches!(crate::commands::explicit_layer(s, &params), Ok(None)) && st.selected_layers().len() > 1 {
        return None;
    }
    let layer = st.doc.layer(crate::commands::layer_param(s, &params).ok()?)?;
    if shown(&st.doc, layer.id) {
        return None;
    }
    // The Art History Brush's text was measured on a layer's pixels only.
    Some(match id {
        "paint.artHistoryBrush" if target == Target::Pixels => {
            if art_history_bits16_first(&st.doc, layer.id) {
                ART_HISTORY_BITS16
            } else {
                ART_HISTORY_HIDDEN
            }
        }
        "paint.backgroundEraser" if background_eraser_hidden_is_measured(&st.doc, layer, target) => BACKGROUND_ERASER_HIDDEN,
        _ => HIDDEN,
    })
}

/// A filter mask and the unmeasured colour modes keep the ordinary hidden-layer error.
fn background_eraser_hidden_is_measured(doc: &Document, layer: &photocraft_doc::Layer, target: Target) -> bool {
    use photocraft_doc::{ColorMode, LayerContent};
    if doc.depth == photocraft_color::SampleType::F32 {
        return false;
    }
    match (&layer.content, target) {
        (LayerContent::Raster(_), Target::Pixels) => true,
        (LayerContent::Raster(_), Target::Mask) => matches!(doc.mode, ColorMode::Rgb | ColorMode::Lab | ColorMode::Grayscale),
        (LayerContent::Adjustment(_) | LayerContent::Group(_), Target::Pixels | Target::Mask) => doc.mode == ColorMode::Rgb,
        _ => false,
    }
}

/// Why `paint.gradient` with `params` (its `target` filled in) can't draw into a pixel layer's mask (#18637): the layer is
/// hidden, else it has Lock All. A hidden or locked adjustment, fill or group layer's mask was not measured and keeps the
/// generic refusals. These texts are Gradient mode's: a Classic call (`"classic": true`) or one without the flag keeps the
/// generic refusals too (#18902).
fn gradient_mask_refusal(s: &Session, params: &Value) -> Option<&'static str> {
    if params.get("classic").and_then(Value::as_bool) != Some(false) || crate::channel_cmds::target_of(params) != crate::channel_cmds::Target::Mask {
        return None;
    }
    let st = s.active()?;
    let id = crate::commands::layer_param(s, params).ok()?;
    let layer = st.doc.layer(id).filter(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)) && l.mask.is_some())?;
    if !shown(&st.doc, layer.id) {
        Some(GRADIENT_MASK_HIDDEN)
    } else if st.doc.effective_locks(layer.id).all {
        Some(GRADIENT_MASK_LOCKED)
    } else {
        None
    }
}

/// Why `paint.colorReplacement` with `params` (its `target` filled in) can't recolour its target
/// (#17782): the tool works on a pixel layer's full colour composite only, not on some of its
/// colour channels (#17783). The target decides
/// before the colour mode, depth, hidden and locked checks. Measured in RGB documents only: other
/// modes, a smart object's filter mask and the masks of type, shape, fill and smart object layers
/// keep the command's generic refusal.
pub fn color_replacement_target(s: &Session, params: &Value) -> Option<&'static str> {
    let st = s.active()?;
    if st.doc.mode != photocraft_doc::ColorMode::Rgb {
        return None;
    }
    let target = target_of(params);
    if matches!(target, Target::Alpha(_) | Target::QuickMask) {
        return Some(COLOR_REPLACEMENT_ALPHA);
    }
    let layer = st.doc.layer(crate::commands::layer_param(s, params).ok()?)?;
    match (&layer.content, target) {
        // An adjustment layer's content is sent as its mask (the canvas's `paint_target`).
        (photocraft_doc::LayerContent::Adjustment(_), Target::Mask | Target::Pixels) => Some(COLOR_REPLACEMENT_ADJUSTMENT),
        (photocraft_doc::LayerContent::Group(_), Target::Mask) => Some(COLOR_REPLACEMENT_GROUP),
        (photocraft_doc::LayerContent::Raster(_), Target::Mask) => Some(COLOR_REPLACEMENT_MASK),
        // Some colour channels of a pixel layer, not all (#17783): one alone is "full color modes",
        // two the composite they don't cover. All of them are the composite and paint.
        (photocraft_doc::LayerContent::Raster(_), Target::Pixels) => {
            let colors = crate::color_channels::target(s, params).ok()??;
            (colors.len() < crate::channel_cmds::color_count(&st.doc)).then_some(if colors.len() == 1 {
                COLOR_REPLACEMENT_MASK
            } else {
                COLOR_REPLACEMENT_COMPOSITE
            })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "brush_hidden_channel_tests.rs"]
mod brush_hidden_channel_tests;

#[cfg(test)]
#[path = "eraser_hidden_channel_tests.rs"]
mod eraser_hidden_channel_tests;

#[cfg(test)]
#[path = "cmd/layer_multi_cmds/move_hidden_in_selection_tests.rs"]
mod move_hidden_in_selection_tests;
