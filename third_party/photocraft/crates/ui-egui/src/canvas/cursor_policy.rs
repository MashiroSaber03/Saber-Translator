//! The rules the tools' cursors and the Alt stand-in share: which tools show a brush-tip centre,
//! which let ⌥ sample or load paint, the Pencil's tip shape, and the pointers of the tools whose
//! cursor is no brush tip.

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor, PointerGlyph};
use craft::keymap::Mods;
use photocraft_engine::prefs::PaintingCursor as PaintingPref;

use super::PhotocraftApp;
use crate::state::Tool;

/// Whether an aliased (Pencil) dab of `size` pixels is round rather than its whole square. The dab
/// fills the pixels whose centres lie within its radius of the grid centre
/// (`paint::grid_center`), so up to 3 px the corner pixels are in and the dab is a square; from 4 px
/// on they fall outside and it is a disc (#2662).
pub(crate) fn pencil_tip_is_round(size: f32) -> bool {
    let n = if size.is_finite() { size.round().clamp(1.0, 100_000.0) } else { 1.0 };
    let h = n / 2.0;
    (h - 0.5) * std::f32::consts::SQRT_2 > h
}

/// Whether a brush-tip circle draws its centre mark.
/// Clone Stamp and Healing Brush stay an empty circle until Option is held, the source-point
/// cursor (their ⌥ with Normal Brush Tip shows the sample target instead, [`source_target`]). Other brushes follow Preferences › Cursors › Show Crosshair in Brush Tip, as
/// in Photoshop; the Background Eraser and the Color Replacement tool (#11934) always show their
/// sampling hotspot, and the Remove tool its centre + (#12550).
pub(crate) fn brush_tip_centre(tool: Tool, option: bool, show_crosshair: bool) -> bool {
    if matches!(tool, Tool::QuickSelection | Tool::SelectionBrush) {
        return false;
    }
    if matches!(tool, Tool::CloneStamp | Tool::Healing) {
        return option || show_crosshair;
    }
    show_crosshair || matches!(tool, Tool::BackgroundEraser | Tool::ColorReplacement | Tool::Remove)
}

/// The mark at the centre of Quick Selection's ring with `mods` held: a "−" while ⌥ would subtract
/// from a selection (#16822). ⇧ alone and no selection keep the plain ring, as in the reference;
/// ⇧⌥, Control+⌥ (the brush-resize drag) and the options bar's mode were not measured and keep it
/// too. The Selection Brush's ring always has a mark: "+", or "−" while ⌥ subtracts, with or
/// without a selection; ⇧ doesn't change it (#20339). On the bar's Subtract the marks swap, as a
/// stroke does: ⌥ then adds (#16848). `None` for any other tool.
pub(crate) fn quick_selection_badge(app: &PhotocraftApp, mods: Mods) -> Option<CursorBadge> {
    if app.ui.tool == Tool::SelectionBrush {
        let subtract = crate::retouch_ui::selection_brush_subtracts(app) != mods.alt;
        return Some(if subtract { CursorBadge::Subtract } else { CursorBadge::Add });
    }
    (app.ui.tool == Tool::QuickSelection && mods.alt && !mods.shift && !mods.ctrl && super::tool_feedback::has_selection(app)).then_some(CursorBadge::Subtract)
}

/// Whether the brush cursor is the reference's fixed sample target (a small circle with a cross
/// through the hotspot) at any tip size: ⌥ with Painting Cursors = Normal Brush Tip, for the Healing
/// Brush (#12113), the Clone Stamp (#12610) and the Spot Healing Brush (#12561, whose ⌥-click only
/// alerts). `resize` is Ctrl+⌥, the brush resize drag's chord: the Clone Stamp and the Spot Healing
/// Brush keep their tip for it. The other Painting Cursors settings were not measured and keep the
/// tip with its centre mark ([`brush_tip_centre`]); Caps Lock keeps the precise crosshair.
pub(crate) fn source_target(tool: Tool, option: bool, resize: bool, painting: PaintingPref, caps_lock: bool) -> bool {
    let sampler = match tool {
        Tool::Healing => true,
        Tool::CloneStamp | Tool::SpotHealing => !resize,
        _ => false,
    };
    sampler && option && painting == PaintingPref::NormalTip && !caps_lock
}

/// The sample target [`source_target`] and the Mixer Brush's ⌥ load show.
pub(crate) fn sample_target() -> Cursor {
    Cursor::Painted(PaintedCursor::circle(5.0).marked(true, None))
}

/// The Color Sampler tool's delete pointer over a sampler with Alt (an arrow with scissors), which
/// a painting tool's Shift+Alt shows over a colour sampler, where a click deletes it (#17570).
pub(crate) fn sampler_delete() -> Cursor {
    PaintedCursor::badged(CursorIcon::Default, CursorBadge::Scissors).into()
}

/// The pointer of a painting tool that acts on a click and has no brush tip: the Paint Bucket's
/// arrow with the bucket below right of it, the hotspot on the arrow's tip, so a click fills the
/// pixel under the tip (#12539), and the Magic Eraser's own icon with the hotspot on the eraser's
/// end at the lower left (#12001). Precise Other Cursors (or Caps Lock, `precise`) gives both the
/// crosshair (#3968). `None` for a tool that strokes with the brush.
pub(crate) fn click_tool_cursor(tool: Tool, precise: bool) -> Option<Cursor> {
    match tool {
        Tool::PaintBucket if !precise => Some(Cursor::Painted(PaintedCursor::pointer_tool(PointerGlyph::Arrow, crate::icons::tool_icon(tool)))),
        Tool::MagicEraser if !precise => Some(Cursor::Painted(PaintedCursor::tool(crate::icons::tool_icon(tool), MAGIC_ERASER_HOTSPOT, None))),
        Tool::PaintBucket | Tool::MagicEraser => Some(Cursor::Painted(PaintedCursor::Crosshair)),
        _ => None,
    }
}

/// Object Selection's pointer (#12865): a crosshair centred on the hotspot with a small dotted
/// rectangle at its lower right, the same with ⇧, ⌥ or ⇧⌥ held (the keys still add, subtract and
/// intersect, but draw no + / − / ×). The options bar's own mode (`bar_badge`, #12853) keeps the
/// badged crosshair, with Precise Other Cursors or Caps Lock too, as before. Otherwise Precise
/// Other Cursors (or Caps Lock, `precise`) keep the plain crosshair, as before: the reference was
/// not measured in either case.
pub(crate) fn object_selection_cursor(bar_badge: Option<CursorBadge>, precise: bool) -> Cursor {
    match bar_badge {
        Some(badge) => PaintedCursor::badged(craft::behavior::CursorIcon::Crosshair, badge).into(),
        None if precise => Cursor::Painted(PaintedCursor::Crosshair),
        None => Cursor::Painted(PaintedCursor::strokes(object_selection_rings())),
    }
}

/// [`object_selection_cursor`]'s strokes around the hotspot: the four crosshair arms, then the
/// dotted rectangle (x 4–12, y 4–10) as dashes 2 points long with 1 point gaps.
pub(crate) fn object_selection_rings() -> Vec<Vec<egui::Pos2>> {
    use egui::pos2;
    let mut rings = vec![vec![pos2(-8.0, 0.0), pos2(8.0, 0.0)], vec![pos2(0.0, -8.0), pos2(0.0, 8.0)]];
    let (x0, y0, x1, y1) = (4.0f32, 4.0f32, 12.0f32, 10.0f32);
    let mut dashes = |a: egui::Pos2, b: egui::Pos2| {
        let len = (b - a).length();
        let dir = (b - a) / len;
        let mut t = 0.0;
        while t < len {
            rings.push(vec![a + dir * t, a + dir * (t + 2.0).min(len)]);
            t += 3.0;
        }
    };
    dashes(pos2(x0, y0), pos2(x1, y0));
    dashes(pos2(x1, y0), pos2(x1, y1));
    dashes(pos2(x1, y1), pos2(x0, y1));
    dashes(pos2(x0, y1), pos2(x0, y0));
    rings
}

/// The Magic Eraser icon's point that sits on the pointer, in its 24-unit box: the middle of the eraser's end, which
/// lies at the lower left of the `eraser_magic` glyph (#12001).
pub(crate) const MAGIC_ERASER_HOTSPOT: egui::Vec2 = egui::vec2(4.6, 18.4);

/// Path Selection's own pointer (#13295): the light arrow, and the solid one with ⌥ (without ⌘)
/// where a press would land on a component (`path_components::over_component`). ⌘ keeps the light
/// one; Precise Other Cursors (or Caps Lock, `precise`) the crosshair. `mods` and `at` are the
/// press's while a drag runs, so the arrow does not flicker under an ⌥-drag: the components move
/// away from the pointer only on release.
pub(crate) fn path_selection_cursor(app: &PhotocraftApp, mods: Mods, at: Option<[f64; 2]>, precise: bool) -> Cursor {
    if precise {
        return Cursor::Painted(PaintedCursor::Crosshair);
    }
    let over = mods.alt && !mods.cmd && at.is_some_and(|at| crate::path_components::over_component(app, at));
    Cursor::Painted(PaintedCursor::arrow(!over))
}

/// Tools on which holding ⌥ (Alt) switches to the Eyedropper: a click or drag sets the
/// foreground colour, as with the Eyedropper itself (#417, the Background Eraser #11906, the Color
/// Replacement tool #11914).
pub(crate) fn alt_samples(tool: Tool, mods: craft::keymap::Mods) -> bool {
    // Control+Alt is the brush-resize drag (`brush_resize`), not sampling.
    mods.alt && !mods.ctrl && matches!(tool, Tool::Brush | Tool::Pencil | Tool::Gradient | Tool::PaintBucket | Tool::BackgroundEraser | Tool::ColorReplacement)
}

/// Whether the Eyedropper can be `tool`'s ⌥ stand-in.
pub(crate) fn alt_eyedropper(tool: Tool) -> bool {
    alt_samples(tool, Mods::ALT) || shape_alt_sets_fill(tool)
}

/// Shape tools whose Alt Eyedropper also updates the tool's Fill.
pub(super) fn shape_alt_sets_fill(tool: Tool) -> bool {
    matches!(tool, Tool::Triangle | Tool::CustomShape | Tool::Rectangle | Tool::EllipseShape | Tool::Polygon | Tool::Star)
}

/// Whether an Alt press samples the foreground and Fill for a shape tool. Sampling requires Shape
/// mode, no active shape layer, and a sampleable pixel. The Star keeps Shift+Alt for drawing a
/// constrained shape from the centre. Control+Alt is excluded, as in [`alt_samples`].
pub(crate) fn shape_alt_samples(app: &mut PhotocraftApp, mods: Mods, x: f64, y: f64) -> bool {
    mods.alt
        && !mods.ctrl
        && (!mods.shift || app.ui.tool != Tool::Star)
        && shape_alt_sets_fill(app.ui.tool)
        && app.ui.tool_options.shape_mode == craft::draw::ui::VectorMode::Shape
        && crate::vector_ui::active_shape_path(app).is_none()
        && super::sampling::eyedropper_color(app, [x, y]).is_some()
}

/// Whether ⌥ loads the Mixer Brush with paint from the canvas instead of painting.
pub(crate) fn alt_loads_mixer(tool: Tool, mods: craft::keymap::Mods) -> bool {
    mods.alt && !mods.ctrl && tool == Tool::MixerBrush
}

/// Whether the painting tool shows the not-allowed cursor for its current target. The Color
/// Replacement tool shows it on a locked layer, group or artboard (#17761, #17788) and on a target
/// it refuses (#17784).
pub(super) fn paint_cursor_blocked(app: &PhotocraftApp) -> bool {
    use photocraft_doc::LayerContent;

    let tool = app.ui.tool;
    // These tools need a raster layer when painting the content of a Smart Object or fill layer
    // (#19625). A mask is a different target and keeps each tool's existing cursor rule.
    if matches!(
        tool,
        Tool::Brush
            | Tool::Pencil
            | Tool::Eraser
            | Tool::PaintBucket
            | Tool::CloneStamp
            | Tool::HistoryBrush
            | Tool::Blur
            | Tool::Dodge
            | Tool::Smudge
            | Tool::SpotHealing
            | Tool::MixerBrush
            | Tool::BackgroundEraser
            | Tool::MagicEraser
            | Tool::ColorReplacement
    ) && let Some(state) = app.session.active()
        && state.doc.mode == photocraft_doc::ColorMode::Rgb
        && state.doc.depth == photocraft_color::SampleType::U8
        && let Some(path) = state.active_layer.and_then(|id| state.doc.layers.index().path(id))
        && state.doc.layer_at(path).is_some_and(|layer| matches!(layer.content, LayerContent::Smart(_) | LayerContent::Fill(_)))
        && state.doc.shown_at(path)
        && state.selected_layers().len() == 1
        && super::paint_target(app).as_str() == Some("pixels")
    {
        return true;
    }
    if tool == Tool::ArtHistoryBrush {
        return app.session.active().is_some_and(|state| matches!(state.doc.mode, photocraft_color::ColorMode::Indexed | photocraft_color::ColorMode::Bitmap));
    }
    if tool == Tool::HistoryBrush {
        use photocraft_color::{ColorMode, SampleType};
        use photocraft_engine::channel_cmds::{Target, read_target_surface, target_of};
        use photocraft_engine::history_source::{checked_source, same_mode_and_depth};

        let Some(state) = app.session.active() else { return false };
        if (state.doc.mode, state.doc.depth) != (ColorMode::Rgb, SampleType::U8) {
            return false;
        }
        let params = serde_json::json!({"target": super::paint_target(app)});
        // #19628 measured the masks of these layer kinds and single-channel targets.
        // A later pixel layer may still use the brush's single-layer source fallback.
        let measured = match target_of(&params) {
            Target::Mask => state.active_layer.and_then(|id| state.doc.layer(id)).is_some_and(|layer| {
                layer.mask.is_some() && matches!(layer.content, LayerContent::Raster(_) | LayerContent::Adjustment(_) | LayerContent::Fill(_))
            }),
            Target::Alpha(i) => state.doc.channels.get(i).is_some_and(|channel| channel.spot.is_none()),
            Target::QuickMask => true,
            _ => false,
        };
        if !measured {
            return false;
        }
        // The same source and borrowed surface lookup as the stroke, without reading
        // any pixels. Overall source or format refusals keep their existing alerts.
        return matches!(
            checked_source(state, &params, "paint.historyBrush"),
            Ok(Ok(source)) if same_mode_and_depth(state, &source) && read_target_surface(&source, state.active_layer, &params).is_err()
        );
    }
    // The Background Eraser refuses a layer mask (#18097), an adjustment layer's mask, an alpha
    // channel alone and Quick Mask (#19627), and the composite of a 32-bit document (#18097), and
    // shows the not-allowed cursor over all of them. The #19627 targets were measured in RGB
    // documents only; in other modes they keep the tip, as do colour channels.
    if tool == Tool::BackgroundEraser {
        let Some(state) = app.session.active() else { return false };
        let target = super::paint_target(app);
        let single = if state.doc.mode == photocraft_doc::ColorMode::Rgb {
            matches!(target.as_str(), Some("mask" | "quickMask")) || target.get("channel").is_some()
        } else {
            target.as_str() == Some("mask") && !crate::adjustment_layer_active(state)
        };
        let wide = target.as_str() == Some("pixels") && state.doc.depth == photocraft_color::SampleType::F32;
        return single || wide;
    }
    // The Magic Eraser refuses a pixel, adjustment or fill layer's mask, an alpha channel alone and
    // Quick Mask (#19627): the not-allowed cursor instead of its icon. That was measured in RGB
    // documents; other modes, a group's mask, a smart filter mask, a vector mask and colour channels
    // were not and keep the icon.
    if tool == Tool::MagicEraser {
        let Some(state) = app.session.active() else { return false };
        if state.doc.mode != photocraft_doc::ColorMode::Rgb {
            return false;
        }
        let target = super::paint_target(app);
        if target.as_str() == Some("quickMask") || target.get("channel").is_some() {
            return true;
        }
        let layer = state.active_layer.and_then(|id| state.doc.layer(id));
        return target.as_str() == Some("mask")
            && layer.is_some_and(|l| matches!(l.content, LayerContent::Raster(_) | LayerContent::Adjustment(_) | LayerContent::Fill(_)));
    }
    if !matches!(tool, Tool::Brush | Tool::Eraser | Tool::PaintBucket | Tool::MixerBrush | Tool::ColorReplacement) {
        return false;
    }
    let Some(state) = app.session.active() else { return false };
    let Some(path) = state.active_layer.and_then(|id| state.doc.layers.index().path(id)) else { return false };
    let Some(layer) = state.doc.layer_at(path) else { return false };
    // The Color Replacement tool's refused targets, measured in RGB documents (#17784): a pixel,
    // adjustment or fill (#19627) layer's mask, an alpha channel, the Quick Mask, one colour channel alone and a
    // smart object. Two colour channels, a group's mask, a disabled mask and a hidden or locked
    // layer were not measured and keep the tip; a vector-mask-only layer paints its pixels.
    if tool == Tool::ColorReplacement && state.doc.mode == photocraft_doc::ColorMode::Rgb {
        let locks = state.doc.locks_at(path);
        let settled = state.doc.shown_at(path) && !locks.all && !locks.pixels;
        let target = super::paint_target(app);
        let refused = match target.as_str() {
            Some("quickMask") => true,
            Some("mask") => {
                settled
                    && layer.mask.as_ref().is_some_and(|m| m.enabled)
                    && matches!(layer.content, LayerContent::Raster(_) | LayerContent::Adjustment(_) | LayerContent::Fill(_))
            }
            Some(name) => settled && name == "pixels" && matches!(layer.content, LayerContent::Smart(_)),
            None if target.get("channel").is_some() => true,
            None => settled && photocraft_engine::color_channels::selected(&app.session).is_some_and(|colors| colors.len() == 1),
        };
        if refused {
            return true;
        }
    }
    if tool == Tool::ColorReplacement && matches!(layer.content, LayerContent::Raster(_) | LayerContent::Group(_)) {
        // #17788: Lock All on the layer or anything around it, also on a hidden layer, and Lock
        // Image Pixels on the shown layer or a group around it (an artboard's was not measured).
        // The active group or artboard itself counts as the layer.
        let chain = (1..=path.len()).filter_map(|n| state.doc.layer_at(path.get(..n)?));
        let (all, pixels) = chain.fold((false, false), |(all, pixels), l| (all || l.locks.all, pixels || (l.locks.pixels && l.artboard().is_none())));
        return (all || (pixels && state.doc.shown_at(path))) && crate::brush_refusal::pixels_target(&super::paint_target(app));
    }
    if tool == Tool::MixerBrush {
        // #11957 checks the active layer's own Lock All for the Mixer Brush.
        return layer.locks.all;
    }
    let blocked = match &layer.content {
        LayerContent::Raster(_) => state.doc.locks_at(path).all,
        LayerContent::Text(_) => matches!(tool, Tool::Brush | Tool::PaintBucket),
        _ => false,
    };
    blocked && state.doc.shown_at(path) && crate::brush_refusal::pixels_target(&super::paint_target(app))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row is (tool, option held, preference on) → centre mark.
    #[test]
    fn brush_tip_centre_rule() {
        let rows = [
            (Tool::QuickSelection, true, true, false),
            (Tool::CloneStamp, false, false, false),
            (Tool::CloneStamp, true, false, true),
            (Tool::CloneStamp, false, true, true),
            (Tool::Healing, false, false, false),
            (Tool::Healing, true, false, true),
            (Tool::PatternStamp, true, false, false),
            (Tool::PatternStamp, false, true, true),
            (Tool::BackgroundEraser, false, false, true),
            (Tool::Remove, false, false, true),
            (Tool::Brush, false, false, false),
            (Tool::Brush, false, true, true),
            (Tool::Eraser, true, false, false),
        ];
        for (tool, option, preference, centre) in rows {
            assert_eq!(brush_tip_centre(tool, option, preference), centre, "{tool:?} option={option} preference={preference}");
        }
    }
}

#[cfg(test)]
#[path = "../color_replacement_cursor_tests.rs"]
mod color_replacement_cursor_tests;

#[cfg(test)]
#[path = "../clone_stamp_alt_cursor_tests.rs"]
mod clone_stamp_alt_cursor_tests;

#[cfg(test)]
#[path = "../healing_alt_cursor_tests.rs"]
mod healing_alt_cursor_tests;

#[cfg(test)]
#[path = "../small_tip_cursor_tests.rs"]
mod small_tip_cursor_tests;

#[cfg(test)]
#[path = "paint_bucket_cursor_tests.rs"]
mod paint_bucket_cursor_tests;

#[cfg(test)]
#[path = "marquee_outline_drag_cursor_tests.rs"]
mod marquee_outline_drag_cursor_tests;

#[cfg(test)]
#[path = "quick_selection_cursor_tests.rs"]
mod quick_selection_cursor_tests;

#[cfg(test)]
#[path = "object_selection_cursor_tests.rs"]
mod object_selection_cursor_tests;

#[cfg(test)]
#[path = "neutral_cursor_tests.rs"]
mod neutral_cursor_tests;

#[cfg(test)]
#[path = "smart_fill_cursor_tests.rs"]
mod smart_fill_cursor_tests;

#[cfg(test)]
#[path = "rectangle_alt_eyedropper_tests.rs"]
mod rectangle_alt_eyedropper_tests;

#[cfg(test)]
#[path = "ellipse_alt_eyedropper_tests.rs"]
mod ellipse_alt_eyedropper_tests;

#[cfg(test)]
#[path = "polygon_alt_eyedropper_tests.rs"]
mod polygon_alt_eyedropper_tests;

#[cfg(test)]
#[path = "../spot_healing_alt_cursor_tests.rs"]
mod spot_healing_alt_cursor_tests;

#[cfg(test)]
#[path = "triangle_alt_eyedropper_tests.rs"]
mod triangle_alt_eyedropper_tests;

#[cfg(test)]
#[path = "custom_shape_alt_eyedropper_tests.rs"]
mod custom_shape_alt_eyedropper_tests;

#[cfg(test)]
#[path = "magic_eraser_cursor_tests.rs"]
mod magic_eraser_cursor_tests;

#[cfg(test)]
#[path = "locked_layer_cursor_tests.rs"]
mod locked_layer_cursor_tests;

#[cfg(test)]
#[path = "color_replacement_locked_cursor_tests.rs"]
mod color_replacement_locked_cursor_tests;

#[cfg(test)]
#[path = "color_replacement_target_cursor_tests.rs"]
mod color_replacement_target_cursor_tests;

#[cfg(test)]
#[path = "color_replacement_pixel_lock_cursor_tests.rs"]
mod color_replacement_pixel_lock_cursor_tests;

#[cfg(test)]
#[path = "art_history_mode_cursor_tests.rs"]
mod art_history_mode_cursor_tests;

#[cfg(test)]
#[path = "background_eraser_target_cursor_tests.rs"]
mod background_eraser_target_cursor_tests;

#[cfg(test)]
#[path = "marquee_ctrl_shift_inside_cursor_tests.rs"]
mod marquee_ctrl_shift_inside_cursor_tests;

#[cfg(test)]
#[path = "colour_tool_channel_target_cursor_tests.rs"]
mod colour_tool_channel_target_cursor_tests;

#[cfg(test)]
#[path = "selection_badge_no_selection_tests.rs"]
mod selection_badge_no_selection_tests;

#[cfg(test)]
#[path = "marquee_mode_badge_no_selection_tests.rs"]
mod marquee_mode_badge_no_selection_tests;

#[cfg(test)]
#[path = "history_brush_source_cursor_tests.rs"]
mod history_brush_source_cursor_tests;

#[cfg(test)]
#[path = "caps_lock_other_cursors_tests.rs"]
mod caps_lock_other_cursors_tests;
