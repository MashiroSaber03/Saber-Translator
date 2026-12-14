//! Photoshop's alerts when a painting tool can't paint (#11898): a press on a hidden target
//! layer, on a layer with Lock All, or with a group active (its pixels, not its mask) opens a
//! modal alert with OK instead of a status-bar message, and paints nothing. Only the tools whose
//! wording was measured have a name here ([`tool_name`]); the others keep today's status bar. The
//! Classic gradient has the same three alerts (#12017); the live Gradient keeps today's. The Remove
//! tool has one alert, without the tool's name: Lock All on a pixel layer (#12552).

use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The alerts; `{tool}` is [`tool_name`].
pub const HIDDEN: &str = "Could not use the {tool} because the target layer is hidden.";
pub const LOCKED: &str = "Could not use the {tool} because the layer is locked.";
pub const GROUP: &str = "Could not use the {tool} because the pixels in a group cannot be edited without merging the group.";
/// The Clone Stamp's group alert, measured with Sample: Current Layer (#12608): the group is its source.
pub const CLONE_STAMP_GROUP: &str = "Could not use the {tool} because the source is a group.";
/// The Brush's alert when an adjustment layer's own content, not its mask, is targeted (#17640).
pub const CONTENT: &str = "Could not use the {tool} because the content of the layer is not directly editable.";
/// The Color Replacement tool's group alert (#11924): its own wording, not the Brush's [`GROUP`].
pub const TARGET_GROUP: &str = "Could not use the {tool} because the target is a group.";
/// The Remove tool's one measured alert, Lock All (#12552): it doesn't name the tool.
pub const REMOVE_LOCKED: &str = "Can't use the tool because the layer is locked.";

/// The colour-mode alerts (#12686); `{tool}` is [`mode_tool_name`]. The engine refuses the
/// command with the same words.
pub const INDEXED: &str = "Could not use the {tool} because it does not work with Indexed Color images (convert image to RGB Color mode to edit).";
pub const BITMAP: &str = "Could not use the {tool} because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

/// The tool's name in the colour-mode alerts, for the tools whose wording was measured: the Dodge,
/// Burn, Sponge, Blur, Sharpen and Smudge tools. Kept apart from [`tool_name`]: the layer alerts
/// aren't wired for all of them yet (#12685).
fn mode_tool_name(tool: Tool) -> Option<&'static str> {
    match tool {
        Tool::Dodge => Some(tl!("dodge tool")),
        Tool::Burn => Some(tl!("burn tool")),
        Tool::Sponge => Some(tl!("sponge tool")),
        Tool::Blur => Some(tl!("blur tool")),
        Tool::Sharpen => Some(tl!("sharpen tool")),
        Tool::Smudge => Some(tl!("smudge tool")),
        _ => None,
    }
}

/// The tool's name in the alerts, for the tools whose wording was measured: the Brush, the
/// Sharpen tool (#12952), the Sponge (#13030), the Smudge tool (#12965), the Burn tool (#12672), the Healing Brush (#12111), the Art History Brush
/// (#12638), the Clone Stamp (#12608), the Paint Bucket (#12537), the Color Replacement tool (#11924) and the Classic gradient (the live Gradient makes a fill layer and isn't measured, #12017).
pub fn tool_name(app: &PhotocraftApp, tool: Tool) -> Option<&'static str> {
    match tool {
        Tool::Brush => Some(tl!("brush tool")),
        // The Magic Eraser's click (#12020).
        Tool::MagicEraser => Some(tl!("magic eraser")),
        Tool::Sharpen => Some(tl!("sharpen tool")),
        Tool::Sponge => Some(tl!("sponge tool")),
        // The Dodge tool (#12685).
        Tool::Dodge => Some(tl!("dodge tool")),
        Tool::Smudge => Some(tl!("smudge tool")),
        // The Spot Healing Brush (#12581).
        Tool::SpotHealing => Some(tl!("spot healing brush")),
        Tool::Burn => Some(tl!("burn tool")),
        Tool::Healing => Some(tl!("healing brush")),
        Tool::ArtHistoryBrush => Some(tl!("art history brush")),
        Tool::CloneStamp => Some(tl!("clone stamp tool")),
        // The Paint Bucket's click (#12537).
        Tool::PaintBucket => Some(tl!("paint bucket")),
        Tool::ColorReplacement => Some(tl!("Color Replacement tool")),
        Tool::MixerBrush => Some(tl!("Mixer Brush tool")),
        Tool::Gradient if app.ui.tool_options.gradient_classic => Some(tl!("gradient tool")),
        _ => None,
    }
}

/// The alert a press with `tool` gets, if any. `hidden` is the press-time hidden-target refusal
/// (`canvas::tool_input`), which this only words; the lock and the group are checked here. Lock
/// transparent pixels is no refusal, and a group's targeted mask paints. A tool with a
/// [`mode_tool_name`] gets its colour-mode alert first, in an Indexed Color or Bitmap document; the
/// Pattern Stamp only the engine's, for any pattern in an Indexed Color document.
pub fn alert(app: &PhotocraftApp, tool: Tool, hidden: bool) -> Option<String> {
    // The Pattern Stamp's colour-mode alert depends on its pattern too (#12887).
    if tool == Tool::PatternStamp {
        use photocraft_engine::retouch_cmds::{PATTERN_STAMP_INDEXED_REFUSAL, pattern_stamp_press_refusal};
        let p = crate::retouch_ui::pattern_stamp_params(app, &[]);
        return pattern_stamp_press_refusal(&app.session, &p).is_some().then(|| tl!(PATTERN_STAMP_INDEXED_REFUSAL).to_owned());
    }
    if let Some(name) = mode_tool_name(tool)
        && let Some(template) = match app.session.active()?.doc.mode {
            photocraft_doc::ColorMode::Indexed => Some(INDEXED),
            photocraft_doc::ColorMode::Bitmap => Some(BITMAP),
            _ => None,
        }
    {
        return Some(crate::i18n::fmt(tl!(template), &[("tool", name)]));
    }
    if tool == Tool::Remove {
        // Measured on a pixel layer only: a hidden target, a group, a type, shape, Smart Object or
        // fill layer keep today's behaviour.
        let st = app.session.active()?;
        let pixel_layer = st.active_layer.and_then(|id| st.doc.layer(id)).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)));
        return (!hidden && pixel_layer && layer_refusal(app, tool) == Some(LOCKED)).then(|| tl!(REMOVE_LOCKED).to_string());
    }
    if tool == Tool::Brush && photocraft_engine::hidden_target::hidden_alpha_target(&app.session) {
        return Some(tl!("Could not use the brush tool because the target channel is hidden.").to_owned());
    }
    if tool == Tool::Eraser && photocraft_engine::hidden_target::hidden_alpha_target(&app.session) {
        return Some(tl!(photocraft_engine::hidden_target::ERASER_ALPHA_HIDDEN).to_owned());
    }
    // A Spot Healing press on a hidden empty pixel layer, Sample All Layers off, is refused quietly (#12581).
    if hidden && spot_healing_quiet(app, tool) {
        return None;
    }
    // The Color Replacement tool's target alerts come before the hidden and locked ones (#17782).
    if tool == Tool::ColorReplacement
        && let Some(why) = photocraft_engine::hidden_target::color_replacement_target(&app.session, &json!({"target": crate::canvas::paint_target(app)}))
    {
        return Some(tl!(why).to_owned());
    }
    if tool == Tool::BackgroundEraser {
        use photocraft_engine::hidden_target::{BACKGROUND_ERASER_HIDDEN, refusal};

        let params = app.with_mask_target("paint.backgroundEraser", json!({}));
        return match refusal(&app.session, "paint.backgroundEraser", &params) {
            Some(BACKGROUND_ERASER_HIDDEN) => Some(tl!(BACKGROUND_ERASER_HIDDEN).to_owned()),
            Some(_) => None,
            None => photocraft_engine::eraser_cmds::background_eraser_target_refusal(&app.session, &params).map(|why| tl!(why).to_owned()),
        };
    }
    let name = tool_name(app, tool)?;
    // The Art History Brush's (#12638), the Color Replacement tool's (#11924) and the Dodge tool's (#12685) hidden alerts
    // were measured on a layer's pixels only: a hidden mask or channel target keeps the status bar.
    if hidden && matches!(tool, Tool::ArtHistoryBrush | Tool::ColorReplacement | Tool::Dodge) && !pixels_target(&crate::canvas::paint_target(app)) {
        return None;
    }
    // In the cases measured for #18505 the Art History Brush's 16-bit alert outranks the hidden, Lock All and group
    // alerts on a layer's pixels, as `paint.artHistoryBrush` does; other cases keep their alerts.
    if tool == Tool::ArtHistoryBrush && pixels_target(&crate::canvas::paint_target(app)) && art_history_16_bit_first(app) {
        return Some(tl!(photocraft_engine::hidden_target::ART_HISTORY_BITS16).to_owned());
    }
    // A group is the Healing Brush's no-source alert (#12109), hidden or not: it keeps today's
    // messages (the status bar for a hidden one, `refuse_group`'s alert for a shown one).
    if tool == Tool::Healing && app.session.active().and_then(|st| st.doc.layer(st.active_layer?)).is_some_and(photocraft_doc::Layer::is_group) {
        return None;
    }
    // The Clone Stamp's group alert was measured with Sample: Current Layer and a shown group only (#12608): a hidden
    // group, or Current & Below / All Layers, keep today's messages (the status bar, `refuse_group`'s alert).
    if tool == Tool::CloneStamp && app.session.active().and_then(|st| st.doc.layer(st.active_layer?)).is_some_and(photocraft_doc::Layer::is_group) {
        if hidden || app.ui.tool_options.clone_sample != "current" {
            return None;
        }
        return (layer_refusal(app, tool)? == GROUP).then(|| crate::i18n::fmt(tl!(CLONE_STAMP_GROUP), &[("tool", name)]));
    }
    // An adjustment layer's content targeted (its thumbnail, or ⌘2 / `channel.target composite`):
    // the Brush alerts instead of painting the mask that `paint_target` falls back to (#17640).
    // Measured for the Brush only; the other tools keep painting the mask.
    if !hidden && tool == Tool::Brush && adjustment_content_targeted(app) {
        return Some(crate::i18n::fmt(tl!(CONTENT), &[("tool", name)]));
    }
    let template = if hidden { HIDDEN } else { layer_refusal(app, tool)? };
    // The Color Replacement tool says a group differently (#11924).
    let template = if tool == Tool::ColorReplacement && template == GROUP { TARGET_GROUP } else { template };
    Some(crate::i18n::fmt(tl!(template), &[("tool", name)]))
}

/// Whether an Art History Brush press meets a case where the 16-bit alert replaces the layer's own (#18505).
fn art_history_16_bit_first(app: &PhotocraftApp) -> bool {
    let Some(st) = app.session.active() else { return false };
    st.active_layer.is_some_and(|id| photocraft_engine::hidden_target::art_history_bits16_first(&st.doc, id))
}

/// Whether `target`, a `canvas::paint_target` value, is a layer's pixels as the engine reads it
/// (`channel_cmds::target_of`): not a layer or filter mask, the Quick Mask or an alpha channel. A
/// set of colour channels edits the layer's pixels.
pub(crate) fn pixels_target(target: &serde_json::Value) -> bool {
    use serde_json::Value;
    match target {
        Value::String(s) => !matches!(s.as_str(), "mask" | "filterMask" | "quickMask"),
        Value::Object(o) => o.get("channel").and_then(Value::as_u64).is_none(),
        _ => true,
    }
}

/// Whether the active layer is an adjustment layer whose content, not its mask, is the target:
/// nothing names the mask (the Layers panel's mask thumbnail, ⌘\, mask view), and no alpha
/// channel, Quick Mask or filter mask takes the paint instead.
fn adjustment_content_targeted(app: &PhotocraftApp) -> bool {
    use photocraft_engine::channel_cmds::ChannelTarget;
    let Some(st) = app.session.active() else { return false };
    if !crate::adjustment_layer_active(st) || app.ui.mask_target || st.channel_view.target == ChannelTarget::LayerMask {
        return false;
    }
    if photocraft_engine::mask_view_cmds::current(st).is_some() {
        return false;
    }
    matches!(crate::canvas::paint_target(app).as_str(), Some("mask" | "pixels"))
}

/// [`GROUP`] or [`LOCKED`] when `tool` can't paint the layer, including the Brush on a locked layer mask.
fn layer_refusal(app: &PhotocraftApp, tool: Tool) -> Option<&'static str> {
    let st = app.session.active()?;
    let layer = st.active_layer.and_then(|id| st.doc.layer(id))?;
    if crate::canvas::paint_target(app) != json!("pixels") {
        // Lock All protects the mask; pixel, transparency and position locks do not.
        let brush_mask = tool == Tool::Brush && crate::canvas::paint_target(app) == json!("mask");
        (brush_mask && st.doc.effective_locks(layer.id).all).then_some(LOCKED)
    } else if layer.is_group() {
        Some(GROUP)
    } else if locked(st.doc.effective_locks(layer.id), tool) {
        Some(LOCKED)
    } else {
        None
    }
}

/// Whether `locks` refuse `tool`: Lock All, and for the Sharpen, Sponge, Smudge, Dodge (#12685) and Burn tools, the
/// Art History Brush, the Magic Eraser, the Paint Bucket (#12537) and the Color Replacement tool (#17787)
/// Lock Image Pixels as well (measured for them; the Brush keeps today's behaviour there).
fn locked(locks: photocraft_doc::Locks, tool: Tool) -> bool {
    locks.all
        || (matches!(
            tool,
            Tool::Sharpen
                | Tool::Sponge
                | Tool::Smudge
                | Tool::Dodge
                | Tool::Burn
                | Tool::ArtHistoryBrush
                | Tool::MagicEraser
                | Tool::PaintBucket
                | Tool::ColorReplacement
        ) && locks.pixels)
}

/// A Spot Healing press on an empty pixel layer with Sample All Layers off (#12581): when that layer is hidden, the
/// press does nothing and says nothing, as in Photoshop; there is nothing to heal from.
pub(crate) fn spot_healing_quiet(app: &PhotocraftApp, tool: Tool) -> bool {
    if tool != Tool::SpotHealing || app.ui.tool_options.sample_all.spot_healing || crate::canvas::paint_target(app) != json!("pixels") {
        return false;
    }
    let Some(st) = app.session.active() else { return false };
    st.active_layer
        .and_then(|id| st.doc.layer(id))
        .is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)) && l.surface().is_some_and(|s| s.content_bounds().is_empty()))
}

#[cfg(test)]
#[path = "../magic_eraser_refusal_alerts_tests.rs"]
mod magic_eraser_refusal_alerts_tests;

#[cfg(test)]
#[path = "../brush_refusal_alert_tests.rs"]
pub(super) mod brush_refusal_alert_tests;

#[cfg(test)]
#[path = "../brush_locked_mask_alert_tests.rs"]
mod brush_locked_mask_alert_tests;

#[cfg(test)]
#[path = "../mixer_brush_refusal_alert_tests.rs"]
mod mixer_brush_refusal_alert_tests;

#[cfg(test)]
#[path = "../brush_adjustment_content_tests.rs"]
mod brush_adjustment_content_tests;

#[cfg(test)]
#[path = "../brush_hidden_alpha_alert_tests.rs"]
mod brush_hidden_alpha_alert_tests;

#[cfg(test)]
mod eraser_hidden_alpha_alert_tests {
    use photocraft_engine::hidden_target::ERASER_ALPHA_HIDDEN;
    use serde_json::json;

    use super::Tool;
    use super::brush_refusal_alert_tests::{alerts, app, steps, stroke};

    #[test]
    fn eraser_alerts_once_per_hidden_channel_attempt_and_still_erases_a_visible_channel() {
        let mut app = app(Tool::Eraser);
        app.run("channel.new", json!({"name": "Alpha 1", "fill": "black"})).unwrap();
        app.run("channel.target", json!({"channel": "Alpha 1"})).unwrap();
        // A targeted alpha channel uses the mask swatch pair, so seed that pair.
        app.run("tools.setColors", json!({"background": "#00c800"})).unwrap();
        app.run("channel.setVisible", json!({"channel": "Alpha 1", "visible": false})).unwrap();
        app.run("channel.setVisible", json!({"channel": "composite", "visible": true})).unwrap();
        app.sync_views();

        let state = app.session.active().unwrap();
        let doc = state.doc.clone();
        let history = steps(&app);
        for command in ["paint.stroke", "paint.pencil"] {
            let error = app.session.execute(command, json!({"points": [[20, 32, 1]], "erase": true})).unwrap_err();
            assert_eq!(error.to_string(), ERASER_ALPHA_HIDDEN);
        }
        assert!(std::sync::Arc::ptr_eq(&app.session.active().unwrap().doc, &doc));
        assert_eq!(steps(&app), history);

        let ctx = app.ctx().clone();
        for mode in ["brush", "pencil", "block"] {
            app.ui.tool_options.eraser_mode = mode.into();
            stroke(&mut app);
            assert_eq!(alerts(&app), [ERASER_ALPHA_HIDDEN], "{mode}: one alert for the attempt");
            let inspected = crate::control::inspect(&app, &ctx);
            let listed = inspected["dialogs"].as_array().unwrap();
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0]["fields"]["message"], ERASER_ALPHA_HIDDEN);
            assert!(std::sync::Arc::ptr_eq(&app.session.active().unwrap().doc, &doc));
            assert_eq!(steps(&app), history);
            let id = app.framework.dialogs.open_dialogs()[0].id;
            crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
            assert!(alerts(&app).is_empty(), "OK closes the alert");
        }

        app.ui.tool_options.eraser_mode = "brush".into();
        app.run("channel.setVisible", json!({"channel": "Alpha 1", "visible": true})).unwrap();
        app.sync_views();
        let history = steps(&app);
        stroke(&mut app);
        assert!(alerts(&app).is_empty());
        let after = &app.session.active().unwrap().doc;
        assert_ne!(after.channels[0].surface.read_region(after.bounds()), doc.channels[0].surface.read_region(doc.bounds()));
        assert_eq!(steps(&app), history + 1);
    }
}

#[cfg(test)]
#[path = "../spot_healing_refusal_alert_tests.rs"]
mod spot_healing_refusal_alert_tests;

#[cfg(test)]
#[path = "../retouch_mode_refusal_alert_tests.rs"]
mod retouch_mode_refusal_alert_tests;

#[cfg(test)]
#[path = "../dodge_refusal_alert_tests.rs"]
mod dodge_refusal_alert_tests;

#[cfg(test)]
#[path = "../smudge_refusal_alert_tests.rs"]
mod smudge_refusal_alert_tests;

#[cfg(test)]
#[path = "../color_replacement_refusal_alert_tests.rs"]
mod color_replacement_refusal_alert_tests;

#[cfg(test)]
#[path = "../color_replacement_lock_pixels_alert_tests.rs"]
mod color_replacement_lock_pixels_alert_tests;

#[cfg(test)]
#[path = "color_replacement_target_alerts_tests.rs"]
mod color_replacement_target_alerts_tests;

#[cfg(test)]
#[path = "remove_hidden_layer_tests.rs"]
mod remove_hidden_layer_tests;

#[cfg(test)]
#[path = "art_history_refusal_alert_tests.rs"]
mod art_history_refusal_alert_tests;

#[cfg(test)]
#[path = "../burn_refusal_alert_tests.rs"]
mod burn_refusal_alert_tests;

#[cfg(test)]
#[path = "../healing_refusal_alert_tests.rs"]
mod healing_refusal_alert_tests;

#[cfg(test)]
#[path = "../clone_stamp_refusal_alert_tests.rs"]
mod clone_stamp_refusal_alert_tests;

#[cfg(test)]
#[path = "../paint_bucket_refusal_alerts_tests.rs"]
mod paint_bucket_refusal_alerts_tests;

#[cfg(test)]
mod background_eraser_target_alert_tests {
    use serde_json::json;

    use super::brush_refusal_alert_tests::{active, alerts, app, refused, steps, stroke};
    use super::*;

    const MASK: &str = "Could not use the background eraser because the target channels do not cover the composite.";
    const ALPHA: &str = "Could not use the background eraser because it does not work with alpha channels.";

    fn masked() -> Box<PhotocraftApp> {
        let mut app = app(Tool::BackgroundEraser);
        app.run("layer.layerMask.revealAll", json!({})).unwrap();
        app.ui.mask_target = true;
        app.sync_views();
        app
    }

    #[test]
    fn a_layer_mask_drag_opens_one_composite_alert() {
        let mut app = masked();
        refused(&mut app, MASK);
        assert!(!app.ui.status_error, "no status-bar error as well: {:?}", app.ui.status);

        let id = active(&app);
        app.run("layer.layerMask.enabled", json!({"layer": id, "enabled": false})).unwrap();
        app.ui.mask_target = true;
        refused(&mut app, MASK);
    }

    #[test]
    fn an_alpha_channel_and_the_quick_mask_open_one_alpha_alert() {
        let mut alpha = app(Tool::BackgroundEraser);
        alpha.run("channel.new", json!({"name": "Alpha", "fill": "white"})).unwrap();
        alpha.run("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
        refused(&mut alpha, ALPHA);

        let mut quick = app(Tool::BackgroundEraser);
        quick.run("select.editInQuickMaskMode", json!({})).unwrap();
        quick.sync_views();
        refused(&mut quick, ALPHA);
    }

    #[test]
    fn a_vector_mask_only_layer_still_erases() {
        let mut app = app(Tool::BackgroundEraser);
        app.run("layer.vectorMask.revealAll", json!({})).unwrap();
        app.sync_views();
        let before = steps(&app);
        stroke(&mut app);
        assert!(alerts(&app).is_empty(), "no alert: {:?}", alerts(&app));
        assert_eq!(steps(&app), before + 1, "the stroke was applied");
    }
}

#[cfg(test)]
#[path = "background_eraser_refusal_alerts_tests.rs"]
mod background_eraser_refusal_alerts_tests;
