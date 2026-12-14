//! UI for the retouching tools (healing, patch, clone, history brush, art history brush,
//! blur/sharpen/smudge, dodge/burn/sponge, Mixer Brush, Color Replacement) and the smart
//! selection tools (Quick Selection, Object Selection): gesture → engine command, options bars,
//! and the clone-source marker point. The options bars are in [`bar`].

use craft::keymap::Mods;
use photocraft_engine::presets::PresetsExt;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::Tool;

/// The tool a stroke uses with ⌥ held: Dodge and Burn swap, as do Blur and Sharpen.
pub(crate) fn alt_flipped(tool: Tool, alt: bool) -> Tool {
    match (tool, alt) {
        (Tool::Dodge, true) => Tool::Burn,
        (Tool::Burn, true) => Tool::Dodge,
        (Tool::Blur, true) => Tool::Sharpen,
        (Tool::Sharpen, true) => Tool::Blur,
        _ => tool,
    }
}

/// A Smudge stroke with ⌥ held at the press turns Finger Painting the other way for that one stroke, as in Photoshop
/// (#12957): `p` is the stroke's `paint.smudge` params. The options bar keeps its value. Only measured at Strength
/// 100 %, so a lower Strength keeps today's behaviour (the issue's "not measured" case).
pub(crate) fn alt_finger_painting(tool: Tool, alt: bool, p: &mut Value) {
    if tool == Tool::Smudge
        && alt
        && p.get("strength").and_then(Value::as_f64).is_some_and(|s| s >= 100.0)
        && let Some(on) = p.get("fingerPainting").and_then(Value::as_bool)
    {
        p["fingerPainting"] = json!(!on);
    }
}

/// Clone Stamp / Healing Brush params for the options bar and the clone source (without
/// `points` and `target`): shared by the live preview and the commit. `None` when no source
/// point is set yet.
pub(crate) fn clone_params(app: &PhotocraftApp) -> Option<Value> {
    clone_params_for(app, app.ui.tool)
}

// A release can arrive after a tool switch; only Aligned follows the stroke's press tool (#12100).
fn clone_params_for(app: &PhotocraftApp, aligned_tool: Tool) -> Option<Value> {
    // Refused there (`healing_refused`): no live preview either.
    if healing_in_indexed(app, app.ui.tool) {
        return None;
    }
    let o = &app.ui.tool_options;
    // The options bar's Mode is the tool's own brush's.
    let mode = crate::blend_keys::brush_tool_mode(app.ui.tool, app.session.tools.brush.mode);
    // View › Pattern Preview: both tools carry a stroke on across the canvas edges (#8883).
    let sample = if clone_stamp_indexed(app) { "current" } else { o.clone_sample.as_str() };
    let aligned = if aligned_tool == Tool::Healing { o.healing_aligned } else { o.clone_aligned };
    let mut p = json!({"aligned": aligned, "sampleLayer": sample, "mode": mode.label(), "wrap": app.ui.view.pattern_preview});
    // The Healing Brush's Replace row (#12101): the stroke copies the source; the word rides the
    // params in place of the brush's blend mode. The Clone Stamp never sends it.
    if app.ui.tool == Tool::Healing && o.healing_replace {
        p["mode"] = json!("replace");
    }
    if app.ui.tool == Tool::CloneStamp {
        p["opacity"] = json!(app.session.tools.brush.opacity * 100.0);
        p["flow"] = json!(app.session.tools.brush.flow * 100.0);
    }
    // The Clone Source panel's active slot (set by ⌥-click) drives the stroke: the engine keeps
    // the aligned pairing and applies the slot's scale/rotation/flip. An empty slot refuses to
    // paint, as with no source at all: `ui.clone_source` / `ui.clone_offset` carry no document,
    // so falling back to them would read another document's coordinates from this one's pixels.
    app.session.presets().clone.active().source?;
    Some(p)
}

/// The Clone Stamp in an Indexed Color document, where the reference greys Sample at Current Layer
/// and names the Normal Mode "Threshold" (#12613).
pub(crate) fn clone_stamp_indexed(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::CloneStamp && app.session.active().is_some_and(|st| st.doc.mode == photocraft_doc::ColorMode::Indexed)
}

/// History Brush params for the live preview and the commit (without `points` and `target`): the
/// options bar's Mode and the tool's own brush. For an Eraser with Erase to History they also
/// carry `eraseToHistory` and the Eraser's Pencil or Block tip.
pub(crate) fn history_brush_params(app: &PhotocraftApp) -> Value {
    history_brush_params_with(app, app.ui.tool_options.erase_to_history)
}

/// [`history_brush_params`], with Erase to History on whatever the option says: ⌥ reverses the
/// option for one stroke.
fn history_brush_params_with(app: &PhotocraftApp, erase_to_history: bool) -> Value {
    // The tool's tip goes in the params: the session's brush changes with the tool, if a tool key
    // is pressed mid-stroke.
    let brush = &*app.session.tools.brush;
    let mut p = json!({
        "mode": brush.mode.label(),
        "opacity": brush.opacity * 100.0,
        "flow": brush.flow * 100.0,
        "size": brush.size,
        "hardness": brush.hardness * 100.0,
        "spacing": brush.spacing * 100.0,
    });
    // The whole brush too (tip shape, sampled tip, dynamics, smoothing), so the commit and any
    // replay paint with the brush the stroke was pressed with. Stored tips go as references
    // (`remembered_settings`, as each tool's remembered brush); only with a sampled tip or pattern
    // too big for that, not yet in the preset store, does the brush go in full. `square` is
    // written out even when off.
    let mut whole = photocraft_engine::brush_cmds::remembered_settings(brush).or_else(|| serde_json::to_value(brush).ok()).unwrap_or(Value::Null);
    if let Some(o) = whole.as_object_mut() {
        o.insert("square".into(), json!(brush.square));
        p["brush"] = whole;
    }
    if app.ui.tool == Tool::Eraser && erase_to_history {
        p["eraseToHistory"] = json!(true);
        // The Eraser's Pencil and Block tips (as `strokes::stroke_params`).
        if crate::eraser_ui::pencil_mode(app, Tool::Eraser) {
            p["pencil"] = json!(true);
            // Pencil mode has no Flow control: the Brush mode's setting must not carry over.
            p["flow"] = json!(100.0);
        }
        if crate::eraser_ui::block_mode(app, Tool::Eraser) {
            p["block"] = json!(true);
            p["zoom"] = json!(app.point_zoom());
        }
    }
    p
}

/// The options a stroke of `tool` keeps from its press (`canvas::Drag::history_params`).
pub(crate) fn history_params_at_press(app: &PhotocraftApp, tool: Tool, alt: bool) -> Option<Value> {
    (tool == Tool::HistoryBrush).then(|| history_brush_params_with(app, alt != app.ui.tool_options.erase_to_history))
}

/// The command and options-bar params (without `points` and `target`) of a sequential-dab tool:
/// Blur, Sharpen, Smudge, Dodge, Burn, Sponge. Shared by the live preview and the commit.
pub(crate) fn dab_params(app: &PhotocraftApp, tool: Tool) -> Option<(&'static str, Value)> {
    let o = &app.ui.tool_options;
    Some(match tool {
        Tool::Blur => ("paint.blur", json!({"strength": o.strength, "sampleAllLayers": o.sample_all.blur})),
        Tool::Sharpen => ("paint.sharpen", json!({"strength": o.strength, "protectDetail": o.protect_detail, "sampleAllLayers": o.sample_all.sharpen})),
        Tool::Smudge => (
            "paint.smudge",
            json!({"strength": o.strength, "fingerPainting": o.finger_painting, "sampleAllLayers": o.sample_all.smudge, "mode": o.smudge_mode.label()}),
        ),
        Tool::Dodge | Tool::Burn => (
            if tool == Tool::Dodge { "paint.dodge" } else { "paint.burn" },
            json!({"range": o.tone_range, "exposure": o.exposure, "protectTones": o.protect_tones}),
        ),
        // Flow as the bar's field stores it (#12976), so a restored fraction paints what the bar shows.
        Tool::Sponge => ("paint.sponge", json!({"mode": o.sponge_mode, "flow": crate::eraser_ui::stored_tolerance(o.sponge_flow), "vibrance": o.vibrance})),
        _ => return None,
    })
}

/// `paint.colorReplacement` params from the options bar (without `points`): shared by the live
/// preview and the commit. The replacement `color` is the foreground, recorded so a replayed
/// stroke paints the same colour; Background Swatch sampling matches the background colour.
pub(crate) fn color_replacement_params(app: &PhotocraftApp) -> Value {
    let o = &app.ui.tool_options;
    json!({
        "color": app.session.tools.foreground,
        "mode": o.cr_mode,
        "sampling": o.cr_sampling,
        "limits": o.cr_limits,
        // As the field stores it (#11930), so a restored fraction replaces the same pixels before
        // and after the options bar shows it.
        "tolerance": crate::eraser_ui::stored_tolerance(o.cr_tolerance),
        // The popup's "Tolerance:" control (#17786): on Pen Pressure each dab's tolerance follows the pen.
        "toleranceControl": o.cr_tolerance_control,
        "antiAlias": o.cr_anti_alias,
        // A mask or channel target is refused: the tool recolours layer pixels only.
        "target": crate::canvas::paint_target(app),
    })
}

/// `paint.patternStamp` params from the options bar and the Patterns panel (without `points` and
/// `target`): shared by the live preview and the commit. The jitter `seed` comes from the stroke's
/// first point, so the live stroke (which starts with only that point) and the commit agree.
pub(crate) fn pattern_stamp_params(app: &PhotocraftApp, points: &[[f64; 3]]) -> Value {
    let o = &app.ui.tool_options;
    let mut p = json!({
        "aligned": o.pattern_stamp_aligned,
        "impressionist": o.pattern_stamp_impressionist,
        "scale": o.pattern_stamp_scale,
        "angle": o.pattern_stamp_angle,
        "seed": stroke_seed(points),
        // The options bar's Mode is the tool's own brush's; Behind is a mode of that list.
        "mode": if app.session.tools.brush.behind { "Behind" } else { app.session.tools.brush.mode.label() },
        "opacity": app.session.tools.brush.opacity * 100.0,
        "flow": app.session.tools.brush.flow * 100.0,
    });
    if o.pattern_stamp_aligned
        && let Some(ph) = app.ui.pattern_stamp_phase
    {
        p["phase"] = json!(ph);
    }
    if let Some(id) = photocraft_engine::presets::patterns::current(&app.session).or(app.session.patterns.items.first()).map(|x| x.id.clone()) {
        p["pattern"] = json!(id);
    }
    p
}

/// The jitter seed of a stroke drawn live and committed on release: from its first position, which
/// the live stroke and the commit share (the engine's default hashes every point, which the live
/// stroke doesn't have yet).
pub(crate) fn stroke_seed(points: &[[f64; 3]]) -> u64 {
    // Position only: a pen tap raises the first point's pressure on release (#1798).
    let first = points.first().map(|p| json!([p[0], p[1]]).to_string()).unwrap_or_default();
    photocraft_engine::paint::rng::seed_from_bytes(first.as_bytes())
}

/// A Clone Stamp press with no source point yet: the reference application's alert, opened at
/// the press (#12609) and once while it is up. Returns whether it refused the stroke. After the
/// desktop took an ⌥-click (`alt_grab`), the alert also says so and how to get ⌥-click back
/// (#21421): the status bar's line is easy to miss behind the alert.
pub(crate) fn clone_stamp_without_source(app: &mut PhotocraftApp, tool: Tool) -> bool {
    if tool != Tool::CloneStamp || clone_params(app).is_some() {
        return false;
    }
    let message = if cfg!(target_os = "macos") {
        tl!("Could not use the clone stamp tool because the area to clone has not been defined (Option-click to define a source point).")
    } else {
        tl!("Could not use the clone stamp tool because the area to clone has not been defined (Alt-click to define a source point).")
    };
    // macOS doesn't move windows with Option-drag, so the hint can only be a false detection there.
    let message =
        if app.ui.alt_click_grabbed && !cfg!(target_os = "macos") { format!("{message}\n\n{}", crate::alt_grab::message()) } else { message.to_string() };
    let _ = crate::dialogs::alerts::alert(app, message);
    true
}

/// Finish a stroke with a retouching tool. Returns false if `tool` isn't one.
pub fn finish_stroke(app: &mut PhotocraftApp, tool: Tool, points: &[[f64; 3]], mods: Mods, line: bool) -> bool {
    finish_stroke_with(app, tool, points, mods, line, None)
}

/// [`finish_stroke`], with a History Brush stroke's options as they were at the press.
pub(crate) fn finish_stroke_with(app: &mut PhotocraftApp, tool: Tool, points: &[[f64; 3]], mods: Mods, line: bool, history: Option<Value>) -> bool {
    let o = app.ui.tool_options.clone();
    let pts = json!(points);
    // Which Remove stroke writes its fill to a new layer above a Smart Object (#12555), settled
    // before the run: the new layer is the active one afterwards.
    let remove_edits = tool == Tool::Remove && remove_on_smart_object(app);
    let (cmd, mut p): (&str, Value) = match tool {
        Tool::SpotHealing => ("paint.spotHealing", json!({"type": o.spot_type, "sampleAllLayers": o.sample_all.spot_healing})),
        Tool::Remove => {
            // The bar's Subtract from brushed area, or Alt held during the drag (#12543), takes the
            // stroke's footprint out of the pending area instead of adding to it. That holds with
            // Remove after each stroke on too: such a stroke never removes pixels itself.
            let subtract = o.remove_subtract || mods.alt;
            if !o.remove_after_each_stroke || subtract {
                remove_pending_stroke(app, points, subtract);
                if subtract && o.remove_after_each_stroke && app.remove_pending.is_empty() {
                    app.ui.status = tl!("No brushed area to subtract from. Turn off Remove after each stroke to brush one first.").into();
                    app.ui.status_error = false;
                }
                return true;
            }
            ("paint.remove", remove_params(&o, crate::canvas::paint_target(app).as_str() == Some("pixels"), remove_edits))
        }
        Tool::MixerBrush => ("paint.mixerBrush", json!({})),
        Tool::ColorReplacement => ("paint.colorReplacement", color_replacement_params(app)),
        Tool::PatternStamp => ("paint.patternStamp", pattern_stamp_params(app, points)),
        Tool::Healing | Tool::CloneStamp => {
            if healing_refused(app, tool) {
                return true;
            }
            let Some(p) = clone_params_for(app, tool) else {
                if clone_stamp_without_source(app, tool) {
                    return true;
                }
                // Option-click on the Mac, Alt-click on Windows.
                app.ui.status = if cfg!(target_os = "macos") {
                    tl!("Option-click to define a source point to clone from")
                } else {
                    tl!("Alt-click to define a source point to clone from")
                }
                .into();
                app.ui.status_error = true;
                return true;
            };
            (if tool == Tool::Healing { "paint.healingBrush" } else { "paint.cloneStamp" }, p)
        }
        Tool::HistoryBrush => ("paint.historyBrush", history.unwrap_or_else(|| history_brush_params(app))),
        Tool::ArtHistoryBrush => (
            "paint.artHistoryBrush",
            json!({
                "style": o.art_history_style,
                "area": o.art_history_area,
                "tolerance": o.art_history_tolerance,
                "opacity": app.session.tools.brush.opacity * 100.0,
                "pressureOpacity": app.session.tools.brush.pressure_opacity,
                // The bar's override, or the preset's Size control on Pen Pressure (#18333).
                "pressureSize": app.session.tools.brush.pressure_size
                    || crate::bg_eraser_popup::size_control(&app.session.tools.brush) == crate::bg_eraser_popup::PEN_PRESSURE,
            }),
        ),
        Tool::Blur | Tool::Sharpen | Tool::Smudge | Tool::Dodge | Tool::Burn | Tool::Sponge => match dab_params(app, tool) {
            Some(cp) => cp,
            None => return false,
        },
        Tool::SelectionBrush => {
            selection_brush_stroke(app, points, mods.alt);
            return true;
        }
        Tool::QuickSelection => {
            // Indexed Color and Bitmap: the reference application's alert with OK (#12934), and nothing runs.
            if let Some(why) = app.session.active().and_then(|st| photocraft_engine::smartselect_cmds::quick_mode_refusal(st.doc.mode)) {
                let _ = crate::dialogs::alerts::alert(app, tl!(why));
                return true;
            }
            let size = app.session.tools.brush.size;
            let xy: Vec<[f64; 2]> = points.iter().map(|q| [q[0], q[1]]).collect();
            let (sample_all, enhance) = (o.sample_all.quick_selection, o.enhance_edge);
            let selected = crate::tool_feedback::has_selection(app);
            // Mode New over an existing selection, with no ⇧ or ⌥ (#12925): a press inside the
            // selection clicks deselect it (one "Deselect" step) and drags move the outline
            // ("Move Selection"), leaving the bar New; a stroke outside replaces the selection
            // below. A drag that starts inside and ends outside was not measured and keeps
            // today's Add stroke.
            let inside = !xy.is_empty()
                && o.quick_selection_mode == crate::state::QuickSelectionMode::New
                && !mods.shift
                && !mods.alt
                && selected
                && patch_drags_selection(app, xy[0], mods);
            if inside {
                let (start, end) = (xy[0], xy[xy.len() - 1]);
                // A click never leaves the press point; a drag that comes back to it moves by zero.
                if xy.iter().all(|p| *p == start) {
                    let _ = app.run("select.deselect", json!({}));
                    return true;
                }
                if patch_drags_selection(app, end, mods) {
                    // The outline may move partly off the canvas, as a marquee drag moves it; no
                    // clamp to the canvas the way the Patch tool holds its source.
                    let (dx, dy) = ((end[0] - start[0]).round(), (end[1] - start[1]).round());
                    if dx.is_finite() && dy.is_finite() && (dx, dy) != (0.0, 0.0) {
                        let (dx, dy) = (dx.clamp(-1e7, 1e7) as i64, dy.clamp(-1e7, 1e7) as i64);
                        let _ = app.run("select.transformSelection", json!({"dx": dx, "dy": dy, "stepName": "Move Selection"}));
                    }
                    return true;
                }
            }
            let mode = if inside {
                "add"
            } else {
                crate::tool_feedback::mode_name(crate::tool_feedback::selection_op(Tool::QuickSelection, o.quick_selection_mode.bar(), mods, selected))
            };
            let r = app.run("select.quick", json!({"points": xy, "size": size, "mode": mode, "enhanceEdge": enhance, "sampleAllLayers": sample_all}));
            // The first plain New-mode stroke on an empty image switches the bar to Add (#12925).
            // It stays Add after a Deselect until New is clicked or Reset Tool sets New again.
            if o.quick_selection_mode == crate::state::QuickSelectionMode::New
                && !mods.shift
                && !mods.alt
                && !selected
                && r.as_ref().is_ok_and(|v| v.get("changed").and_then(Value::as_bool) == Some(true))
            {
                app.ui.tool_options.quick_selection_mode = crate::state::QuickSelectionMode::Add;
            }
            report_smart_result(app, r, tl!("Quick Selection found nothing there"));
            return true;
        }
        _ => return false,
    };
    alt_finger_painting(tool, mods.alt, &mut p);
    p["points"] = pts;
    // The layer mask, an alpha channel or the Quick Mask when targeted, as the Brush paints.
    p["target"] = crate::canvas::paint_target(app);
    crate::canvas::unsmoothed_line(&mut p, line);
    let pixels = crate::brush_refusal::pixels_target(&p["target"]);
    let result = app.run(cmd, p);
    app.retouch_from_live = matches!(&result, Ok(r) if r.get("fromLive").and_then(Value::as_bool) == Some(true));
    match result {
        Ok(r) if matches!(tool, Tool::Healing | Tool::CloneStamp) => {
            // Aligned: keep the offset for later strokes; non-aligned: every stroke restarts at the source.
            let aligned = if tool == Tool::Healing { o.healing_aligned } else { o.clone_aligned };
            app.ui.clone_offset = r.get("offset").and_then(|v| serde_json::from_value(v.clone()).ok()).filter(|_| aligned);
        }
        Ok(r) if tool == Tool::PatternStamp => {
            app.ui.pattern_stamp_phase = r.get("phase").and_then(|v| serde_json::from_value(v.clone()).ok()).filter(|_| o.pattern_stamp_aligned);
        }
        // A removal that wrote to a new layer above a Smart Object says so in its result: the inline
        // one lands here, the job one in [`crate::jobs_ui`]'s end (#12555).
        Ok(r) if removal_edits_a_smart_object(&r) => notice_edits_layer(app),
        Ok(_) => {}
        // Art History reports source refusals on pixel targets as alerts. Erase to History
        // reports a source in the wrong colour mode the same way.
        Err(e)
            if (tool == Tool::ArtHistoryBrush && pixels && e.starts_with("Could not use the art history brush because"))
                || (tool == Tool::HistoryBrush && e == photocraft_engine::history_source::ERASER_MODE_MISMATCH) =>
        {
            app.ui.status.clear();
            app.ui.status_error = false;
            let _ = crate::dialogs::alerts::alert(app, tl!(&e).to_owned());
        }
        Err(e) => {
            use photocraft_engine::retouch_cmds::{HISTORY_BRUSH_MISSING_CHANNEL, HISTORY_BRUSH_MISSING_LAYER};
            if tool == Tool::HistoryBrush && matches!(e.as_str(), HISTORY_BRUSH_MISSING_LAYER | HISTORY_BRUSH_MISSING_CHANNEL) {
                app.ui.status.clear();
                app.ui.status_error = false;
                let _ = crate::dialogs::alerts::alert(app, tl!(&e).to_owned());
            } else {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        }
    }
    true
}

/// A Selection Brush stroke (#20339): the drag's points painted into the selection with the tool's
/// own brush (Size, Hardness and the options bar's Opacity, #16848). Alt held at the press does the
/// other of Add and Subtract than the bar shows, as measured. A Bitmap document answers with an
/// alert and nothing is selected.
fn selection_brush_stroke(app: &mut PhotocraftApp, points: &[[f64; 3]], alt: bool) {
    use photocraft_engine::selection_brush_cmds::BITMAP_REFUSAL;
    if app.session.active().is_some_and(|st| st.doc.mode == photocraft_doc::ColorMode::Bitmap) {
        let _ = crate::dialogs::alerts::alert(app, tl!(BITMAP_REFUSAL));
        return;
    }
    let s = selection_brush_settings(app, alt);
    let xy: Vec<[f64; 2]> = points.iter().map(|q| [q[0], q[1]]).collect();
    let p = json!({
        "points": xy,
        "size": s.size,
        "hardness": s.hardness,
        "opacity": s.opacity,
        "mode": if s.subtract { "subtract" } else { "add" },
    });
    if let Err(e) = app.run("select.brush", p) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
    // A Subtract stroke that removed everything puts the bar back on Add.
    settle_selection_brush_mode(app);
}

/// What a Selection Brush stroke sends to `select.brush`, in its units (size px, hardness and opacity
/// in per cent). The live preview (#20340) paints with the same values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SelectionBrushSettings {
    pub(crate) size: f32,
    pub(crate) hardness: f32,
    pub(crate) opacity: f32,
    pub(crate) subtract: bool,
}

/// The settings of a Selection Brush stroke now; `alt`: Alt held at the press, which flips the mode.
pub(crate) fn selection_brush_settings(app: &PhotocraftApp, alt: bool) -> SelectionBrushSettings {
    let brush = &app.session.tools.brush;
    SelectionBrushSettings {
        size: brush.size.round().clamp(1.0, 5000.0),
        hardness: (brush.hardness * 100.0).round().clamp(0.0, 100.0),
        opacity: (brush.opacity * 100.0).round().clamp(1.0, 100.0),
        subtract: selection_brush_subtracts(app) != alt,
    }
}

/// Whether the Selection Brush's options bar is on Subtract (#16848): chosen, and the document has
/// a selection. Without one Subtract is greyed and the bar shows Add.
pub(crate) fn selection_brush_subtracts(app: &PhotocraftApp) -> bool {
    app.ui.tool_options.selection_brush_subtract && crate::tool_feedback::has_selection(app)
}

/// Puts the Selection Brush's bar back on Add once the selection is gone (Deselect, or a Subtract
/// stroke that removed everything), as the reference application does: a later selection does not
/// bring Subtract back.
pub(crate) fn settle_selection_brush_mode(app: &mut PhotocraftApp) {
    if app.ui.tool_options.selection_brush_subtract && !crate::tool_feedback::has_selection(app) {
        app.ui.tool_options.selection_brush_subtract = false;
    }
}

/// `paint.remove` params from the options bar (without the strokes). A Smart Object is never
/// painted into: its fill always goes to a new layer above it (#12555).
fn remove_params(o: &crate::state::ToolOptions, composite: bool, smart_object: bool) -> Value {
    json!({"sampleAllLayers": o.sample_all.remove, "newLayer": (o.remove_new_layer || smart_object) && composite})
}

/// Whether the Remove tool's stroke lands on a Smart Object layer, which keeps its own pixels while
/// the fill goes to a new layer above it (#12555).
fn remove_on_smart_object(app: &PhotocraftApp) -> bool {
    app.session
        .active()
        .is_some_and(|st| st.active_layer.is_some_and(|id| st.doc.layer(id).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Smart(_)))))
}

/// What the reference says the first time the Remove tool keeps a Smart Object intact (#12555).
pub(crate) const EDITS_NOTICE: &str = "We created a new layer with your edits to help you make changes without affecting the original content.";

/// The notice's dismiss key: the card's Do not show again stores it, and the notice center then
/// keeps the notice out of later removals.
pub(crate) const EDITS_NOTICE_PREF: &str = "removeTool.newLayerNotice";

/// Whether a finished `paint.remove` wrote its fill to a new layer above a Smart Object, which kept
/// its own pixels (#12555). The result says so itself, which is how the job path learns it too.
pub(crate) fn removal_edits_a_smart_object(result: &Value) -> bool {
    result.get("smartObject").and_then(Value::as_bool) == Some(true)
}

/// Post [`EDITS_NOTICE`]: it stays until closed, and one card at a time.
pub(crate) fn notice_edits_layer(app: &mut PhotocraftApp) {
    if crate::notices::shown_titled(app, EDITS_NOTICE) {
        return;
    }
    let id = crate::notices::post(app, EDITS_NOTICE, Vec::new(), craft::theme::variant::Tone::Neutral, Some(EDITS_NOTICE_PREF));
    if let Some(notice) = app.ui.notices.iter_mut().find(|notice| notice.id == id) {
        notice.sticky = true;
    }
}

/// The selection a queued Remove stroke was drawn against. A later selection must not
/// redirect the queued strokes to a different layer or colour component.
#[derive(Clone, PartialEq)]
pub(crate) struct RemoveTarget {
    doc: photocraft_doc::DocId,
    layer: Option<photocraft_doc::LayerId>,
    channel: photocraft_engine::channel_cmds::ChannelTarget,
    paint: Value,
}

fn remove_target(app: &PhotocraftApp) -> Option<RemoveTarget> {
    let st = app.session.active()?;
    Some(RemoveTarget { doc: st.doc.id, layer: st.active_layer, channel: st.channel_view.target, paint: crate::canvas::paint_target(app) })
}

/// [`remove_pending_stroke`] with the stroke adding its footprint: the bar's Add to brushed area.
pub fn remove_pending_add(app: &mut PhotocraftApp, points: &[[f64; 3]]) {
    remove_pending_stroke(app, points, false);
}

/// Remove after each stroke off: a finished stroke waits with the others, tinted on the canvas,
/// until ↩ or the options bar's ✓ applies them all as one removal (Esc or ⊘ drops them).
///
/// `subtract` is the bar's Subtract from brushed area, or an Alt held through the drag (#12543):
/// the stroke waits as a `paint.remove` subtract entry, so ↩ leaves its pixels as they were. Its
/// own footprint is no part of what the tint shows; with nothing waiting the stroke changes nothing
/// and adds no History state.
pub fn remove_pending_stroke(app: &mut PhotocraftApp, points: &[[f64; 3]], subtract: bool) {
    let Some(target) = remove_target(app) else { return };
    let Some(st) = app.session.active() else { return };
    let size = [st.doc.size.width, st.doc.size.height];
    if app.remove_pending_target.as_ref() != Some(&target) {
        app.remove_pending.clear();
        app.remove_trail = None;
        app.remove_pending_target = Some(target);
    }
    if subtract && app.remove_pending.is_empty() {
        // Nothing waiting to take a footprint out of: the stroke is dropped as the no-op the issue
        // pins, and no subtract-only removal ever reaches the command.
        return;
    }
    // The brush it was drawn with goes with it: the tint shows it, the removal uses it, however
    // the brush changes before ↩.
    let b = &app.session.tools.brush;
    let mut entry = json!({"points": points, "size": b.size, "hardness": b.hardness * 100.0, "spacing": b.spacing * 100.0});
    if subtract {
        entry["subtract"] = json!(true);
    }
    // While every waiting stroke adds, the new one is stamped into the tint as it stands; the first
    // Subtract stroke, and every stroke after it, rebuilds the tint from the whole set.
    let adds_only = !subtract && !app.remove_pending.iter().any(pending_subtracts);
    if adds_only && let Some(trail) = app.remove_trail.as_mut() {
        let brush = photocraft_engine::retouch_cmds::stroke_brush(&app.session.tools.brush, &entry);
        trail.feed_stroke_reach(points, || brush);
        app.remove_pending.push(entry);
    } else {
        app.remove_pending.push(entry);
        retint_remove_pending(app, size);
    }
    app.ui.status = crate::i18n::fmt(tl!("Strokes to remove: {n} (Enter applies, Esc cancels)"), &[("n", &app.remove_pending.len().to_string())]);
    app.ui.status_error = false;
}

/// Rebuild the tint from every waiting stroke. What the canvas tints is what Enter removes, so the
/// tint is rebuilt from everything that waits instead of only growing. A coverage mask cannot forget
/// what an Add stroke stamped into it, so an Add stroke's tint would otherwise still stand where a
/// Subtract stroke has taken the pixels out of the removal, and an Add drawn after a Subtract would
/// show as if it removed again (#16613 review). Each waiting stroke brings the brush it was drawn
/// with, as the removal uses them.
fn retint_remove_pending(app: &mut PhotocraftApp, size: [u32; 2]) {
    let waiting: Vec<_> = app
        .remove_pending
        .iter()
        .map(|e| (pending_points(e), photocraft_engine::retouch_cmds::stroke_brush(&app.session.tools.brush, e), pending_subtracts(e)))
        .collect();
    let mut trail = crate::stroke_trail::Trail::new(&mut app.texture_serials, size);
    trail.restamp_waiting(&waiting);
    app.remove_trail = Some(trail);
}

/// Whether a waiting stroke takes its footprint out of the removal (#12543).
fn pending_subtracts(entry: &Value) -> bool {
    entry["subtract"].as_bool().unwrap_or(false)
}

/// The points a waiting stroke was drawn with, as its footprint needs them.
fn pending_points(entry: &Value) -> Vec<[f64; 3]> {
    entry["points"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|p| {
                    p.as_array().filter(|v| v.len() == 3).map(|v| [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0), v[2].as_f64().unwrap_or(1.0)])
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Apply the waiting strokes as one removal (one job, one undo step). False when none wait.
pub fn remove_pending_commit(app: &mut PhotocraftApp) -> bool {
    // Enter can arrive before the next canvas frame checks pending-stroke lifetime.
    if !remove_pending_live(app) {
        return false;
    }
    let strokes = std::mem::take(&mut app.remove_pending);
    let (trail, target) = (app.remove_trail.take(), app.remove_pending_target.take());
    // Taken before the run: a removal that writes to a new layer above a Smart Object makes that
    // layer the active one (#12555).
    let smart_object = remove_on_smart_object(app);
    let mut p = remove_params(&app.ui.tool_options, crate::canvas::paint_target(app).as_str() == Some("pixels"), smart_object);
    p["strokes"] = json!(strokes);
    p["target"] = crate::canvas::paint_target(app);
    app.ui.status.clear();
    match app.run("paint.remove", p) {
        // Inline (the web build, and the tests): the notice. With background jobs on, the run ends
        // in [`crate::jobs_ui`]'s end, which posts the same notice from the job's result.
        Ok(r) if removal_edits_a_smart_object(&r) => notice_edits_layer(app),
        Ok(_) => {}
        Err(e) => {
            // A refused removal changed nothing: the strokes keep waiting, to be changed or applied again.
            app.remove_pending = strokes;
            (app.remove_trail, app.remove_pending_target) = (trail, target);
            app.ui.status = e;
            app.ui.status_error = true;
        }
    }
    true
}

/// Drop the waiting strokes. False when none wait.
pub fn remove_pending_cancel(app: &mut PhotocraftApp) -> bool {
    if app.remove_pending.is_empty() {
        return false;
    }
    app.remove_pending.clear();
    app.remove_trail = None;
    app.remove_pending_target = None;
    app.ui.status.clear();
    app.ui.status_error = false;
    true
}

/// Undo while strokes wait takes back the last one, as the Pen takes back its last point (#12544): the document and
/// its history stay as they are, and the tint is redrawn from the strokes left. The last one taken back leaves nothing
/// waiting. False when none wait, so Undo goes on to the document.
pub fn remove_pending_undo_last(app: &mut PhotocraftApp) -> bool {
    if !remove_pending_live(app) {
        return false;
    }
    if app.remove_pending.len() == 1 {
        return remove_pending_cancel(app);
    }
    app.remove_pending.pop();
    if let Some(st) = app.session.active() {
        let size = [st.doc.size.width, st.doc.size.height];
        retint_remove_pending(app, size);
    }
    app.ui.status = crate::i18n::fmt(tl!("Strokes to remove: {n} (Enter applies, Esc cancels)"), &[("n", &app.remove_pending.len().to_string())]);
    app.ui.status_error = false;
    true
}

/// Whether Remove strokes are still waiting: they are dropped when the tool or the document
/// changed under them (checked every frame).
pub fn remove_pending_live(app: &mut PhotocraftApp) -> bool {
    if app.remove_pending.is_empty() {
        return false;
    }
    if app.ui.tool == Tool::Remove && remove_target(app).as_ref() == app.remove_pending_target.as_ref() {
        return true;
    }
    remove_pending_cancel(app);
    false
}

/// Patch Tool and Content-Aware Move Tool: a drag that starts inside the selection (without ⇧ or
/// ⌥) drags the selection; any other drag draws a lasso selection.
pub fn patch_drags_selection(app: &PhotocraftApp, at: [f64; 2], mods: Mods) -> bool {
    if mods.shift || mods.alt {
        return false;
    }
    let Some(sel) = app.session.active().and_then(|st| st.doc.selection.as_ref()) else { return false };
    sel.sample_channel(at[0].floor() as i32, at[1].floor() as i32, 0) > 0.0
}

/// The Patch or Content-Aware Move press.
#[derive(Clone, Debug)]
pub(crate) struct PatchPress {
    /// The tool pressed.
    pub tool: Tool,
    /// The press point, in document pixels.
    pub start: [f64; 2],
    /// The modifiers held at the press.
    pub modifiers: Mods,
}

impl PatchPress {
    /// The press of `tool` at `start` with `modifiers` held.
    pub(crate) fn new(tool: Tool, start: [f64; 2], modifiers: Mods) -> Self {
        Self { tool, start, modifiers }
    }
}

/// Where a Patch drag ends: with ⇧ pressed after the press (⇧ at the press adds to the selection
/// instead, so this never sees it) the end is held to the dominant axis from the start, 0 or 90
/// degrees only (#12129). Other tools, and a drag without ⇧, end at `end`; so does a drag that
/// never moved.
pub(crate) fn patch_end(press: &PatchPress, end: [f64; 2], shift: bool) -> [f64; 2] {
    if press.tool != Tool::Patch || !shift {
        return end;
    }
    let (dx, dy) = (end[0] - press.start[0], end[1] - press.start[1]);
    if dx.abs() >= dy.abs() { [end[0], press.start[1]] } else { [press.start[0], end[1]] }
}

/// Whole-pixel offset for a drag from `start` to `end`. The Patch Tool keeps the whole dragged
/// outline on the canvas (the engine rejects a patch that leaves it); the Content-Aware Move Tool
/// only needs one pixel of the selection's bounding box there (what goes past the edge is dropped); the
/// engine also refuses a drop where no selected pixel lands, so the user gets an error and nothing changes.
pub fn patch_offset(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2]) -> [i32; 2] {
    // The drag in progress names its own tool; the toolbar may have changed since it started.
    let tool = app.canvas_tools.retouch.press().map_or(app.ui.tool, |press| press.tool);
    patch_offset_for(app, tool, start, end)
}

/// The area a Content-Aware Move plans over: the canvas for an inverted selection (its default pixel
/// selected), else the selection's bounds on the canvas. Mirrors the engine's `patch::selection_area` rule.
pub(crate) fn cam_area(app: &mut PhotocraftApp, sel: &photocraft_raster::Surface, canvas: photocraft_geom::Rect, key: u64) -> photocraft_geom::Rect {
    if sel.default_pixel().first().is_some_and(|v| *v > 0.0) { canvas } else { app.cached_bounds(key, sel).intersect(&canvas) }
}

/// [`patch_offset`] for a drag made with `tool` (the finishers know theirs; the recorded press is gone by then).
fn patch_offset_for(app: &mut PhotocraftApp, tool: Tool, start: [f64; 2], end: [f64; 2]) -> [i32; 2] {
    let (dx, dy) = ((end[0] - start[0]).round(), (end[1] - start[1]).round());
    let (dx, dy) = if dx.is_finite() && dy.is_finite() { (dx.clamp(-1e7, 1e7) as i32, dy.clamp(-1e7, 1e7) as i32) } else { (0, 0) };
    let Some((canvas, sel)) = app.session.active().and_then(|st| Some((st.doc.bounds(), st.doc.selection.clone()?))) else { return [dx, dy] };
    let key = u64::MAX - app.session.active().map_or(0, |st| st.doc.id.0);
    // Only the Content-Aware Move plans over the canvas for an inverted selection; the engine's
    // `patch::selection_area` rule is mirrored by `cam_area`.
    let b = if tool == Tool::ContentAwareMove { cam_area(app, &sel, canvas, key) } else { app.cached_bounds(key, &sel).intersect(&canvas) };
    if b.is_empty() {
        return [dx, dy];
    }
    let clamp = |d: i32, lo: i32, hi: i32| if lo > hi { 0 } else { d.clamp(lo, hi) };
    if tool == Tool::ContentAwareMove {
        // The clamp keeps one pixel of the selection's bounding box on the canvas; the rest may go past the
        // edge. The engine also refuses a drop where no selected pixel lands (an error, nothing changes).
        let span = |lo: i32, hi: i32, c0: i32, c1: i32| (c0.saturating_sub(hi).saturating_add(1), c1.saturating_sub(lo).saturating_sub(1));
        let (xl, xh) = span(b.x0, b.x1, canvas.x0, canvas.x1);
        let (yl, yh) = span(b.y0, b.y1, canvas.y0, canvas.y1);
        return [clamp(dx, xl, xh), clamp(dy, yl, yh)];
    }
    [clamp(dx, canvas.x0 - b.x0, canvas.x1 - b.x1), clamp(dy, canvas.y0 - b.y0, canvas.y1 - b.y1)]
}

/// Status-bar hint for the Patch and Content-Aware Move tools: the selection is the patch and it
/// has to be dragged somewhere. Without it a lasso, or a click inside the selection, changes
/// nothing on the canvas and the tool looks dead (#1715).
pub fn patch_hint(app: &mut PhotocraftApp) {
    app.ui.status = tl!("Now drag the selection onto another area").into();
    app.ui.status_error = false;
}

/// Patch Tool: the patch was dragged from `start` to `end`.
pub fn finish_patch(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2]) {
    let off = patch_offset_for(app, Tool::Patch, start, end);
    if off == [0, 0] {
        patch_hint(app);
        return;
    }
    let preview = crate::patch_preview::take(app);
    let o = &app.ui.tool_options;
    if o.patch_content_aware {
        // A background job (progress dialog, Esc cancels), like the Content-Aware Move.
        let p = json!({
            "offset": off,
            "contentAware": true,
            "structure": o.patch_structure.round().clamp(1.0, 7.0),
            "color": o.patch_color.round().clamp(0.0, 10.0),
            "sampleAllLayers": o.sample_all.patch,
            "target": crate::canvas::paint_target(app),
        });
        if let Err(e) = app.run("paint.patch", p) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        return;
    }
    let mut p = json!({"offset": off, "mode": o.patch_mode, "target": crate::canvas::paint_target(app)});
    if o.patch_transparent {
        p["transparent"] = json!(true);
    }
    let diffusion = o.patch_diffusion.round().clamp(1.0, 7.0) as u8;
    // The engine defaults to 5, so the default leaves older recorded steps unchanged.
    if diffusion != 5 {
        p["diffusion"] = json!(diffusion);
    }
    // #12121: on a Type layer the reference asks its rasterize question instead of refusing, and OK
    // applies this very patch on the layer it just rasterized. Only the measured case asks: the
    // layer's own pixels in plain mode, and only on a layer that is actually shown: the engine never
    // writes to a hidden one, so a prompt there would let OK destroy the text for no patch. Every
    // other target, hidden layer and layer kind keeps the engine's refusal.
    if let Some((kind, layer)) = crate::rasterize_prompt::needed(app)
        && kind == crate::rasterize_prompt::Kind::Type
        && photocraft_engine::hidden_target::refusal(&app.session, "paint.patch", &p).is_none()
    {
        crate::rasterize_prompt::open_patch(app, kind, layer, p);
        return;
    }
    match app.run("paint.patch", p) {
        Ok(_) => crate::patch_preview::committed(app, preview, off),
        Err(e) => {
            app.ui.status = e;
            app.ui.status_error = true;
        }
    }
}

/// Content-Aware Move Tool: the selection was dragged from `start` to `end`. The engine runs it as
/// a background job (progress dialog, Esc cancels); the selection follows the content. With
/// Transform On Drop a transform box comes up on the dropped patch first ([`crate::cam_transform`]).
pub fn finish_content_aware_move(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2]) {
    let off = patch_offset_for(app, Tool::ContentAwareMove, start, end);
    if off == [0, 0] {
        patch_hint(app);
        return;
    }
    if app.ui.tool_options.cam_transform_on_drop && crate::cam_transform::begin(app, off) {
        return;
    }
    let p = content_aware_move_params(app, [i64::from(off[0]), i64::from(off[1])]);
    if let Err(e) = app.run("paint.contentAwareMove", p) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// The Content-Aware Move tool's "Don't show again" for [`content_aware_move_no_pixels`].
pub(crate) const CAM_NO_PIXELS_PREF: &str = "contentAwareMove.noPixelsSelected";

/// Content-Aware Move Tool with no selection: a drag whose lasso would select no pixel (a click,
/// a straight line) selects nothing and adds no History state, and says so in the alert "No pixels
/// are selected." with "Don't show again" (#12192). Returns whether this drag was such a one. With
/// a selection, or a lasso that selects pixels, it is the tool's lasso as before.
pub fn content_aware_move_no_pixels(app: &mut PhotocraftApp, points: &[[f64; 2]]) -> bool {
    let Some(canvas) = app.session.active().filter(|s| s.doc.selection.is_none()).map(|s| s.doc.bounds()) else { return false };
    if lasso_selects_pixels(points, canvas, app.ui.tool_options.anti_alias) {
        return false;
    }
    let _ = crate::dialogs::alerts::alert_once(app, tl!("No pixels are selected."), CAM_NO_PIXELS_PREF);
    true
}

/// The Spot Healing Brush's "Don't show again" for [`spot_healing_alt_click`].
pub(crate) const SPOT_HEALING_ALT_PREF: &str = "spotHealing.altClick";

/// The Spot Healing Brush samples by itself, so an Alt-click (Option-click) heals nothing and adds
/// no History state: it says so in the reference's alert, with Continue, Cancel and "Don't show
/// again", and the tool stays (#12563). Returns whether `mods` make the press such a one; once the
/// box was ticked the press still heals nothing, with no alert.
pub(crate) fn spot_healing_alt_click(app: &mut PhotocraftApp, tool: Tool, mods: Mods) -> bool {
    if tool != Tool::SpotHealing || !mods.alt {
        return false;
    }
    let message = tl!(
        "The Spot Healing Brush Tool automatically samples pixels to correct a spot with one step. To manually set the source, use the Healing Brush Tool."
    );
    let _ = crate::dialogs::alerts::alert_once_continue(app, message, SPOT_HEALING_ALT_PREF);
    true
}

/// Whether `select.lasso` through `points` would select any pixel of `canvas`: the same
/// rasterization (its coverage over the canvas's coordinates), kept where it rounds to a nonzero
/// 8-bit value as the selection stores it. Only the lasso's bounds are rasterized, a strip of rows
/// at a time, stopping at the first selected pixel. The strips start at 64 rows, so a lasso that
/// selects is answered after the first, and double up to about 4 MP (16 MB), so a lasso that
/// selects nothing (a long line) is rasterized and scanned in parallel: a corner-to-corner line
/// on 7360 x 4912 takes 25-32 ms, about what the `select.lasso` it replaces took (23-27 ms).
fn lasso_selects_pixels(points: &[[f64; 2]], canvas: photocraft_geom::Rect, anti_alias: bool) -> bool {
    const FIRST_STRIP: u32 = 64;
    const MAX_STRIP_PIXELS: u32 = 1 << 22;
    // `coverage8` of the selection combine: the 8-bit value a pixel's coverage is stored as. It
    // only grows with the coverage, so a pixel is kept from the least coverage it keeps (found
    // once over the f32 bits in [0, 1]), and the scan is a single compare per pixel.
    let stored = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let (mut below, mut kept) = (0u32, 1.0f32.to_bits());
    while kept - below > 1 {
        let mid = below + (kept - below) / 2;
        if stored(f32::from_bits(mid)) > 0 { kept = mid } else { below = mid }
    }
    let least = f32::from_bits(kept);
    // As `select.lasso` reads the points.
    let pts: Vec<(f32, f32)> = points.iter().map(|p| (p[0] as f32, p[1] as f32)).collect();
    if pts.len() < 3 {
        return false;
    }
    let (mut lo, mut hi) = ((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY));
    for &(x, y) in pts.iter().filter(|(x, y)| x.is_finite() && y.is_finite()) {
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    if lo.0 > hi.0 || lo.1 > hi.1 {
        return false;
    }
    // Saturating float-to-int casts; the canvas clips them.
    let bounds =
        photocraft_geom::Rect::new(lo.0.floor() as i32, lo.1.floor() as i32, (hi.0.ceil() as i32).saturating_add(1), (hi.1.ceil() as i32).saturating_add(1));
    let window = bounds.intersect(&canvas);
    let max_rows = (MAX_STRIP_PIXELS / window.width().max(1)).max(FIRST_STRIP);
    let (mut y, mut rows) = (window.y0, FIRST_STRIP);
    while y < window.y1 {
        let strip = photocraft_geom::Rect::new(window.x0, y, window.x1, y.saturating_add_unsigned(rows).min(window.y1));
        if any_at_least(&photocraft_algo::selection::polygon_window(&pts, canvas, strip, anti_alias), least) {
            return true;
        }
        y = strip.y1;
        rows = rows.saturating_mul(2).min(max_rows);
    }
    false
}

/// Whether any of `mask` is at least `least`: in parallel blocks, each one a branch-free pass the
/// compiler vectorizes.
fn any_at_least(mask: &[f32], least: f32) -> bool {
    let block = |b: &[f32]| b.iter().fold(false, |found, v| found | (*v >= least));
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        mask.par_chunks(1 << 16).any(block)
    }
    #[cfg(target_arch = "wasm32")]
    mask.chunks(1 << 16).any(block)
}

/// `paint.contentAwareMove`'s params for a drag by `offset`, from the options bar.
pub fn content_aware_move_params(app: &PhotocraftApp, offset: [i64; 2]) -> Value {
    let o = &app.ui.tool_options;
    json!({
        "offset": offset,
        "mode": o.cam_mode,
        "structure": o.cam_structure.round().clamp(1.0, 7.0),
        "color": o.cam_color.round().clamp(0.0, 10.0),
        "sampleAllLayers": o.sample_all.content_aware_move,
        "target": crate::canvas::paint_target(app),
    })
}

/// Object Selection: the dragged rectangle. A click (or a sub-2 px nudge) cannot be a
/// rectangle: with Object Finder on it selects the object under the pointer, the one hovering
/// highlighted (#4087), and finding nothing stays silent. With it off a click or a nudge does
/// nothing at all: no selection, no History state and no message, so the tool is not mistaken
/// for a Quick Selection brush (#12864). Larger drags run the rectangle GrabCut; one that finds
/// nothing opens the reference application's alert with "Don't show again" (#12861). Both
/// combine as the options bar's New / Add / Subtract / Intersect buttons say, with ⇧ adding, ⌥
/// subtracting and ⇧⌥ intersecting (#12853).
pub fn finish_object_selection(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2], mods: Mods) {
    // Indexed Color and Bitmap: the reference application's alert with OK (#12867), and nothing runs.
    if let Some(why) = app.session.active().and_then(|st| photocraft_engine::smartselect_cmds::object_mode_refusal(st.doc.mode)) {
        crate::object_finder::clear(app);
        let _ = crate::dialogs::alerts::alert(app, tl!(why));
        return;
    }
    let (x, y) = (start[0].min(end[0]), start[1].min(end[1]));
    let (w, h) = ((end[0] - start[0]).abs(), (end[1] - start[1]).abs());
    let sample_all = app.ui.tool_options.sample_all.object_selection;
    let hard_edge = app.ui.tool_options.object_hard_edge;
    let mode = crate::tool_feedback::mode_name(crate::tool_feedback::selection_op(
        Tool::ObjectSelection,
        app.ui.tool_options.selection_mode(Tool::ObjectSelection),
        mods,
        crate::tool_feedback::has_selection(app),
    ));
    if (w < 2.0 || h < 2.0) && app.ui.tool_options.object_finder {
        // Object Finder (#4087): the object under the click, as hovering highlighted it.
        // A click that finds nothing stays silent, as in the reference application (#12861):
        // where the point click would only report the engine's empty-sampled-pixels error, the
        // command is not run at all - gated on the shared #12863 predicate, so a plain-group
        // click and the flat-area answers keep running and commit their selection (#12863).
        let here = photocraft_geom::Rect::from_xywh((end[0] as f32).floor() as i32, (end[1] as f32).floor() as i32, 1, 1);
        let no_pixels = photocraft_engine::smartselect_cmds::click_reports_sampled_pixels_error(&app.session, sample_all, here);
        if !no_pixels {
            let _ = app.run("select.object", json!({"point": [end[0], end[1]], "mode": mode, "sampleAllLayers": sample_all, "hardEdge": hard_edge}));
        }
        crate::object_finder::clear(app);
        return;
    }
    if w < 2.0 || h < 2.0 {
        // Object Finder off: the click has nothing to select from, so it does nothing (#12864).
        return;
    }
    let r = app.run(
        "select.object",
        json!({"rect": [x.round(), y.round(), w.round(), h.round()], "mode": mode, "sampleAllLayers": sample_all, "hardEdge": hard_edge, "recordEmptyArea": true}),
    );
    if matches!(r, Ok(ref v) if v.get("changed").and_then(Value::as_bool) == Some(false)) {
        let why = tl!("Couldn't find an object to select. There might not be enough edge contrast, or the object might be too small.");
        let _ = crate::dialogs::alerts::alert_once(app, why, OBJECT_NOT_FOUND_PREF);
    }
}

/// The "Don't show again" of the alert for an Object Selection rectangle that finds nothing.
const OBJECT_NOT_FOUND_PREF: &str = "objectSelection.notFound";

/// Reports a smart-selection command result in the status bar. Engine errors are already
/// reported by [`PhotocraftApp::run`], but an empty result (`changed: false`) is a silent
/// success that looks like a dead button (Select Subject finding nothing on a busy photo).
/// `empty_msg` says what to try next.
pub fn report_smart_result(app: &mut PhotocraftApp, res: Result<Value, String>, empty_msg: &str) {
    if matches!(res, Ok(ref v) if v.get("changed").and_then(Value::as_bool) == Some(false)) {
        app.ui.status = empty_msg.into();
        app.ui.status_error = false;
    }
}

/// The Healing Brush in an Indexed Color document: the reference's alert with OK at the ⌥-click
/// and at a stroke, and nothing changes (#12112). The engine refuses the stroke with the same words.
fn healing_refused(app: &mut PhotocraftApp, tool: Tool) -> bool {
    if !healing_in_indexed(app, tool) {
        return false;
    }
    let _ = crate::dialogs::alerts::alert(
        app,
        tl!("Could not set the clone source because it does not work with Indexed Color images (convert image to RGB Color mode to edit)."),
    );
    true
}

fn healing_in_indexed(app: &PhotocraftApp, tool: Tool) -> bool {
    tool == Tool::Healing && app.session.active().is_some_and(|st| st.doc.mode == photocraft_doc::ColorMode::Indexed)
}

/// ⌥-click with Clone Stamp / Healing Brush sets the source. A refused `cloneSource.set` keeps the
/// source it had and says why in the status bar, not that the source was set.
pub fn set_source(app: &mut PhotocraftApp, x: f64, y: f64) {
    if healing_refused(app, app.ui.tool) {
        return;
    }
    if let Err(error) = app.run("cloneSource.set", json!({"source": [x.round(), y.round()]})) {
        // `run` reports most refusals itself; one that returns early leaves the status as it was.
        app.ui.status = crate::app::refusal_status(&error);
        app.ui.status_error = true;
        return;
    }
    app.ui.clone_source = Some([x.round(), y.round()]);
    app.ui.clone_offset = None;
    let template = "Clone source set at {x}, {y}";
    app.ui.status = crate::i18n::fmt(tl!(template), &[("x", &format!("{x:.0}")), ("y", &format!("{y:.0}"))]);
    app.ui.status_error = false;
}

/// Where the clone source is sampled from, shown only while a Clone Stamp or Healing Brush stroke
/// is painted, as in Photoshop: setting the source (⌥-click) leaves nothing on the canvas (#668).
/// `at` is the last point of the running stroke, `None` while none runs. A source in another open
/// document has no point on this canvas.
pub fn source_marker_point(app: &PhotocraftApp, at: Option<[f64; 2]>) -> Option<[f64; 2]> {
    if !matches!(app.ui.tool, Tool::CloneStamp | Tool::Healing) {
        return None;
    }
    let slot = app.session.presets().clone.active();
    if slot.document_closed || slot.document.is_some_and(|id| app.session.active().is_none_or(|st| st.doc.id != id)) {
        return None;
    }
    crate::preset_panels::clone_sample_point(app, Some(at?))
}

pub(crate) mod bar;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../healing_indexed_alert_tests.rs"]
mod healing_indexed_alert_tests;

#[cfg(test)]
#[path = "../clone_stamp_no_source_alert_tests.rs"]
mod clone_stamp_no_source_alert_tests;

#[cfg(test)]
#[path = "../healing_bar_angle_pressure_tests.rs"]
mod healing_bar_angle_pressure_tests;

#[cfg(test)]
#[path = "remove_options_bar_labels_tests.rs"]
mod remove_options_bar_labels_tests;

#[cfg(test)]
#[path = "remove_pending_undo_tests.rs"]
mod remove_pending_undo_tests;

#[cfg(test)]
#[path = "object_selection_finder_off_tests.rs"]
mod object_selection_finder_off_tests;

#[cfg(test)]
#[path = "../smudge_bar_angle_tests.rs"]
mod smudge_bar_angle_tests;

#[cfg(test)]
#[path = "../healing_aligned_default_tests.rs"]
mod healing_aligned_default_tests;

#[cfg(test)]
#[path = "../smudge_bar_pressure_size_tests.rs"]
mod smudge_bar_pressure_size_tests;

#[cfg(test)]
#[path = "quick_selection_mode_tests.rs"]
mod quick_selection_mode_tests;

#[cfg(test)]
#[path = "remove_subtract_mode_tests.rs"]
mod remove_subtract_mode_tests;

#[cfg(test)]
#[path = "../spot_healing_alt_click_tests.rs"]
mod spot_healing_alt_click_tests;

#[cfg(test)]
#[path = "../selection_brush_tool_tests.rs"]
mod selection_brush_tool_tests;

#[cfg(test)]
#[path = "history_brush_mask_channel_alert_tests.rs"]
mod history_brush_mask_channel_alert_tests;

#[cfg(test)]
#[path = "remove_generative_mode_tests.rs"]
mod remove_generative_mode_tests;
