//! Reset Tool and Reset All Tools (#2825), as in Photoshop: right-click the tool icon at the far
//! left of the options bar. Reset Tool puts the current tool's options back to their defaults
//! (all but the few it keeps, [`kept_by_reset_tool`]);
//! Reset All Tools asks first ("Restore the defaults for every tool?", under the app's name with
//! a warning icon), then resets every tool's options.
//!
//! Both are shell commands (`tool.reset`, `tool.resetAll`) that the control channel can run.
//! `tool.resetAll` opens the confirmation as a hosted prompt (`ui.dialog.confirm` /
//! `ui.dialog.cancel` answer it, and its answer reaches [`answer`] through `PROMPTS`);
//! `{"confirmed": true}` skips it, for agents that already asked.
//!
//! What a tool's options are: [`ToolOptions`] is one struct, not one per tool, and a few fields
//! are shared by the tools that show them (Tolerance, Anti-alias and Contiguous by the Magic Wand,
//! Paint Bucket and Magic Eraser; Feather by the marquees and lassos; Strength by Blur, Sharpen and
//! Smudge). Resetting one of those tools resets the shared field too. Sample All Layers is kept per
//! tool, as in Photoshop, so resetting a tool resets only its own.
//! [`reset_options`] lists the fields of each tool. The selection tools also go back to New
//! Selection, and the painting tools (the ones with a brush in the options bar) get their starting
//! brush (`paint_mouse::fresh_brush`: the Brush tool's 13 px soft round, the default brush for the
//! others), keeping the colours. Tools without options (Rotate View, Ruler, Note, …) have
//! nothing to reset.

use craft::behavior::IconId;
use craft::ui::dialog::{PromptAnswer, PromptChoice, StandardPrompt};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::{Tool, ToolOptions};

pub const RESET: &str = "tool.reset";
pub const RESET_ALL: &str = "tool.resetAll";

/// Tags the Reset All Tools confirmation, so [`answer`] knows its prompt among the others.
struct ResetAllTools;

/// Run `tool.reset` / `tool.resetAll`; `None` for any other command.
pub fn invoke(app: &mut PhotocraftApp, id: &str, params: &Value) -> Option<Result<Value, String>> {
    match id {
        RESET => {
            let tool = app.ui.tool;
            reset_tool(app, tool);
            Some(Ok(json!({"reset": tool.label()})))
        }
        RESET_ALL if params.get("confirmed").and_then(Value::as_bool) == Some(true) => {
            reset_all(app);
            Some(Ok(json!({"reset": "all"})))
        }
        RESET_ALL => {
            let prompt = StandardPrompt::custom(tl!("Restore the defaults for every tool?"))
                .title(tl!("PhotoCraft"))
                .icon(IconId::new("warning"))
                .button(PromptChoice::Proceed, tl!("OK"))
                .button(PromptChoice::Cancel, tl!("Cancel"))
                .tag(ResetAllTools);
            Some(match app.framework.dialogs.open_unless_open(prompt) {
                Ok(id) => Ok(json!({"dialog": id.value().to_string(), "confirmationPending": true})),
                Err(_) => Err("command is unavailable while a modal dialog is open".to_string()),
            })
        }
        _ => None,
    }
}

/// Answers the Reset All Tools prompt: OK resets every tool, Cancel resets nothing. `false` for
/// another prompt's answer. A host cancel (a replaced prompt, a closed parent) reaches no answer
/// and resets nothing. The answer is taken once, so a second pass of the frame resets nothing again.
pub(crate) fn answer(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    if answer.take_tag::<ResetAllTools>().is_none() {
        return false;
    }
    if answer.choice == PromptChoice::Proceed {
        reset_all(app);
    }
    true
}

/// Reset Tool: `tool`'s options, its selection mode and its brush.
fn reset_tool(app: &mut PhotocraftApp, tool: Tool) {
    if tool == Tool::Move {
        crate::transform_tool::set_reference_point(app, false);
    }
    if tool == Tool::Frame {
        crate::frame_tool::clear(app);
        app.ui.frame_tool = Default::default();
    }
    if tool == Tool::Artboard {
        app.ui.artboard_tool = Default::default();
    }
    reset_options(&mut app.ui.tool_options, tool);
    // Resize Windows to Fit is Preferences › Zoom Resizes Windows, not a ToolOptions field; Reset
    // Tool on Zoom turns it off as in the reference (#18192). Other tools leave it alone.
    if tool == Tool::Zoom {
        app.session.prefs.edit(|p| p.general.zoom_resizes_windows = false);
    }
    if crate::paint_mouse::has_brush_picker(tool) {
        // The session brush is the options bar's tool's: make sure it is `tool`'s before resetting.
        crate::paint_mouse::sync_tool_brush(app);
        app.ui.tool_brushes.retain(|(t, _)| *t != tool);
        // Reset the tip but keep Pressure for Size and Pressure for Opacity for the Eraser
        // (#17700), Pencil (#17768), Art History Brush (#18335) and History Brush (#17825).
        // Background Eraser keeps only Size (#18058).
        let brush = &app.session.tools.brush;
        let keep_opacity = matches!(tool, Tool::Eraser | Tool::ArtHistoryBrush | Tool::Pencil | Tool::HistoryBrush);
        let size = (keep_opacity || tool == Tool::BackgroundEraser).then_some(brush.pressure_size);
        let opacity = keep_opacity.then_some(brush.pressure_opacity);
        reset_session_brush(app);
        if size.is_some() || opacity.is_some() {
            let brush = &mut app.session.tools.brush;
            brush.pressure_size = size.unwrap_or(brush.pressure_size);
            brush.pressure_opacity = opacity.unwrap_or(brush.pressure_opacity);
            app.session.tools.brush_changed();
        }
    }
}

/// Reset All Tools: every option except Zoom In/Out, the selection mode and every tool's brush.
fn reset_all(app: &mut PhotocraftApp) {
    crate::transform_tool::set_reference_point(app, false);
    crate::frame_tool::clear(app);
    app.ui.frame_tool = Default::default();
    let zoom_in = app.ui.tool_options.zoom_in;
    *app.ui.tool_options = ToolOptions { zoom_in, ..ToolOptions::default() };
    // Resize Windows to Fit (Preferences › Zoom Resizes Windows) goes back to off (#18192).
    app.session.prefs.edit(|p| p.general.zoom_resizes_windows = false);
    app.ui.artboard_tool = Default::default();
    // Toolbar slots show each group's default tool again (#18193).
    app.ui.group_tools.clear();
    app.prefs_rt.group_tools = Some(Vec::new());
    if app.session.prefs().group_tools.as_array().is_some_and(|a| !a.is_empty()) {
        app.session.prefs.remember(|p| p.group_tools = json!([]));
    }
    reset_session_brush(app);
    // Every other painting tool gets its own starting brush. Left without one, it would take the
    // live brush when picked (`sync_tool_brush`), and the tools' starting tips differ (#11810).
    let (live, current) = (app.ui.brush_tool, (*app.session.tools.brush).clone());
    let quick_selection = app.ui.tool_brushes.iter().find(|(tool, _)| *tool == Tool::QuickSelection).map(|(_, brush)| brush.clone());
    app.ui.tool_brushes = Tool::ALL
        .iter()
        .filter(|t| **t != live && crate::paint_mouse::has_brush_picker(**t))
        .map(|t| {
            // Quick Selection keeps its own hardness, spacing and angle; never used, it gets its
            // first-use tip (#12929).
            let brush = match (*t, &quick_selection) {
                (Tool::QuickSelection, Some(old)) => crate::paint_mouse::fresh_brush(*t, old),
                (Tool::QuickSelection, None) => crate::paint_mouse::first_quick_selection_brush(&current),
                _ => crate::paint_mouse::fresh_brush(*t, &current),
            };
            (*t, brush)
        })
        .collect();
}

/// The live brush is `app.ui.brush_tool`'s: give it that tool's starting brush.
fn reset_session_brush(app: &mut PhotocraftApp) {
    *app.session.tools.brush = crate::paint_mouse::fresh_brush(app.ui.brush_tool, &app.session.tools.brush);
    app.session.tools.brush_gesture = None;
    app.session.tools.current_preset = None;
    app.session.tools.brush_changed();
}

/// The fields of [`option_keys`] that Reset Tool leaves as they are, as the reference app does
/// (Zoom Out, #12066; Patch Structure and Color, #12127; Content-Aware Move Mode, #12183).
/// They stay in [`option_keys`], so a tool preset still stores them; Reset All Tools keeps
/// `zoom_in` (#18191) and still resets the rest (not measured for Reset All Tools).
fn kept_by_reset_tool(tool: Tool) -> &'static [&'static str] {
    match tool {
        Tool::Zoom => &["zoom_in"],
        Tool::Patch => &["patch_structure", "patch_color"],
        Tool::ContentAwareMove => &["cam_mode"],
        // #12860 measured only that Reset Tool puts the Overlay Options Opacity back to 32 %. The
        // other four are not measured, so they keep what they hold, which is what they do today.
        Tool::ObjectSelection => &["object_overlay_color", "object_overlay_outline", "object_overlay_show", "object_show_all_objects"],
        // "Choose an object" stays as the user left it, as the reference application's does (#17619).
        Tool::AdjustmentBrush => &["adjustment_brush_choose_object"],
        // Select: stays as the user left it, as measured (#13272).
        Tool::PathSelection => &["path_select_all_layers"],
        _ => &[],
    }
}

/// Put `tool`'s fields of `o` back to their defaults, except those Reset Tool keeps.
pub fn reset_options(o: &mut ToolOptions, tool: Tool) {
    if ToolOptions::has_selection_mode(tool) {
        o.set_selection_mode(tool, 0);
    }
    let keys = option_keys(tool);
    let kept = kept_by_reset_tool(tool);
    if keys.is_empty() {
        return;
    }
    // A tool whose every option Reset Tool keeps (Path Selection's Select:, #13272) rebuilds nothing: the round
    // trip below would clear the options serde skips, such as the Adjustment Brush's followed adjustment.
    if keys.iter().all(|k| kept.contains(k)) {
        reset_sample_all(o, tool);
        return;
    }
    let (Ok(Value::Object(mut cur)), Ok(Value::Object(d))) = (serde_json::to_value(&*o), serde_json::to_value(ToolOptions::default())) else {
        return;
    };
    // Move's `transform` section also holds Free Transform's Legacy choice, the W/H link and the
    // size unit, which Reset Tool never touched: relative position and interpolation go back
    // here, and reset_tool handles the shared visibility preference.
    let transform_before = (tool == Tool::Move).then(|| o.transform.clone());
    for k in keys.iter().filter(|k| !kept.contains(k)) {
        if let Some(v) = d.get(*k) {
            cur.insert((*k).to_string(), v.clone());
        }
    }
    if let Ok(n) = serde_json::from_value(Value::Object(cur)) {
        *o = n;
    }
    if let Some(before) = transform_before {
        o.transform.legacy = before.legacy;
        o.transform.aspect_linked = before.aspect_linked;
        o.transform.size_unit = before.size_unit;
    }
    reset_sample_all(o, tool);
}

/// Sample All Layers is each tool's own (#5524): only `tool`'s goes back.
fn reset_sample_all(o: &mut ToolOptions, tool: Tool) {
    let d = ToolOptions::default();
    if let Some(all) = o.sample_all.slot_mut(tool) {
        *all = d.sample_all.get(tool);
    }
}

/// The serialized name of `tool`'s own Sample All Layers inside `sample_all`, if it has one: a
/// tool preset stores that one alone, not the other tools' (#5524, #7356).
pub fn sample_all_key(tool: Tool) -> Option<String> {
    let base = crate::state::SampleAllLayers::default();
    let mut probe = base;
    let slot = probe.slot_mut(tool)?;
    *slot = !*slot;
    let (Ok(Value::Object(b)), Ok(Value::Object(m))) = (serde_json::to_value(base), serde_json::to_value(probe)) else { return None };
    m.into_iter().find(|(k, v)| b.get(k) != Some(v)).map(|(k, _)| k)
}

/// The [`ToolOptions`] fields `tool` shows, by their serialized names: what Reset Tool resets
/// (less [`kept_by_reset_tool`]) and what a tool preset made with + stores (#7356).
pub fn option_keys(tool: Tool) -> &'static [&'static str] {
    // `reset!` names each field once; one that is misspelt or gone fails to compile.
    macro_rules! serialized_key {
        // The one Align Edges checkbox goes by the reference application's script name.
        (align_edges) => {
            "useAlignedRendering"
        };
        ($f:ident) => {
            stringify!($f)
        };
    }
    macro_rules! reset {
        ($($f:ident),* $(,)?) => {{
            let _ = |o: &ToolOptions| { $(let _ = &o.$f;)* };
            &[$(serialized_key!($f)),*]
        }};
    }
    match tool {
        Tool::Move => reset!(
            move_auto_select,
            move_target,
            move_show_transform,
            move_show_hover_bounds,
            move_expand_group_on_click,
            move_show_layers_hover_bounds,
            transform
        ),
        Tool::RectMarquee | Tool::EllipseMarquee => {
            reset!(feather, anti_alias, marquee_style, marquee_width, marquee_height, marquee_ratio, marquee_size, marquee_unit, marquee_height_unit)
        }
        // The single-pixel marquees are never anti-aliased: Feather is their only option.
        Tool::SingleRowMarquee | Tool::SingleColumnMarquee => reset!(feather),
        Tool::Lasso | Tool::PolygonLasso => reset!(feather, anti_alias),
        Tool::MagneticLasso => reset!(feather, anti_alias, magnetic),
        Tool::MagicWand => reset!(tolerance, anti_alias, contiguous, magic_wand_sample_size),
        Tool::QuickSelection => reset!(enhance_edge, quick_selection_mode),
        // Reset Tool restoring the Overlay Options Opacity is measured (0 back to 32 %); whether it
        // restores Color, Outline, the Show Overlay radios and Show all objects is not (#12860), so
        // those keep the setting they have, as they do today.
        Tool::ObjectSelection => {
            reset!(
                enhance_edge,
                object_finder,
                object_subtract,
                object_finder_mode,
                object_hard_edge,
                object_overlay_color,
                object_overlay_outline,
                object_overlay_opacity,
                object_overlay_show,
                object_show_all_objects
            )
        }
        Tool::Crop => reset!(crop),
        Tool::PerspectiveCrop => reset!(perspective_crop, perspective_crop_grid),
        Tool::Eyedropper => reset!(eyedropper),
        Tool::Brush => reset!(brush_clear),
        Tool::Pencil => reset!(pencil_auto_erase, pencil_clear),
        Tool::Eraser => reset!(eraser_mode, erase_to_history),
        Tool::Remove => reset!(remove_new_layer, remove_after_each_stroke, remove_subtract, remove_generative),
        // Add and the Magenta overlay again; Size, Hardness and Opacity come back with its brush (#16848, #16849).
        Tool::SelectionBrush => reset!(selection_brush_subtract, selection_brush_overlay),
        Tool::AdjustmentBrush => reset!(adjustment_brush_kind, adjustment_brush_subtract, adjustment_brush_overlay, adjustment_brush_choose_object),
        Tool::BackgroundEraser => reset!(bg_sampling, bg_limits, bg_tolerance, bg_protect_fg, bg_tolerance_control),
        Tool::ColorReplacement => reset!(cr_mode, cr_sampling, cr_limits, cr_tolerance, cr_anti_alias, cr_tolerance_control),
        Tool::MagicEraser => reset!(tolerance, anti_alias, contiguous, magic_eraser_opacity),
        Tool::Gradient => reset!(gradient_style, gradient_reverse, gradient_dither, gradient_classic, gradient_blend_mode, gradient_behind, fill_opacity),
        Tool::PaintBucket => reset!(bucket_fill_pattern, bucket_blend_mode, bucket_clear, bucket_behind, fill_opacity, tolerance, anti_alias, contiguous),
        Tool::Type | Tool::VerticalType | Tool::HorizontalTypeMask | Tool::VerticalTypeMask => {
            reset!(type_font, type_style, type_size, type_aa, type_align, type_direction, type_style_defaults)
        }
        Tool::Zoom => reset!(zoom_scrubby, zoom_in, zoom_all_windows),
        Tool::Hand => reset!(hand_scroll_all),
        Tool::SpotHealing => reset!(spot_type),
        Tool::Healing => reset!(healing_aligned, clone_sample, healing_replace),
        Tool::Patch => reset!(patch_mode, patch_transparent, patch_diffusion, patch_content_aware, patch_structure, patch_color),
        Tool::ContentAwareMove => reset!(cam_mode, cam_structure, cam_color, cam_transform_on_drop),
        Tool::RedEye => reset!(red_eye_pupil_size, red_eye_darken),
        Tool::CloneStamp => reset!(clone_aligned, clone_sample),
        Tool::ArtHistoryBrush => reset!(art_history_style, art_history_area, art_history_tolerance),
        Tool::PatternStamp => reset!(pattern_stamp_aligned, pattern_stamp_impressionist, pattern_stamp_scale, pattern_stamp_angle),
        Tool::Blur | Tool::Sharpen => reset!(strength, protect_detail),
        Tool::Smudge => reset!(strength, finger_painting, smudge_mode),
        Tool::Dodge | Tool::Burn => reset!(tone_range, exposure, protect_tones),
        Tool::Sponge => reset!(sponge_mode, sponge_flow, vibrance),
        Tool::Slice => reset!(slice_style, slice_width, slice_height),
        Tool::Pen => reset!(vector_mode, align_edges, pen_path_op, pen_auto_add_delete, path_options),
        Tool::CurvaturePen => reset!(vector_mode, align_edges, pen_path_op),
        Tool::FreeformPen => reset!(vector_mode, align_edges, pen_path_op, curve_fit),
        Tool::Line => reset!(
            shape_mode,
            shape_path_op,
            shape_fill,
            align_edges,
            stroke_width,
            shape_stroke,
            shape_fill_gradient,
            shape_stroke_gradient,
            corner_radius,
            polygon_sides,
            line_weight,
            arrow_start,
            arrow_end,
            arrow_width,
            arrow_length,
            arrow_concavity,
        ),
        // The Rectangle's gear settings are its own (#13343).
        Tool::Rectangle => reset!(
            shape_mode,
            shape_path_op,
            shape_fill,
            stroke_width,
            shape_stroke,
            shape_fill_gradient,
            shape_stroke_gradient,
            corner_radius,
            align_edges,
            polygon_sides,
            line_weight,
            rect_constraint,
            rect_fixed_width,
            rect_fixed_height,
            rect_ratio_width,
            rect_ratio_height,
            rect_from_center,
        ),
        // The Triangle tool's own radius (#13355) resets with that tool only, not with its siblings.
        Tool::Triangle => reset!(
            shape_mode,
            shape_path_op,
            shape_fill,
            stroke_width,
            shape_stroke,
            shape_fill_gradient,
            shape_stroke_gradient,
            align_edges,
            polygon_sides,
            star_points,
            polygon_corner_radius,
            triangle_corner_radius,
            line_weight
        ),
        Tool::EllipseShape | Tool::Polygon | Tool::Star | Tool::CustomShape => {
            reset!(
                shape_mode,
                shape_path_op,
                shape_fill,
                stroke_width,
                shape_stroke,
                shape_fill_gradient,
                shape_stroke_gradient,
                corner_radius,
                align_edges,
                polygon_sides,
                star_points,
                polygon_corner_radius,
                line_weight
            )
        }
        Tool::MixerBrush => reset!(mixer_combination),
        Tool::PathSelection => reset!(path_select_all_layers),
        Tool::ColorSampler
        | Tool::Ruler
        | Tool::Note
        | Tool::Count
        | Tool::RotateView
        | Tool::HistoryBrush
        | Tool::DirectSelection
        | Tool::SliceSelect
        | Tool::AddAnchorPoint
        | Tool::DeleteAnchorPoint
        | Tool::ConvertPoint
        | Tool::Artboard
        | Tool::Frame
        | Tool::EditToolbar => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> Box<PhotocraftApp> {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        PhotocraftApp::new(s, crate::Services::default())
    }

    /// Every serialized option belongs to a tool. Flat fields use `option_keys`, and fields
    /// with per-tool slots use their own ownership checks.
    #[test]
    fn every_option_belongs_to_a_tool() {
        let all = serde_json::to_value(ToolOptions::default()).unwrap();
        let all = all.as_object().unwrap();
        let listed: std::collections::BTreeSet<&str> = Tool::ALL
            .iter()
            .flat_map(|&tool| {
                option_keys(tool)
                    .iter()
                    .copied()
                    .chain(sample_all_key(tool).map(|_| "sample_all"))
                    .chain(ToolOptions::has_selection_mode(tool).then_some("selection_modes"))
            })
            .collect();
        for k in all.keys() {
            assert!(listed.contains(k.as_str()), "{k} is no tool's option");
        }
        for k in listed {
            assert!(all.contains_key(k), "{k} is not a ToolOptions field");
        }
    }

    /// What Reset Tool keeps is the tool's own option, by a name that exists: a renamed or
    /// misspelt field would otherwise silently be reset again (#12127, #12183).
    #[test]
    fn kept_options_are_the_tools_own() {
        for t in Tool::ALL {
            for k in kept_by_reset_tool(t) {
                assert!(option_keys(t).contains(k), "{k} is not an option of {t:?}");
            }
        }
    }

    /// Reset Tool resets only the current tool's options; Reset All Tools asks, then resets all.
    #[test]
    fn reset_tool_and_reset_all_tools() {
        let mut app = app();
        let ctx = app.ctx().clone();
        app.ui.tool_options.move_auto_select = false;
        app.ui.tool_options.feather = 12.0;
        app.ui.tool = Tool::Move;
        crate::menus::invoke(&mut app, &ctx, RESET, json!({})).unwrap();
        assert!(app.ui.tool_options.move_auto_select, "Move › Auto-Select is back to its default");
        assert_eq!(app.ui.tool_options.feather, 12.0, "the marquee's Feather is not the Move tool's");

        app.ui.tool_options.move_auto_select = false;
        let r = crate::menus::invoke(&mut app, &ctx, RESET_ALL, json!({})).unwrap();
        let dialog = r["dialog"].as_str().expect("the id is a decimal string").to_string();
        assert_eq!(app.ui.tool_options.feather, 12.0, "nothing changes before OK");
        assert_eq!(answer_dialog(&mut app, &ctx, "ui.dialog.cancel", &dialog)["ok"], true);
        assert_eq!(app.ui.tool_options.feather, 12.0, "Cancel keeps the options");
        assert!(!app.dialog_open());

        let dialog = crate::menus::invoke(&mut app, &ctx, RESET_ALL, json!({})).unwrap()["dialog"].as_str().unwrap().to_string();
        assert_eq!(answer_dialog(&mut app, &ctx, "ui.dialog.confirm", &dialog)["ok"], true);
        assert_eq!(*app.ui.tool_options, ToolOptions::default());
        assert!(!app.dialog_open());
    }

    /// `ui.dialog.confirm` / `ui.dialog.cancel` on a hosted dialog, as the control channel sends them.
    fn answer_dialog(app: &mut PhotocraftApp, ctx: &egui::Context, method: &str, dialog: &str) -> Value {
        use crate::control::{ControlRequest, Reply, handle};
        let (req, _rx) = ControlRequest::new(method, json!({"dialog": dialog}));
        match handle(app, ctx, &req) {
            Reply::Done(v) => v,
            _ => panic!("{method}: expected an immediate reply"),
        }
    }

    /// Reset Tool on Move puts back what production reset (reference point, relative position,
    /// interpolation) and leaves Free Transform's Legacy choice, W/H link and unit, which share
    /// the `transform` section.
    #[test]
    fn reset_tool_on_move_keeps_the_transform_choices_it_never_reset() {
        let mut app = app();
        app.ui.tool = Tool::Move;
        app.run("prefs.set", json!({"path": "tools.showReferencePoint", "value": true})).unwrap();
        app.ui.tool_options.transform.relative_position = true;
        app.ui.tool_options.transform.legacy = true;
        app.ui.tool_options.transform.aspect_linked = false;
        let ctx = app.ctx().clone();
        crate::menus::invoke(&mut app, &ctx, RESET, json!({})).unwrap();
        let o = &app.ui.tool_options;
        assert!(!app.session.prefs().tools.show_reference_point && !o.transform.relative_position);
        assert!(o.transform.legacy && !o.transform.aspect_linked);
    }

    /// Object Selection › Hard Edge (#12855) is on by default, Reset Tool turns it back on, and
    /// both gestures hand it to `select.object`.
    #[test]
    fn object_selection_hard_edge_resets_on_and_reaches_the_command() {
        let ctx = egui::Context::default();
        let mut app = app();
        assert!(app.ui.tool_options.object_hard_edge);
        app.ui.tool = Tool::ObjectSelection;
        let last = |app: &PhotocraftApp| app.session.journal.last().filter(|(id, _)| id == "select.object").map(|(_, p)| p["hardEdge"].clone());
        for hard in [false, true] {
            app.ui.tool_options.object_hard_edge = hard;
            crate::retouch_ui::finish_object_selection(&mut app, [4.0, 4.0], [4.0, 4.0], craft::keymap::Mods::default());
            assert_eq!(last(&app), Some(json!(hard)), "a click");
            crate::retouch_ui::finish_object_selection(&mut app, [1.0, 1.0], [7.0, 7.0], craft::keymap::Mods::default());
            assert_eq!(last(&app), Some(json!(hard)), "a dragged rectangle");
        }
        app.ui.tool_options.object_hard_edge = false;
        app.ui.tool = Tool::QuickSelection;
        crate::menus::invoke(&mut app, &ctx, RESET, json!({})).unwrap();
        assert!(!app.ui.tool_options.object_hard_edge, "Hard Edge is not Quick Selection's");
        app.ui.tool = Tool::ObjectSelection;
        crate::menus::invoke(&mut app, &ctx, RESET, json!({})).unwrap();
        assert!(app.ui.tool_options.object_hard_edge);
        // Preferences saved before the option existed load with it on.
        let mut old = serde_json::to_value(ToolOptions::default()).unwrap();
        old.as_object_mut().unwrap().remove("object_hard_edge");
        assert!(serde_json::from_value::<ToolOptions>(old).unwrap().object_hard_edge);
    }

    /// Sample All Layers is per tool (#5524): resetting Blur turns off only Blur's.
    #[test]
    fn reset_tool_resets_only_its_own_sample_all_layers() {
        let mut o = ToolOptions::default();
        o.sample_all.blur = true;
        o.sample_all.magic_wand = true;
        reset_options(&mut o, Tool::Blur);
        assert!(!o.sample_all.blur);
        assert!(o.sample_all.magic_wand, "the Magic Wand's Sample All Layers is not Blur's");
        reset_options(&mut o, Tool::Remove);
        assert!(o.sample_all.magic_wand);
        reset_options(&mut o, Tool::MagicWand);
        assert_eq!(o.sample_all, Default::default());
    }

    /// Every tool with a Sample All Layers names its own key, and a tool without one names none.
    #[test]
    fn sample_all_key_names_the_tools_own() {
        assert_eq!(sample_all_key(Tool::MagicWand).as_deref(), Some("magic_wand"));
        assert_eq!(sample_all_key(Tool::Blur).as_deref(), Some("blur"));
        assert_eq!(sample_all_key(Tool::Brush), None);
        let keys: Vec<String> = Tool::ALL.iter().filter_map(|t| sample_all_key(*t)).collect();
        let distinct: std::collections::BTreeSet<&String> = keys.iter().collect();
        assert!(!keys.is_empty());
        assert_eq!(keys.len(), distinct.len(), "one key per tool with the option");
    }
}

#[cfg(test)]
#[path = "../patch_sample_all_default_tests.rs"]
mod patch_sample_all_default_tests;

#[cfg(test)]
#[path = "eraser_reset_keeps_pressure_tests.rs"]
mod eraser_reset_keeps_pressure_tests;

#[cfg(test)]
#[path = "art_history_reset_keeps_pressure_tests.rs"]
mod art_history_reset_keeps_pressure_tests;

#[cfg(test)]
#[path = "pencil_reset_keeps_pressure_tests.rs"]
mod pencil_reset_keeps_pressure_tests;

#[cfg(test)]
#[path = "bg_eraser_reset_pressure_tests.rs"]
mod bg_eraser_reset_pressure_tests;

#[cfg(test)]
#[path = "history_brush_reset_keeps_pressure_tests.rs"]
mod history_brush_reset_keeps_pressure_tests;

#[cfg(test)]
#[path = "zoom_reset_all_keeps_mode_tests.rs"]
mod zoom_reset_all_keeps_mode_tests;

#[cfg(test)]
#[path = "zoom_resize_windows_reset_preset_tests.rs"]
mod zoom_resize_windows_reset_preset_tests;

#[cfg(test)]
#[path = "pencil_default_pressure_tests.rs"]
mod pencil_default_pressure_tests;

#[cfg(test)]
#[path = "../reset_all_tools_alert_tests.rs"]
mod reset_all_tools_alert_tests;

#[cfg(test)]
#[path = "reset_all_tools_toolbar_slots_tests.rs"]
mod reset_all_tools_toolbar_slots_tests;
