//! Photoshop's on-canvas brush resize (#231, #297): with a painting tool, Alt+right-drag
//! (Windows, Linux) or Control+Option+drag (macOS; Control+Alt+drag works everywhere) changes the
//! brush instead of painting. Left and right set the diameter, up and down the hardness (the opacity
//! with "Vary Round Brush Hardness on HUD" off). The gesture, its rates and its readout rows are the
//! framework's `BrushResize`; this file applies its steps to the brush and shows its falloff preview.
//!
//! The change is `tools.setBrush` calls sharing one `coalesce` key, so the whole drag is one
//! journal entry (Rule 1) and, the brush being tool state, no history step. Krita's ⇧+drag (the
//! request in #231) is not used: ⇧ is Photoshop's straight-line modifier for painting tools.

use craft::behavior::{CancelReason, GesturePhase, PointerButton};
use craft::keymap::Mods;
use craft::ui::canvas::{ToolContext, ToolPointer};
use craft::ui::canvas_controls::CanvasControlWords;
use craft::ui::canvas_controls::brush::{BrushDimensions, BrushLevel, BrushResize, BrushResizeOptions, ResizeStep, TipFalloff};
use craft::ui::contract::Show as _;
use craft::ui::runtime::env::UnitKind;
use craft::ui::style::DataColor;
use photocraft_engine::paint::MAX_BRUSH_SIZE;

use crate::PhotocraftApp;
use crate::state::Tool;

/// Screen points of vertical drag that take the hardness from 0 % to 100 %: Photoshop's rate of
/// 0.25 % per screen point (#11891, #17569), where 50 points down from 0 % give 13 % and 150 points
/// give 38 %.
const HARDNESS_TRAVEL: f32 = 400.0;
/// Screen points of vertical drag that take the opacity from 0 % to 100 % when "Vary Round Brush
/// Hardness on HUD" is off.
const OPACITY_TRAVEL: f32 = 400.0;
/// Screen points of vertical drag that take the Color Replacement Tolerance from 0 % to 100 % when "Vary Round Brush
/// Hardness on HUD" is off: the reference's 0.25 % per screen point, where 50 points down from 30 % give 43 % (#17760).
const TOLERANCE_TRAVEL: f32 = 400.0;
/// The overlay alpha of the preview tint.
const TINT_ALPHA: u8 = 110;

/// The brush resize drag of the painting tools, kept in `PhotocraftApp::brush_resize`. The painting tool takes it
/// out of the app for each call, so its methods get the app as an argument.
#[derive(Default)]
pub(crate) struct PaintResize {
    resize: BrushResize,
    /// Numbers the drags: the `coalesce` key of one drag's `tools.setBrush` calls.
    key: u64,
    /// Whether the running resize was started with Ctrl as well as Alt (the primary-button chord).
    needs_ctrl: bool,
    /// The screen point of the last movement the resize took: where it ends when the chord is let go.
    last: Option<egui::Pos2>,
    /// The Color Replacement Tolerance when the drag began, put back as it was on a cancel (#17760).
    start_tolerance: Option<f32>,
    /// The exact starting opacity, restored on cancel only if the drag changed it.
    start_opacity: f32,
    /// The exact starting hardness, and the whole-percent level the drag started from: a step whose level is still the
    /// start level (a diameter-only movement) keeps the exact value instead of writing the rounded one.
    start_hardness: f32,
    start_level: f64,
    opacity_changed: bool,
    /// Whether this drag has set the brush yet: a later step back to the start values then puts them back.
    applied: bool,
}

/// Tools that have a brush the gesture can resize: every painting tool, Quick Selection and the Selection Brush.
fn brushlike(tool: Tool) -> bool {
    tool.is_brushlike() || matches!(tool, Tool::QuickSelection | Tool::SelectionBrush)
}

/// Tools the gesture resizes. The Eraser's Block mode has no size or hardness to change (#17696).
fn applies(app: &PhotocraftApp) -> bool {
    !crate::eraser_ui::block_mode(app, app.ui.tool) && brushlike(app.ui.tool)
}

/// Whether the vertical movement takes the hardness, else the opacity: "Vary Round Brush Hardness on HUD" is on and
/// the tip is round. The Brush's sampled tip has no hardness to vary, so it takes the opacity either way (#17617).
fn varies_hardness(app: &PhotocraftApp) -> bool {
    let sampled_brush = app.ui.tool == Tool::Brush && app.session.tools.brush.tip.bitmap().is_some();
    app.session.prefs().tools.vary_round_brush_hardness_on_hud && !sampled_brush
}

/// Whether the level row is the Color Replacement Tolerance: the tool has no opacity, and the reference's "Opacity"
/// row shows and, with "Vary Round Brush Hardness on HUD" off, changes its Tolerance (#17760).
fn levels_tolerance(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::ColorReplacement
}

/// How a resize behaves for the current preferences.
fn options(app: &PhotocraftApp) -> BrushResizeOptions {
    let options = BrushResizeOptions::new(f64::from(MAX_BRUSH_SIZE));
    let options = if varies_hardness(app) {
        options.level(BrushLevel::Hardness).travel(HARDNESS_TRAVEL)
    } else if levels_tolerance(app) {
        options.level(BrushLevel::Opacity).travel(TOLERANCE_TRAVEL)
    } else {
        let travel = if app.session.prefs().tools.disable_brush_opacity_on_hud { 0.0 } else { OPACITY_TRAVEL };
        options.level(BrushLevel::Opacity).travel(travel)
    };
    // Preferences ▸ Cursors ▸ Brush Preview colour; red, as in Photoshop, when it is unreadable.
    let [r, g, b] =
        crate::color_picker_ui::parse_hex(&app.session.prefs().cursors.brush_preview_color).map_or([255, 0, 0], |c| c.map(|v| (v * 255.0).round() as u8));
    // The Brush judges each movement on its own and clamps the vertical value as it goes (#17614); the other tools'
    // drags were not measured and keep measuring from the press.
    let options = options.step_by_axis(app.ui.tool == Tool::Brush);
    options.tint(DataColor::new(egui::Color32::from_rgba_unmultiplied(r, g, b, TINT_ALPHA)))
}

impl PaintResize {
    /// Whether the current painting tool takes a press of `button` with `mods` held: the gesture's buttons and chords
    /// on a tool it resizes. The Eraser's Block mode still takes the chord so the paint tool claims the press without
    /// resizing, erasing or opening a menu (#17696).
    pub(crate) fn takes(app: &PhotocraftApp, button: PointerButton, mods: Mods) -> bool {
        if crate::eraser_ui::block_mode(app, app.ui.tool) {
            return BrushResize::chord(button, mods);
        }
        applies(app) && BrushResize::takes(button, mods)
    }

    /// Whether a press of `button` with `mods` on the painting `tool` is the resize gesture's chord (Ctrl+Alt with the
    /// primary button): the tool takes that press even where it would hand the press to the ⌘ stand-in. Block mode
    /// stays a chord here so the press reaches [`press`](Self::press), which claims it without resizing (#17696).
    pub(crate) fn chord(tool: Tool, button: PointerButton, mods: Mods) -> bool {
        brushlike(tool) && BrushResize::chord(button, mods)
    }

    /// Whether a resize runs.
    pub(crate) fn active(&self) -> bool {
        self.resize.active()
    }

    /// A press: begins a resize when it is the gesture's chord on a tool it resizes, and says whether it did, so the
    /// tool paints nothing. In the Eraser's Block mode the chord is claimed without beginning a resize (#17696).
    pub(crate) fn press(&mut self, app: &mut PhotocraftApp, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> bool {
        if !BrushResize::chord(pointer.button, pointer.mods) {
            return false;
        }
        if crate::eraser_ui::block_mode(app, app.ui.tool) {
            return true;
        }
        if !applies(app) {
            return false;
        }
        let Some(space) = cx.space() else { return false };
        let brush = &app.session.tools.brush;
        let tolerance = app.ui.tool_options.cr_tolerance;
        let level = if varies_hardness(app) {
            brush.hardness
        } else if levels_tolerance(app) {
            tolerance / 100.0
        } else {
            brush.opacity
        };
        // The drag starts from the whole percent the readout shows (#17569): the brush keeps the
        // level as `f32`, where 38 % is a hair below 0.38, which would round a 25.5 % result down.
        let level = (f64::from(level) * 100.0).round() / 100.0;
        let start = BrushDimensions::new(f64::from(brush.size), level);
        if self.resize.begin(&space.view, pointer.pos, start, &options(app)).is_none() {
            return false;
        }
        self.key += 1;
        self.needs_ctrl = pointer.button == PointerButton::Primary;
        self.last = Some(pointer.pos);
        self.start_tolerance = levels_tolerance(app).then_some(tolerance);
        self.start_opacity = brush.opacity;
        self.start_hardness = brush.hardness;
        self.start_level = level;
        self.opacity_changed = false;
        self.applied = false;
        self.hud(app, cx);
        true
    }

    /// Whether `mods` still hold the chord the resize started with: Alt, and Ctrl too for the primary-button chord
    /// (#17616). Letting go of either ends the resize.
    fn chord_held(&self, mods: Mods) -> bool {
        mods.alt && (!self.needs_ctrl || mods.ctrl)
    }

    /// Ends the resize where its last movement left it, keeping the values reached: the chord was let go.
    fn end_at_last(&mut self, app: &mut PhotocraftApp, cx: &mut ToolContext<'_>) {
        let Some(space) = cx.space() else { return };
        let step = match self.last.take() {
            Some(at) => self.resize.finish(&space.view, at),
            None => self.resize.cancel(),
        };
        self.apply(app, step);
    }

    /// Every pass of a running resize: letting go of the chord ends it even with the pointer still. Before the press
    /// leaves the click distance the host hands the tool pointer moves only, so a modifier change alone reaches no
    /// `drag` (#17616). A window that lost focus lets go of every key too; the host cancels the press with a lost
    /// pointer later in that pass, and that cancel puts the start values back, so the resize is left to it.
    pub(crate) fn each_pass(&mut self, app: &mut PhotocraftApp, cx: &mut ToolContext<'_>) {
        let focused = app.ctx().input(|input| input.focused);
        if self.resize.active() && focused && !self.chord_held(cx.mods) {
            self.end_at_last(app, cx);
        }
    }

    /// The pointer moved during a resize. Applies only the movement this call carries: a pass without pointer input
    /// does not call it, so a second pass in a frame sets nothing again.
    pub(crate) fn drag(&mut self, app: &mut PhotocraftApp, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        if !self.chord_held(pointer.mods) {
            self.end_at_last(app, cx);
            return;
        }
        let Some(space) = cx.space() else { return };
        let step = self.resize.track(&space.view, pointer.pos);
        self.last = Some(pointer.pos);
        self.apply(app, step);
        self.hud(app, cx);
    }

    /// The button came up: the last values stay.
    pub(crate) fn release(&mut self, app: &mut PhotocraftApp, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        if !self.chord_held(pointer.mods) {
            self.end_at_last(app, cx);
            return;
        }
        self.last = None;
        let Some(space) = cx.space() else { return };
        let step = self.resize.finish(&space.view, pointer.pos);
        self.apply(app, step);
    }

    /// Ends the resize. Escape keeps the values the drag reached (#17615); a lost pointer (and every
    /// other cancel) puts back the values the resize started from. The drag already wrote each step
    /// into the brush, so Escape only drops the gesture.
    pub(crate) fn cancel(&mut self, app: &mut PhotocraftApp, reason: CancelReason) {
        self.last = None;
        let step = self.resize.cancel();
        if reason == CancelReason::Escape {
            return;
        }
        self.apply(app, step);
    }

    /// Asks for the diameter and level readout beside the pointer while a resize runs. `hud`, not `readout`: Show
    /// Transformation Values never hides it. The request lasts one pass, so the tool repeats it every pass.
    /// The Background Eraser shows its Tolerance on the third row labeled Opacity (#18053).
    /// The round-tip Brush (#16792), the Art History Brush (#18512) and round-tip Mixer Brush (#17736) show their
    /// opacity.
    /// Color Replacement shows its tolerance (#17760).
    pub(crate) fn hud(&self, app: &PhotocraftApp, cx: &mut ToolContext<'_>) {
        if !self.resize.active() {
            return;
        }

        let words = cx.words::<CanvasControlWords>();
        let mut rows = self.resize.readout_rows(&cx.units(), &words);
        // The reference's third row is there beside a Hardness row; with "Vary Round Brush Hardness on HUD" off the
        // level row is already Opacity, and a second one would repeat it.
        if varies_hardness(app) {
            let brush = &app.session.tools.brush;
            let stored_opacity = (f64::from(brush.opacity) * 100.0).round();
            let opacity = match app.ui.tool {
                // This tool has no opacity: the reference shows its Tolerance, including 0 and 100 % (#18053).
                Tool::BackgroundEraser => Some(f64::from(app.ui.tool_options.bg_tolerance)),
                Tool::ArtHistoryBrush => Some(stored_opacity),
                // Only the round tip gets the row (#16792, #17736): a sampled Brush tip has no Hardness row (#17617).
                Tool::Brush | Tool::MixerBrush => brush.tip.bitmap().is_none().then_some(stored_opacity),
                _ => None,
            };
            if let Some(opacity) = opacity {
                rows.push((words.opacity.clone(), cx.units().percent(opacity)));
            }
        }
        if levels_tolerance(app) && varies_hardness(app) {
            let tolerance = cx.units().text(UnitKind::Percent, f64::from(app.ui.tool_options.cr_tolerance), 0..=0);
            rows.push((words.opacity.clone(), tolerance));
        }
        cx.hud(rows);
    }

    /// The falloff preview at the press point, shown in the canvas body (`brush_feedback::show`). Nothing while no
    /// resize runs.
    pub(crate) fn show_preview(&self, ui: &mut egui::Ui, app: &PhotocraftApp, rect: egui::Rect) {
        // The brush already holds the resize's current values: each step is applied as it comes.
        let brush = &app.session.tools.brush;
        let (radius, hardness) = (brush.size / 2.0, brush.hardness);
        let (core, _) = photocraft_paint::tip_shape(radius, hardness);
        let reach = photocraft_paint::tip_reach(radius, hardness).max(core);
        let falloff = TipFalloff::sampled(f64::from(core), f64::from(reach), |d| photocraft_paint::tip_falloff(d as f32, radius, hardness));
        if let Some(preview) = self.resize.preview(&falloff) {
            preview.show_at(ui, rect);
        }
    }

    /// Sets the brush to the step's values: an `Update` or `Commit` that changed them, or a `Cancel`'s start values.
    fn apply(&mut self, app: &mut PhotocraftApp, step: Option<ResizeStep>) {
        let Some(step) = step else { return };
        let cancel = step.phase == GesturePhase::Cancel;
        // A step back to the start values (`changed` false) puts them back as a cancel does, once the drag has set
        // anything (#17614: a drag back to the press point returns to the start); before that it has nothing to set.
        let back = !step.changed && !cancel;
        if back && !self.applied {
            return;
        }
        self.applied = true;
        let restore = cancel || back;
        let vary = varies_hardness(app);
        let tolerance = !vary && self.start_tolerance.is_some();
        let size = step.dimensions.diameter.round() as f32;
        // Whole percent, like the readout and the options bar.
        let level = ((step.dimensions.level * 100.0).round() / 100.0) as f32;
        // The level has not moved off its start (a diameter-only step, or one back to the start): the exact start value
        // stays, not the whole percent the drag started from.
        let level_at_start = step.dimensions.level == self.start_level;
        let before = (*app.session.tools.brush).clone();
        let mut after = before.clone();
        after.size = size;
        if vary {
            after.hardness = if level_at_start { self.start_hardness } else { level };
        } else if tolerance {
            // A cancel, or a level still at its start, keeps the exact Tolerance, which the start level rounded to a
            // whole percent.
            let start = self.start_tolerance.filter(|_| restore || level_at_start);
            app.ui.tool_options.cr_tolerance = start.unwrap_or(level * 100.0);
        } else if !restore && !app.session.prefs().tools.disable_brush_opacity_on_hud {
            after.opacity = if level_at_start { self.start_opacity } else { level };
        }
        if restore && self.opacity_changed {
            after.opacity = self.start_opacity;
        }
        // #17618: the HUD opacity drag can reach 0 % while `tools.setBrush` keeps its 1 % floor for
        // typed input, digit keys and default command callers (#11812). A cancel that restores a start
        // value of 0 % takes the same path, so Escape does not raise it to 1 %.
        if !vary && !tolerance && after.opacity < 0.01 {
            if before != after {
                let p = serde_json::json!({
                    "brush": {"size": after.size, "opacity": after.opacity},
                    "coalesce": format!("brush-resize:{}", self.key),
                    "allowZeroOpacity": true,
                });
                if let Err(e) = app.run("tools.setBrush", p) {
                    app.ui.status = e;
                }
            }
            if !cancel {
                self.opacity_changed |= app.session.tools.brush.opacity.to_bits() != before.opacity.to_bits();
            }
            return;
        }
        crate::panels::brush_panel::commit_keyed(app, &before, &after, Some(format!("brush-resize:{}", self.key)));
        if !cancel {
            self.opacity_changed |= app.session.tools.brush.opacity.to_bits() != before.opacity.to_bits();
        }
    }
}

#[cfg(test)]
#[path = "brush_hud_disable_opacity_tests.rs"]
mod brush_hud_disable_opacity_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "brush_resize_escape_tests.rs"]
mod brush_resize_escape_tests;

#[cfg(test)]
#[path = "brush_resize_background_eraser_opacity_row_tests.rs"]
mod background_eraser_opacity_row_tests;

#[cfg(test)]
#[path = "brush_resize_art_history_opacity_row_tests.rs"]
mod art_history_opacity_row_tests;

#[cfg(test)]
#[path = "brush_resize_color_replacement_tolerance_tests.rs"]
mod color_replacement_tolerance_tests;

#[cfg(test)]
#[path = "brush_resize_alt_release_tests.rs"]
mod brush_resize_alt_release_tests;

#[cfg(test)]
#[path = "../brush_resize_hardness_rate_tests.rs"]
mod brush_resize_hardness_rate_tests;

#[cfg(test)]
#[path = "brush_resize_opacity_rate_tests.rs"]
mod brush_resize_opacity_rate_tests;

#[cfg(test)]
#[path = "mixer_hud_opacity_row_tests.rs"]
mod mixer_hud_opacity_row_tests;

#[cfg(test)]
#[path = "brush_resize_brush_opacity_row_tests.rs"]
mod brush_opacity_row_tests;

#[cfg(test)]
#[path = "brush_resize_opacity_zero_tests.rs"]
mod brush_resize_opacity_zero_tests;

#[cfg(test)]
#[path = "eraser_block_mode_resize_tests.rs"]
mod eraser_block_mode_resize_tests;

#[cfg(test)]
#[path = "brush_resize_axis_tests.rs"]
mod brush_resize_axis_tests;

#[cfg(test)]
#[path = "brush_resize_sampled_tip_tests.rs"]
mod brush_resize_sampled_tip_tests;
