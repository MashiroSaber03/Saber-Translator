//! The Eyedropper tool and the Alt stand-in that samples with a painting tool: PhotoCraft's two
//! uses of the framework's `EyedropperTool`.
//!
//! As the Eyedropper tool, a press and each drag sample the foreground (Alt: the background), and a
//! Shift press places a colour sampler instead (Shift+Alt on a sampler deletes it, #11748). As
//! the Alt stand-in, every sample goes to the foreground, because Alt is the key that called the
//! stand-in, and Shift+Alt adds a colour sampler at the clicked pixel instead (#11890), or deletes
//! the one under it with the Color Sampler tool's scissors cursor (#17570). As the
//! Triangle or Custom Shape stand-in, a sample also becomes the tool's solid Fill, and Shift+Alt
//! samples as Alt does (#13364, #15856). As the Eyedropper tool, a Ctrl press on a colour sampler
//! carries it as the Color Sampler tool does, and off one leaves the press, hover and cursor to the
//! Move stand-in (#11749).

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use craft::behavior::{CancelReason, Cursor, IconId, PaintedCursor, PointerButton};
use craft::color_ui::ui::{ColorSamplerPass, EyedropperRing, EyedropperTool, SampleSize, SampleSource};
use craft::keymap::Mods;
use craft::theme::Srgba;
use craft::ui::canvas::{CanvasTool, ToolAction, ToolContext, ToolHost, ToolHostResponse, ToolPath, ToolPointer};
use craft::ui::primitives::Draw;
use craft::ui::runtime::windows::{ScreenshotSlot, WindowHost};
use serde_json::json;

use super::cursor_policy::shape_alt_sets_fill;
use super::document_display::CanvasHost;
use super::sampling;
use super::tools::{FamilyTool, ToolScope};
use crate::PhotocraftApp;

#[cfg(test)]
#[path = "../eyedropper_cmyk_tests.rs"]
mod cmyk_tests;

#[cfg(test)]
#[path = "../eyedropper_32bit_tests.rs"]
mod eyedropper_32bit_tests;

#[cfg(test)]
#[path = "other_precise_cursor_tests.rs"]
mod other_precise_cursor_tests;

#[cfg(test)]
#[path = "eyedropper_drag_autoscroll_tests.rs"]
mod eyedropper_drag_autoscroll_tests;

#[cfg(test)]
#[path = "eyedropper_ring_drawn_tests.rs"]
mod ring_drawn_tests;

#[cfg(test)]
#[path = "eyedropper_ring_no_sample_tests.rs"]
mod ring_no_sample_tests;

#[cfg(test)]
#[path = "eyedropper_ring_look_tests.rs"]
mod ring_look_tests;

#[cfg(test)]
#[path = "../eyedropper_ctrl_sampler_tests.rs"]
mod eyedropper_ctrl_sampler_tests;

/// The tip of the Color Sampler tool's pipette in its 24-unit icon box, as the framework places it.
const SAMPLER_HOTSPOT: [f32; 2] = [2.0, 22.0];

/// The most one grab of the window's frame may hold, for the Eyedropper's samples outside the image area.
const FRAME_BYTES: usize = 256 * 1024 * 1024;

/// The gesture's flags, kept in `CanvasTools::eyedropper`.
#[derive(Debug, Default)]
pub(crate) struct EyedropperState {
    /// The running press added (or, with the Eyedropper, deleted) a colour sampler, so its drags
    /// sample nothing.
    sampler_added: bool,
    /// The running press is a Ctrl press on a colour sampler, which the Color Sampler tool's pass carries (#11749).
    carrying: bool,
    /// Where the carrying press was on screen, until the pointer leaves it: a release with this still set is a click,
    /// which leaves the sampler where it is, also on a pixel next to it within reach.
    carry_from: Option<egui::Pos2>,
    /// A Shift press on a colour sampler: the sampler, where the press was and where the pointer is
    /// now (document points). A release away from the press moves the sampler there.
    sampler_drag: Option<SamplerDrag>,
    /// The sampling ring the held button shows, with the canvas it shows on. The tool is built anew each pass, so
    /// the next pass's tool takes it back and a pass with no pointer input still paints it (#17931).
    ring: Option<(egui::Id, EyedropperRing)>,
    /// The window's frame grab on its way, while a drag runs outside the image area (#11755).
    frame_slot: Option<ScreenshotSlot>,
    /// The window's last grabbed frame, which a drag outside the image area samples.
    pub(crate) frame: Option<Arc<egui::ColorImage>>,
}

impl EyedropperState {
    /// Drops the gesture's frame grab.
    fn end_frame(&mut self) {
        self.frame_slot = None;
        self.frame = None;
    }
}

/// A Shift drag that started on a colour sampler.
#[derive(Debug, Clone, Copy)]
struct SamplerDrag {
    index: usize,
    from: [f64; 2],
    to: [f64; 2],
}

impl EyedropperState {
    /// Whether a Shift drag of a colour sampler is running (for the Info panel's hint, #17728).
    pub(crate) fn dragging_sampler(&self) -> bool {
        self.sampler_drag.is_some()
    }

    /// Whether a Ctrl press is carrying a colour sampler (for the Info panel's hint, #11749).
    pub(crate) fn carrying_sampler(&self) -> bool {
        self.carrying
    }
}

/// The Eyedropper over PhotoCraft's sampling, options and colours. A pick applies only in the
/// `press` or `drag` call that took it, so a second pass in a frame, which gets no new pointer
/// input, picks nothing again.
pub(crate) struct PcEyedropper<'a> {
    scope: &'a ToolScope<'a>,
    state: &'a mut EyedropperState,
    inner: EyedropperTool<'a>,
    native: std::rc::Rc<std::cell::Cell<Option<[f32; 4]>>>,
    /// Runs as the Alt stand-in of a painting tool.
    stand_in: bool,
    /// Runs as a shape tool's Alt stand-in: a pick also sets the tool's Fill.
    shape_fill: bool,
    /// The named Eyedropper uses a target under the canvas's precise cursor (Precise Other Cursors, swapped by Caps
    /// Lock); the Alt stand-in keeps the crosshair.
    precise_target: bool,
    /// The canvas the tool runs on, which keeps the sampling ring.
    canvas: egui::Id,
    /// Whether the sample being taken may read the pasteboard off the image ([`Self::arm_pasteboard`]).
    on_pasteboard: Rc<Cell<bool>>,
    /// The window's colour under the pointer, which the sample being taken returns ([`Self::sample_window`]).
    window_color: Rc<Cell<Option<Srgba>>>,
    /// The Color Sampler tool over the document's points, which a Ctrl press on one carries (#11749). The Eyedropper
    /// tool's only; `None` with no document.
    samplers: Option<ColorSamplerPass<'a>>,
}

/// The Eyedropper tool, for `Tool::Eyedropper`, with the Color Sampler tool's pass over the document's points
/// (`analysis::canvas::sampler_pass`), which its Ctrl press on a point drives.
pub(crate) fn tool<'a>(scope: &'a ToolScope<'a>, state: &'a mut EyedropperState, host: CanvasHost, samplers: Option<ColorSamplerPass<'a>>) -> FamilyTool<'a> {
    Box::new(PcEyedropper { samplers, ..PcEyedropper::new(scope, state, host, false) })
}

/// The Alt stand-in of the tools where `cursor_policy::alt_eyedropper` holds, registered as
/// `stand_in(StandInKey::Alt, ..)`.
pub(crate) fn stand_in_tool<'a>(scope: &'a ToolScope<'a>, state: &'a mut EyedropperState, host: CanvasHost) -> FamilyTool<'a> {
    Box::new(PcEyedropper::new(scope, state, host, true))
}

/// Nothing to drain: `press`, `release` and `cancel` clear the gesture's flags themselves. Kept for
/// the family shape of `CanvasTools`.
pub(crate) fn drain(_app: &mut PhotocraftApp, _state: &mut EyedropperState, _response: &ToolHostResponse) {}

impl<'a> PcEyedropper<'a> {
    fn new(scope: &'a ToolScope<'a>, state: &'a mut EyedropperState, host: CanvasHost, stand_in: bool) -> Self {
        let (mut options, foreground, precise, shape_fill) = scope.with_app(|app| {
            let [r, g, b, _] = app.session.tools.foreground;
            let precise = app.session.prefs().cursors.other == photocraft_engine::prefs::OtherCursor::Precise;
            (app.ui.tool_options.eyedropper, Srgba::rgb(r, g, b), precise, shape_alt_sets_fill(app.ui.tool))
        });
        // The document window's scroll bars show in Standard Screen Mode (`document_display`); they lie outside the
        // image area, so a drag over them scrolls.
        let bars = scope.with_app(|app| !app.ui.view.hides_chrome());
        // The sampling ring is the colour preview while held, separate from the pointer.
        options.show_ring &= !precise;
        let native = std::rc::Rc::new(std::cell::Cell::new(None));
        let sampled_native = native.clone();
        let on_pasteboard = Rc::new(Cell::new(false));
        let pasteboard = Rc::clone(&on_pasteboard);
        let window_color = Rc::new(Cell::new(None));
        let window = Rc::clone(&window_color);
        let sample = move |at: [f64; 2], size: SampleSize, source: SampleSource| {
            // Off the image outside the image area, the window as drawn (#11755), so the ring shows it too. `at` is
            // the point after the drag's auto-scroll step, which decides whether the pointer is off the image.
            if let Some(c) = window.take()
                && scope.with_app(|app| measures_window(app, at, source))
            {
                sampled_native.set(None);
                return Some(c);
            }
            scope
                .with_app(|app| {
                    // Off the image, the Eyedropper takes the pasteboard as drawn, whatever the Sample mode (#11755).
                    // A pick from a targeted layer mask is not measured there and keeps picking nothing; nor is a
                    // drag off an inactive document's image (#17719), which reads that document only.
                    if pasteboard.get() && !sampling::has_inactive_source(app) && sampling::off_image(app, at) && !sampling::samples_mask(app, source) {
                        sampled_native.set(None);
                        return Some(sampling::pasteboard_rgb(app));
                    }
                    let picked = sampling::eyedropper_pick(app, at, size, source);
                    sampled_native.set(picked.and_then(|(_, inks)| inks));
                    picked.map(|(rgb, _)| rgb)
                })
                .map(|c| Srgba::rgb(c[0], c[1], c[2]))
        };
        // Only this canvas's running gesture keeps the ring: one that ended without reaching the tool leaves none.
        let canvas = host.canvas_id();
        let ring = state.ring.filter(|(on, _)| *on == canvas && ToolHost::in_gesture(scope.ctx(), canvas)).map(|(_, ring)| ring);
        PcEyedropper {
            scope,
            state,
            inner: EyedropperTool::new(options, sample).foreground(foreground).held(ring).scroll_bars(bars),
            native,
            stand_in,
            shape_fill: stand_in && shape_fill,
            precise_target: !stand_in,
            canvas,
            on_pasteboard,
            window_color,
            samplers: None,
        }
    }

    /// Whether a press with `mods` is the Eyedropper tool's Ctrl press, which carries a colour sampler it lands on
    /// (#11749). Ctrl with Alt or Shift is not measured and stays the Move stand-in's.
    fn sampler_press(&self, mods: Mods) -> bool {
        !self.stand_in && mods == Mods::CMD
    }

    /// The colour sampler under the pointer of `cx`, within the Color Sampler tool's reach.
    fn sampler_under(&self, cx: &ToolContext<'_>) -> Option<usize> {
        let pointer = cx.pointer.as_ref()?;
        self.samplers.as_ref()?.hit(cx, pointer.pos)
    }

    /// Where a sample at `pointer` off the image reads, for the Eyedropper tool itself without Alt (#11755): inside
    /// the image area the pasteboard's colour (armed here for the sample function), outside it (the scroll bars, the
    /// rulers, another panel) the window as drawn, which the caller samples: returns whether it may. Alt's background
    /// pick and the painting tools' Alt stand-in outside the image are not measured, so they keep picking nothing there.
    fn arm_pasteboard(&self, pointer: &ToolPointer, cx: &ToolContext<'_>) -> bool {
        let eyedropper = !self.stand_in && !pointer.mods.alt;
        let inside = self.inner.image_area(cx).is_some_and(|area| area.contains(pointer.pos));
        self.on_pasteboard.set(eyedropper && inside);
        eyedropper && !inside
    }

    /// The colour the window shows at `pointer` while it is off the image and outside the image area (#11755), through
    /// the view as it is now ([`measures_window`]).
    fn sample_window(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> Option<Srgba> {
        let at = cx.space()?.view.to_doc(pointer.pos);
        if !self.scope.with_app(|app| measures_window(app, [at.x, at.y], app.ui.tool_options.eyedropper.source)) {
            return None;
        }
        self.window_pixel(pointer, cx)
    }

    /// The colour the window shows at `pointer`: the last grabbed frame's pixel there. Each call asks for a newer
    /// frame, which arrives in a later pass, so the first call of a gesture finds none, and the sample follows the
    /// window as it changes.
    fn window_pixel(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> Option<Srgba> {
        let windows = WindowHost::of(self.scope.ctx());
        let viewport = windows.current();
        let facts = windows.screenshot_facts(viewport)?;
        match self.state.frame_slot.as_ref().and_then(ScreenshotSlot::take) {
            Some(Ok(frame)) => {
                self.state.frame = Some(frame);
                self.state.frame_slot = None;
            }
            Some(Err(_)) => self.state.frame_slot = None,
            None => {}
        }
        if self.state.frame_slot.is_none() {
            self.state.frame_slot = Some(windows.screenshot(viewport, FRAME_BYTES));
        }
        cx.request_repaint();
        frame_pixel(self.state.frame.as_deref()?, facts.pixels_per_point, pointer.pos)
    }

    /// Keeps the ring the inner tool holds after a pointer call, for the next pass's tool.
    fn keep_ring(&mut self) {
        self.state.ring = self.inner.ring().map(|ring| (self.canvas, ring));
    }

    /// Writes the newest pick to its swatch; as a shape tool's stand-in, also makes the tool's Fill
    /// solid, so it follows the foreground (`vector_ui::shapes::tool_paint`).
    fn apply(&mut self) {
        let Some(pick) = self.inner.take() else { return };
        let inks = self.native.get();
        self.set_color(pick.color, !self.stand_in && pick.background, inks);
    }

    /// Writes `c` to the background or the foreground swatch, with the document's own ink values when it has them.
    fn set_color(&mut self, c: Srgba, background: bool, inks: Option<[f32; 4]>) {
        let key = if background { "background" } else { "foreground" };
        let shape_fill = self.shape_fill;
        self.scope.with_app(|app| {
            let mut params = json!({ key: [c.r, c.g, c.b, 1.0] });
            if let Some(inks) = inks {
                params[format!("{key}Cmyk")] = json!(inks);
            }
            if app.run("tools.setColors", params).is_ok() && shape_fill {
                app.ui.tool_options.shape_fill = true;
                app.ui.tool_options.shape_fill_gradient = None;
            }
        });
    }

    /// The painting tools' Shift+Alt stand-in adds a colour sampler.
    fn shift_adds_samplers(&self) -> bool {
        self.stand_in && !self.shape_fill
    }

    /// The Eyedropper tool's Shift press places or deletes a colour sampler (#11748).
    fn shift_edits_samplers(&self) -> bool {
        !self.stand_in
    }

    /// The Eyedropper tool's Shift press at the pointer (#11748). Without Alt, a press on a colour
    /// sampler waits for the release: dragged, it moves the sampler; clicked, it adds one as before.
    fn shift_press(&mut self, pointer: &ToolPointer, cx: &ToolContext<'_>) {
        let Some(space) = cx.space() else { return };
        let p = space.view.to_doc(pointer.pos);
        let alt = pointer.mods.alt;
        let at = [p.x, p.y];
        let grabbed = (!alt).then(|| self.scope.with_app(|app| crate::analysis::sampler_at(app, at))).flatten();
        match grabbed {
            Some(index) => self.state.sampler_drag = Some(SamplerDrag { index, from: at, to: at }),
            None => self.scope.with_app(|app| shift_click(app, p.x, p.y, alt)),
        }
    }

    /// Ends a Shift press on a colour sampler: moves the sampler to the release point when the
    /// pointer moved, otherwise adds a sampler at the press as a Shift click does. A release off
    /// the canvas leaves the sampler where it was.
    fn finish_sampler_drag(&mut self, pointer: &ToolPointer, cx: &ToolContext<'_>) {
        let Some(SamplerDrag { index, from, mut to }) = self.state.sampler_drag.take() else { return };
        if let Some(space) = cx.space() {
            let p = space.view.to_doc(pointer.pos);
            to = [p.x, p.y];
        }
        self.scope.with_app(|app| {
            let inside = app
                .session
                .active()
                .is_some_and(|d| (0.0..f64::from(d.doc.size.width)).contains(&to[0]) && (0.0..f64::from(d.doc.size.height)).contains(&to[1]));
            if to == from {
                shift_click(app, from[0], from[1], false);
            } else if inside && let Err(e) = app.run("view.colorSamplers.move", json!({"index": index, "x": to[0], "y": to[1]})) {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        });
    }

    /// Shift+Alt: adds a colour sampler at the clicked pixel, as the Color Sampler tool places one;
    /// on an existing sampler it deletes that one, as the Color Sampler tool's Alt+click does
    /// (#17570). Returns whether the press did either, so it samples and paints nothing.
    fn add_sampler(&mut self, pointer: &ToolPointer, cx: &ToolContext<'_>) -> bool {
        let Some(space) = cx.space() else { return false };
        let p = space.view.to_doc(pointer.pos);
        let (x, y) = (p.x, p.y);
        self.scope.with_app(|app| {
            if let Some(index) = crate::analysis::sampler_at(app, [x, y]) {
                if let Err(e) = app.run("view.colorSamplers.delete", json!({"index": index})) {
                    app.ui.status = e;
                    app.ui.status_error = true;
                }
                return true;
            }
            let size = app.session.active().map(|d| d.doc.size);
            let inside = size.is_some_and(|s| (0.0..f64::from(s.width)).contains(&x) && (0.0..f64::from(s.height)).contains(&y));
            // The Color Sampler tool places no point off the canvas and says nothing.
            if inside && let Err(e) = app.run("view.colorSamplers.add", json!({"x": x, "y": y})) {
                // Only the limit is a plain report; any other refusal (a failed Pen draft left in
                // another document) stays an error, also when the document is full.
                let limit = e == photocraft_engine::sampler_cmds::limit_message();
                app.ui.status = e;
                app.ui.status_error = !limit;
            }
            true
        })
    }
}

/// An Eyedropper Shift+click at document point (`x`, `y`) (#11748): adds a colour sampler on the
/// clicked pixel, as the Color Sampler tool places one, and leaves the foreground alone. With Alt
/// on an existing sampler it deletes that one instead. At the 10-sampler limit the Color Sampler
/// tool's alert opens and nothing is added; off the canvas nothing happens.
fn shift_click(app: &mut PhotocraftApp, x: f64, y: f64, alt: bool) {
    if alt && let Some(index) = crate::analysis::sampler_at(app, [x, y]) {
        if let Err(e) = app.run("view.colorSamplers.delete", json!({"index": index})) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        return;
    }
    let Some((size, full)) = app.session.active().map(|d| (d.doc.size, d.color_samplers.len() >= photocraft_engine::sampler_cmds::MAX_SAMPLERS)) else {
        return;
    };
    if !((0.0..f64::from(size.width)).contains(&x) && (0.0..f64::from(size.height)).contains(&y)) {
        return;
    }
    if full {
        crate::analysis::canvas::open_max_samplers_alert(app);
    } else if let Err(e) = app.run("view.colorSamplers.add", json!({"x": x, "y": y})) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// Whether a sample at document point `at` outside the image area takes the window's colour (#11755): off the image
/// only, and not for a pick from a targeted layer mask nor a drag off an inactive document's image (#17719), which
/// both keep picking nothing, as the sample function does inside the image area.
fn measures_window(app: &PhotocraftApp, at: [f64; 2], source: SampleSource) -> bool {
    sampling::off_image(app, at) && !sampling::has_inactive_source(app) && !sampling::samples_mask(app, source)
}

/// The colour of `frame` (the window's pixels at `pixels_per_point`) under the window point `at`.
fn frame_pixel(frame: &egui::ColorImage, pixels_per_point: f32, at: egui::Pos2) -> Option<Srgba> {
    let [w, h] = frame.size;
    let (x, y) = (at.x * pixels_per_point, at.y * pixels_per_point);
    if !(x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32) {
        return None;
    }
    let c = frame.pixels.get(y as usize * w + x as usize)?;
    Some(Srgba::rgb(f32::from(c.r()) / 255.0, f32::from(c.g()) / 255.0, f32::from(c.b()) / 255.0))
}

/// Whether the pointer is on a colour sampler, by the Color Sampler tool's hit test.
fn over_sampler(scope: &ToolScope<'_>, cx: &ToolContext<'_>) -> bool {
    let (Some(space), Some(pointer)) = (cx.space(), cx.pointer.as_ref()) else { return false };
    let p = space.view.to_doc(pointer.pos);
    scope.with_app(|app| crate::analysis::sampler_at(app, [p.x, p.y]).is_some())
}

impl CanvasTool for PcEyedropper<'_> {
    fn press(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> ToolAction {
        self.state.sampler_added = false;
        self.state.sampler_drag = None;
        self.state.ring = None;
        self.state.end_frame();
        self.state.carrying = false;
        self.state.carry_from = None;
        // Ctrl on a colour sampler carries it; off one the Move stand-in takes the press (#11749).
        if self.sampler_press(pointer.mods) {
            let Some(samplers) = self.samplers.as_mut().filter(|s| s.hit(cx, pointer.pos).is_some()) else {
                return ToolAction::Ignored;
            };
            let action = samplers.press(pointer, cx);
            self.state.carrying = action == ToolAction::Claimed;
            self.state.carry_from = self.state.carrying.then_some(pointer.pos);
            return action;
        }
        if self.shift_edits_samplers() && pointer.mods.shift {
            self.shift_press(pointer, cx);
            self.state.sampler_added = true;
            return ToolAction::Claimed;
        }
        if self.shift_adds_samplers() && pointer.mods.shift && self.add_sampler(pointer, cx) {
            self.state.sampler_added = true;
            return ToolAction::Claimed;
        }
        let _ = self.arm_pasteboard(pointer, cx);
        let action = self.inner.press(pointer, cx);
        self.keep_ring();
        self.apply();
        action
    }

    fn drag(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        if self.state.carrying {
            if self.state.carry_from != Some(pointer.pos) {
                self.state.carry_from = None;
            }
            if let Some(samplers) = self.samplers.as_mut() {
                samplers.drag(pointer, cx);
            }
            return;
        }
        if let Some(drag) = self.state.sampler_drag.as_mut() {
            if let Some(space) = cx.space() {
                let p = space.view.to_doc(pointer.pos);
                drag.to = [p.x, p.y];
            }
            return;
        }
        // The moves of a press that added a sampler sample nothing, Shift held or not; Shift
        // pressed in the middle of a sampling drag keeps the Eyedropper sampling. While Shift+Alt
        // stay held, the painting tools' stand-in samples nothing either.
        if self.state.sampler_added || (self.shift_adds_samplers() && pointer.mods.shift) {
            return;
        }
        let window = self.arm_pasteboard(pointer, cx);
        self.native.set(None);
        // The sample function decides whether it is taken: the drag scrolls a step first, which can move the pointer
        // off the image.
        let shown = if window { self.window_pixel(pointer, cx) } else { None };
        self.window_color.set(shown);
        self.inner.drag(pointer, cx);
        self.window_color.set(None);
        self.keep_ring();
        self.apply();
    }

    /// A release past the edge of the image area scrolls a last step and samples there; off the image outside the
    /// image area the window's colour at the release point wins (#11755).
    fn release(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        if std::mem::take(&mut self.state.carrying) {
            // A click moves nothing: the Color Sampler tool's pass would move the point to a pixel next to it.
            let clicked = self.state.carry_from.take().is_some();
            if let Some(samplers) = self.samplers.as_mut() {
                if clicked {
                    samplers.cancel(CancelReason::Unchanged, cx);
                } else {
                    samplers.release(pointer, cx);
                }
            }
            return;
        }
        self.finish_sampler_drag(pointer, cx);
        if !std::mem::take(&mut self.state.sampler_added) {
            let window = self.arm_pasteboard(pointer, cx);
            self.native.set(None);
            self.inner.release(pointer, cx);
            self.apply();
            if window && let Some(c) = self.sample_window(pointer, cx) {
                self.set_color(c, false, None);
            }
        }
        self.keep_ring();
        self.state.end_frame();
    }

    fn cancel(&mut self, reason: CancelReason, cx: &mut ToolContext<'_>) {
        if std::mem::take(&mut self.state.carrying)
            && let Some(samplers) = self.samplers.as_mut()
        {
            samplers.cancel(reason, cx);
        }
        self.state.end_frame();
        self.state.carry_from = None;
        self.state.sampler_added = false;
        self.state.sampler_drag = None;
        self.inner.cancel(reason, cx);
        self.keep_ring();
    }

    fn paint(&self, draw: &Draw<'_>, cx: &ToolContext<'_>) {
        self.inner.paint(draw, cx);
    }

    fn cursor(&self, cx: &ToolContext<'_>) -> Cursor {
        // Carrying a colour sampler, or Ctrl over one: the Color Sampler tool's arrow with the target (#11749).
        if let Some(samplers) = &self.samplers
            && (self.state.carrying || (self.sampler_press(cx.mods) && self.sampler_under(cx).is_some()))
        {
            return samplers.cursor(cx);
        }
        if self.precise_target && cx.precise() {
            return super::cursor_policy::sample_target();
        }
        // With Shift held a click places a colour sampler, so the cursor is the Color Sampler
        // tool's eyedropper with the target (#11748).
        if self.shift_edits_samplers() && cx.mods.shift && !cx.precise() {
            return PaintedCursor::tool(IconId::new("sampler"), egui::Vec2::from(SAMPLER_HOTSPOT), None).into();
        }
        // Shift+Alt over a sampler: a click deletes it, so the Color Sampler tool's scissors (#17570).
        if self.shift_adds_samplers() && cx.mods.shift && cx.mods.alt && over_sampler(self.scope, cx) {
            return super::cursor_policy::sampler_delete();
        }
        self.inner.cursor(cx)
    }

    fn takes(&self, button: PointerButton, mods: Mods) -> bool {
        // ⌘ is the Move stand-in's, here as with the painting tools, but for the Eyedropper tool's plain ⌘ press,
        // which carries a colour sampler it lands on and hands any other to the stand-in (`Ignored`, #11749).
        button == PointerButton::Primary && (self.stand_in || !mods.cmd || self.sampler_press(mods))
    }

    /// Off a colour sampler a ⌘ press is the Move stand-in's, so hover and cursor are too (#11749).
    fn lends(&self, cx: &ToolContext<'_>) -> bool {
        self.sampler_press(cx.mods) && self.sampler_under(cx).is_none()
    }

    fn autoscrolls(&self) -> bool {
        !self.state.carrying && self.inner.autoscrolls()
    }

    /// Each pointer move is a drag call: past the edge of the image area each one scrolls a step (#17713).
    fn takes_every_move(&self) -> bool {
        self.inner.takes_every_move()
    }

    fn command_form(&self) -> ToolPath {
        self.inner.command_form()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../brush_shift_alt_sampler_tests.rs"]
mod brush_shift_alt_sampler_tests;

#[cfg(test)]
#[path = "../eyedropper_outside_document_tests.rs"]
mod eyedropper_outside_document_tests;

#[cfg(test)]
#[path = "../brush_shift_alt_delete_sampler_tests.rs"]
mod brush_shift_alt_delete_sampler_tests;
