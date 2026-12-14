//! The painting cursor of the brush tools, over the framework's `BrushCursor`.
//!
//! The app keeps one [`BrushTip`] for the brush (`PhotocraftApp::brush_tip`), rebuilt by [`sync_tip`] only when
//! a field the outline depends on changes, so the framework reuses its cursor image while the pointer moves.
//! The Pencil and the Eraser in Pencil or Block mode have no held tip: their pixel cell follows the pointer, so
//! [`cursor`] builds it per call.
//!
//! The ring is black over a light backdrop and white over a dark one ([`ring_tone`]), read from the displayed
//! composite around the pointer.

use craft::behavior::kurbo::Rect;
use craft::behavior::{Cursor, CursorIcon, OutlineWeight, PaintedCursor, PointerSample, RingTone};
use craft::keymap::Mods;
use craft::ui::canvas::ToolContext;
use craft::ui::canvas_controls::brush::{BrushCursor, BrushCursorOptions, BrushTip, BrushTipOutline, PaintingCursor, TipPose, TipRings};
use photocraft_engine::display_color::CanvasDisplay;
use photocraft_engine::prefs::{BrushTipOutlineWeight, PaintingCursor as PaintingPref};
use photocraft_paint::brush::{BrushSettings, Control, TipShape};
use photocraft_paint::dynamics::{StepInput, apply_pose, control_angle};

use crate::PhotocraftApp;
use crate::state::Tool;

/// The brush fields a tip's outline depends on. The size is part of it only for a plain round tip, whose radii
/// scale with it; a traced outline is in radius units.
#[derive(Clone, PartialEq)]
pub(crate) struct TipKey {
    tip: TipShape,
    angle: f32,
    roundness: f32,
    hardness: f32,
    flip_x: bool,
    flip_y: bool,
    /// The size of a plain round tip, 0 for a traced one.
    size: f32,
}

impl TipKey {
    fn of(b: &BrushSettings) -> Self {
        Self {
            tip: (*b.tip).clone(),
            angle: b.angle,
            roundness: b.roundness,
            hardness: b.hardness,
            flip_x: b.flip_x,
            flip_y: b.flip_y,
            size: if is_plain(b) { b.size } else { 0.0 },
        }
    }
}

/// A round tip with no angle or flattening: the circle says it all.
fn is_plain(b: &BrushSettings) -> bool {
    matches!(*b.tip, TipShape::Round) && b.angle == 0.0 && b.roundness >= 1.0
}

/// The size and kind of the aliased cursor tip the `tool` has: the Pencil's, the Eraser's in Pencil mode, and the
/// Eraser's square Block (`true`), which takes the block size.
fn aliased(app: &PhotocraftApp, tool: Tool) -> Option<(f32, bool)> {
    if crate::eraser_ui::block_mode(app, tool) {
        return Some((crate::eraser_ui::block_size(app), true));
    }
    (tool == Tool::Pencil || crate::eraser_ui::pencil_mode(app, tool)).then_some((app.session.tools.brush.size, false))
}

/// Builds the held tip for the active brush when its outline changed; a size change alone only updates the
/// diameter. Runs once per pass before the tool host, so [`cursor`] only reads.
pub(crate) fn sync_tip(app: &mut PhotocraftApp) {
    if aliased(app, app.ui.tool).is_some() {
        return;
    }
    let brush = &app.session.tools.brush;
    let key = TipKey::of(brush);
    let size = f64::from(brush.size);
    if let Some((held, tip)) = &mut app.brush_tip
        && *held == key
    {
        tip.diameter = size;
        return;
    }
    let tip = build(brush);
    app.brush_tip = Some((key, tip));
}

/// The tip of `brush`: two circles for a plain round tip, else the engine's traced outlines.
fn build(brush: &BrushSettings) -> BrushTip {
    let size = f64::from(brush.size);
    if !is_plain(brush)
        && let (Some(normal), Some(full)) = (photocraft_paint::outline::tip_outline(brush, false), photocraft_paint::outline::tip_outline(brush, true))
    {
        return BrushTip::new(size, BrushTipOutline::traced(TipRings::new(normal), TipRings::new(full)));
    }
    // The reference application's rings for a round tip of radius r and hardness h, fitted to its measured widths
    // (#16831): Normal at r (0.68 + 0.30 h), a little inside the nominal edge; Full Size at r (1 + 0.5 (1 - h)),
    // out to most of the soft falloff. Full Size may cut through the dab's faint outer tail. Normal is not clamped: a tip
    // under 3 points across shows at its own size inside the framework's small-tip arms (#13602).
    let radius = size / 2.0;
    let hardness = f64::from(brush.hardness).clamp(0.0, 1.0);
    let normal = radius * (0.68 + 0.30 * hardness);
    let full = (radius * (1.0 + 0.5 * (1.0 - hardness))).max(normal);
    BrushTip::new(size, BrushTipOutline::round(normal, full))
}

/// The tip's axes for the pen's pose, in document space before the view: the brush angle from the shape dynamics
/// (pen tilt or barrel rotation), plus the barrel rotation and the tilt's shortening under Brush Projection. Upright
/// without shape dynamics or a pen.
pub(crate) fn pose(brush: &BrushSettings, pen: Option<PointerSample>) -> TipPose {
    let sd = &brush.shape_dynamics;
    let Some(pen) = pen.filter(|_| sd.enabled) else { return TipPose::upright() };
    let pen = pen.sanitized();
    let point = apply_pose(
        brush,
        photocraft_paint::StrokePoint {
            pressure: pen.pressure.clamp(0.0, 1.0),
            tilt_x: pen.tilt[0].to_degrees(),
            tilt_y: pen.tilt[1].to_degrees(),
            rotation: pen.rotation.to_degrees(),
            ..Default::default()
        },
    );
    let step = StepInput { point, direction: 0.0, initial_direction: 0.0, step: 0 };
    let mut angle = match sd.angle.control {
        Control::PenTilt | Control::Rotation => control_angle(sd.angle.control, sd.angle.fade_steps, &step),
        _ => 0.0,
    };
    if sd.brush_projection {
        angle += point.rotation;
    }
    TipPose::pen(f64::from(angle), sd.brush_projection.then_some([point.tilt_x, point.tilt_y]))
}

/// Preferences › Cursors › Painting Cursors as the framework names it.
fn painting_cursor(pref: PaintingPref) -> PaintingCursor {
    match pref {
        PaintingPref::Standard => PaintingCursor::Standard,
        PaintingPref::Precise => PaintingCursor::Precise,
        PaintingPref::NormalTip => PaintingCursor::NormalBrushTip,
        PaintingPref::FullSizeTip => PaintingCursor::FullSizeBrushTip,
    }
}

/// The brightness (Rec.601 luma of the sRGB values, 0 to 1) at and above which the ring is black: the reference
/// application shows grey 102 white, grey 103 and green 0,174,0 (luma 102.1) black.
const DARK_RING_LUMA: f32 = 102.1 / 255.0;
/// The ring reads a square of this many screen pixels on each side of the hotspot's pixel, at 100 % and below in
/// document pixels: a 10 px light square centred under the pointer on black is too small to turn the ring black, a
/// 60 px one is not.
const BACKDROP_REACH: f32 = 32.0;
/// How soon a pass looks again for the answer of a read still running, in seconds. The canvas is a memoized view: a
/// repaint the worker thread asks for replays its last run, so the run that takes the answer is asked for from inside
/// the canvas while a read runs.
const READ_POLL_SECONDS: f64 = 0.03;

/// What the last [`ring_tone`] read: the document, its revision, the hotspot's pixel, the reach in document pixels and
/// the luma transparency shows.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct BackdropKey {
    doc: u64,
    revision: u64,
    pixel: [i64; 2],
    reach: i32,
    clear: u32,
    display: u64,
}

/// What [`ring_tone`] keeps between passes: the last answer with the key it was read for, and the read still
/// running on a worker thread (at most one).
#[derive(Default)]
pub(crate) struct RingBackdrop {
    seen: Option<(BackdropKey, RingTone)>,
    pending: Option<(BackdropKey, std::sync::Arc<std::sync::Mutex<Option<RingTone>>>)>,
    /// Tests read on the calling thread unless they set this: a cursor compared between passes then does not depend on
    /// when the worker finishes.
    #[cfg(test)]
    pub(crate) on_worker: bool,
}

impl RingBackdrop {
    /// Whether a read is still running on the worker thread.
    #[cfg(test)]
    pub(crate) fn is_reading(&self) -> bool {
        self.pending.as_ref().is_some_and(|(_, result)| result.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_none())
    }

    /// Whether a read was started that the ring has not taken yet, finished or not.
    #[cfg(test)]
    pub(crate) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }
}

/// Rec.601 luma of straight sRGB `rgb`.
fn luma([r, g, b]: [f32; 3]) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// The ring's look for the `side` by `side` pixel square at `shown` of `doc`: black when more than half of its
/// pixels are light. Composites the square, which on a layer with effects can take seconds (their maps are built over
/// the whole layer), so it never runs on the UI thread.
fn read_tone(doc: &photocraft_doc::Document, shown: photocraft_geom::Rect, side: i64, clear: f32, display: Option<&CanvasDisplay>) -> RingTone {
    let light = if shown.is_empty() {
        0
    } else {
        let composite = photocraft_compose::render(doc, shown);
        let is_light = |[r, g, b, a]: [f32; 4]| {
            let alpha = a.clamp(0.0, 1.0);
            luma([r, g, b]) * alpha + clear * (1.0 - alpha) >= DARK_RING_LUMA
        };
        if let Some(display) = display.filter(|d| !d.is_identity()) {
            let shown = display.to_rgba8(&composite);
            shown.pixels.as_chunks::<4>().0.iter().filter(|&&rgba| is_light(rgba.map(|v| f32::from(v) / 255.0))).count()
        } else {
            composite.px.iter().filter(|&&rgba| is_light(rgba)).count()
        }
    };
    if (light as i64) * 2 > side * side { RingTone::Dark } else { RingTone::Light }
}

/// The ring's look at the pointer: black ([`RingTone::Dark`]) when at least half of the square around the hotspot's
/// pixel is at or above [`DARK_RING_LUMA`] in the displayed composite, white ([`RingTone::Light`]) otherwise. Pixels
/// off the canvas count as the dark pasteboard; transparency counts as the checkerboard it shows. A stroke in progress
/// (`stroking`: the tool's own stroke state, which is out of the app while the tool runs) keeps the look it started
/// with. The answer is kept until the pointer reaches another pixel or the document changes,
/// so a move within one pixel composites nothing. The composite runs on a worker thread (a layer with effects can
/// take seconds to build its maps after each stroke): until it arrives the ring keeps the look it had, and the canvas
/// runs again every [`READ_POLL_SECONDS`] to take it.
pub(crate) fn ring_tone(app: &mut PhotocraftApp, cx: &ToolContext<'_>, stroking: bool) -> RingTone {
    // A finished read is taken first, whichever pixel it was for: it is the newest answer there is.
    let done = app
        .ring_backdrop
        .pending
        .as_ref()
        .and_then(|(asked, result)| result.lock().unwrap_or_else(std::sync::PoisonError::into_inner).map(|tone| (*asked, tone)));
    if let Some(done) = done {
        app.ring_backdrop.seen = Some(done);
        app.ring_backdrop.pending = None;
    }
    let held = app.ring_backdrop.seen.map_or(RingTone::Light, |(_, tone)| tone);
    if stroking || crate::canvas::paint_tool::stroking(app).is_some() {
        return held;
    }
    let (Some(space), Some(pointer), Some(st)) = (cx.space(), cx.pointer.as_ref(), app.session.active()) else { return RingTone::Light };
    let at = space.view.to_doc(pointer.pos);
    if !(at.x.is_finite() && at.y.is_finite()) {
        return RingTone::Light;
    }
    let zoom = app.current_zoom();
    let reach = if zoom.is_finite() && zoom > 1.0 { (BACKDROP_REACH / zoom).ceil() } else { BACKDROP_REACH } as i32;
    // The checkerboard's two colours average to what a transparent pixel shows; no checkerboard shows white.
    let transparency = &app.session.prefs().transparency_and_gamut;
    let clear = if transparency.square().is_some() {
        let [a, b] = transparency.colors().map(|c| luma(c.map(|v| f32::from(v) / 255.0)));
        (a + b) / 2.0
    } else {
        1.0
    };
    // Saturating float-to-int casts: a point far off the canvas still names a pixel, which then reads only pasteboard.
    let pixel = [at.x.floor() as i64, at.y.floor() as i64];
    let output = crate::monitor_status::view_display(app, app.ctx());
    let (display, display_key) = crate::canvas::canvas_display(app, &st.doc, output);
    let key = BackdropKey { doc: st.doc.id.0, revision: st.revision, pixel, reach, clear: clear.to_bits(), display: display_key };
    if let Some((seen, tone)) = app.ring_backdrop.seen
        && seen == key
    {
        return tone;
    }
    // One read at a time: the look stays as it was until the running one arrives.
    if app.ring_backdrop.pending.is_some() {
        craft::ui::runtime::frame::request_repaint_after(app.ctx(), READ_POLL_SECONDS);
        return held;
    }
    let side = i64::from(reach) * 2 + 1;
    let clamp = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let area = photocraft_geom::Rect::new(
        clamp(pixel[0].saturating_sub(i64::from(reach))),
        clamp(pixel[1].saturating_sub(i64::from(reach))),
        clamp(pixel[0].saturating_add(i64::from(reach) + 1)),
        clamp(pixel[1].saturating_add(i64::from(reach) + 1)),
    );
    let shown = area.intersect(&st.doc.bounds());
    #[cfg(test)]
    if !app.ring_backdrop.on_worker {
        let tone = read_tone(&st.doc, shown, side, clear, display.as_deref());
        app.ring_backdrop.seen = Some((key, tone));
        return tone;
    }
    let doc = st.doc.clone();
    let result = std::sync::Arc::new(std::sync::Mutex::new(None));
    let shared = result.clone();
    let worker_display = display.clone();
    let started = std::thread::Builder::new().name("brush-ring-backdrop".into()).spawn(move || {
        let read = || read_tone(&doc, shown, side, clear, worker_display.as_deref());
        let tone = std::panic::catch_unwind(std::panic::AssertUnwindSafe(read)).unwrap_or(RingTone::Light);
        *shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tone);
    });
    if started.is_err() {
        // No thread to read on (the web build): read here.
        let tone = read_tone(&st.doc, shown, side, clear, display.as_deref());
        app.ring_backdrop.seen = Some((key, tone));
        return tone;
    }
    app.ring_backdrop.pending = Some((key, result));
    craft::ui::runtime::frame::request_repaint_after(app.ctx(), READ_POLL_SECONDS);
    held
}

/// Preferences › Cursors › Brush Tip Outline as the framework names it.
fn outline_weight(pref: BrushTipOutlineWeight) -> OutlineWeight {
    match pref {
        BrushTipOutlineWeight::Thin => OutlineWeight::Thin,
        BrushTipOutlineWeight::Normal => OutlineWeight::Normal,
        BrushTipOutlineWeight::Bold => OutlineWeight::Bold,
        BrushTipOutlineWeight::ExtraBold => OutlineWeight::ExtraBold,
    }
}

/// The cursor of the active painting tool over the canvas. Reads the tip [`sync_tip`] built; with no view or no
/// tip it is the system arrow. The ring takes the [`ring_tone`] of the backdrop, held while `painting`.
pub(crate) fn cursor(app: &mut PhotocraftApp, cx: &ToolContext<'_>, painting: bool) -> Cursor {
    let arrow = Cursor::System(CursorIcon::Default);
    let Some(space) = cx.space() else { return arrow };
    let tool = app.ui.tool;
    // "Choose an object" on the Adjustment Brush: the pointer is Object Selection's, the crosshair
    // with the small dotted square at its lower right, instead of the brush tip (#17619).
    if tool == Tool::AdjustmentBrush && app.ui.tool_options.adjustment_brush_choose_object {
        return crate::canvas::cursor_policy::object_selection_cursor(None, cx.precise());
    }
    let prefs = &app.session.prefs().cursors;
    let options = BrushCursorOptions::new(painting_cursor(prefs.painting))
        .show_only_crosshair_while_painting(prefs.show_only_crosshair_while_painting)
        .outline_weight(outline_weight(prefs.brush_tip_outline))
        .caps_lock_precise(true);
    let option = cx.mods.alt || app.ui.shell.latched.alt;
    let resize = super::brush_resize::PaintResize::chord(tool, craft::behavior::PointerButton::Primary, cx.mods);
    if crate::canvas::cursor_policy::source_target(tool, option, resize, prefs.painting, cx.caps_lock) {
        return crate::canvas::cursor_policy::sample_target();
    }
    if painting && prefs.no_cursor_while_painting && !prefs.show_only_crosshair_while_painting && !cx.caps_lock {
        return Cursor::Painted(PaintedCursor::Hidden);
    }
    let centre = crate::canvas::cursor_policy::brush_tip_centre(tool, option, prefs.show_crosshair_in_brush_tip);
    // The framework's Standard cursor is the tool's icon.
    let icon = crate::icons::tool_icon(tool);
    if let Some((size, block)) = aliased(app, tool) {
        // The whole-pixel cell the dab fills at the pointer; without a pointer there is nothing to outline.
        let Some(pointer) = cx.pointer.as_ref() else { return arrow };
        let at = space.view.to_doc(pointer.pos);
        // The Block's square is the one it erases around the pointer (#17667).
        let square = if block { photocraft_engine::paint::block_square } else { photocraft_engine::paint::grid_square };
        let [x0, y0, x1, y1] = square(at.x, at.y, size);

        let round = !block && crate::canvas::cursor_policy::pencil_tip_is_round(size);
        let tip = BrushTip::new(f64::from(size), BrushTipOutline::pixels(Rect::new(x0, y0, x1, y1), round));
        // The Eraser's Block square stays as it is with Caps Lock on; Brush and Pencil mode and the Pencil keep
        // the precise crosshair (#17697). Under Precise, Caps Lock would swap to the Normal Brush Tip; the Pencil and
        // the Eraser's Pencil mode keep Precise's crosshair.
        let options = if block || prefs.painting == PaintingPref::Precise { options.caps_lock_precise(false) } else { options };
        // A cell small enough for the framework's small tip draws it in the backdrop's tone, like the round ring.
        let tone = ring_tone(app, cx, painting);
        let brush = BrushCursor::new(&tip).centre(centre).painting(painting).icon(icon).tone(tone);
        let cursor = brush.cursor(cx, &options, &space.view);
        // The framework hides the pointer for a cell as wide as the crosshair and leaves the cell to the tool: the
        // canvas shows it after the tools run (`brush_feedback::show_tip_cell`).
        if cursor == Cursor::Painted(PaintedCursor::Hidden) {
            let cell = Rect::new(x0, y0, x1, y1);
            let square_pixels = (space.view.aspect - 1.0).abs() <= f64::EPSILON;
            let boxed = space.view.axis_aligned() && (!round || square_pixels);
            app.tip_cell = Some(crate::tools::brush_feedback::TipCellOutline { cell, round, boxed });
        }
        return cursor;
    }
    if app.brush_tip.is_none() {
        return arrow;
    }
    let tone = ring_tone(app, cx, painting);
    let Some((_, tip)) = &app.brush_tip else { return arrow };
    let brush = &app.session.tools.brush;
    let cursor = BrushCursor::new(tip).pose(pose(brush, cx.pointer.as_ref().map(|p| p.sample))).centre(centre).painting(painting).icon(icon).tone(tone).cursor(
        cx,
        &options,
        &space.view,
    );
    // Quick Selection's "−" goes on its ring only: the icon and crosshair the other Painting Cursors settings, Caps
    // Lock or a small tip give were not measured and stay as they are.
    let held = Mods { alt: option, shift: cx.mods.shift || app.ui.shell.latched.shift, ..cx.mods };
    match (cursor, crate::canvas::cursor_policy::quick_selection_badge(app, held)) {
        (Cursor::Painted(ring), Some(badge)) => Cursor::Painted(ring.marked(centre, Some(badge))),
        (cursor, _) => cursor,
    }
}

#[cfg(test)]
#[path = "brush_ring_backdrop_tests.rs"]
mod brush_ring_backdrop_tests;
#[cfg(test)]
#[path = "../canvas/eraser_block_caps_lock_cursor_tests.rs"]
mod eraser_block_caps_lock_cursor_tests;

#[cfg(test)]
#[path = "../canvas/brush_tip_outline_tests.rs"]
mod brush_tip_outline_tests;

#[cfg(test)]
#[path = "../canvas/pencil_tip_cell_tests.rs"]
mod pencil_tip_cell_tests;

#[cfg(test)]
#[path = "../canvas/no_cursor_while_painting_tests.rs"]
mod no_cursor_while_painting_tests;

#[cfg(test)]
#[path = "brush_cursor_soft_size_tests.rs"]
mod brush_cursor_soft_size_tests;
