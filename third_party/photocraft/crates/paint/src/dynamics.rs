//! From input points to dabs: smoothing, brush pose, path walking (spacing, airbrush build-up) and
//! the per-dab dynamics (shape, scattering, transfer, colour, texture depth).
//!
//! Everything is incremental (feed points in any chunking, get the same dabs) and deterministic:
//! jitter comes from [`crate::rng`] keyed by the stroke seed and the step/dab index.

use photocraft_geom::Point;

use crate::brush::{BrushSettings, Control, Dynamic, Smoothing};
use crate::rng::{rand_signed, rand01, stream};
use crate::{Dab, StrokePoint};

/// Maximum pulled-string length at 100 % smoothing, in screen pixels: 150 px at 50 %, as measured
/// in the reference application (#11888).
pub const MAX_STRING_PX: f64 = 300.0;
/// Stroke time over which exponential smoothing moves its fraction of the way to the pointer.
pub const SMOOTHING_STEP_MS: f64 = 16.0;
/// Exponential smoothing's time constant at 100 % smoothing, in ms, and the power of the amount
/// it scales by: `tau = SMOOTHING_TAU_MS · amount^SMOOTHING_TAU_EXP`. Fitted to the reference
/// application's lag (#11888): a 200 px drag in 40 moves 10 ms apart ends 19 px short at 10 %
/// (tau 43 ms) and 78 px short at 50 % (tau 173 ms).
pub const SMOOTHING_TAU_MS: f64 = 314.0;
pub const SMOOTHING_TAU_EXP: f64 = 0.864;

/// The short calibration ends at 200 px. Blend into the long-stroke response after that.
const LONG_RUN_START: f64 = 200.0;
const LONG_RUN_END: f64 = 280.0;
/// A turn of about 10 degrees starts a new straight run, retaining the existing wobble damping.
const STRAIGHT_RUN_COS: f64 = 0.985;

fn smooth_ramp(value: f64, low: f64, high: f64) -> f64 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn smoothing_tau(amount: f64) -> f64 {
    SMOOTHING_TAU_MS * amount.clamp(0.0, 1.0).powf(SMOOTHING_TAU_EXP)
}

/// The fraction of the way to the pointer exponential smoothing moves in one
/// [`SMOOTHING_STEP_MS`] at `amount`, clamped to 0..1. At 0 (or NaN) it is 1.0: no smoothing.
pub fn smoothing_pull(amount: f64) -> f64 {
    let tau = smoothing_tau(amount);
    if tau > 0.0 { 1.0 - (-SMOOTHING_STEP_MS / tau).exp() } else { 1.0 }
}

/// With Spacing unchecked, one dab per this many milliseconds of stroke time, so faster strokes
/// space their dabs further apart (Photoshop: "the speed of the cursor determines the spacing").
pub const SPEED_SPACING_MS: f64 = 8.0;

/// Longest pixel-grid segment (in pixels) before falling back to distance spacing.
const MAX_GRID_STEPS: f64 = 1e7;
/// Widest gap (in pixels) [`PathWalker::bridge`] fills between two pixel-grid segments.
const MAX_BRIDGE: f64 = 4.0;

/// Densest speed spacing, in pixels between dabs (a slow, long stroke never floods the buffer).
const MIN_SPEED_STEP: f64 = 0.5;
/// Maximum airbrush catch-up dabs for one input segment.
const MAX_AIRBRUSH_DABS_PER_SEGMENT: usize = 512;
/// Most steps one distance-spaced segment emits: two far-apart points at a quarter-pixel spacing
/// would otherwise be billions of steps, all buffered before the first is drawn.
const MAX_DISTANCE_STEPS_PER_SEGMENT: usize = 1 << 20;
/// Most steps one stroke emits in total, over all its segments and spacing modes; later ones are
/// dropped (a real stroke is orders of magnitude shorter).
const MAX_STEPS_PER_STROKE: u64 = 1 << 21;

/// The dab centre of the pixel-grid cell holding `v` (see [`PathWalker::pixel_grid`]): the
/// pixel's centre for `offset` 0.5, the nearest pixel corner for 0. A value within rounding
/// noise of a cell boundary counts as on it, so snapping and line stepping agree.
pub(crate) fn grid_cell(v: f64, offset: f64) -> f64 {
    let w = v - offset + 0.5;
    let w = if (w - w.round()).abs() < 1e-7 { w.round() } else { w };
    w.floor() + offset
}

#[inline]
fn lerp_pt(a: &StrokePoint, b: &StrokePoint, f: f64) -> StrokePoint {
    let ff = f as f32;
    StrokePoint {
        x: a.x + (b.x - a.x) * f,
        y: a.y + (b.y - a.y) * f,
        pressure: a.pressure + (b.pressure - a.pressure) * ff,
        pressure_present: if f <= 0.0 {
            a.pressure_present
        } else if f >= 1.0 {
            b.pressure_present
        } else {
            a.pressure_present || b.pressure_present
        },
        tilt_x: a.tilt_x + (b.tilt_x - a.tilt_x) * ff,
        tilt_y: a.tilt_y + (b.tilt_y - a.tilt_y) * ff,
        rotation: a.rotation + (b.rotation - a.rotation) * ff,
        wheel: a.wheel + (b.wheel - a.wheel) * ff,
        time: a.time + (b.time - a.time) * f,
    }
}

// ---------------------------------------------------------------------------
// Smoothing
// ---------------------------------------------------------------------------

/// The smoothed brush moved `f` of the way from `brush` towards the pointer `p`. Its pose
/// (pressure, tilt, rotation, wheel) moves with it, so the lagging brush paints with the pose the
/// pen had along the way, not the pointer's newest one. Taking the pointer's pressure made a fast
/// stroke's lift thin the brush while it still trailed far behind, and the end catch-up a hairline
/// (#5713). Time is the pointer's.
fn pull(brush: &StrokePoint, p: &StrokePoint, f: f64) -> StrokePoint {
    let ff = f as f32;
    // Barrel rotation takes the shorter way round.
    let dr = (p.rotation - brush.rotation + 540.0).rem_euclid(360.0) - 180.0;
    StrokePoint {
        x: brush.x + (p.x - brush.x) * f,
        y: brush.y + (p.y - brush.y) * f,
        pressure: brush.pressure + (p.pressure - brush.pressure) * ff,
        pressure_present: brush.pressure_present || p.pressure_present,
        tilt_x: brush.tilt_x + (p.tilt_x - brush.tilt_x) * ff,
        tilt_y: brush.tilt_y + (p.tilt_y - brush.tilt_y) * ff,
        rotation: (brush.rotation + dr * ff).rem_euclid(360.0),
        wheel: brush.wheel + (p.wheel - brush.wheel) * ff,
        time: p.time,
    }
}

/// Does the brush's pose (pressure, tilt, rotation, wheel) differ from `p`'s by more than `eps`?
/// [`pull`] moves the pose with the position, so a pen that only changes pressure or tilt in place
/// leaves the brush behind too (#7747).
fn pose_differs(brush: &StrokePoint, p: &StrokePoint, eps: f32) -> bool {
    let dr = (p.rotation - brush.rotation + 540.0).rem_euclid(360.0) - 180.0;
    (p.pressure - brush.pressure).abs() > eps
        || (p.tilt_x - brush.tilt_x).abs() > eps
        || (p.tilt_y - brush.tilt_y).abs() > eps
        || dr.abs() > eps
        || (p.wheel - brush.wheel).abs() > eps
}

/// Incremental stroke smoothing: exponential (with optional time-based catch-up) or pulled string.
#[derive(Clone, Debug)]
pub struct Smoother {
    cfg: Smoothing,
    zoom: f64,
    pos: Option<StrokePoint>,
    last_input: Option<StrokePoint>,
    /// Has time passed between two input points? Then the stroke is timed, and a later point
    /// with no time since the last one moves the brush no further (not by the untimed pull).
    timed: bool,
    /// Length and direction of the current run of timed moves without a turn.
    straight_run: f64,
    run_direction: Option<[f64; 2]>,
}

impl Smoother {
    /// `zoom` is the view zoom (only used with `adjust_for_zoom`).
    pub fn new(cfg: &Smoothing, zoom: f32) -> Self {
        Self { cfg: cfg.clone(), zoom: f64::from(zoom.max(0.01)), pos: None, last_input: None, timed: false, straight_run: 0.0, run_direction: None }
    }

    fn active(&self) -> bool {
        self.cfg.enabled && self.cfg.amount > 0.0
    }

    /// Feed one input point; returns the brush positions to paint through.
    pub fn push(&mut self, p: StrokePoint, out: &mut Vec<StrokePoint>) {
        // A point without a position is dropped: kept, it would make every later smoothed position NaN.
        if !(p.x.is_finite() && p.y.is_finite()) {
            return;
        }
        let prev_input = self.last_input.replace(p);
        if !self.active() {
            out.push(p);
            return;
        }
        let Some(pos) = self.pos else {
            self.pos = Some(p);
            out.push(p);
            return;
        };
        let amount = f64::from(self.cfg.amount.clamp(0.0, 1.0));
        if self.cfg.pulled_string {
            let len = self.string_length();
            let (dx, dy) = (p.x - pos.x, p.y - pos.y);
            let d = (dx * dx + dy * dy).sqrt();
            if d > len {
                let k = (d - len) / d;
                let np = pull(&pos, &p, k);
                self.pos = Some(np);
                out.push(np);
            }
            return;
        }
        // Exponential: every SMOOTHING_STEP_MS of stroke time moves `a` of the way towards the
        // pointer, so the feel doesn't depend on how often the device reports. Input without
        // timestamps was never measured: it takes one step per point with the pull it always had.
        let dt = prev_input.map_or(0.0, |q| p.time - q.time);
        let still = prev_input.is_some_and(|q| q.x == p.x && q.y == p.y);
        if still && !self.cfg.catch_up {
            // Without Stroke Catch-Up the brush stops while the pointer pauses (Photoshop).
            return;
        }
        let has_time = dt > 0.0 && dt.is_finite();
        self.timed |= has_time;
        if self.timed && !has_time {
            // The brush stays put, but the skipped position is the next report's origin.
            // Remember a turn here even when the next timed move is parallel to the old run.
            if !still && let (Some(q), Some([x, y])) = (prev_input, self.run_direction) {
                let (dx, dy) = (p.x - q.x, p.y - q.y);
                let distance = dx.hypot(dy);
                if !distance.is_finite() || x * (dx / distance) + y * (dy / distance) < STRAIGHT_RUN_COS {
                    self.straight_run = 0.0;
                    self.run_direction = None;
                }
            }
            return;
        }
        let (iters, step) = if has_time {
            let steps = dt / SMOOTHING_STEP_MS;
            let iters = steps.ceil().clamp(1.0, 64.0);
            let a = self.timed_pull(amount, p, prev_input, dt);
            // Each of `iters` moves covers `steps / iters` steps' worth of pull.
            (iters as usize, 1.0 - (1.0 - a).powf(steps.min(64.0) / iters))
        } else {
            (1, 1.0 - amount.min(0.95))
        };
        let mut cur = pos;
        for _ in 0..iters {
            cur = pull(&cur, &p, step);
            out.push(cur);
        }
        self.pos = Some(cur);
    }

    /// Short moves and turns keep the calibrated response. Sustained straight travel uses the
    /// measured speed-dependent lag, and its stationary catch-up eases over about two seconds.
    fn timed_pull(&mut self, amount: f64, pointer: StrokePoint, previous: Option<StrokePoint>, dt: f64) -> f64 {
        let Some(previous) = previous else { return smoothing_pull(amount) };
        let (dx, dy) = (pointer.x - previous.x, pointer.y - previous.y);
        let distance = dx.hypot(dy);
        if !distance.is_finite() {
            self.straight_run = 0.0;
            self.run_direction = None;
            return smoothing_pull(amount);
        }
        if distance > 0.0 {
            let direction = [dx / distance, dy / distance];
            if self.run_direction.is_none_or(|[x, y]| x * direction[0] + y * direction[1] < STRAIGHT_RUN_COS) {
                self.straight_run = 0.0;
                self.run_direction = Some(direction);
            }
            self.straight_run = (self.straight_run + distance).min(LONG_RUN_END);
        }
        let blend = smooth_ramp(self.straight_run, LONG_RUN_START, LONG_RUN_END);
        if blend == 0.0 {
            return smoothing_pull(amount);
        }

        let base = smoothing_tau(amount);
        let tau = if distance == 0.0 {
            base * 4.4
        } else {
            // The measured gain peaks at medium speed, then eases at either end of the sweep.
            // The long-stroke response is already near its limit at 75% smoothing.
            let speed = distance / dt;
            let gain = 2.53 + 0.52 * smooth_ramp(speed, 0.1, 0.2) - 1.65 * smooth_ramp(speed, 0.25, 0.75);
            (smoothing_tau(amount.min(0.75)) * gain).max(base)
        };
        1.0 - (-SMOOTHING_STEP_MS / (base + blend * (tau - base))).exp()
    }

    /// Is Stroke Catch-Up still pulling the brush towards a pointer that has stopped? Then the
    /// stroke needs time to keep passing (repeats of the last point) while the pointer is held.
    pub fn lagging(&self) -> bool {
        match (self.active() && self.cfg.catch_up && !self.cfg.pulled_string, self.pos, self.last_input) {
            (true, Some(pos), Some(last)) => (pos.x - last.x).abs() + (pos.y - last.y).abs() > 0.01 || pose_differs(&pos, &last, 1e-3),
            _ => false,
        }
    }

    /// The string between the brush and the pointer: `(brush, pointer)` document positions while
    /// smoothing holds the brush back from the last input point, `None` when they coincide (or
    /// smoothing is off). The canvas draws it, as Photoshop does for Pulled String Mode.
    pub fn string(&self) -> Option<([f64; 2], [f64; 2])> {
        let (pos, last) = (self.pos?, self.last_input?);
        (self.active() && (pos.x != last.x || pos.y != last.y)).then_some(([pos.x, pos.y], [last.x, last.y]))
    }

    /// The length of Pulled String Mode's string, in document units: `amount × MAX_STRING_PX` screen pixels, over
    /// the view zoom with Adjust for Zoom.
    fn string_length(&self) -> f64 {
        let len = f64::from(self.cfg.amount.clamp(0.0, 1.0)) * MAX_STRING_PX;
        if self.cfg.adjust_for_zoom { len / self.zoom } else { len }
    }

    /// Pulled String Mode's string while the stroke runs: the brush end and the string length, in document units.
    /// The canvas rings the brush end with it from the press on, as the reference application does (#21276). `None`
    /// without Pulled String Mode, with smoothing off, or before the first point.
    pub fn pulled_string(&self) -> Option<([f64; 2], f64)> {
        let pos = self.pos.filter(|_| self.active() && self.cfg.pulled_string)?;
        Some(([pos.x, pos.y], self.string_length()))
    }

    /// End of stroke: with Catch-Up On Stroke End the brush finishes at the last pointer position
    /// and pose. Not in Pulled String Mode: the brush stays the string's length behind the pointer
    /// (measured, #11888).
    pub fn finish(&mut self, out: &mut Vec<StrokePoint>) {
        if !self.active() || !self.cfg.catch_up_on_end || self.cfg.pulled_string {
            return;
        }
        if let (Some(pos), Some(last)) = (self.pos, self.last_input)
            && (pos.x != last.x || pos.y != last.y || pose_differs(&pos, &last, 0.0))
        {
            self.pos = Some(last);
            out.push(last);
        }
    }
}

/// Smooth a whole point list with the brush's smoothing settings.
pub fn smooth_points(cfg: &Smoothing, zoom: f32, pts: &[StrokePoint]) -> Vec<StrokePoint> {
    let mut s = Smoother::new(cfg, zoom);
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        s.push(*p, &mut out);
    }
    s.finish(&mut out);
    out
}

// ---------------------------------------------------------------------------
// Path walking
// ---------------------------------------------------------------------------

/// One spacing (or airbrush time) step along the path.
#[derive(Clone, Copy, Debug)]
pub struct StepInput {
    pub point: StrokePoint,
    /// Visual (counter-clockwise, y-up) direction of travel in radians.
    pub direction: f32,
    pub initial_direction: f32,
    /// Sequential step number (0 = first).
    pub step: u64,
}

/// Walks a polyline and emits steps every `step_len(point)` pixels, plus airbrush steps in time.
#[derive(Clone, Debug)]
pub struct PathWalker {
    last: Option<StrokePoint>,
    /// Path distance from `last` to the next step.
    next_at: f64,
    /// First point, emitted lazily once the initial direction is known.
    pending_first: Option<StrokePoint>,
    initial_dir: Option<f32>,
    dir: f32,
    step: u64,
    /// Airbrush interval in ms (None = off).
    interval: Option<f64>,
    time_acc: f64,
    /// Speed spacing (Spacing unchecked): one step per this many ms of stroke time.
    speed: Option<f64>,
    speed_acc: f64,
    /// Pixel-grid stepping for small aliased tips: the dab-centre offset inside a pixel (see
    /// [`PathWalker::pixel_grid`]).
    grid: Option<f64>,
    /// The last pixel-grid step, on its grid cell, so the next segment joins it (#8040). Only pixel
    /// steps set it: speed spacing and airbrush build-up leave their gaps on purpose.
    cell: Option<StrokePoint>,
    /// Step on the stroke's last point too, where spacing left it (see [`PathWalker::end_step`]).
    end_step: bool,
    /// Where the last step along the path was, for [`PathWalker::end_step`]. An airbrush dab short
    /// of a segment's end does not move it, so an end that spacing reached is not stepped twice.
    stepped: Option<(f64, f64)>,
}

impl PathWalker {
    pub fn new(build_up_interval_ms: Option<f64>) -> Self {
        Self {
            last: None,
            next_at: 0.0,
            pending_first: None,
            initial_dir: None,
            dir: 0.0,
            step: 0,
            interval: build_up_interval_ms,
            time_acc: 0.0,
            speed: None,
            speed_acc: 0.0,
            grid: None,
            cell: None,
            end_step: false,
            stepped: None,
        }
    }

    /// Also step on the stroke's last point when spacing did not land on it, so the stroke ends
    /// where the pointer did: the Eraser's Block, whose square follows the pointer's sub-pixel
    /// position (#17667).
    pub fn end_step(mut self) -> Self {
        self.end_step = true;
        self
    }

    /// Step pixel by pixel instead of by distance: one step per pixel along the segment's major
    /// axis, each at the dab centre (`offset` 0.5 for odd tip diameters, 0 for even ones, as
    /// `render::grid_center` snaps) of the pixel the segment's line crosses at that column (or
    /// row, when steep). A small aliased tip (the Pencil) then draws a clean 8-connected
    /// staircase: stepping by distance put two dabs in a row wherever the line crossed a pixel
    /// corner (#2139). The line is sampled where it really runs, not between the pixels holding
    /// the segment's ends, so a straight line split into pieces (by Smoothing, or the pointer
    /// samples of a ⇧-drag) paints the pixels of the whole line, whichever end it starts from
    /// (#6336).
    pub fn pixel_grid(mut self, offset: f64) -> Self {
        self.grid = Some(offset);
        self
    }

    /// Emits the pixel steps from `a` to `p` (see [`PathWalker::pixel_grid`]). False, emitting
    /// nothing, when the span is not finite or implausibly long: distance spacing takes over.
    fn grid_steps(&mut self, a: &StrokePoint, p: &StrokePoint, offset: f64, out: &mut impl FnMut(StepInput)) -> bool {
        // The pieces of a 45° line differ in rounding noise: keep them all on one major axis.
        let steep = (p.y - a.y).abs() > (p.x - a.x).abs() * (1.0 + 1e-9);
        let (am, an, pm, pn) = if steep { (a.y, a.x, p.y, p.x) } else { (a.x, a.y, p.x, p.y) };
        let (m0, m1) = (grid_cell(am, offset), grid_cell(pm, offset));
        let (dm, dn) = (pm - am, pn - an);
        let n = (m1 - m0).abs();
        if !(n.is_finite() && dn.is_finite()) || n > MAX_GRID_STEPS || dm == 0.0 {
            self.cell = None;
            return false;
        }
        let dir = (m1 - m0).signum();
        for i in 1..=n as u64 {
            let c = m0 + dir * i as f64;
            // The last column's centre can sit up to half a pixel past `p`: the line goes on to
            // it, so the next piece of a straight line picks up where this one left off.
            let t = (c - am) / dm;
            let mut q = lerp_pt(a, p, t.clamp(0.0, 1.0));
            let cn = grid_cell(an + dn * t, offset);
            (q.x, q.y) = if steep { (cn, c) } else { (c, cn) };
            self.bridge(&q, out);
            self.emit(q, out);
            self.cell = Some(q);
        }
        true
    }

    /// Fills the pixels between the last grid step and `q` when they don't touch. Each segment
    /// samples its own line, so where a freehand stroke turns, the last pixel of one segment and
    /// the first of the next can sit two pixels apart, and the 1 px Pencil line breaks (#8040).
    fn bridge(&mut self, q: &StrokePoint, out: &mut impl FnMut(StepInput)) {
        let Some(last) = self.cell else { return };
        let (mut x, mut y) = (last.x, last.y);
        let n = (q.x - x).abs().max((q.y - y).abs()).round();
        // Only a turn's small gap: a step cut off by the walker's budget is not filled in.
        if n > MAX_BRIDGE {
            return;
        }
        let mut i = 0.0;
        while (q.x - x).abs() > 1.5 || (q.y - y).abs() > 1.5 {
            if (q.x - x).abs() > 0.5 {
                x += (q.x - x).signum();
            }
            if (q.y - y).abs() > 0.5 {
                y += (q.y - y).signum();
            }
            // Pressure, tilt and time run on across the filled-in cells too.
            i += 1.0;
            self.emit(StrokePoint { x, y, ..lerp_pt(&last, q, i / n) }, out);
        }
    }

    /// Space steps by stroke time instead of distance ([`SPEED_SPACING_MS`]): faster movement
    /// spreads them out. Segments without timestamps are spaced by distance.
    pub fn speed_spacing(mut self, interval_ms: f64) -> Self {
        self.speed = Some(interval_ms.max(0.1));
        self
    }

    /// The stroke's first point. With the airbrush on it lays two dabs, so a plain click builds
    /// up as Photoshop's does (#11886).
    fn emit_first(&mut self, point: StrokePoint, out: &mut impl FnMut(StepInput)) {
        self.emit(point, out);
        if self.interval.is_some() {
            self.emit(point, out);
        }
    }

    fn emit(&mut self, point: StrokePoint, out: &mut impl FnMut(StepInput)) {
        if self.step >= MAX_STEPS_PER_STROKE {
            return;
        }
        let s = StepInput { point, direction: self.dir, initial_direction: self.initial_dir.unwrap_or(self.dir), step: self.step };
        self.step += 1;
        self.stepped = Some((point.x, point.y));
        out(s);
    }

    pub fn push(&mut self, p: StrokePoint, step_len: &impl Fn(&StrokePoint) -> f64, out: &mut impl FnMut(StepInput)) {
        self.push_indexed(p, &|point, _| step_len(point), out);
    }

    /// The index belongs to the dab before the gap, including the initial dab at step zero.
    fn push_indexed(&mut self, p: StrokePoint, step_len: &impl Fn(&StrokePoint, u64) -> f64, out: &mut impl FnMut(StepInput)) {
        let Some(a) = self.last else {
            self.last = Some(p);
            self.pending_first = Some(p);
            self.next_at = step_len(&p, 0);
            return;
        };
        let (dx, dy) = (p.x - a.x, p.y - a.y);
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-9 {
            self.dir = (-dy).atan2(dx) as f32;
            if self.initial_dir.is_none() {
                self.initial_dir = Some(self.dir);
            }
        }
        if let Some(f) = self.pending_first.take() {
            if let Some(g) = self.grid {
                self.cell = Some(StrokePoint { x: grid_cell(f.x, g), y: grid_cell(f.y, g), ..f });
            }
            self.emit_first(f, out);
        }
        if len > 1e-9 {
            // Speed spacing needs the segment's duration; without timestamps (a straight ⇧-click
            // line, or input that carries no times) the segment is spaced by distance instead.
            let dt = p.time - a.time;
            match self.speed.filter(|_| dt > 0.0 && dt.is_finite()) {
                None => {
                    if !self.grid.is_some_and(|g| self.grid_steps(&a, &p, g, out)) {
                        let mut emitted = 0usize;
                        while self.next_at <= len + 1e-9 && emitted < MAX_DISTANCE_STEPS_PER_SEGMENT && self.step < MAX_STEPS_PER_STROKE {
                            let q = lerp_pt(&a, &p, (self.next_at / len).min(1.0));
                            self.emit(q, out);
                            self.next_at += step_len(&q, self.step.saturating_sub(1)).max(0.25);
                            emitted += 1;
                        }
                        // Cut short: the rest of the segment is skipped, spacing restarts at its end.
                        // Only when the cap held back a step that was still due; a segment that ends right at the cap keeps its carry-over.
                        let cut_short = emitted == MAX_DISTANCE_STEPS_PER_SEGMENT && self.next_at <= len + 1e-9;
                        self.next_at = if cut_short { step_len(&p, self.step.saturating_sub(1)).max(0.25) } else { self.next_at - len };
                    }
                }
                Some(iv) => {
                    // The stroke moves on without pixel steps: a later pixel segment starts afresh.
                    self.cell = None;
                    self.speed_acc += dt;
                    let max_n = (len / MIN_SPEED_STEP).ceil().max(1.0) as usize;
                    let mut n = 0;
                    while self.speed_acc >= iv && n < max_n && self.step < MAX_STEPS_PER_STROKE {
                        self.speed_acc -= iv;
                        let f = ((dt - self.speed_acc) / dt).clamp(0.0, 1.0);
                        self.emit(lerp_pt(&a, &p, f), out);
                        n += 1;
                    }
                    if n == max_n {
                        self.speed_acc = self.speed_acc.rem_euclid(iv);
                    }
                }
            }
        }
        if let Some(iv) = self.interval {
            let dt = p.time - a.time;
            if dt > 0.0 && dt.is_finite() {
                if dt > iv * MAX_AIRBRUSH_DABS_PER_SEGMENT as f64 {
                    // A stalled or hostile timestamp must not replay an arbitrarily long backlog.
                    self.time_acc = 0.0;
                    self.emit(p, out);
                    self.last = Some(p);
                    return;
                }
                self.time_acc += dt;
                let mut n = 0;
                while self.time_acc >= iv && n < MAX_AIRBRUSH_DABS_PER_SEGMENT {
                    self.time_acc -= iv;
                    let f = ((dt - self.time_acc) / dt).clamp(0.0, 1.0);
                    let q = lerp_pt(&a, &p, f);
                    // A dab inside the segment leaves the end as covered as spacing left it.
                    let stepped = self.stepped;
                    self.emit(q, out);
                    if (q.x, q.y) != (p.x, p.y) {
                        self.stepped = stepped;
                    }
                    n += 1;
                }
            }
        }
        self.last = Some(p);
    }

    pub fn finish(&mut self, out: &mut impl FnMut(StepInput)) {
        if let Some(f) = self.pending_first.take() {
            self.emit_first(f, out);
        }
        if let Some(l) = self.last.filter(|l| self.end_step && self.stepped != Some((l.x, l.y))) {
            self.emit(l, out);
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamics
// ---------------------------------------------------------------------------

/// Scalar control value in 0..1.
pub fn control_value(c: Control, fade_steps: u32, s: &StepInput) -> f32 {
    let p = &s.point;
    match c {
        Control::Off | Control::InitialDirection | Control::Direction => 1.0,
        Control::Fade => 1.0 - (s.step as f32 / fade_steps.max(1) as f32).min(1.0),
        Control::PenPressure => p.pressure.clamp(0.0, 1.0),
        // Upright pen = 1, flat pen = 0 (a mouse reports no tilt, so paints at full value).
        Control::PenTilt => 1.0 - (p.tilt_x.hypot(p.tilt_y) / 90.0).clamp(0.0, 1.0),
        Control::StylusWheel => p.wheel.clamp(0.0, 1.0),
        Control::Rotation => (p.rotation.rem_euclid(360.0)) / 360.0,
    }
}

/// A dynamic's control value passed through its own response curve ([`Dynamic::curve`]). Controls
/// with no 0..1 input (Off, the direction controls) read 1 and skip the curve.
pub fn dynamic_value(d: &Dynamic, s: &StepInput) -> f32 {
    let v = control_value(d.control, d.fade_steps, s);
    match d.control {
        Control::Off | Control::InitialDirection | Control::Direction => v,
        Control::Fade | Control::PenPressure | Control::PenTilt | Control::StylusWheel | Control::Rotation => d.curve.eval(v),
    }
}

/// Angle contributed by a control, in degrees (counter-clockwise).
pub fn control_angle(c: Control, fade_steps: u32, s: &StepInput) -> f32 {
    let p = &s.point;
    match c {
        Control::Off => 0.0,
        Control::Fade => 360.0 * (s.step as f32 / fade_steps.max(1) as f32).min(1.0),
        Control::PenPressure => 360.0 * p.pressure.clamp(0.0, 1.0),
        Control::PenTilt => {
            if p.tilt_x == 0.0 && p.tilt_y == 0.0 {
                0.0
            } else {
                // The tip's long axis lies across the lean, with tilt Y positive down-screen.
                (-p.tilt_y).atan2(p.tilt_x).to_degrees() + 90.0
            }
        }
        Control::StylusWheel => 360.0 * p.wheel.clamp(0.0, 1.0),
        Control::Rotation => p.rotation,
        Control::InitialDirection => s.initial_direction.to_degrees(),
        Control::Direction => s.direction.to_degrees(),
    }
}

/// A 0..1 multiplier from a dynamic: control lerps from `minimum` to 1, jitter reduces randomly,
/// never below `minimum`.
fn scalar(d: &Dynamic, s: &StepInput, r: f32) -> f32 {
    if !d.is_active() {
        return 1.0;
    }
    let min = d.minimum.clamp(0.0, 1.0);
    let cv = dynamic_value(d, s);
    let v = (min + (1.0 - min) * cv) * (1.0 - d.jitter.clamp(0.0, 1.0) * r);
    v.max(min)
}

fn rgb_to_hsv(c: [f32; 3]) -> [f32; 3] {
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    let d = mx - mn;
    let h = if d <= 0.0 {
        0.0
    } else if mx == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if mx == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    } / 6.0;
    [h, if mx > 0.0 { d / mx } else { 0.0 }, mx]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let i = h6.floor();
    let f = h6 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match i as i32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Colour Dynamics for one dab (or once per stroke, with `index = 0`).
pub fn dynamic_color(b: &BrushSettings, s: &StepInput, seed: u64, index: u64) -> [f32; 4] {
    let cd = &b.color_dynamics;
    let (fg, bg) = (b.color, b.background);
    let r = |st: u64| rand01(seed, index, st);
    let base = if cd.fg_bg.control != Control::Off { 1.0 - dynamic_value(&cd.fg_bg, s) } else { 0.0 };
    let t = (base + (1.0 - base) * cd.fg_bg.jitter.clamp(0.0, 1.0) * r(stream::FG_BG)).clamp(0.0, 1.0);
    let rgb = [fg[0] + (bg[0] - fg[0]) * t, fg[1] + (bg[1] - fg[1]) * t, fg[2] + (bg[2] - fg[2]) * t];
    let [mut h, mut sat, mut v] = rgb_to_hsv(rgb);
    h += rand_signed(seed, index, stream::HUE) * cd.hue_jitter.clamp(0.0, 1.0) * 0.5;
    sat = (sat + rand_signed(seed, index, stream::SAT) * cd.saturation_jitter.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let pu = cd.purity.clamp(-1.0, 1.0);
    sat = if pu >= 0.0 { sat + (1.0 - sat) * pu } else { sat * (1.0 + pu) };
    v = (v + rand_signed(seed, index, stream::BRIGHT) * cd.brightness_jitter.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let o = hsv_to_rgb(h, sat, v);
    [o[0], o[1], o[2], fg[3] + (bg[3] - fg[3]) * t]
}

/// Base (pre-jitter) diameter at a step: size × size control (pressure etc.). Drives spacing.
pub fn base_diameter(b: &BrushSettings, s: &StepInput) -> f32 {
    let diameter = unfloored_base_diameter(b, s);
    pencil_pressure_minimum(b).map_or(diameter, |minimum| diameter.max(minimum))
}

/// The pre-jitter minimum for a qualifying pressure-controlled Pencil; other tips have no floor.
pub(crate) fn pencil_pressure_minimum(b: &BrushSettings) -> Option<f32> {
    let sd = &b.shape_dynamics;
    let pressure_controlled = b.pressure_size || (sd.enabled && sd.size.control == Control::PenPressure);
    let eligible = !b.pencil_pressure_floor_disabled
        && pressure_controlled
        && b.aliased
        && !b.square
        && b.hardness >= 1.0
        && matches!(&*b.tip, crate::brush::TipShape::Round);
    // Cap small tips at their nominal diameter, retaining the existing spacing and footprint policy.
    eligible.then(|| (b.size * 0.5).ceil().min(3.0).min(b.size))
}

/// Whether pressure enlarged this dab before jitter. Only pressure-controlled size can get
/// the floor, so the other StepInput fields cannot affect this comparison.
pub(crate) fn pencil_pressure_floor_applies(b: &BrushSettings, pressure: f32) -> bool {
    let s = StepInput { point: StrokePoint { pressure, ..Default::default() }, direction: 0.0, initial_direction: 0.0, step: 0 };
    base_diameter(b, &s) > unfloored_base_diameter(b, &s)
}
/// Size control before the Pencil footprint floor. Background Eraser uses this for its
/// sub-half-pixel no-op gate, which must not inherit a painted Pencil footprint.
pub(crate) fn unfloored_base_diameter(b: &BrushSettings, s: &StepInput) -> f32 {
    let sd = &b.shape_dynamics;
    let mut f = 1.0;
    // The options bar's Pressure for Size overrides the preset's Size Control and Minimum
    // Diameter, as in the reference (#17766).
    if b.pressure_size {
        f = s.point.pressure.clamp(0.0, 1.0);
    } else if sd.enabled && sd.size.control != Control::Off {
        let min = sd.size.minimum.clamp(0.0, 1.0);
        f = min + (1.0 - min) * dynamic_value(&sd.size, s);
    }
    b.size * f
}

/// Distance after this dab: checked spacing uses its current pre-jitter short axis.
/// Unchecked spacing falls back to the full diameter when a segment has no usable timestamps.
fn step_len_for(brush: &BrushSettings, p: &StrokePoint, step: u64) -> f64 {
    // The two initial Airbrush dabs share Fade step zero, as in DabBuilder::build_step.
    let step = if brush.build_up { step.saturating_sub(1) } else { step };
    let s = StepInput { point: *p, direction: 0.0, initial_direction: 0.0, step };
    let d = base_diameter(brush, &s).max(1.0);
    let short_axis = if !brush.spacing_enabled || (brush.aliased && brush.square) { d } else { d * brush.roundness.clamp(0.01, 1.0) };
    f64::from(short_axis * brush.spacing.max(0.01)).max(0.5)
}

/// Builds the primary dabs of a step (Shape Dynamics, Scattering, Transfer, Color, Texture depth).
#[derive(Clone, Debug)]
pub struct DabBuilder {
    pub brush: BrushSettings,
    pub seed: u64,
    /// Per-stroke colour (Color Dynamics with per-tip off), computed at the first step.
    stroke_color: Option<[f32; 4]>,
    next_index: u64,
    /// Only History Brush opts into the measured small pressure-dab restore ceiling.
    history_brush: bool,
}

impl DabBuilder {
    pub fn new(brush: &BrushSettings) -> Self {
        Self { brush: brush.clone(), seed: brush.seed, stroke_color: None, next_index: 0, history_brush: false }
    }

    pub fn step_len(&self, p: &StrokePoint) -> f64 {
        step_len_for(&self.brush, p, 0)
    }

    pub fn build(&mut self, s: &StepInput, out: &mut Vec<Dab>) {
        self.build_step(*s, out);
    }

    fn build_step(&mut self, mut s: StepInput, out: &mut Vec<Dab>) {
        let b = &self.brush;
        // Both initial Airbrush dabs share the first Fade step. Count jitter uses the emitted step.
        let emitted_step = s.step;
        if b.build_up {
            s.step = emitted_step.saturating_sub(1);
        }
        let s = &s;
        let seed = self.seed;
        let sd = &b.shape_dynamics;
        let sc = &b.scattering;
        let count = if sc.enabled {
            let n = sc.count.clamp(1, 16) as f32;
            let k = scalar(&sc.count_jitter, s, rand01(seed, emitted_step, stream::COUNT));
            ((n * k).round() as u32).clamp(1, 16)
        } else {
            1
        };
        let base_d = base_diameter(b, s);
        // A zero Size Fade ends the stroke; pressure, jitter and other fades keep their floors.
        if sd.enabled && sd.size.control == Control::Fade && sd.size.minimum <= 0.0 && base_d <= 0.0 {
            return;
        }
        for _ in 0..count {
            let i = self.next_index;
            self.next_index += 1;
            let r = |st: u64| rand01(seed, i, st);
            // Shape.
            let mut diameter = base_d;
            let mut angle = b.angle;
            let mut roundness = b.roundness.clamp(0.01, 1.0);
            let (mut fx, mut fy) = (b.flip_x, b.flip_y);
            if sd.enabled {
                if sd.size.jitter > 0.0 {
                    let min = sd.size.minimum.clamp(0.0, 1.0);
                    let f = (1.0 - sd.size.jitter.clamp(0.0, 1.0) * r(stream::SIZE)).max(min);
                    diameter *= f;
                }
                angle +=
                    control_angle(sd.angle.control, sd.angle.fade_steps, s) + rand_signed(seed, i, stream::ANGLE) * sd.angle.jitter.clamp(0.0, 1.0) * 180.0;
                // Jitter alone keeps a quarter of the base tip; unmeasured controllers keep their existing range.
                roundness = (roundness * scalar(&sd.roundness, s, r(stream::ROUNDNESS) * if sd.roundness.control == Control::Off { 0.75 } else { 1.0 }))
                    .clamp(0.01, 1.0);
                if sd.flip_x_jitter && r(stream::FLIP_X) < 0.5 {
                    fx = !fx;
                    // Reflect the oriented tip, not just its local bitmap. Projection is unmeasured.
                    if !sd.brush_projection {
                        angle = -angle;
                    }
                }
                if sd.flip_y_jitter && r(stream::FLIP_Y) < 0.5 {
                    fy = !fy;
                    if !sd.brush_projection {
                        angle = -angle;
                    }
                }
            }
            // Tilt Scale and Brush Projection (Shape Dynamics).
            let (mut proj_angle, mut proj_scale) = (0.0, 1.0);
            if sd.enabled {
                let tilt = s.point.tilt_x.hypot(s.point.tilt_y).clamp(0.0, 90.0);
                if sd.size.control == Control::PenTilt && sd.tilt_scale > 0.0 {
                    let k = 1.0 - sd.tilt_scale.clamp(0.0, 2.0) * 0.5 * tilt / 90.0;
                    roundness = (roundness * k).clamp(0.01, 1.0);
                }
                if sd.brush_projection {
                    angle += s.point.rotation;
                    if tilt > 0.0 {
                        proj_angle = (-s.point.tilt_y).atan2(s.point.tilt_x);
                        proj_scale = tilt.to_radians().cos().max(0.05);
                    }
                }
            }
            let radius = (diameter / 2.0).max(0.5);
            // Scatter.
            let mut c = Point::new(s.point.x, s.point.y);
            if sc.enabled && sc.scatter.jitter > 0.0 {
                let cv = dynamic_value(&sc.scatter, s);
                let amt = f64::from(sc.scatter.jitter * cv * radius);
                let (ox, oy) = (rand_signed(seed, i, stream::SCATTER_X) as f64 * amt, rand_signed(seed, i, stream::SCATTER_Y) as f64 * amt);
                if sc.both_axes {
                    c.x += ox;
                    c.y += oy;
                } else {
                    // Perpendicular to the direction of travel (y-down image space).
                    let (dx, dy) = (f64::from(s.direction.cos()), -f64::from(s.direction.sin()));
                    c.x += -dy * ox;
                    c.y += dx * ox;
                }
            }
            // Transfer.
            let tr = &b.transfer;
            let (mut opacity, mut flow) = (1.0, b.flow);
            if tr.enabled {
                // Pressure for Opacity overrides the preset's Opacity Control and its Minimum
                // (#17766), also with the control Off; the Opacity Jitter still applies.
                opacity = if b.pressure_opacity {
                    scalar(&Dynamic { control: Control::Off, minimum: 0.0, ..tr.opacity }, s, r(stream::OPACITY))
                } else {
                    scalar(&tr.opacity, s, r(stream::OPACITY))
                };
                flow *= scalar(&tr.flow, s, r(stream::FLOW));
            }
            let (wet, mix) = if tr.enabled { (scalar(&tr.wetness, s, r(stream::WET)), scalar(&tr.mix, s, r(stream::MIX))) } else { (1.0, 1.0) };
            if b.pressure_opacity {
                opacity *= s.point.pressure.clamp(0.0, 1.0);
            }
            if self.history_brush {
                opacity *= history_brush_small_dab_ceiling(b, s, diameter);
            }
            // Colour.
            let color = if b.color_dynamics.enabled {
                if b.color_dynamics.per_tip { dynamic_color(b, s, seed, i) } else { *self.stroke_color.get_or_insert_with(|| dynamic_color(b, s, seed, 0)) }
            } else {
                b.color
            };
            // Texture depth (per tip).
            let tx = &b.texture;
            let depth = if tx.enabled && tx.each_tip {
                // Texture Fade grows from Minimum Depth to Depth, unlike the other Fade controls.
                // Reverse only its step so scalar keeps the same response curve, floor and jitter.
                let depth_step = if tx.depth_jitter.control == Control::Fade {
                    StepInput { step: u64::from(tx.depth_jitter.fade_steps.max(1)).saturating_sub(s.step), ..*s }
                } else {
                    *s
                };
                tx.depth.clamp(0.0, 1.0) * scalar(&tx.depth_jitter, &depth_step, r(stream::DEPTH))
            } else {
                tx.depth.clamp(0.0, 1.0)
            };
            out.push(Dab {
                center: c,
                radius,
                alpha: flow.clamp(0.0, 1.0),
                angle: angle.to_radians(),
                roundness,
                flip_x: fx,
                flip_y: fy,
                opacity: opacity.clamp(0.0, 1.0),
                color,
                depth,
                index: i,
                proj_angle,
                proj_scale,
                wet,
                mix,
                pressure: s.point.pressure.clamp(0.0, 1.0),
            });
        }
    }
}

/// Builds Dual Brush dabs (the second tip: size, spacing, scatter, count, flip).
#[derive(Clone, Debug)]
pub struct DualBuilder {
    pub brush: BrushSettings,
    next_index: u64,
}

impl DualBuilder {
    pub fn new(brush: &BrushSettings) -> Self {
        Self { brush: brush.clone(), next_index: 0 }
    }
    pub fn step_len(&self, _p: &StrokePoint) -> f64 {
        let d = &self.brush.dual_brush;
        f64::from(d.size.max(1.0) * d.spacing.max(0.01)).max(0.5)
    }
    pub fn build(&mut self, s: &StepInput, out: &mut Vec<Dab>) {
        let d = &self.brush.dual_brush;
        let seed = self.brush.seed ^ 0xD0A1;
        for _ in 0..d.count.clamp(1, 16) {
            let i = self.next_index;
            self.next_index += 1;
            let radius = (d.size / 2.0).max(0.5);
            let amt = f64::from(d.scatter * radius);
            let (ox, oy) = (rand_signed(seed, i, stream::DUAL_X) as f64 * amt, rand_signed(seed, i, stream::DUAL_Y) as f64 * amt);
            let mut c = Point::new(s.point.x, s.point.y);
            if d.both_axes {
                c.x += ox;
                c.y += oy;
            } else {
                let (dx, dy) = (f64::from(s.direction.cos()), -f64::from(s.direction.sin()));
                c.x += -dy * ox;
                c.y += dx * ox;
            }
            let flip = d.flip && rand01(seed, i, stream::DUAL_FLIP) < 0.5;
            out.push(Dab {
                center: c,
                radius,
                alpha: 1.0,
                angle: d.angle.to_radians(),
                roundness: d.roundness.clamp(0.01, 1.0),
                flip_x: flip,
                flip_y: false,
                opacity: 1.0,
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
                index: i,
                proj_angle: 0.0,
                proj_scale: 1.0,
                wet: 1.0,
                mix: 1.0,
                pressure: 1.0,
            });
        }
    }
}

/// A tiny hard History Brush dab cannot restore a whole pixel even after overlapping dabs.
/// Keep its unfloored area relative to a 2 px dab as the accumulation ceiling; at 2 px this
/// reaches one, retaining the already-matching wider strokes. Other tools never opt in.
fn history_brush_small_dab_ceiling(b: &BrushSettings, s: &StepInput, diameter: f32) -> f32 {
    let sd = &b.shape_dynamics;
    let pressure_size = if sd.enabled && sd.size.control != Control::Off { sd.size.control == Control::PenPressure } else { b.pressure_size };
    if pressure_size
        && s.point.pressure < 1.0
        && diameter < 2.0
        && b.hardness >= 1.0
        && b.flow >= 1.0
        && !b.aliased
        && !b.transfer.enabled
        && !b.pressure_opacity
        && matches!(&*b.tip, crate::brush::TipShape::Round)
    {
        (diameter.max(0.0) * 0.5).powi(2)
    } else {
        1.0
    }
}

/// Apply Brush Pose to an input point. A point without pen data (a mouse: no pressure, and no
/// tilt or rotation reading) takes the pose's pressure, tilt and rotation; a pen keeps its own,
/// including a 0° rotation it does not sense, unless the matching Override box is on (#17628).
pub fn apply_pose(b: &BrushSettings, mut p: StrokePoint) -> StrokePoint {
    let pose = &b.pose;
    if pose.enabled {
        let no_pen = !p.pressure_present;
        let no_tilt = no_pen && p.tilt_x == 0.0 && p.tilt_y == 0.0;
        if pose.override_tilt_x || no_tilt {
            p.tilt_x = pose.tilt_x;
        }
        if pose.override_tilt_y || no_tilt {
            p.tilt_y = pose.tilt_y;
        }
        if pose.override_rotation || (no_pen && p.rotation == 0.0) {
            p.rotation = pose.rotation;
        }
        if pose.override_pressure || no_pen {
            p.pressure = pose.pressure;
            p.pressure_present = true;
        }
    }
    p
}

/// The pose's pressure, tilt and rotation for a point without pen data, before it is interpolated
/// with pen points; the Override boxes are left to [`apply_pose`].
pub fn resolve_no_pen(b: &BrushSettings, p: StrokePoint) -> StrokePoint {
    let posed = apply_pose(b, p);
    StrokePoint {
        pressure: posed.pressure,
        pressure_present: posed.pressure_present,
        tilt_x: posed.tilt_x,
        tilt_y: posed.tilt_y,
        rotation: posed.rotation,
        ..p
    }
}

/// Incremental dab generation for a whole brush (primary and optional dual dabs).
#[derive(Clone, Debug)]
pub struct DabGenerator {
    smoother: Smoother,
    walker: PathWalker,
    dual_walker: Option<PathWalker>,
    builder: DabBuilder,
    dual: Option<DualBuilder>,
    scratch: Vec<StrokePoint>,
    /// The brush the step length is read from, apart from the builder so the walker can read it
    /// while its callback has the builder.
    step_brush: std::sync::Arc<BrushSettings>,
}

impl DabGenerator {
    pub(crate) fn for_history_brush(mut self) -> Self {
        self.builder.history_brush = true;
        self
    }

    /// Does the stroke change with time while the pointer is held still (airbrush Build-up, or
    /// smoothing still catching up)? The canvas then keeps feeding it the held point.
    pub fn wants_time(&self) -> bool {
        self.walker.interval.is_some() || self.smoother.lagging()
    }

    /// See [`Smoother::string`].
    pub fn smoothing_string(&self) -> Option<([f64; 2], [f64; 2])> {
        self.smoother.string()
    }

    /// See [`Smoother::pulled_string`].
    pub fn pulled_string(&self) -> Option<([f64; 2], f64)> {
        self.smoother.pulled_string()
    }

    pub fn new(brush: &BrushSettings, zoom: f32) -> Self {
        let brush = brush.bounded_for_render();
        let interval = brush.build_up.then(|| 1000.0 / f64::from(brush.build_up_rate.clamp(0.1, 1000.0)));
        let dual_on = brush.dual_brush.enabled;
        let mut walker = if brush.spacing_enabled { PathWalker::new(interval) } else { PathWalker::new(interval).speed_spacing(SPEED_SPACING_MS) };
        // A small aliased tip whose dabs are at most a pixel apart steps pixel by pixel (#2139).
        // The Block's square follows the pointer's sub-pixel position, so it steps on the line
        // itself and ends on its last point (#17667).
        if brush.aliased && brush.square {
            walker = walker.end_step();
        } else if brush.aliased && brush.size * brush.spacing.max(0.01) <= 1.0 {
            walker = walker.pixel_grid(f64::from(crate::render::grid_center(0.0, 0.0, brush.size).0));
        }
        Self {
            smoother: Smoother::new(&brush.smoothing, zoom),
            walker,
            dual_walker: dual_on.then(|| PathWalker::new(None)),
            builder: DabBuilder::new(&brush),
            dual: dual_on.then(|| DualBuilder::new(&brush)),
            scratch: Vec::new(),
            step_brush: std::sync::Arc::new(brush),
        }
    }

    fn walk(&mut self, pts: &[StrokePoint], dabs: &mut Vec<Dab>, dual: &mut Vec<Dab>) {
        for p in pts {
            let p = apply_pose(&self.builder.brush, *p);
            // Each step becomes its dabs as the walker emits it: a long segment never holds its
            // step list (the pixel-grid mode can emit 1e7 steps for one).
            let brush = &*self.step_brush;
            let builder = &mut self.builder;
            self.walker.push_indexed(p, &|q, step| step_len_for(brush, q, step), &mut |s| builder.build_step(s, dabs));
            if let (Some(w), Some(db)) = (self.dual_walker.as_mut(), self.dual.as_mut()) {
                let step = db.step_len(&p);
                w.push(p, &|_| step, &mut |s| db.build(&s, dual));
            }
        }
    }

    /// Feed input points; appends the new primary and dual dabs.
    pub fn push(&mut self, pts: &[StrokePoint], dabs: &mut Vec<Dab>, dual: &mut Vec<Dab>) {
        let mut sm = std::mem::take(&mut self.scratch);
        sm.clear();
        for p in pts {
            // Resolve each endpoint without pen data before smoothing interpolates it with pen
            // points: its pressure, tilt and rotation come from the pose, also with Pressure
            // Override on (the smoothed points count as pen points). Overrides still apply after
            // smoothing.
            let mut p = *p;
            if !p.pressure_present {
                p = resolve_no_pen(&self.builder.brush, p);
            }
            self.smoother.push(p, &mut sm);
        }
        self.walk(&sm, dabs, dual);
        self.scratch = sm;
    }

    /// End of stroke.
    pub fn finish(&mut self, dabs: &mut Vec<Dab>, dual: &mut Vec<Dab>) {
        let mut sm = Vec::new();
        self.smoother.finish(&mut sm);
        self.walk(&sm, dabs, dual);
        self.walker.finish(&mut |s| self.builder.build_step(s, dabs));
        if let (Some(w), Some(db)) = (self.dual_walker.as_mut(), self.dual.as_mut()) {
            w.finish(&mut |s| db.build(&s, dual));
        }
    }
}

#[cfg(test)]
mod walker_budget_tests {
    use super::*;

    #[test]
    fn one_far_segment_emits_a_bounded_number_of_steps() {
        let steps = std::cell::Cell::new(0usize);
        let mut count = |_: StepInput| steps.set(steps.get() + 1);
        let mut walker = PathWalker::new(None);
        walker.push(StrokePoint::new(0.0, 0.0, 1.0), &|_: &StrokePoint| 1.0, &mut count);
        // At a quarter pixel, a billion-pixel segment is four billion steps.
        walker.push(StrokePoint::new(1.0e9, 0.0, 1.0), &|_: &StrokePoint| 0.25, &mut count);
        assert!(steps.get() <= MAX_DISTANCE_STEPS_PER_SEGMENT + 1, "{}", steps.get());
        // Spacing carries on from the end of the cut segment.
        let before = steps.get();
        walker.push(StrokePoint::new(1.0e9 + 10.0, 0.0, 1.0), &|_: &StrokePoint| 1.0, &mut count);
        assert!(steps.get() > before && steps.get() - before <= 11, "{} more steps", steps.get() - before);
    }

    #[test]
    fn a_stroke_of_many_far_segments_stops_at_the_total_cap() {
        let steps = std::cell::Cell::new(0u64);
        let mut count = |_: StepInput| steps.set(steps.get() + 1);
        let mut walker = PathWalker::new(None);
        let quarter = |_: &StrokePoint| 0.25;
        walker.push(StrokePoint::new(0.0, 0.0, 1.0), &quarter, &mut count);
        for i in 1..=8 {
            walker.push(StrokePoint::new(1.0e9 * f64::from(i), 0.0, 1.0), &quarter, &mut count);
        }
        assert!(steps.get() <= MAX_STEPS_PER_STROKE, "{}", steps.get());
        // Speed spacing over absurd timestamps stops too, without iterating billions of times.
        let mut speed = PathWalker::new(None).speed_spacing(1.0);
        speed.push(StrokePoint::new(0.0, 0.0, 1.0), &quarter, &mut count);
        let mut far = StrokePoint::new(1.0e9, 0.0, 1.0);
        far.time = 1.0e12;
        let before = steps.get();
        speed.push(far, &quarter, &mut count);
        assert!(steps.get() - before <= MAX_STEPS_PER_STROKE, "{}", steps.get() - before);
    }

    #[test]
    fn a_segment_ending_at_the_cap_keeps_its_carry_over() {
        let steps = std::cell::Cell::new(0usize);
        let mut count = |_: StepInput| steps.set(steps.get() + 1);
        let mut walker = PathWalker::new(None);
        let one = |_: &StrokePoint| 1.0;
        walker.push(StrokePoint::new(0.0, 0.0, 1.0), &one, &mut count);
        // Exactly the cap in steps, then 0.75 left before the next is due.
        let end = MAX_DISTANCE_STEPS_PER_SEGMENT as f64 + 0.25;
        walker.push(StrokePoint::new(end, 0.0, 1.0), &one, &mut count);
        let before = steps.get();
        walker.push(StrokePoint::new(end + 0.8, 0.0, 1.0), &one, &mut count);
        assert_eq!(steps.get(), before + 1);
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    /// The step-by-step walk before the steps were streamed: every step of a point is collected
    /// first, then built. The streamed walk must produce the same dabs.
    fn buffered(brush: &BrushSettings, pts: &[StrokePoint]) -> (Vec<Dab>, Vec<Dab>) {
        let brush = brush.bounded_for_render();
        let mut smoother = Smoother::new(&brush.smoothing, 1.0);
        let mut walker = DabGenerator::new(&brush, 1.0).walker;
        let mut dual_walker = brush.dual_brush.enabled.then(|| PathWalker::new(None));
        let (mut builder, mut dual_builder) = (DabBuilder::new(&brush), brush.dual_brush.enabled.then(|| DualBuilder::new(&brush)));
        let (mut dabs, mut dual) = (Vec::new(), Vec::new());
        let mut sm = Vec::new();
        for p in pts {
            smoother.push(*p, &mut sm);
        }
        smoother.finish(&mut sm);
        for p in sm {
            let p = apply_pose(&builder.brush, p);
            let mut steps = Vec::new();
            walker.push_indexed(p, &|q, step| step_len_for(&brush, q, step), &mut |s| steps.push(s));
            for s in &steps {
                builder.build(s, &mut dabs);
            }
            if let (Some(w), Some(db)) = (dual_walker.as_mut(), dual_builder.as_mut()) {
                let mut steps = Vec::new();
                w.push(p, &|q| db.step_len(q), &mut |s| steps.push(s));
                for s in &steps {
                    db.build(s, &mut dual);
                }
            }
        }
        let mut steps = Vec::new();
        walker.finish(&mut |s| steps.push(s));
        for s in &steps {
            builder.build(s, &mut dabs);
        }
        if let (Some(w), Some(db)) = (dual_walker.as_mut(), dual_builder.as_mut()) {
            let mut steps = Vec::new();
            w.finish(&mut |s| steps.push(s));
            for s in &steps {
                db.build(s, &mut dual);
            }
        }
        (dabs, dual)
    }

    fn streamed(brush: &BrushSettings, pts: &[StrokePoint], chunk: usize) -> (Vec<Dab>, Vec<Dab>) {
        let mut g = DabGenerator::new(brush, 1.0);
        let (mut dabs, mut dual) = (Vec::new(), Vec::new());
        for c in pts.chunks(chunk) {
            g.push(c, &mut dabs, &mut dual);
        }
        g.finish(&mut dabs, &mut dual);
        (dabs, dual)
    }

    fn path() -> Vec<StrokePoint> {
        let mut pts = Vec::new();
        for i in 0..40 {
            let t = f64::from(i);
            let mut p = StrokePoint::new(10.0 + t * 9.3, 50.0 + (t * 0.7).sin() * 30.0, 0.3 + 0.7 * ((t * 0.31).sin().abs() as f32));
            p.time = t * 7.0;
            pts.push(p);
        }
        pts
    }

    #[test]
    fn streamed_dabs_equal_the_buffered_walk() {
        let mut variants: Vec<BrushSettings> = vec![BrushSettings::default()];
        variants.push(BrushSettings { size: 14.0, spacing: 0.05, ..BrushSettings::default() });
        variants.push(BrushSettings { size: 1.0, aliased: true, ..BrushSettings::default() });
        variants.push(BrushSettings { size: 9.0, spacing_enabled: false, ..BrushSettings::default() });
        variants.push(BrushSettings { size: 12.0, build_up: true, build_up_rate: 40.0, ..BrushSettings::default() });
        let mut rich = BrushSettings { size: 18.0, spacing: 0.2, ..BrushSettings::default() };
        rich.scattering.enabled = true;
        rich.scattering.scatter.jitter = 0.5;
        rich.scattering.count = 3;
        rich.dual_brush.enabled = true;
        rich.dual_brush.size = 8.0;
        rich.dual_brush.count = 2;
        rich.shape_dynamics.enabled = true;
        rich.shape_dynamics.size.jitter = 0.6;
        rich.smoothing.amount = 0.5;
        variants.push(rich);
        for (n, b) in variants.iter().enumerate() {
            let (want, want_dual) = buffered(b, &path());
            assert!(want.len() > 10, "variant {n}: {} dabs", want.len());
            for chunk in [1, 7, 1000] {
                let (got, got_dual) = streamed(b, &path(), chunk);
                assert_eq!(got, want, "variant {n}, chunk {chunk}");
                assert_eq!(got_dual, want_dual, "variant {n}, chunk {chunk} (dual)");
            }
        }
    }

    #[test]
    fn a_nan_opacity_flow_hardness_or_spacing_paints_as_the_default() {
        let pts = path();
        let base = BrushSettings { size: 10.0, ..BrushSettings::default() };
        let (want, _) = streamed(&base, &pts, 1000);
        for broken in [
            BrushSettings { opacity: f32::NAN, ..base.clone() },
            BrushSettings { flow: f32::NAN, ..base.clone() },
            BrushSettings { hardness: f32::NAN, ..base.clone() },
            BrushSettings { spacing: f32::NAN, ..base.clone() },
        ] {
            // The default brush has opacity, flow and hardness 1 and spacing 0.1, as `base` does.
            let (got, _) = streamed(&broken, &pts, 1000);
            assert_eq!(got, want);
            let b = broken.bounded_for_render();
            assert!(b.opacity.is_finite() && b.flow.is_finite() && b.hardness.is_finite() && b.spacing.is_finite());
        }
        // Finite values are not touched, even out of range.
        let odd = BrushSettings { opacity: 3.0, flow: f32::NEG_INFINITY, spacing: f32::INFINITY, ..base };
        let b = odd.bounded_for_render();
        assert_eq!((b.opacity, b.flow, b.spacing), (3.0, f32::NEG_INFINITY, f32::INFINITY));
    }

    #[test]
    fn a_nan_dual_hardness_or_spacing_paints_as_the_default() {
        let pts = path();
        let mut explicit = BrushSettings { size: 10.0, ..BrushSettings::default() };
        explicit.dual_brush.enabled = true;
        explicit.dual_brush.size = 6.0;
        explicit.dual_brush.hardness = 1.0;
        explicit.dual_brush.spacing = 0.25;
        let (_, want_dual) = streamed(&explicit, &pts, 1000);
        assert!(!want_dual.is_empty());
        let mut broken = explicit.clone();
        broken.dual_brush.spacing = f32::NAN;
        assert_eq!(streamed(&broken, &pts, 1000).1, want_dual);
        broken.dual_brush.hardness = f32::NAN;
        let b = broken.bounded_for_render();
        assert_eq!((b.dual_brush.hardness, b.dual_brush.spacing), (1.0, 0.25));
    }

    #[test]
    fn a_point_without_a_position_does_not_poison_a_smoothed_stroke() {
        let mut brush = BrushSettings { size: 8.0, ..BrushSettings::default() };
        brush.smoothing.amount = 0.6;
        let clean = path();
        let mut dirty = clean.clone();
        dirty.insert(10, StrokePoint::new(f64::NAN, 40.0, 1.0));
        dirty.insert(20, StrokePoint::new(30.0, f64::INFINITY, 1.0));
        assert_eq!(streamed(&brush, &dirty, 1000).0, streamed(&brush, &clean, 1000).0);
        brush.smoothing.amount = 0.0;
        assert_eq!(streamed(&brush, &dirty, 1000).0, streamed(&brush, &clean, 1000).0);
    }

    #[test]
    fn a_long_pixel_grid_segment_streams() {
        let brush = BrushSettings { size: 1.0, aliased: true, spacing: 1.0, ..BrushSettings::default() };
        let (dabs, _) = streamed(&brush, &[StrokePoint::new(0.0, 0.0, 1.0), StrokePoint::new(2.0e6, 3.0, 1.0)], 1000);
        assert_eq!(dabs.len(), 2_000_001);
    }
}

#[cfg(test)]
mod grid_bridge_tests {
    use super::*;

    fn walk(mut walker: PathWalker, pts: &[StrokePoint]) -> Vec<StrokePoint> {
        let mut steps = Vec::new();
        let mut out = |s: StepInput| steps.push(s.point);
        for p in pts {
            walker.push(*p, &|_: &StrokePoint| 1.0, &mut out);
        }
        walker.finish(&mut out);
        steps
    }

    fn at(x: f64, y: f64, time: f64) -> StrokePoint {
        StrokePoint { time, ..StrokePoint::new(x, y, 1.0) }
    }

    /// #9059 review: the bridge joins pixel steps only. Speed spacing leaves its gaps on purpose
    /// (Spacing off: faster movement spreads the dabs out), so a pixel segment after one starts
    /// afresh instead of filling the gap back in from the cell before it.
    #[test]
    fn a_pixel_segment_after_speed_spacing_leaves_its_gap() {
        // A fast 8 px move in 60 ms: speed steps about every 1.07 px, the last (at 7.97) half a pixel
        // short of the move's end. The segment after it has no timestamps, so it takes pixel steps.
        let pts = [at(0.5, 0.5, 0.0), at(8.5, 0.5, 60.0), at(12.5, 0.5, 60.0)];
        let steps = walk(PathWalker::new(None).speed_spacing(SPEED_SPACING_MS).pixel_grid(0.5), &pts);
        let xs: Vec<f64> = steps.iter().map(|p| p.x).collect();
        assert!(xs.iter().all(|x| !(8.0..9.4).contains(x)), "no cell filled in after the last speed step: {xs:?}");
        assert!(xs.windows(2).all(|w| w[1] > w[0]), "forward only: {xs:?}");
        assert!(steps.windows(2).all(|w| w[1].time >= w[0].time), "time runs on: {steps:?}");
    }

    /// #9059 review: a cell filled in at a bend takes the pressure and time between its two
    /// neighbours, not the later one's, so pressure dynamics change across it.
    #[test]
    fn a_bridged_cell_blends_its_neighbours_dynamics() {
        // Shallow, then steep: the steep segment's first step lands two cells from the last one.
        let bend = [(0.3, 0.6), (10.6, 3.0), (13.0, 14.0)];
        let pts: Vec<_> = bend.iter().enumerate().map(|(i, &(x, y))| StrokePoint { pressure: 0.5 * i as f32, ..at(x, y, 100.0 * i as f64) }).collect();
        let steps = walk(PathWalker::new(None).pixel_grid(0.5), &pts);
        let cell = |p: &StrokePoint| (grid_cell(p.x, 0.5), grid_cell(p.y, 0.5));
        for w in steps.windows(2) {
            let ((ax, ay), (bx, by)) = (cell(&w[0]), cell(&w[1]));
            assert!((bx - ax).abs() <= 1.0 && (by - ay).abs() <= 1.0, "8-connected: {:?} then {:?}", w[0], w[1]);
            assert!(w[1].time > w[0].time && w[1].pressure > w[0].pressure, "dynamics run on: {:?} then {:?}", w[0], w[1]);
        }
    }
}

#[cfg(test)]
#[path = "smoothing_lag_tests.rs"]
mod smoothing_lag_tests;

#[cfg(test)]
#[path = "smoothing_long_stroke_lag_tests.rs"]
mod smoothing_long_stroke_lag_tests;

#[cfg(test)]
#[path = "pen_tilt_angle_tests.rs"]
mod pen_tilt_angle_tests;
