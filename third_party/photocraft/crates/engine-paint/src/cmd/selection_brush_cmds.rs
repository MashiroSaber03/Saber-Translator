//! The Selection Brush (#20337, #20338): a round brush stroke painted straight into the
//! document's selection. The stroke's coverage is the Brush tool's round tip at 10 % spacing, its
//! dabs building up over each other; the stroke's opacity is applied once, after the build-up, and
//! the stroke then composites over the old selection (Add: `old + o·c·(1 − old)`, Subtract:
//! `old · (1 − o·c)`). In Add mode a stroke that ends near its start also selects what it encloses.
//! The result never depends on the image, as measured in the reference application.

use photocraft_color::{ColorMode, PixelFormat};
use photocraft_geom::Rect;
use photocraft_paint::{BrushSettings, StrokePoint, StrokeRenderer};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const CMD: &str = "select.brush";

/// The history state of a stroke.
pub const LABEL: &str = "Selection Brush";

/// What a stroke on a Bitmap document says; nothing is selected.
pub const BITMAP_REFUSAL: &str = "The Selection Brush can't paint a selection in a Bitmap image. Convert the image to Grayscale first.";

/// The tool's starting tip and stroke values.
pub const DEFAULT_SIZE: f32 = 200.0;
pub const DEFAULT_HARDNESS: f32 = 100.0;
pub const DEFAULT_OPACITY: f32 = 100.0;

/// The most points one call takes: far more than a long drag sends, and the dab budget of the
/// stroke renderer bounds the work of the points it does take.
const MAX_POINTS: usize = 100_000;

/// The selection is worked on in squares of this side, so a stroke around a huge canvas never
/// needs a canvas-sized buffer.
const CHUNK: i32 = 256;

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

/// Whether a stroke along `points` (document pixels, in order) with a tip `size` px wide ends close
/// enough to its start to close, so that Add mode fills what it encloses (#20338). The measured gap
/// limit grows with the loop and with the tip; this fit stays within about 5 px of every measured
/// case: half the loop's radius (half the mean side of the path's box) plus 0.7 tip sizes, less 6 px.
pub fn closes(points: &[[f64; 2]], size: f32) -> bool {
    let (Some(first), Some(last)) = (points.first(), points.last()) else { return false };
    if points.len() < 3 {
        return false;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in points {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let radius = ((x1 - x0) + (y1 - y0)) / 4.0;
    let limit = 0.5 * radius + 0.7 * f64::from(size) - 6.0;
    (last[0] - first[0]).hypot(last[1] - first[1]) <= limit
}

/// The coverage of one stroke over the canvas, before its opacity: the round tip's build-up along
/// the points and, for a closed Add stroke, the even-odd inside of its centre line (closed by a
/// straight line back to the start, which the tip also paints). The live preview (#20340) reads
/// the same values the command commits.
pub struct StrokeCoverage {
    renderer: StrokeRenderer,
    fill: Option<Vec<(f32, f32)>>,
    canvas: Rect,
}

impl StrokeCoverage {
    /// The stroke along `points` with a `size` px tip of `hardness` (0..1), clipped to `canvas`.
    /// `fill_closed`: fill the inside when the stroke [`closes`].
    pub fn new(points: &[[f64; 2]], size: f32, hardness: f32, fill_closed: bool, canvas: Rect) -> Self {
        let mut renderer = tip(size, hardness, canvas);
        let closed = fill_closed && closes(points, size);
        let mut pts: Vec<StrokePoint> = points.iter().map(|p| StrokePoint::without_pressure(p[0], p[1])).collect();
        if closed && let Some(first) = points.first() {
            // The gap closes with a straight stroke back to the start.
            pts.push(StrokePoint::without_pressure(first[0], first[1]));
        }
        renderer.push(&pts);
        renderer.finish();
        let fill = closed.then(|| points.iter().map(|p| (p[0] as f32, p[1] as f32)).collect());
        Self { renderer, fill, canvas }
    }

    /// The canvas area the stroke can change.
    pub fn bounds(&self) -> Rect {
        let mut b = self.renderer.bounds();
        if let Some(poly) = &self.fill {
            b = b.union(&poly_bounds(poly));
        }
        b.intersect(&self.canvas)
    }

    /// Whether the stroke fills its inside.
    pub fn fills(&self) -> bool {
        self.fill.is_some()
    }

    /// The coverage over `r` when it is the same everywhere there: `r` lies away from the stroke's
    /// line, so it is wholly inside (1) or outside (0) the filled path. `None` when `r` meets the
    /// line or an edge of the filled path, or when the dab budget ran out and the line may not be
    /// fully painted.
    pub fn uniform(&self, r: Rect) -> Option<f32> {
        if self.renderer.touches(r) || self.renderer.budget_exhausted() {
            return None;
        }
        let Some(poly) = &self.fill else { return Some(0.0) };
        // The tip paints every edge only while its step caps hold; a far-off edge it stopped short
        // of can still cross `r`, so the edges are checked themselves.
        if edges(poly).any(|(a, b)| segment_meets(a, b, r)) {
            return None;
        }
        // No edge crosses `r`: one sample tells the whole square.
        let (cx, cy) = ((r.x0 + r.x1) as f32 / 2.0, (r.y0 + r.y1) as f32 / 2.0);
        Some(if inside(poly, cx, cy) { 1.0 } else { 0.0 })
    }

    /// The coverage (0..1) over `r`, one value per pixel in rows.
    pub fn values(&self, r: Rect) -> Vec<f32> {
        let n = r.width() as usize * r.height() as usize;
        let mut v = if self.renderer.touches(r) { self.renderer.coverage_in(r) } else { vec![0.0; n] };
        if let Some(poly) = &self.fill
            && poly_bounds(poly).intersect(&r).width() > 0
        {
            // `r` lies inside the canvas (callers read within `bounds`), so both cover the same pixels.
            let inside = photocraft_algo::selection::polygon_window(poly, self.canvas, r, true);
            if inside.len() == v.len() {
                for (c, f) in v.iter_mut().zip(inside) {
                    *c = c.max(f);
                }
            }
        }
        v
    }
}

/// The renderer of the stroke's round tip: `size` px, `hardness` 0..1, dabs every 10 % of the size, no
/// smoothing, clipped to `canvas`. The command and the live preview both paint with it.
fn tip(size: f32, hardness: f32, canvas: Rect) -> StrokeRenderer {
    let brush = BrushSettings {
        size,
        hardness: hardness.clamp(0.0, 1.0),
        spacing: 0.1,
        spacing_enabled: true,
        opacity: 1.0,
        flow: 1.0,
        smoothing: photocraft_paint::Smoothing { enabled: false, amount: 0.0, ..Default::default() },
        ..BrushSettings::default()
    };
    StrokeRenderer::new(&brush, None, 1.0).with_clip(canvas)
}

/// A stroke fed point by point while the drag goes on, for the live preview (#20340). Its coverage at
/// every step is what [`StrokeCoverage`] gives for the points so far as an open stroke: the dabs, and
/// what finishing the stroke now would add. The closed-stroke fill is not part of it: in the reference
/// application the inside fills with the release.
pub struct LiveStroke {
    renderer: StrokeRenderer,
    /// What finishing the stroke now would add (a lone first dab), and the area it covers.
    tail: Option<StrokeRenderer>,
    tail_rect: Rect,
    canvas: Rect,
}

impl LiveStroke {
    /// An empty stroke with a `size` px tip of `hardness` (0..1), clipped to `canvas`.
    pub fn new(size: f32, hardness: f32, canvas: Rect) -> Self {
        Self { renderer: tip(size, hardness, canvas), tail: None, tail_rect: Rect::EMPTY, canvas }
    }

    /// Adds the drag's next `points` (document pixels) and returns the canvas area whose coverage may
    /// have changed: the new dabs, and the finishing tail before and after.
    pub fn push(&mut self, points: &[[f64; 2]]) -> Rect {
        let pts: Vec<StrokePoint> = points.iter().map(|p| StrokePoint::without_pressure(p[0], p[1])).collect();
        self.renderer.push(&pts);
        let mut changed = self.renderer.take_dirty_rect().union(&self.tail_rect);
        self.tail = self.renderer.tail_preview();
        self.tail_rect = self.tail.as_mut().map_or(Rect::EMPTY, StrokeRenderer::take_dirty_rect);
        changed = changed.union(&self.tail_rect);
        changed.intersect(&self.canvas)
    }

    /// The coverage (0..1) over `r`, one value per pixel in rows: the same values the command reads
    /// for these points as an open stroke.
    pub fn values(&self, r: Rect) -> Vec<f32> {
        let n = r.width() as usize * r.height() as usize;
        let mut v = if self.renderer.touches(r) { self.renderer.coverage_in(r) } else { vec![0.0; n] };
        // The tail holds the finished copy of every tile it touches, so it is the larger value there.
        if let Some(tail) = &self.tail
            && tail.touches(r)
        {
            for (c, t) in v.iter_mut().zip(tail.coverage_in(r)) {
                *c = c.max(t);
            }
        }
        v
    }
}

/// Writes `r` of the selection after a stroke of coverage `cov` (one value per pixel of `r`, rows) at
/// `opacity` over `old` (GRAY8; `None` is no selection) into `out`. Returns whether `out` changed there.
/// The command and the live preview both composite with it.
pub fn composite_rect(old: Option<&Surface>, out: &mut Surface, r: Rect, cov: &[f32], opacity: f32, subtract: bool) -> bool {
    let before = old.map_or_else(|| vec![0u8; cov.len()], |s| s.to_interleaved(r));
    let after: Vec<u8> = before.iter().zip(cov).map(|(&o, &c)| composite(o, c, opacity, subtract)).collect();
    if after == out.to_interleaved(r) {
        return false;
    }
    out.write_interleaved(r, &after);
    true
}

fn poly_bounds(poly: &[(f32, f32)]) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in poly {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    if x1 < x0 {
        return Rect::EMPTY;
    }
    Rect::new(x0.floor() as i32, y0.floor() as i32, x1.ceil() as i32 + 1, y1.ceil() as i32 + 1)
}

/// One 8-bit selection value after a stroke of coverage `c` at `opacity` (0..1).
#[inline]
pub fn composite(old: u8, c: f32, opacity: f32, subtract: bool) -> u8 {
    let a = f64::from((c * opacity).clamp(0.0, 1.0));
    let old = f64::from(old);
    let v = if subtract { old * (1.0 - a) } else { old + a * (255.0 - old) };
    // Half-way values round up (Opacity 50 over nothing is 128, 70 is 179). `c · opacity` is an f32
    // product (0.7 is 0.69999999), off by up to a few 1e-7, which is up to about 1e-4 after the
    // scale to 255: the epsilon covers that, so such values don't round down.
    (v + 0.5 + 1e-4).floor().clamp(0.0, 255.0) as u8
}

/// The selection after the stroke over `old`, and whether anything changed. `None` is no selection.
pub fn apply(old: Option<&Surface>, stroke: &StrokeCoverage, opacity: f32, subtract: bool) -> (Option<Surface>, bool) {
    let old_gray = old.map(|s| if s.format() == PixelFormat::GRAY8 { s.clone() } else { s.convert(PixelFormat::GRAY8) });
    let mut out = old_gray.clone().unwrap_or_else(|| Surface::new(PixelFormat::GRAY8));
    let area = stroke.bounds();
    let mut changed = false;
    if area.width() > 0 && area.height() > 0 && !(subtract && old.is_none()) {
        // Squares on the selection's tile grid, so a solid inside fills whole shared tiles.
        let mut y = area.y0.div_euclid(CHUNK) * CHUNK;
        while y < area.y1 {
            let mut x = area.x0.div_euclid(CHUNK) * CHUNK;
            while x < area.x1 {
                let r = Rect::new(x, y, x + CHUNK, y + CHUNK).intersect(&area);
                x += CHUNK;
                let before_tiles = old_gray.as_ref().is_some_and(|s| s.has_tiles_in(r));
                let cov = match stroke.uniform(r) {
                    Some(c) if c <= 0.0 => continue,
                    // Inside a closed stroke, away from its line, over nothing selected yet.
                    Some(c) if !before_tiles => {
                        let v = composite(0, c, opacity, subtract);
                        if v > 0 {
                            out.fill_rect(r, &[f32::from(v) / 255.0]);
                            changed = true;
                        }
                        continue;
                    }
                    Some(c) => vec![c; r.width() as usize * r.height() as usize],
                    None => stroke.values(r),
                };
                if cov.iter().all(|&c| c <= 0.0) {
                    continue;
                }
                changed |= composite_rect(old_gray.as_ref(), &mut out, r, &cov, opacity, subtract);
            }
            y += CHUNK;
        }
    }
    if !changed {
        return (old.cloned(), false);
    }
    out.prune();
    let empty = out.content_bounds().is_empty();
    ((!empty).then_some(out), true)
}

/// The edges of the closed polygon `poly`, the closing one included.
fn edges(poly: &[(f32, f32)]) -> impl Iterator<Item = ((f32, f32), (f32, f32))> + '_ {
    poly.iter().copied().zip(poly.iter().copied().cycle().skip(1))
}

/// Whether the segment `a`-`b` meets the pixel square `r` (Liang-Barsky clipping).
fn segment_meets(a: (f32, f32), b: (f32, f32), r: Rect) -> bool {
    let (dx, dy) = (f64::from(b.0) - f64::from(a.0), f64::from(b.1) - f64::from(a.1));
    let (ax, ay) = (f64::from(a.0), f64::from(a.1));
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (p, q) in [(-dx, ax - f64::from(r.x0)), (dx, f64::from(r.x1) - ax), (-dy, ay - f64::from(r.y0)), (dy, f64::from(r.y1) - ay)] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

/// Whether `(x, y)` is inside the closed polygon `poly` by the even-odd rule.
fn inside(poly: &[(f32, f32)], x: f32, y: f32) -> bool {
    let mut odd = false;
    for (a, b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0) {
            odd = !odd;
        }
    }
    odd
}

fn number(p: &Value, key: &str, default: f32, lo: f32, hi: f32) -> Result<f32> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_f64().ok_or_else(|| bad(format!("`{key}` must be a number")))?;
            if !n.is_finite() || n < f64::from(lo) || n > f64::from(hi) {
                return Err(bad(format!("`{key}` must be between {lo} and {hi}")));
            }
            Ok(n as f32)
        }
    }
}

fn points(p: &Value) -> Result<Vec<[f64; 2]>> {
    let arr = p.get("points").and_then(Value::as_array).ok_or_else(|| bad("`points` must be an array of [x, y] points"))?;
    if arr.is_empty() {
        return Err(bad("`points` is empty"));
    }
    if arr.len() > MAX_POINTS {
        return Err(bad(format!("`points` takes at most {MAX_POINTS} points")));
    }
    let max = crate::brush_cmds::MAX_COORD;
    arr.iter()
        .map(|q| {
            let x = q.get(0).and_then(Value::as_f64);
            let y = q.get(1).and_then(Value::as_f64);
            match (x, y) {
                (Some(x), Some(y)) if x.abs() <= max && y.abs() <= max => Ok([x, y]),
                _ => Err(bad(format!("every point must be [x, y] with finite coordinates within ±{max}"))),
            }
        })
        .collect()
}

/// `select.brush`.
fn run(s: &mut Session, p: &Value) -> Result<Value> {
    if !p.is_object() {
        return Err(bad("params must be an object"));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    if st.doc.mode == ColorMode::Bitmap {
        return Err(EngineError::Other(BITMAP_REFUSAL.into()));
    }
    let canvas = st.doc.bounds();
    let pts = points(p)?;
    let size = number(p, "size", DEFAULT_SIZE, 1.0, 5000.0)?;
    let hardness = number(p, "hardness", DEFAULT_HARDNESS, 0.0, 100.0)? / 100.0;
    let opacity = number(p, "opacity", DEFAULT_OPACITY, 1.0, 100.0)? / 100.0;
    let subtract = match p.get("mode") {
        None | Some(Value::Null) => false,
        Some(Value::String(m)) if m == "add" => false,
        Some(Value::String(m)) if m == "subtract" => true,
        Some(other) => return Err(bad(format!("`mode` must be \"add\" or \"subtract\", not {other}"))),
    };
    // Subtract never fills a closed stroke.
    let stroke = StrokeCoverage::new(&pts, size, hardness, !subtract, canvas);
    let (selection, changed) = apply(st.doc.selection.as_ref(), &stroke, opacity, subtract);
    if !changed {
        return Ok(json!({"changed": false, "selected": selection.is_some()}));
    }
    let bounds = stroke.bounds();
    let selected = s.edit(LABEL, |doc, _| {
        doc.selection = selection;
        Ok(doc.selection.is_some())
    })?;
    Ok(json!({
        "changed": true,
        "selected": selected,
        "filled": stroke.fills(),
        "bounds": [bounds.x0, bounds.y0, bounds.width(), bounds.height()],
    }))
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: LABEL,
        menu: &[],
        shortcut: None,
        params: r#"{"points":[[x,y],…] (document pixels),"size":1..5000=200,"hardness":0..100=100,"opacity":1..100=100,"mode":"add|subtract"="add"} → {"changed":bool,"selected":bool,"filled"?:bool,"bounds"?:[x,y,w,h]} (paints a round brush stroke into the selection; in Add mode a stroke that ends near its start also selects its inside; one history step per stroke that changes the selection)"#,
        enabled: has_doc,
        run,
        journal: true,
    }]
}
