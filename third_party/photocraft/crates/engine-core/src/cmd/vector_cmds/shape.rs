use super::params::{
    f64p, fill_json, layer_id, live_from_params, live_json, nums, op_from, parse_fill, parse_path, parse_stroke, path_json, radii, stroke_json,
};
use super::vector_mask::with;
use super::{
    Affine, Color, Document, EngineError, Fill, FillRule, Layer, LayerContent, LayerId, LiveShape, Path, PathOp, Point, Result, SHAPE_BLOCKS, Session,
    ShapeLayer, Value, bad, json, sel, vector,
};

fn active_shape(s: &Session) -> std::result::Result<&ShapeLayer, String> {
    let d = s.active().ok_or("no document open")?;
    let id = d.active_layer.ok_or("no active layer")?;
    let layer = d.doc.layer(id).ok_or("no active layer")?;
    match &layer.content {
        LayerContent::Shape(shape) => Ok(shape),
        _ => Err("active layer is not a shape layer".into()),
    }
}

pub(super) fn has_shape_fill(s: &Session) -> std::result::Result<(), String> {
    active_shape(s)?.fill.as_ref().map(|_| ()).ok_or_else(|| "shape has no fill".into())
}

pub(super) fn has_shape_stroke(s: &Session) -> std::result::Result<(), String> {
    active_shape(s)?.stroke.as_ref().map(|_| ()).ok_or_else(|| "shape has no stroke".into())
}

/// Whether the locks keep a shape layer's fill and stroke as they are.
pub fn shape_look_locked(doc: &Document, id: LayerId) -> bool {
    let locks = doc.effective_locks(id);
    locks.all || locks.pixels
}

/// Why Paste Shape Attributes (#18487) can't put the copied fill and stroke on `ids`: nothing
/// copied, a layer that is no shape layer, or one whose locks keep its look. The menu passes every
/// selected layer; a call naming its `layer` passes that layer alone.
pub fn shape_attributes_paste_refusal(s: &Session, ids: &[LayerId]) -> std::result::Result<(), String> {
    if s.shape_attributes_clipboard.is_none() {
        return Err("no shape attributes have been copied".into());
    }
    let d = s.active().ok_or("no document open")?;
    if ids.is_empty() {
        return Err("no layer selected".into());
    }
    if !ids.iter().all(|id| d.doc.layer(*id).is_some_and(|l| matches!(l.content, LayerContent::Shape(_)))) {
        return Err("a target layer is not a shape layer".into());
    }
    if ids.iter().any(|id| shape_look_locked(&d.doc, *id)) { Err("a target shape layer is locked".into()) } else { Ok(()) }
}

pub(super) fn can_paste_shape_fill(s: &Session) -> std::result::Result<(), String> {
    active_shape(s)?;
    s.path_fill_clipboard.as_ref().map(|_| ()).ok_or_else(|| "no shape fill copied".into())
}

pub(super) fn can_paste_shape_stroke(s: &Session) -> std::result::Result<(), String> {
    active_shape(s)?;
    s.path_stroke_clipboard.as_ref().map(|_| ()).ok_or_else(|| "no shape stroke copied".into())
}

pub(super) fn copy_shape_fill(s: &mut Session, _p: &Value) -> Result<Value> {
    let fill = active_shape(s).map_err(EngineError::Other)?.fill.clone().ok_or_else(|| EngineError::Other("shape has no fill".into()))?;
    s.path_fill_clipboard = Some(fill);
    Ok(Value::Null)
}

pub(super) fn copy_shape_stroke(s: &mut Session, _p: &Value) -> Result<Value> {
    let shape = active_shape(s).map_err(EngineError::Other)?;
    let stroke = shape.stroke.clone().ok_or_else(|| EngineError::Other("shape has no stroke".into()))?;
    s.path_stroke_clipboard = Some((stroke, shape.use_aligned_rendering));
    Ok(Value::Null)
}

pub(super) fn paste_shape_fill(s: &mut Session, p: &Value) -> Result<Value> {
    let fill = s.path_fill_clipboard.clone().ok_or_else(|| EngineError::Other("no shape fill copied".into()))?;
    let id = layer_id(s, p)?;
    with_shape(s, id, "Paste Fill", |shape, _| {
        shape.fill = Some(fill);
        Ok(())
    })?;
    shape_info(s, id)
}

pub(super) fn paste_shape_stroke(s: &mut Session, p: &Value) -> Result<Value> {
    let (stroke, use_aligned_rendering) = s.path_stroke_clipboard.clone().ok_or_else(|| EngineError::Other("no shape stroke copied".into()))?;
    let id = layer_id(s, p)?;
    with_shape(s, id, "Paste Complete Stroke", |shape, _| {
        shape.stroke = Some(stroke);
        shape.use_aligned_rendering = use_aligned_rendering;
        Ok(())
    })?;
    shape_info(s, id)
}

/// The path `shape.create` draws for live-shape params `p` (the Shape tools preview it while dragging).
pub fn shape_path(p: &Value) -> Result<Path> {
    let kind = p.get("kind").and_then(Value::as_str).unwrap_or("rect");
    Ok(vector::shapes::live_path(&live_from_params("shape.create", kind, p, None)?))
}

fn live_kind(l: &LiveShape) -> &'static str {
    match l {
        LiveShape::Rect { radii, .. } if radii.iter().any(|r| *r > 0.0) => "roundedRect",
        LiveShape::Rect { .. } => "rect",
        LiveShape::Ellipse { .. } => "ellipse",
        LiveShape::Polygon { star_ratio, .. } if *star_ratio < 1.0 => "star",
        LiveShape::Polygon { .. } => "polygon",
        LiveShape::Triangle { .. } => "triangle",
        LiveShape::Line { .. } | LiveShape::ArrowLine { .. } => "line",
    }
}

/// Re-renders a shape layer's cache for `doc` (canvas-clipped, document pixel format).
pub fn refresh_shape(doc: &Document, sh: &mut ShapeLayer) {
    sh.cache = Some(vector::render_shape(sh, doc.pixel_format(), doc.bounds()));
}

/// A staged stroke edit rendered with the same validation and cache refresh as `shape.edit`.
/// The caller owns this snapshot; the session and its history remain untouched.
pub fn preview_shape_stroke(doc: &Document, id: LayerId, params: &Value) -> Result<Document> {
    let mut result = doc.clone();
    let layer = result.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Shape(shape) = &mut layer.content else {
        return Err(EngineError::Other("preview target is not a shape layer".into()));
    };
    shape.stroke = parse_stroke(params, shape.stroke.clone(), Color::BLACK).map_err(|e| bad("shape.edit", e))?;
    vector::flatten::validate_shape(&shape.path, shape.stroke.as_ref()).map_err(|e| bad("shape.edit", e))?;
    refresh_shape(doc, shape);
    Ok(result)
}

/// Moves a layer's vector content by `(dx, dy)`: shape paths (re-rendered) and linked vector
/// masks, recursing into groups. For the Move tool / `layer.move`.
pub fn translate_vectors(doc: &Document, l: &mut Layer, dx: f64, dy: f64) {
    translate_vectors_wrapped(doc, l, dx, dy, None);
}

/// [`translate_vectors`]. `wrap` is the canvas when View › Pattern Preview is on: a linked vector
/// mask on a wrapping layer folds with the raster pixels. Shape paths keep the raw delta.
pub(crate) fn translate_vectors_wrapped(doc: &Document, l: &mut Layer, dx: f64, dy: f64, wrap: Option<photocraft_geom::Rect>) {
    let a = Affine::translate(dx, dy);
    if let Some(f) = &mut l.frame {
        f.transform = a.mul(&f.transform);
        // Past `Frame::valid`'s bounds it would no longer load; the vector mask, moved below,
        // keeps the clip as a plain masked group.
        if !f.valid() {
            l.frame = None;
        }
    }
    let mask_wrap = wrap.filter(|_| crate::layer_multi_cmds::wraps_linked_masks(&l.content));
    if let Some(vm) = l.vector_mask.as_mut()
        && vm.linked
    {
        vm.path = match mask_wrap {
            Some(tile) => crate::layer_multi_cmds::wrap_path(&vm.path, dx as i32, dy as i32, tile),
            None => vm.path.transform(&a),
        };
    }
    match &mut l.content {
        LayerContent::Shape(sh) => shift_shape(doc, sh, dx, dy),
        LayerContent::Group(g) => {
            for c in &mut g.children {
                translate_vectors_wrapped(doc, c, dx, dy, wrap);
            }
        }
        _ => {}
    }
}

/// Moves a shape by `(dx, dy)`. A whole-pixel move shifts the rendered pixels as they are, so a
/// shape from a PSD keeps Photoshop's anti-aliasing (as moved type does). The render is cut at
/// the canvas, so a shape reaching past it renders again, as does a fractional move.
pub(crate) fn shift_shape(doc: &Document, sh: &mut ShapeLayer, dx: f64, dy: f64) {
    transform_shape(sh, &Affine::translate(dx, dy));
    let whole = |v: f64| (v.fract() == 0.0 && v.abs() <= f64::from(i32::MAX)).then_some(v as i32);
    let canvas = doc.bounds();
    let inside = sh.cache.as_ref().is_some_and(|c| {
        let b = photocraft_compose::bounds::content_bounds(c);
        // An empty cache can be an off-canvas shape moving back into view.
        !b.is_empty() && b.x0 > canvas.x0 && b.y0 > canvas.y0 && b.x1 < canvas.x1 && b.y1 < canvas.y1
    });
    let stroke_pad = sh.stroke.as_ref().filter(|s| s.opacity > 0.0).map_or(0.0, |s| f64::from(s.width.ceil()));
    let stays_inside = sh.path.control_bounds().is_some_and(|(x0, y0, x1, y1)| {
        (x0 - stroke_pad) > canvas.x0 as f64
            && (y0 - stroke_pad) > canvas.y0 as f64
            && (x1 + stroke_pad) < canvas.x1 as f64
            && (y1 + stroke_pad) < canvas.y1 as f64
    });
    match (&mut sh.cache, whole(dx), whole(dy)) {
        (Some(c), Some(dx), Some(dy)) if inside && stays_inside => *c = crate::layer_multi_cmds::shift_surface(c, dx, dy),
        _ => refresh_shape(doc, sh),
    }
}

/// Returns arrow-local scales when the transformed axes remain perpendicular.
fn arrow_axis_scales(a: &Affine, from: [f64; 2], to: [f64; 2]) -> Option<(f64, f64)> {
    let [m0, m1, m2, m3, _, _] = a.m;
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let old_length = dx.hypot(dy);
    if !old_length.is_finite() || old_length <= 1e-12 {
        return None;
    }
    let (ux, uy) = (dx / old_length, dy / old_length);
    let (ax, ay) = (m0 * ux + m2 * uy, m1 * ux + m3 * uy);
    let (px, py) = (-m0 * uy + m2 * ux, -m1 * uy + m3 * ux);
    let axial = ax.hypot(ay);
    let perpendicular = px.hypot(py);
    if !axial.is_finite() || !perpendicular.is_finite() || axial <= 1e-12 || perpendicular <= 1e-12 {
        return None;
    }
    let dot = ax * px + ay * py;
    (dot.abs() <= 1e-10 * axial * perpendicular).then_some((axial, perpendicular))
}

/// A live line's own frame.
struct LineFrame {
    /// The start.
    from: [f64; 2],
    /// The unit direction from the start to the end.
    u: [f64; 2],
    /// The normal, `(-u.y, u.x)`.
    n: [f64; 2],
    length: f64,
    /// The weight, or the arrowhead width when it is wider and an arrowhead is on.
    thickness: f64,
}

/// A live line's own frame; `None` for another live shape or a degenerate or non-finite line.
fn line_frame(live: &LiveShape) -> Option<LineFrame> {
    let (from, to, thickness) = match live {
        LiveShape::Line { from, to, weight } => (*from, *to, *weight),
        LiveShape::ArrowLine { from, to, weight, start, end, width, .. } => (*from, *to, if *start || *end { weight.max(*width) } else { *weight }),
        _ => return None,
    };
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let length = dx.hypot(dy);
    if !length.is_finite() || length <= 1e-12 || !thickness.is_finite() || !from.iter().all(|v| v.is_finite()) {
        return None;
    }
    let u = [dx / length, dy / length];
    Some(LineFrame { from, u, n: [-u[1], u[0]], length, thickness })
}

/// The size of a live line in its own rotated frame, as the Line tool's W and H fields show it
/// (#13250): `(length, thickness)`, the thickness being the weight, or the arrowhead width when an
/// arrowhead is on and wider. `None` for another live shape or a degenerate line.
pub fn line_frame_size(live: &LiveShape) -> Option<(f64, f64)> {
    line_frame(live).map(|f| (f.length, f.thickness))
}

/// The transform that resizes a live line in its own rotated frame to `new_length` (W) by
/// `new_thickness` (H), for `shape.edit {"transform": m}` (#13250; the Properties Transform of a
/// line, #13265, builds on it). Along the line it scales about the start, so the start stays put
/// and the angle is kept; across it, it scales about the edge of the rotated box on the start's
/// side opposite the normal, `from - (thickness / 2) * n` with `n = (-u.y, u.x)`: the measured
/// reference moves the start of a 15 px thick line from 400,300 to 398.88,302.24 for H 20.
/// [`transform_shape`] keeps the line live under it and scales the weight and arrowhead width by
/// the thickness factor and the arrowhead length by the length factor.
///
/// `None` (no edit) for another live shape, a degenerate line, or a size that is not finite and
/// positive. Never panics.
pub fn line_frame_scale(live: &LiveShape, new_length: f64, new_thickness: f64) -> Option<Affine> {
    if !new_length.is_finite() || !new_thickness.is_finite() || new_length <= 0.0 || new_thickness <= 0.0 {
        return None;
    }
    let LineFrame { from, u, n, length, thickness } = line_frame(live)?;
    if thickness <= 1e-12 {
        return None;
    }
    let (sa, sp) = (new_length / length, new_thickness / thickness);
    if !sa.is_finite() || !sp.is_finite() {
        return None;
    }
    // M = I + (sa - 1) u u^T + (sp - 1) n n^T, about the pivot P: x' = M x + (P - M P).
    let (ka, kp) = (sa - 1.0, sp - 1.0);
    let a = 1.0 + ka * u[0] * u[0] + kp * n[0] * n[0];
    let b = ka * u[0] * u[1] + kp * n[0] * n[1];
    let d = 1.0 + ka * u[1] * u[1] + kp * n[1] * n[1];
    let pivot = [from[0] - thickness / 2.0 * n[0], from[1] - thickness / 2.0 * n[1]];
    let e = pivot[0] - (a * pivot[0] + b * pivot[1]);
    let f = pivot[1] - (b * pivot[0] + d * pivot[1]);
    let m = [a, b, b, d, e, f];
    m.iter().all(|v| v.is_finite()).then_some(Affine { m })
}

/// Whether `m` scales a live line only along and across itself (a non-trivial [`line_frame_scale`]):
/// its direction and normal map onto themselves with positive factors, not both 1.
fn is_line_frame_scale(live: &LiveShape, m: &[f64; 6]) -> bool {
    let Some(LineFrame { u, n, .. }) = line_frame(live) else { return false };
    let [a, b, c, d, _, _] = *m;
    let map = |v: [f64; 2]| [a * v[0] + c * v[1], b * v[0] + d * v[1]];
    let factor = |v: [f64; 2]| {
        let w = map(v);
        let along = w[0] * v[0] + w[1] * v[1];
        let across = w[0] * -v[1] + w[1] * v[0];
        (along.is_finite() && along > 1e-12 && across.abs() <= 1e-9 * along.max(1.0)).then_some(along)
    };
    match (factor(u), factor(n)) {
        (Some(sa), Some(sp)) => (sa - 1.0).abs() > 1e-12 || (sp - 1.0).abs() > 1e-12,
        _ => false,
    }
}

/// Applies an affine transform to a shape's path, keeping the live shape when the transform
/// is a translation plus axis-aligned scale (otherwise the shape stops being parametric).
pub fn transform_shape(sh: &mut ShapeLayer, a: &Affine) {
    // Check original arrow dimensions before transforming the path.
    // Parameters already clamped by arrow_line cannot faithfully
    // regenerate the transformed geometry.
    if let Some(LiveShape::ArrowLine { from, to, weight, start, end, width, length, .. }) = sh.live.as_ref()
        && (*start || *end)
    {
        let original_length = (to[0] - from[0]).hypot(to[1] - from[1]);

        if !weight.is_finite()
            || *weight < 0.1
            || !width.is_finite()
            || *width < 1.0
            || !length.is_finite()
            || *length < 1.0
            || !original_length.is_finite()
            || original_length < 1.0
        {
            sh.live = None;
        }
    }

    sh.path = sh.path.transform(a);
    let [m0, m1, m2, m3, tx, ty] = a.m;
    let axis_aligned = m1.abs() < 1e-12 && m2.abs() < 1e-12 && m0 > 0.0 && m3 > 0.0;
    // The path has already received the exact affine transform. Drop live arrow
    // parameters if later edits would regenerate a different, unskewed head.
    if let Some(LiveShape::ArrowLine { from, to, .. }) = sh.live.as_ref()
        && (to[0] - from[0]).hypot(to[1] - from[1]) > 1e-12
        && arrow_axis_scales(a, *from, *to).is_none()
    {
        sh.live = None;
    }
    sh.live = match (sh.live.take(), axis_aligned) {
        (Some(l), true) => {
            let r = |r: [f64; 4]| [r[0] * m0 + tx, r[1] * m3 + ty, r[2] * m0, r[3] * m3];
            let pt = |p: [f64; 2]| [p[0] * m0 + tx, p[1] * m3 + ty];
            Some(match l {
                LiveShape::Rect { rect, radii } => {
                    let k = m0.min(m3);
                    LiveShape::Rect { rect: r(rect), radii: radii.map(|v| v * k) }
                }
                LiveShape::Ellipse { rect } => LiveShape::Ellipse { rect: r(rect) },
                LiveShape::Polygon { rect, sides, star_ratio, corner_radius } => {
                    LiveShape::Polygon { rect: r(rect), sides, star_ratio, corner_radius: corner_radius * m0.min(m3) }
                }
                LiveShape::Triangle { rect, corner_radius } => LiveShape::Triangle { rect: r(rect), corner_radius: corner_radius * m0.min(m3) },
                LiveShape::ArrowLine { from, to, weight, start, end, width, length, concavity } => {
                    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
                    let old_len = dx.hypot(dy);
                    let new_len = (dx * m0).hypot(dy * m3);
                    let perpendicular_scale = if old_len > 0.0 && new_len > 0.0 { m0 * m3 * old_len / new_len } else { m0.min(m3) };
                    LiveShape::ArrowLine {
                        from: pt(from),
                        to: pt(to),
                        weight: weight * perpendicular_scale,
                        start,
                        end,
                        width: width * perpendicular_scale,
                        length: length * if old_len > 0.0 { new_len / old_len } else { m0.min(m3) },
                        concavity,
                    }
                }
                LiveShape::Line { from, to, weight } => {
                    // Live-shape edits regenerate the line's filled bar from its parameters.
                    // Keep the weight in sync with a positive scale of the path, or an
                    // unchanged endpoint edit unexpectedly restores the old thickness (#3063).
                    // A line's width scales perpendicular to its direction.
                    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
                    let old_length = dx.hypot(dy);
                    let new_length = (dx * m0).hypot(dy * m3);
                    let width_scale = if old_length > 0.0 && new_length > 0.0 { m0 * m3 * old_length / new_length } else { m0.min(m3) };
                    LiveShape::Line { from: pt(from), to: pt(to), weight: weight * width_scale }
                }
            })
        }
        // Flips and 90° turns keep rectangles, ellipses and lines live (Image Rotation): the new
        // live box is the mapped box. Polygons/stars would change orientation, so they don't.
        (Some(l), false) if (m1.abs() < 1e-12 && m2.abs() < 1e-12) || (m0.abs() < 1e-12 && m3.abs() < 1e-12) => {
            let pt = |p: [f64; 2]| [m0 * p[0] + m2 * p[1] + tx, m1 * p[0] + m3 * p[1] + ty];
            let r = |r: [f64; 4]| {
                let (p, q) = (pt([r[0], r[1]]), pt([r[0] + r[2], r[1] + r[3]]));
                [p[0].min(q[0]), p[1].min(q[1]), (q[0] - p[0]).abs(), (q[1] - p[1]).abs()]
            };
            let k = (m0.abs() + m1.abs()).min(m2.abs() + m3.abs());
            match l {
                LiveShape::Rect { rect, radii } if radii.iter().all(|v| (v - radii[0]).abs() < 1e-9) => {
                    Some(LiveShape::Rect { rect: r(rect), radii: radii.map(|v| v * k) })
                }
                LiveShape::Ellipse { rect } => Some(LiveShape::Ellipse { rect: r(rect) }),
                LiveShape::Line { from, to, weight } => Some(LiveShape::Line { from: pt(from), to: pt(to), weight: weight * k }),
                LiveShape::ArrowLine { from, to, weight, start, end, width, length, concavity } => {
                    // Flips and quarter-turns can have different axial and perpendicular
                    // scales; using the smaller axis for both loses arrowhead length.
                    let (axial_scale, perpendicular_scale) = arrow_axis_scales(a, from, to).unwrap_or((k, k));
                    Some(LiveShape::ArrowLine {
                        from: pt(from),
                        to: pt(to),
                        weight: weight * perpendicular_scale,
                        start,
                        end,
                        width: width * perpendicular_scale,
                        length: length * axial_scale,
                        concavity,
                    })
                }
                _ => None,
            }
        }
        // Arbitrary rotations and other orthogonal-axis affine transforms also
        // preserve arrow geometry and should keep their editable live parameters.
        (Some(LiveShape::ArrowLine { from, to, weight, start, end, width, length, concavity }), false) => {
            arrow_axis_scales(a, from, to).map(|(axial_scale, perpendicular_scale)| {
                let pt = |p: [f64; 2]| [m0 * p[0] + m2 * p[1] + tx, m1 * p[0] + m3 * p[1] + ty];
                LiveShape::ArrowLine {
                    from: pt(from),
                    to: pt(to),
                    weight: weight * perpendicular_scale,
                    start,
                    end,
                    width: width * perpendicular_scale,
                    length: length * axial_scale,
                    concavity,
                }
            })
        }
        // A plain line under the same transforms (the W and H of a diagonal line, #13250).
        (Some(LiveShape::Line { from, to, weight }), false) => arrow_axis_scales(a, from, to).map(|(_, perpendicular_scale)| {
            let pt = |p: [f64; 2]| [m0 * p[0] + m2 * p[1] + tx, m1 * p[0] + m3 * p[1] + ty];
            LiveShape::Line { from: pt(from), to: pt(to), weight: weight * perpendicular_scale }
        }),
        _ => None,
    };
    // Keep the exact transformed outline. Remove live arrow parameters
    // when minimum-size constraints would alter its regenerated geometry.
    if let Some(LiveShape::ArrowLine { from, to, weight, start, end, width, length, .. }) = sh.live.as_ref()
        && (*start || *end)
    {
        let line_length = (to[0] - from[0]).hypot(to[1] - from[1]);
        if !weight.is_finite()
            || *weight < 0.1
            || !width.is_finite()
            || *width < 1.0
            || !length.is_finite()
            || *length < 1.0
            || !line_length.is_finite()
            || line_length < 1.0
        {
            sh.live = None;
        }
    }
    sh.psd_raw = None;
}

/// Is every anchor and control point of `path` a finite point?
fn finite_path(path: &Path) -> bool {
    path.subpaths.iter().flat_map(|s| &s.knots).all(|k| [k.anchor, k.in_ctrl, k.out_ctrl].iter().all(|p| p.x.is_finite() && p.y.is_finite()))
}

/// `path` through Distort / Perspective (`h`, a projective map of its points: exact for straight
/// segments, the end tangents of curves exact) or, with `warp`, Warp (split where the warp bends
/// it). Refused when the map sends a point to infinity (past a perspective's horizon).
pub(crate) fn map_path(path: &Path, h: Option<&photocraft_algo::transform::Homography>, warp: Option<&photocraft_geom::warp::Warp>) -> Result<Path> {
    let out = match (h, warp) {
        (_, Some(w)) => vector::map::map_path(
            path,
            |p| {
                let (x, y) = w.map(p.x, p.y);
                Point::new(x, y)
            },
            0.1,
        ),
        (Some(h), None) => vector::map::map_points(path, |p| {
            let (x, y) = h.apply(p.x, p.y);
            Point::new(x, y)
        }),
        (None, None) => path.clone(),
    };
    if !finite_path(&out) {
        return Err(EngineError::Other("the distortion sends part of the path out of bounds".into()));
    }
    Ok(out)
}

/// Distort, Perspective or Warp of a shape layer (#3009): the shape stays a shape, its path
/// mapped ([`map_path`]), as in Photoshop. A live rectangle, ellipse, polygon or line becomes a
/// plain path, as its parameters can't describe the distorted outline.
pub(crate) fn map_shape(sh: &mut ShapeLayer, h: Option<&photocraft_algo::transform::Homography>, warp: Option<&photocraft_geom::warp::Warp>) -> Result<()> {
    sh.path = map_path(&sh.path, h, warp)?;
    sh.live = None;
    sh.psd_raw = None;
    Ok(())
}

pub(super) fn shape_info(s: &Session, id: LayerId) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let l = d.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Shape(sh) = &l.content else {
        return Err(EngineError::Other(format!("layer {} is {} {} layer, not a shape layer", id.0, l.content.article(), l.content.kind_name())));
    };
    let bounds = sh.cache.as_ref().map(|c| c.content_bounds()).filter(|r| !r.is_empty()).map(|r| json!([r.x0, r.y0, r.width(), r.height()]));
    Ok(json!({
        "layer": id.0,
        "name": l.name,
        "path": path_json(&sh.path),
        "fill": sh.fill.as_ref().map(fill_json),
        "stroke": sh.stroke.as_ref().map(stroke_json),
        "useAlignedRendering": sh.use_aligned_rendering,
        "live": sh.live.as_ref().map(live_json),
        "kind": sh.live.as_ref().map_or("path", live_kind),
        "bounds": bounds,
    }))
}

/// Edit a shape and refresh its cache as one undoable operation.
pub fn with_shape<R>(s: &mut Session, id: LayerId, label: &str, f: impl FnOnce(&mut ShapeLayer, &mut Layer) -> Result<R>) -> Result<R> {
    if let Some(st) = s.active() {
        let locks = st.doc.effective_locks(id);
        if locks.all || locks.pixels {
            return Err(EngineError::Other("shape layer is locked".into()));
        }
    }
    s.edit(label, |doc, _| {
        // Retain the slot while the callback edits the layer, then refresh with full document resources.
        let path = doc.path_of(id).ok_or(EngineError::NoLayer(id))?;
        let l = doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?;
        if !matches!(l.content, LayerContent::Shape(_)) {
            return Err(EngineError::Other(format!("layer {} is {} {} layer, not a shape layer", id.0, l.content.article(), l.content.kind_name())));
        }
        let LayerContent::Shape(mut sh) = std::mem::replace(&mut l.content, LayerContent::Fill(Fill::Solid(Color::BLACK))) else {
            return Err(EngineError::Other(format!("layer {} is not a shape layer", id.0)));
        };
        let r = f(&mut sh, l);
        if r.is_ok() {
            refresh_shape(doc, &mut sh);
        }
        doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?.content = LayerContent::Shape(sh);
        r
    })
}

fn default_name(kind: &str) -> &'static str {
    match kind {
        "rect" | "rectangle" => "Rectangle",
        "roundedRect" | "roundRect" => "Rounded Rectangle",
        "ellipse" => "Ellipse",
        "polygon" => "Polygon",
        "triangle" => "Triangle",
        "star" => "Star",
        "line" => "Line",
        _ => "Shape",
    }
}

/// The label of a shape addition (`addTo`): Add Shape, or the tool's own step named by
/// `addHistoryName`. Only the Polygon tool's press-time operation names its addition ("Polygon
/// Tool", storytold/photocraft#13320); any other value is refused.
fn addition_history_name(p: &Value, cmd: &str) -> Result<&'static str> {
    match p.get("addHistoryName") {
        None | Some(Value::Null) => Ok("Add Shape"),
        Some(v) if v.as_str() == Some("Polygon Tool") => Ok("Polygon Tool"),
        Some(_) => Err(bad(cmd, "`addHistoryName` must be \"Polygon Tool\"")),
    }
}

/// The optional `useAlignedRendering` param (a shape layer's Align Edges): `None` when omitted.
fn aligned_param(cmd: &str, p: &Value) -> Result<Option<bool>> {
    match p.get("useAlignedRendering") {
        None => Ok(None),
        Some(Value::Bool(enabled)) => Ok(Some(*enabled)),
        Some(_) => Err(bad(cmd, "`useAlignedRendering` must be a boolean")),
    }
}

/// Creates a shape layer, or adds path components to the shape identified by `addTo`.
/// Line Tool additions keep the tool's History name; the Polygon tool's press-time additions take
/// the one `addHistoryName` names ([`addition_history_name`]). Other shape additions use Add Shape.
pub(super) fn shape_create(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "shape.create";
    let add_to = p.get("addTo").and_then(Value::as_u64);
    let default_label = if add_to.is_some() { "Add Shape" } else { "New Shape Layer" };
    let label = super::paths::pen_history_name(p, CMD, default_label)?;
    let add_label = addition_history_name(p, CMD)?;
    let kind = p.get("kind").and_then(Value::as_str).unwrap_or("rect");
    let (path, live) = if kind == "path" {
        let v = p.get("path").ok_or_else(|| bad(CMD, "kind \"path\" needs `path`"))?;
        (parse_path(v).map_err(|e| bad(CMD, e))?, None)
    } else {
        let l = live_from_params(CMD, kind, p, None)?;
        (vector::shapes::live_path(&l), Some(l))
    };
    let (fill, stroke) = new_fill_stroke(s, CMD, p)?;
    vector::flatten::validate_shape(&path, stroke.as_ref()).map_err(|e| bad(CMD, e))?;
    let use_aligned_rendering = aligned_param(CMD, p)?;
    // Add to an existing shape layer with a path operation (Shape tool in combine/subtract… mode).
    if let Some(target) = add_to {
        let op = p.get("op").and_then(Value::as_str).map_or(Some(PathOp::Combine), op_from).ok_or_else(|| bad(CMD, "unknown `op`"))?;
        let id = LayerId(target);
        let label = if kind == "line" && label == "Line Tool" { label } else { add_label };
        with_shape(s, id, label, |sh, _| {
            // An addition keeps the target layer's Align Edges unless the param says otherwise.
            if let Some(enabled) = use_aligned_rendering {
                sh.use_aligned_rendering = enabled;
            }
            for mut sp in path.subpaths {
                // A joined subpath (a hole) belongs to the component before it, which takes `op`.
                if sp.op != PathOp::Join {
                    sp.op = op;
                }
                sh.path.subpaths.push(sp);
            }
            sh.live = None;
            sh.psd_raw = None;
            vector::flatten::validate_shape(&sh.path, sh.stroke.as_ref()).map_err(|e| bad(CMD, e))?;
            Ok(())
        })?;
        return shape_info(s, id);
    }
    let name = p.get("name").and_then(Value::as_str).map(str::to_string);
    let mut sh = ShapeLayer { path, fill, stroke, live, use_aligned_rendering: use_aligned_rendering.unwrap_or(false), ..Default::default() };
    let id = s.edit(label, |doc, active| {
        refresh_shape(doc, &mut sh);
        let name = name.unwrap_or_else(|| doc.next_layer_name(default_name(kind)));
        let id = crate::layer_place::insert_new(doc, *active, Layer::new(name, LayerContent::Shape(sh)), crate::layer_place::Place::AutoEditable);
        *active = Some(id);
        Ok(id)
    })?;
    shape_info(s, id)
}

/// A new shape layer's `fill` (default the foreground colour) and `stroke` (default none).
fn new_fill_stroke(s: &Session, cmd: &str, p: &Value) -> Result<(Option<Fill>, Option<photocraft_doc::ShapeStroke>)> {
    let fg = s.tools.foreground;
    let fgc = Color::rgba(fg[0], fg[1], fg[2], fg[3]);
    let fill = match p.get("fill") {
        Some(v) => parse_fill(v).map_err(|e| bad(cmd, e))?,
        None => Some(Fill::Solid(fgc)),
    };
    let stroke = match p.get("stroke") {
        Some(v) => parse_stroke(v, None, fgc).map_err(|e| bad(cmd, e))?,
        None => None,
    };
    Ok((fill, stroke))
}

/// The Pen options bar's Make: Shape: a new shape layer, as one History step, from the work path
/// or a saved path (`name`), or from an inline `path` (a Pen path still being drawn). The Work
/// Path becomes the shape's path, so it is gone afterwards; a saved path stays. An inline `path`
/// leaves the document's paths alone unless `consumeWorkPath` says it was drawn into the Work
/// Path. Unlike the other path commands, `"work"` never falls back to the active layer's path:
/// that would duplicate the selected shape or vector mask.
pub(super) fn path_to_shape(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "path.toShape";
    let use_aligned_rendering = aligned_param(CMD, p)?.unwrap_or(false);
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.as_str()),
        Some(_) => return Err(bad(CMD, "`name` must be a path name: \"work\", \"layer\" or a saved path's name")),
    };
    let consume_flag = match p.get("consumeWorkPath") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(CMD, "`consumeWorkPath` must be true or false")),
    };
    let (path, consume_work) = match p.get("path").filter(|v| !v.is_null()) {
        Some(_) if name.is_some() => return Err(bad(CMD, "give `name` or `path`, not both")),
        Some(v) => (parse_path(v).map_err(|e| bad(CMD, e))?, consume_flag),
        None if super::is_work(name) => {
            let d = s.active().ok_or(EngineError::NoDocument)?;
            (d.doc.work_path.clone().ok_or_else(|| bad(CMD, "there is no Work Path"))?, true)
        }
        None => (super::resolve_path(s, name)?, false),
    };
    if !path.subpaths.iter().any(|sp| sp.knots.len() >= 2) {
        return Err(bad(CMD, "the path has no segment to make a shape from"));
    }
    let (fill, stroke) = new_fill_stroke(s, CMD, p)?;
    vector::flatten::validate_shape(&path, stroke.as_ref()).map_err(|e| bad(CMD, e))?;
    let layer_name = match p.get("layerName") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) if !n.trim().is_empty() => Some(n.clone()),
        Some(_) => return Err(bad(CMD, "`layerName` must be a name that isn't empty")),
    };
    let mut sh = ShapeLayer { path, fill, stroke, use_aligned_rendering, ..Default::default() };
    // The step the Make Shape button records is named for what it does with the path, as the reference application
    // names it (#12890); a shape layer drawn with a Shape tool keeps "New Shape Layer" (`shape.create`).
    let id = s.edit("Make shape from path", |doc, active| {
        refresh_shape(doc, &mut sh);
        let name = layer_name.unwrap_or_else(|| doc.next_layer_name(default_name("path")));
        let id = crate::layer_place::insert_new(doc, *active, Layer::new(name, LayerContent::Shape(sh)), crate::layer_place::Place::AutoEditable);
        if consume_work {
            doc.work_path = None;
        }
        *active = Some(id);
        Ok(id)
    })?;
    shape_info(s, id)
}

/// The History name of a `shape.edit` of layer `id`: an edit of one arrowhead setting of a line
/// is named after it, "Change Arrowhead End" (#13267). The reference application was measured for
/// End and Width; Start, Length and Concavity follow the same pattern. Rounding a live triangle
/// alone is "Change Rounded Triangle" (#13354); a three-sided Polygon is not a Triangle and keeps
/// "Edit Shape" until the Polygon naming issue lands. Any other edit, several keys at once, or
/// these keys sent to another shape stay "Edit Shape". A lone `transform` of a line that only scales
/// it along and across itself (the options bar's W and H, [`line_frame_scale`]) is "Scale Paths"
/// (#13250).
fn edit_history_name(s: &Session, id: LayerId, p: &Value) -> &'static str {
    const EDIT: &str = "Edit Shape";
    let live = s.active().and_then(|st| st.doc.layer(id)).and_then(|l| match &l.content {
        LayerContent::Shape(sh) => sh.live.as_ref(),
        _ => None,
    });
    let Some(o) = p.as_object() else { return EDIT };
    let mut changed = o.keys().map(String::as_str).filter(|k| !matches!(*k, "layer" | "coalesce") && !k.starts_with("__"));
    let line = matches!(live, Some(LiveShape::Line { .. } | LiveShape::ArrowLine { .. }));
    match (changed.next(), changed.next()) {
        (Some("arrowStart"), None) if line => "Change Arrowhead Start",
        (Some("arrowEnd"), None) if line => "Change Arrowhead End",
        (Some("arrowWidth"), None) if line => "Change Arrowhead Width",
        (Some("arrowLength"), None) if line => "Change Arrowhead Length",
        (Some("arrowConcavity"), None) if line => "Change Arrowhead Concavity",
        (Some("cornerRadius"), None) if matches!(live, Some(LiveShape::Triangle { .. })) => "Change Rounded Triangle",
        // The options bar's W and H of a line (#13250): a resize in the line's own frame.
        (Some("transform"), None) if live.zip(nums::<6>(p, "transform")).is_some_and(|(l, m)| is_line_frame_scale(l, &m)) => "Scale Paths",
        _ => EDIT,
    }
}

pub(super) fn shape_edit(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "shape.edit";
    let id = layer_id(s, p)?;
    let fg = s.tools.foreground;
    let fgc = Color::rgba(fg[0], fg[1], fg[2], fg[3]);
    let name = p.get("name").and_then(Value::as_str).map(str::to_string);
    let label = edit_history_name(s, id, p);
    with_shape(s, id, label, |sh, layer| {
        if let Some(v) = p.get("path") {
            sh.path = parse_path(v).map_err(|e| bad(CMD, e))?;
            sh.live = None;
            sh.psd_raw = None;
        }
        let geom_keys = [
            "kind",
            "rect",
            "radii",
            "radius",
            "sides",
            "starRatio",
            "cornerRadius",
            "from",
            "to",
            "weight",
            "arrowStart",
            "arrowEnd",
            "arrowWidth",
            "arrowLength",
            "arrowConcavity",
        ];
        if geom_keys.iter().any(|k| p.get(*k).is_some()) {
            let kind = p.get("kind").and_then(Value::as_str).map(str::to_string).or_else(|| sh.live.as_ref().map(|l| live_kind(l).to_string()));
            let kind = kind.ok_or_else(|| bad(CMD, "this shape has no live-shape parameters; pass `kind` or `path`"))?;
            // Explicit radii on a plain rectangle keep it a (now rounded) rectangle.
            let kind = if kind == "rect" && radii(p).is_some_and(|r| r.iter().any(|v| *v > 0.0)) { "roundedRect".to_string() } else { kind };
            let l = live_from_params(CMD, &kind, p, sh.live.as_ref())?;
            // A transformed live shape's path may carry nonuniform corner scaling
            // that its scalar radii cannot represent. Re-entering unchanged values
            // must not regenerate the outline and silently discard that geometry.
            if sh.live.as_ref() != Some(&l) {
                sh.path = vector::shapes::live_path(&l);
                sh.live = Some(l);
                sh.psd_raw = None;
            }
        }
        if let Some(m) = nums::<6>(p, "transform") {
            transform_shape(sh, &Affine { m });
        }
        if let Some([dx, dy]) = nums::<2>(p, "move") {
            transform_shape(sh, &Affine::translate(dx, dy));
        }
        if let Some(op) = p.get("op").and_then(Value::as_str) {
            // Operation of the selected subpath(s) (`subpath`: index, default all but the first).
            let op = op_from(op).ok_or_else(|| bad(CMD, format!("unknown op `{op}`")))?;
            match p.get("subpath").and_then(Value::as_u64) {
                Some(i) => sh.path.subpaths.get_mut(i as usize).ok_or_else(|| bad(CMD, "no such subpath"))?.op = op,
                None => sh.path.subpaths.iter_mut().skip(1).for_each(|sp| sp.op = op),
            }
            sh.live = None;
        }
        if let Some(r) = p.get("fillRule").and_then(Value::as_str) {
            sh.path.fill_rule = if r.eq_ignore_ascii_case("evenodd") { FillRule::EvenOdd } else { FillRule::NonZero };
        }
        if let Some(v) = p.get("fill") {
            sh.fill = parse_fill(v).map_err(|e| bad(CMD, e))?;
        }
        if let Some(v) = p.get("stroke") {
            sh.stroke = parse_stroke(v, sh.stroke.clone(), fgc).map_err(|e| bad(CMD, e))?;
        }
        if let Some(enabled) = aligned_param(CMD, p)? {
            sh.use_aligned_rendering = enabled;
        }
        if let Some(n) = name {
            layer.name = n;
        }
        vector::flatten::validate_shape(&sh.path, sh.stroke.as_ref()).map_err(|e| bad(CMD, e))?;
        Ok(())
    })?;
    shape_info(s, id)
}

/// Replace a shape with its document-format cached pixels in one undoable edit.
pub(super) fn shape_rasterize(s: &mut Session, p: &Value) -> Result<Value> {
    let id = layer_id(s, p)?;
    s.edit("Rasterize Shape", |doc, _| {
        let fmt = doc.pixel_format();
        let path = doc.path_of(id).ok_or(EngineError::NoLayer(id))?;
        let l = doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?;
        let mut sh = match std::mem::replace(&mut l.content, LayerContent::Fill(Fill::Solid(Color::BLACK))) {
            LayerContent::Shape(sh) => sh,
            content => {
                l.content = content;
                return Err(EngineError::Other(format!("layer {} is not a shape layer", id.0)));
            }
        };
        if sh.cache.is_none() {
            refresh_shape(doc, &mut sh);
        }
        let surface = sh.cache.take().unwrap_or_else(|| photocraft_raster::Surface::new(fmt));
        let surface = if surface.format() == fmt { surface } else { surface.convert(fmt) };
        let l = doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?;
        l.content = LayerContent::Raster(surface);
        l.psd_blocks.retain(|(k, _)| !SHAPE_BLOCKS.contains(&k));
        Ok(())
    })?;
    Ok(json!({ "layer": id.0 }))
}

/// Traces the exact coverage of the shape's path back into plain outlines.
pub(super) fn merge_components(s: &mut Session, p: &Value) -> Result<Value> {
    let tol = f64p(p, "tolerance").unwrap_or(0.1).clamp(0.05, 10.0);
    if let Some(ids) = combine_targets(s, p, &["layer"])? {
        return merge_shape_layers(s, &ids, None, "Merge Shape Components", Some(tol));
    }
    let id = layer_id(s, p)?;
    with_shape(s, id, "Merge Shape Components", |sh, _| bake_components(sh, tol))?;
    shape_info(s, id)
}

/// Bakes `sh`'s path operations into plain combined outlines, traced from the exact coverage.
fn bake_components(sh: &mut ShapeLayer, tol: f64) -> Result<()> {
    sh.path = bake_path(&sh.path, tol)?;
    sh.live = None;
    sh.psd_raw = None;
    Ok(())
}

/// `path` with its path operations baked into plain combined outlines, traced from the exact
/// coverage within `tol` px (Merge Shape Components). An empty area gives an empty path; an
/// inverted path (a vector mask's) stays inverted around the merged area. An open subpath is
/// refused: tracing its fill would close it, or drop a straight one or a lone anchor (a dot under
/// a round or square cap), losing the stroked geometry.
pub fn bake_path(path: &Path, tol: f64) -> Result<Path> {
    if path.subpaths.iter().any(|sp| !sp.closed && !sp.knots.is_empty()) {
        return Err(EngineError::Other("Merge Shape Components needs closed paths: close or delete the open subpaths first".into()));
    }
    // Trace at 4× resolution so the fitted outline follows the anti-aliased edge closely.
    const K: f64 = 4.0;
    let up = Path { inverted: false, ..path.transform(&Affine::scale(K)) };
    let r = vector::fill_rasterizer(&up, vector::DEFAULT_TOLERANCE);
    let Some(b) = r.pixel_bounds() else {
        return Ok(Path { subpaths: Vec::new(), ..path.clone() });
    };
    let b = b.inflate(2);
    if u64::from(b.width()) * u64::from(b.height()) > 400_000_000 {
        return Err(EngineError::Other("shape too large to merge".into()));
    }
    let cov = r.render(b);
    let traced = vector::trace::trace_mask(&cov, b, 0.0, tol * K);
    Ok(Path { inverted: path.inverted, ..traced.transform(&Affine::scale(1.0 / K)) })
}

/// The shape layers Layer › Combine Shapes merges into one: with none of the `narrow` params
/// given and two or more shape layers selected, those layers bottom-to-top (other selected layers
/// are left alone). `None` keeps the single-layer behaviour (acting on one layer's components).
fn combine_targets(s: &Session, p: &Value, narrow: &[&str]) -> Result<Option<Vec<LayerId>>> {
    if narrow.iter().any(|k| p.get(*k).is_some()) {
        return Ok(None);
    }
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let sel = d.selected_layers();
    let ids = crate::layer_multi_cmds::top_level(&d.doc, sel);
    let ids: Vec<LayerId> = ids.into_iter().filter(|id| d.doc.layer(*id).is_some_and(|l| matches!(l.content, LayerContent::Shape(_)))).collect();
    Ok((ids.len() > 1).then_some(ids))
}

/// Layer › Combine Shapes with several shape layers selected: Photoshop merges them into the
/// top-most one. The bottom layer's components keep their operations; every component of the
/// layers above takes `op` (front shapes subtract, intersect… in stacking order), or, with no
/// `op` (Merge Shape Components), keeps its own with each layer's first component combined, and
/// the result is then baked with tolerance `bake`. The other layers are removed; one history step.
fn merge_shape_layers(s: &mut Session, ids: &[LayerId], op: Option<PathOp>, label: &str, bake: Option<f64>) -> Result<Value> {
    let (&keep, _) = ids.split_last().ok_or_else(|| EngineError::Other("Combine Shapes needs two or more shape layers".into()))?;
    // No lock blocks the four Combine Shapes operations; the result is the top layer, with its own locks (#18452).
    // Merge Shape Components was not measured and still refuses.
    if let Some(st) = s.active().filter(|_| op.is_none()) {
        for id in ids {
            let locks = st.doc.effective_locks(*id);
            if locks.all || locks.pixels {
                return Err(EngineError::Other("a selected shape layer is locked".into()));
            }
        }
    }
    s.edit(label, |doc, active| {
        let mut path: Option<Path> = None;
        for id in ids {
            let l = doc.layer(*id).ok_or(EngineError::NoLayer(*id))?;
            let LayerContent::Shape(sh) = &l.content else {
                return Err(EngineError::Other(format!("layer {} is not a shape layer", id.0)));
            };
            let Some(acc) = path.as_mut() else {
                path = Some(sh.path.clone());
                continue;
            };
            for (j, sp) in sh.path.subpaths.iter().enumerate() {
                let mut sp = sp.clone();
                sp.op = match op {
                    Some(op) => op,
                    None if j == 0 => PathOp::Combine,
                    None => sp.op,
                };
                acc.subpaths.push(sp);
            }
        }
        let path = path.ok_or_else(|| EngineError::Other("Combine Shapes needs two or more shape layers".into()))?;
        let l = doc.layer(keep).ok_or(EngineError::NoLayer(keep))?;
        let LayerContent::Shape(sh) = &l.content else {
            return Err(EngineError::Other(format!("layer {} is not a shape layer", keep.0)));
        };
        let mut merged = ShapeLayer { path, live: None, psd_raw: None, cache: None, ..sh.clone() };
        if let Some(tol) = bake {
            bake_components(&mut merged, tol)?;
        }
        vector::flatten::validate_shape(&merged.path, merged.stroke.as_ref()).map_err(|e| bad(label, e))?;
        refresh_shape(doc, &mut merged);
        let l = doc.layer_mut(keep).ok_or(EngineError::NoLayer(keep))?;
        l.content = LayerContent::Shape(merged);
        // The four Combine Shapes operations show their result even if the top layer was hidden.
        if op.is_some() {
            l.visible = true;
        }
        for id in ids.iter().filter(|id| **id != keep) {
            doc.remove(*id);
        }
        *active = Some(keep);
        Ok(())
    })?;
    crate::layer_multi_cmds::reselect(s, vec![keep], Some(keep));
    shape_info(s, keep)
}

/// Layer › Combine Shapes › Unite / Subtract Front Shape / Intersect / Exclude: merges the
/// selected shape layers with `op` ([`merge_shape_layers`]), or with one layer (or an explicit
/// `layer`/`subpath`) sets the operation of that layer's components (`shape.edit`'s `op`).
pub(super) fn combine_shapes(s: &mut Session, p: &Value, op: &str, label: &str) -> Result<Value> {
    if let Some(ids) = combine_targets(s, p, &["layer", "subpath"])? {
        let op = op_from(op).ok_or_else(|| EngineError::Other(format!("unknown op `{op}`")))?;
        return merge_shape_layers(s, &ids, Some(op), label, None);
    }
    shape_edit(s, &with(p, "op", json!(op)))
}

pub(super) fn selection_to_shape(s: &mut Session, p: &Value) -> Result<Value> {
    let tol = f64p(p, "tolerance").or_else(|| f64p(p, "simplifyTolerance")).unwrap_or(2.0).clamp(0.5, 10.0);
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let area = d.doc.bounds();
    let mask = sel::mask_from_surface(d.doc.selection.as_ref(), area);
    let path = vector::trace::trace_mask(&mask, area, 0.0, tol);
    let mut q = json!({ "kind": "path", "path": path_json(&path) });
    for k in ["fill", "name", "stroke"] {
        if let Some(v) = p.get(k) {
            q[k] = v.clone();
        }
    }
    shape_create(s, &q)
}

#[cfg(test)]
#[path = "triangle_layer_name_tests.rs"]
mod triangle_layer_name_tests;

#[cfg(test)]
#[path = "triangle_box_geometry_tests.rs"]
mod triangle_box_geometry_tests;

#[cfg(test)]
#[path = "combine_shapes_locked_layers_tests.rs"]
mod combine_shapes_locked_layers_tests;

#[cfg(test)]
mod arrow_affine_regression_tests {
    use super::*;

    #[test]
    fn forty_five_degree_rotation_retains_live_arrow_and_geometry() {
        let live =
            LiveShape::ArrowLine { from: [0.0, 0.0], to: [100.0, 0.0], weight: 8.0, start: false, end: true, width: 31.0, length: 31.0, concavity: 50.0 };
        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };
        let mut a = Affine::translate(0.0, 0.0);
        let c = std::f64::consts::FRAC_PI_4.cos();
        let s = std::f64::consts::FRAC_PI_4.sin();
        a.m = [c, s, -s, c, 0.0, 0.0];
        transform_shape(&mut sh, &a);
        let Some(LiveShape::ArrowLine { width, length, .. }) = sh.live.as_ref() else {
            panic!("Arrow must remain parametrically editable after 45-degree rotation");
        };
        assert!((*width - 31.0).abs() < 1e-9);
        assert!((*length - 31.0).abs() < 1e-9);
        let rebuilt = vector::shapes::live_path(sh.live.as_ref().unwrap());
        assert_eq!(sh.path.subpaths.len(), rebuilt.subpaths.len());
        for (existing, generated) in sh.path.subpaths.iter().zip(rebuilt.subpaths.iter()) {
            assert_eq!(existing.knots.len(), generated.knots.len());
            for (a, b) in existing.knots.iter().zip(generated.knots.iter()) {
                assert!((a.anchor.x - b.anchor.x).abs() < 1e-8);
                assert!((a.anchor.y - b.anchor.y).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn subpixel_scale_keeps_transformed_path_but_drops_unreproducible_live_parameters() {
        let live = LiveShape::ArrowLine { from: [0.0, 0.0], to: [100.0, 0.0], weight: 5.0, start: false, end: true, width: 31.0, length: 31.0, concavity: 0.0 };
        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };
        let mut a = Affine::translate(0.0, 0.0);
        a.m = [0.01, 0.0, 0.0, 0.01, 0.0, 0.0];

        let expected_path = sh.path.transform(&a);
        transform_shape(&mut sh, &a);

        assert_eq!(sh.path, expected_path);
        assert!(sh.live.is_none());
    }

    #[test]
    fn headless_arrow_survives_nonuniform_diagonal_scale() {
        let live =
            LiveShape::ArrowLine { from: [0.0, 0.0], to: [100.0, 100.0], weight: 5.0, start: false, end: false, width: 52.0, length: 50.0, concavity: 0.0 };

        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };

        let mut a = Affine::translate(0.0, 0.0);
        a.m = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];

        let expected_path = sh.path.transform(&a);
        transform_shape(&mut sh, &a);

        assert_eq!(sh.path, expected_path);
        assert!(sh.live.is_none());
    }

    #[test]
    fn zero_length_headless_arrow_survives_scale() {
        let live = LiveShape::ArrowLine { from: [0.0, 0.0], to: [0.0, 0.0], weight: 5.0, start: false, end: false, width: 52.0, length: 50.0, concavity: 0.0 };

        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };

        let mut a = Affine::translate(0.0, 0.0);
        a.m = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];

        let expected_path = sh.path.transform(&a);
        transform_shape(&mut sh, &a);

        assert_eq!(sh.path, expected_path);
        assert!(matches!(sh.live, Some(LiveShape::ArrowLine { start: false, end: false, .. })));
    }

    #[test]
    fn headless_short_arrow_remains_editable_after_scaling() {
        let live = LiveShape::ArrowLine { from: [0.0, 0.0], to: [0.5, 0.0], weight: 0.05, start: false, end: false, width: 31.0, length: 31.0, concavity: 0.0 };
        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };

        let mut a = Affine::translate(0.0, 0.0);
        a.m = [0.5, 0.0, 0.0, 0.5, 0.0, 0.0];

        let expected = sh.path.transform(&a);
        transform_shape(&mut sh, &a);

        assert_eq!(sh.path, expected);
        assert!(matches!(sh.live, Some(LiveShape::ArrowLine { start: false, end: false, .. })));
    }

    #[test]
    fn scale_above_minimum_still_keeps_live_arrow_editable() {
        let live = LiveShape::ArrowLine { from: [0.0, 0.0], to: [100.0, 0.0], weight: 5.0, start: false, end: true, width: 31.0, length: 31.0, concavity: 0.0 };
        let mut sh = ShapeLayer { path: vector::shapes::live_path(&live), live: Some(live), ..ShapeLayer::default() };
        let mut a = Affine::translate(0.0, 0.0);
        a.m = [0.5, 0.0, 0.0, 0.5, 0.0, 0.0];

        transform_shape(&mut sh, &a);

        let Some(LiveShape::ArrowLine { width, length, .. }) = sh.live else {
            panic!("Ordinary scaling must preserve editable arrow parameters");
        };

        assert!((width - 15.5).abs() < 1e-9);
        assert!((length - 15.5).abs() < 1e-9);
    }

    #[test]
    fn reflected_horizontal_arrow_uses_axial_scale_for_head_length() {
        let mut a = Affine::translate(0.0, 0.0);
        a.m = [-2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (axial, perpendicular) = arrow_axis_scales(&a, [0.0, 0.0], [100.0, 0.0]).unwrap();
        assert!((axial - 2.0).abs() < 1e-10);
        assert!((perpendicular - 1.0).abs() < 1e-10);
    }

    #[test]
    fn anisotropic_diagonal_arrow_cannot_remain_parametric() {
        let mut a = Affine::translate(0.0, 0.0);
        a.m = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert!(arrow_axis_scales(&a, [0.0, 0.0], [100.0, 100.0]).is_none());
    }

    #[test]
    fn uniform_scale_preserves_diagonal_arrow_axes() {
        let mut a = Affine::translate(0.0, 0.0);
        a.m = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let (axial, perpendicular) = arrow_axis_scales(&a, [0.0, 0.0], [100.0, 100.0]).unwrap();
        assert!((axial - 2.0).abs() < 1e-10);
        assert!((perpendicular - 2.0).abs() < 1e-10);
    }
}
