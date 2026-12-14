//! Edit › Transform › Warp, Layer › Smart Objects › Warp and split warps.
//!
//! A warp is a [`Warp`] (preset style + bend/distortions, or a custom bicubic Bezier mesh)
//! defined over a source box in document space. Pixel layers are resampled once
//! (`photocraft_algo::warp`); smart objects store the warp in their source space and re-render
//! from the source, so editing a smart object's warp never degrades it.
//!
//! The split and grid commands edit a mesh: either one passed in (`"warp"`, returned edited —
//! what the Free Transform warp UI uses) or the active smart object's stored warp (a history step).

use photocraft_algo::transform::{Homography, Interp};
use photocraft_algo::warp::{Fold, Outline, warp_mesh_gray_with, warp_mesh_surface_outline, warp_mesh_surface_with};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, Locks, Rect};
use photocraft_geom::warp::{BezierMesh, Warp, WarpStyle};
use photocraft_raster::{Interrupt, Surface};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_layer(s: &Session) -> std::result::Result<(), String> {
    s.active().and_then(|d| d.active_layer).map(|_| ()).ok_or_else(|| "no active layer".into())
}

/// Edit › Transform › Warp takes one layer: not several, not one that linked layers move with, and not a group, the
/// targets the menu greys (#18500). Artboards keep their state, as in the menu rule. Not measured, so as before: a
/// smart object, type or shape layer among several selected layers, and a linked partner that is hidden or locked.
fn one_warp_target(s: &Session) -> std::result::Result<(), String> {
    const ONE_LAYER: &str = "Warp works on one layer at a time: select a single layer";
    has_layer(s)?;
    let st = s.active().ok_or("no document")?;
    let doc = &st.doc;
    // A group is refused whatever is selected with it.
    if st.active_layer.and_then(|id| doc.layer(id)).is_some_and(|layer| layer.is_group() && layer.artboard().is_none()) {
        return Err("Warp doesn't work on a group".into());
    }
    let targets = crate::transform_cmds::selection_targets(st);
    if targets.len() > 1 {
        let unmeasured =
            |id: &LayerId| doc.layer(*id).is_some_and(|l| matches!(l.content, LayerContent::Smart(_) | LayerContent::Text(_) | LayerContent::Shape(_)));
        return if targets.iter().any(unmeasured) { Ok(()) } else { Err(ONE_LAYER.into()) };
    }
    if targets.first() != st.active_layer.as_ref() {
        return Err(ONE_LAYER.into());
    }
    let plain = |id: &LayerId| doc.path_of(*id).is_some_and(|path| doc.shown_at(&path) && doc.locks_at(&path) == Locks::default());
    let mut partners = crate::transform_cmds::box_targets(doc, &targets).into_iter().filter(|id| !targets.contains(id)).peekable();
    if partners.peek().is_some() && partners.all(|id| plain(&id)) {
        return Err(ONE_LAYER.into());
    }
    Ok(())
}

fn active_smart(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document")?;
    match d.active_layer.and_then(|id| d.doc.layer(id)).map(|l| &l.content) {
        Some(LayerContent::Smart(_)) => Ok(()),
        _ => Err("the active layer is not a smart object".into()),
    }
}

fn rect_f(r: Rect) -> [f64; 4] {
    [f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1)]
}

/// `p` through a projective map: a smart object's placement (affine, or Distort / Perspective).
fn hom_apply(h: &Homography, p: [f64; 2]) -> [f64; 2] {
    let (x, y) = h.apply(p[0], p[1]);
    [x, y]
}

/// The box a warp of `layer` starts from (Free Transform's frame).
/// For a warped smart object that is its (unwarped) source box, so re-warping replaces the warp
/// over the same frame.
pub fn warp_bounds(doc: &Document, layer: &Layer) -> Rect {
    if let LayerContent::Smart(sm) = &layer.content
        && let Some(w) = &sm.warp
    {
        let t = crate::smart_cmds::placement(sm);
        let c = [[w.bounds[0], w.bounds[1]], [w.bounds[2], w.bounds[1]], [w.bounds[2], w.bounds[3]], [w.bounds[0], w.bounds[3]]].map(|p| hom_apply(&t, p));
        let b = c.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]);
        return Rect::new(b[0].round() as i32, b[1].round() as i32, b[2].round() as i32, b[3].round() as i32);
    }
    crate::transform_cmds::transform_bounds(doc, layer)
}

/// A smart object's stored warp expressed in document space (for editing), if it has one. Under a
/// placement that only scales and moves, a preset (Arc … Twist) stays that preset with its Bend,
/// H, V and orientation over the placed box (#12491), and a cylinder stays a cylinder with its
/// seven values in document space, so Warp mode shows their own handles and a commit stores the
/// style again. Under any other placement it is its mesh, a custom warp, like a stored custom one.
pub fn smart_warp_doc_space(layer: &Layer) -> Option<Warp> {
    let LayerContent::Smart(sm) = &layer.content else { return None };
    let w = sm.warp.as_ref()?;
    let t = crate::smart_cmds::placement(sm);
    let corners = [[w.bounds[0], w.bounds[1]], [w.bounds[2], w.bounds[1]], [w.bounds[2], w.bounds[3]], [w.bounds[0], w.bounds[3]]].map(|p| hom_apply(&t, p));
    let b = corners.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]);
    if let Some(c) = cylinder_through(w, &t, b) {
        return Some(c);
    }
    if let Some(p) = preset_through(w, &t, b) {
        return Some(p);
    }
    let mesh = w.to_mesh(1, 1).map_points(|p| hom_apply(&t, p));
    Some(Warp::custom(mesh, b))
}

/// A stored preset warp `w` under a placement `h` that only scales and moves, over its placed box
/// `b`: the same style, Bend, H, V and orientation, as a preset is defined relative to its box
/// (#12491). `None` for Custom, None and Cylinder, and under any other placement.
fn preset_through(w: &Warp, h: &Homography, b: [f64; 4]) -> Option<Warp> {
    let m = h.0;
    let axis_aligned = m[8] != 0.0 && m[1] == 0.0 && m[3] == 0.0 && m[6] == 0.0 && m[7] == 0.0;
    let (sx, sy) = (m[0] / m[8], m[4] / m[8]);
    if matches!(w.style, WarpStyle::None | WarpStyle::Custom | WarpStyle::Cylinder) || !axis_aligned || !(sx > 0.0 && sy > 0.0) {
        return None;
    }
    // The arc family is defined by its box's aspect (it stays circular in pixels), so over an uneven
    // scale the preset would be a different shape from the stored one drawn through the placement.
    let arc_family = matches!(
        w.style,
        WarpStyle::Arc | WarpStyle::Arch | WarpStyle::Bulge | WarpStyle::ArcLower | WarpStyle::ArcUpper | WarpStyle::ShellLower | WarpStyle::ShellUpper
    );
    if arc_family && (sx - sy).abs() > 1e-9 * sx.max(sy) {
        return None;
    }
    Some(Warp { bounds: b, mesh: None, values: Vec::new(), ..w.clone() })
}

/// Parses the warp params: a full `"warp"` object, or `"style"` (+ `"bend"`, `"hDistort"`,
/// `"vDistort"`, `"vertical"`; `"values"` for a cylinder), `"mesh"` and `"grid"` over `rect`.
pub fn warp_from_params(cmd: &str, p: &Value, rect: [f64; 4]) -> Result<Warp> {
    if let Some(w) = p.get("warp") {
        let mut w: Warp = serde_json::from_value(w.clone()).map_err(|e| bad(cmd, format!("bad `warp`: {e}")))?;
        // A cylinder is its values: the mesh is rebuilt from them, whatever was passed.
        if w.style == WarpStyle::Cylinder {
            if w.vertical || w.h_distort != 0.0 || w.v_distort != 0.0 {
                return Err(bad(cmd, CYLINDER_SHAPE));
            }
            w = Warp::cylinder(&w.values, w.bounds).ok_or_else(|| bad(cmd, CYLINDER_VALUES))?;
        }
        if w.mesh.as_ref().is_some_and(|m| !m.is_valid()) {
            return Err(bad(cmd, "malformed warp mesh"));
        }
        return Ok(w);
    }
    let num = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d);
    let style = match p.get("style").and_then(Value::as_str) {
        Some(st) => WarpStyle::parse(st).ok_or_else(|| bad(cmd, format!("unknown warp style \"{st}\"")))?,
        None if p.get("mesh").is_some() || p.get("grid").is_some() => WarpStyle::Custom,
        None => return Err(bad(cmd, "pass `style` (arc, flag, …, custom), `mesh` or `warp`")),
    };
    let mut w = Warp::preset(style, num("bend", 50.0), rect);
    w.h_distort = num("hDistort", 0.0);
    w.v_distort = num("vDistort", 0.0);
    w.vertical = p.get("vertical").and_then(Value::as_bool).unwrap_or(false);
    if style == WarpStyle::Cylinder {
        if w.vertical || w.h_distort != 0.0 || w.v_distort != 0.0 {
            return Err(bad(cmd, CYLINDER_SHAPE));
        }
        let values: Option<Vec<f64>> = p.get("values").and_then(Value::as_array).and_then(|a| a.iter().map(Value::as_f64).collect());
        return values.and_then(|v| Warp::cylinder(&v, rect)).ok_or_else(|| bad(cmd, CYLINDER_VALUES));
    }
    if style == WarpStyle::Custom {
        let mesh = match p.get("mesh") {
            Some(m) => {
                let m: BezierMesh = serde_json::from_value(m.clone()).map_err(|e| bad(cmd, format!("bad `mesh`: {e}")))?;
                if !m.is_valid() {
                    return Err(bad(cmd, "malformed mesh (need (3·cols+1)×(3·rows+1) points and knots 0..1)"));
                }
                m
            }
            None => {
                let g = p.get("grid").and_then(Value::as_array);
                let at = |i: usize| g.and_then(|a| a.get(i)).and_then(Value::as_u64).unwrap_or(1) as usize;
                BezierMesh::identity(rect, at(0), at(1))
            }
        };
        w.mesh = Some(mesh);
    }
    Ok(w)
}

const CYLINDER_VALUES: &str =
    "a cylinder needs `values`: seven numbers [left, bottom, right, top, top depth, bottom depth, wrap 0..1], the right silhouette right of the left one";
const CYLINDER_SHAPE: &str = "a cylinder is horizontal, with no hDistort or vDistort";

/// The cylinder `w` carried through `h` over the box `b` (its warp box's image), when `h` only
/// scales and moves: the silhouettes and edges map, and the ellipses' depth, in units of the half
/// axis, follows the change of aspect. `None` for any other map (rotated, skewed, flipped, in
/// perspective), or when `w` is not a cylinder: the mesh is the only way to carry it then.
fn cylinder_through(w: &Warp, h: &Homography, b: [f64; 4]) -> Option<Warp> {
    let m = h.0;
    let axis_aligned = m[8] != 0.0 && m[1] == 0.0 && m[3] == 0.0 && m[6] == 0.0 && m[7] == 0.0;
    let (sx, sy) = (m[0] / m[8], m[4] / m[8]);
    if w.style != WarpStyle::Cylinder || !axis_aligned || !(sx > 0.0 && sy > 0.0) {
        return None;
    }
    let v: [f64; 7] = w.values.as_slice().try_into().ok()?;
    let (x, y) = (|v: f64| sx * v + m[2] / m[8], |v: f64| sy * v + m[5] / m[8]);
    let k = sy / sx;
    Warp::cylinder(&[x(v[0]), y(v[1]), x(v[2]), y(v[3]), v[4] * k, v[5] * k, v[6]], b)
}

/// A document-space cylinder `w` stored on a smart object, whose placement's inverse is `inv` and
/// whose warp box `w.bounds` lands on `sb` in source space. A placement that only scales and
/// moves keeps it a cylinder (written to PSD as one, [`cylinder_through`]). Otherwise (rotated,
/// skewed, flipped, in perspective) it becomes its mesh, a custom warp.
fn cylinder_in_source(w: &Warp, inv: &Homography, sb: [f64; 4]) -> Option<Warp> {
    if let Some(c) = cylinder_through(w, inv, sb) {
        return Some(c);
    }
    let mesh = w.to_mesh(1, 1).map_points(|p| hom_apply(inv, p));
    Some(Warp::custom(mesh, sb))
}

/// Whether `w` is exactly what Warp mode shows for `layer`'s stored cylinder
/// ([`smart_warp_doc_space`]): the same cylinder over the same box, or its mesh (what a rotated
/// placement shows, and what Warp mode showed before it had a cylinder editor), so committing it
/// untouched changes nothing. Stored as a custom warp instead, the cylinder would be lost, as a
/// PSD keeps it only as `warpCylinder` (#4112).
fn is_stored_cylinder(layer: &Layer, w: &Warp) -> bool {
    let LayerContent::Smart(sm) = &layer.content else { return false };
    if sm.warp.as_ref().is_none_or(|s| s.style != WarpStyle::Cylinder) {
        return false;
    }
    let Some(shown) = smart_warp_doc_space(layer) else { return false };
    let Some(o) = shown.mesh.as_ref() else { return false };
    let tol = 1e-6 * (1.0 + o.points.iter().flatten().chain(&shown.bounds).fold(0.0f64, |a, v| a.max(v.abs())));
    let near = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol);
    // A cylinder's depths and wrap are dimensionless: at a large document offset the coordinate
    // tolerance would pass off a change of wrap as none.
    let near_values =
        |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).enumerate().all(|(i, (x, y))| (x - y).abs() <= if i < 4 { tol } else { 1e-9 });
    match (w.style, w.mesh.as_ref()) {
        (WarpStyle::Cylinder, _) => shown.style == WarpStyle::Cylinder && near(&shown.bounds, &w.bounds) && near_values(&shown.values, &w.values),
        (WarpStyle::Custom, Some(m)) => {
            o.us == m.us && o.vs == m.vs && near(&shown.bounds, &w.bounds) && near(o.points.as_flattened(), m.points.as_flattened())
        }
        _ => false,
    }
}

/// A Background is turned into a normal layer by the caller first
/// ([`crate::extra_cmds::background_to_layer`]).
/// `Err(Cancelled)` once `ctl` is cancelled: between the steps of a warp that don't check it.
fn cancelled(ctl: &Interrupt) -> Result<()> {
    if ctl.cancelled() { Err(EngineError::Cancelled) } else { Ok(()) }
}

/// `ctl` reports progress and cancels (`Err(Cancelled)`, the layer left half-done for the caller
/// to discard). `outline` is how a pixel layer's warped edge meets the transparency.
#[allow(clippy::too_many_arguments)]
fn warp_layer(
    doc_sel: Option<&Surface>,
    group: Locks,
    l: &mut Layer,
    w: &Warp,
    rect: Rect,
    (interp, outline): (Interp, Outline),
    frames: Option<&Frames>,
    ctl: &Interrupt,
) -> Result<()> {
    let locks = l.locks.union(group);
    if locks.position || locks.all {
        return Err(EngineError::Other(format!("layer \"{}\" is locked", l.name)));
    }
    // The layer's own pixels decide the kernel (#17577); a group passes the choice on to each child.
    let interp = l.surface().map_or(interp, |s| photocraft_algo::warp::warp_interp(interp, s.format()));
    let map = |x: f64, y: f64| w.map(x, y);
    // A selection limits the linked mask exactly as it limits the pixels (#4175, as Free Transform
    // and Perspective Warp do, #3083); a layer that moves whole takes its whole mask along.
    let mask_sel = doc_sel.filter(|_| !crate::transform_cmds::moves_whole(l));
    // The masks (and so a fill's frame) move, but a fill layer's cached render isn't warped:
    // drop it, the fill re-renders from its model.
    l.fill_cache = None;
    match &mut l.content {
        LayerContent::Group(g) => {
            for c in g.children.iter_mut() {
                warp_layer(None, locks, c, w, rect, (interp, outline), frames, ctl)?;
            }
        }
        LayerContent::Text(_) => return Err(EngineError::Other("Warp needs rasterized type (or use Type › Warp Text)".into())),
        // The path is warped and the shape stays a shape (#3009).
        LayerContent::Shape(sh) => crate::vector_cmds::map_shape(sh, None, Some(w))?,
        LayerContent::Smart(sm) => {
            // Store in source space: undo the placement (affine, or Distort / Perspective) around the warp.
            let inv = crate::smart_cmds::placement(sm).inverse().ok_or_else(|| EngineError::Other("the smart object's transform is degenerate".into()))?;
            let corners =
                [[w.bounds[0], w.bounds[1]], [w.bounds[2], w.bounds[1]], [w.bounds[2], w.bounds[3]], [w.bounds[0], w.bounds[3]]].map(|p| hom_apply(&inv, p));
            let sb = corners.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]);
            let src_warp = match w.style {
                WarpStyle::None => None,
                WarpStyle::Custom => {
                    let mesh = w.to_mesh(1, 1).map_points(|p| hom_apply(&inv, p));
                    // A `mesh` parameter's knots span the contents, not the warp box's image (#4113).
                    match frames.and_then(|f| f.get(&l.id)).and_then(|&c| content_frame_warp(&mesh, c, sb)) {
                        Some(cw) => Some(cw),
                        None => Some(Warp::custom(mesh, sb)),
                    }
                }
                WarpStyle::Cylinder => cylinder_in_source(w, &inv, sb),
                _ => Some(Warp { bounds: sb, mesh: None, ..w.clone() }),
            };
            sm.warp = src_warp.filter(|w| !w.is_identity());
            // Fallback appearance for sources that can't be re-rendered.
            if let Some(c) = &mut sm.cache {
                *c = warp_mesh_surface_with(c, rect, &map, Fold::IN_PLACE, interp, ctl).ok_or(EngineError::Cancelled)?;
            }
            if let Some(m) = &mut sm.filter_mask {
                m.surface = warp_mesh_gray_with(&m.surface, &map, Fold::IN_PLACE, interp);
            }
        }
        _ => {
            if let Some(surf) = l.surface_mut() {
                // The hard outline is measured on 8 and 16 bit RGB; 32 bit and other modes keep
                // the antialiased one.
                let fmt = surf.format();
                let measured = fmt.mode == photocraft_color::ColorMode::Rgb && fmt.sample != photocraft_color::SampleType::F32;
                let outline = if measured { outline } else { Outline::Antialiased };
                *surf = match doc_sel {
                    Some(sel) => {
                        let (lifted, mut rest) = crate::transform_cmds::split_selected(surf, sel)?;
                        let moved = warp_mesh_surface_outline(&lifted, rect, &map, Fold::IN_PLACE, interp, outline, ctl).ok_or(EngineError::Cancelled)?;
                        cancelled(ctl)?;
                        crate::transform_cmds::composite_over(&mut rest, &moved);
                        rest.prune();
                        rest
                    }
                    None => {
                        // Content outside the warp box stays where it is.
                        let warped = warp_mesh_surface_outline(surf, rect, &map, Fold::IN_PLACE, interp, outline, ctl).ok_or(EngineError::Cancelled)?;
                        cancelled(ctl)?;
                        // Tiles are shared, so a surface that has alpha already costs nothing to copy.
                        let mut rest = if fmt.alpha { surf.clone() } else { surf.convert(photocraft_color::PixelFormat::new(fmt.mode, fmt.sample, true)) };
                        crate::pixels::try_clear_surface(&mut rest, rect, None)?;
                        if rest.content_bounds().is_empty() {
                            // The box held all of the layer: the warp is the whole result.
                            warped
                        } else {
                            cancelled(ctl)?;
                            crate::transform_cmds::composite_over(&mut rest, &warped);
                            rest.prune();
                            rest
                        }
                    }
                };
            }
        }
    }
    if let Some(m) = l.mask.as_mut()
        && m.linked
    {
        // The mask follows the pixels, the part on top of a fold included.
        let whole = |m: &Surface| Ok(warp_mesh_gray_with(m, &map, Fold::IN_PLACE, interp));
        m.surface = match mask_sel {
            Some(sel) => crate::transform_cmds::move_gray_selected(
                &m.surface,
                sel,
                &|lifted, src| warp_mesh_surface_with(lifted, src, &map, Fold::IN_PLACE, interp, ctl).ok_or(EngineError::Cancelled),
                &whole,
            )?,
            None => whole(&m.surface)?,
        };
    }
    if let Some(vm) = l.vector_mask.as_mut()
        && vm.linked
    {
        vm.path = crate::vector_cmds::map_path(&vm.path, None, Some(w))?;
    }
    Ok(())
}

/// Source boxes of the smart objects under a warped layer, by layer id.
type Frames = std::collections::HashMap<LayerId, [f64; 4]>;

fn source_frames(doc: &Document, l: &Layer, out: &mut Frames) {
    match &l.content {
        LayerContent::Group(g) => g.children.iter().for_each(|c| source_frames(doc, c, out)),
        LayerContent::Smart(sm) => {
            if let Some(b) = crate::smart_cmds::source_box(doc, sm) {
                out.insert(l.id, b);
            }
        }
        _ => {}
    }
}

/// Rescales `knots` (spanning the box starting at `c0`, `cs` long) to span the frame `t0`, `ts`
/// (which contains it). Returns the knots and whether the frame extends past the box at the start / end.
fn reframe_knots(knots: &[f64], c0: f64, cs: f64, t0: f64, ts: f64) -> (Vec<f64>, bool, bool) {
    let pre = (c0 - t0) / ts > 1e-9;
    let post = (t0 + ts - (c0 + cs)) / ts > 1e-9;
    let mut out: Vec<f64> = Vec::with_capacity(knots.len() + 2);
    if pre {
        out.push(0.0);
    }
    out.extend(knots.iter().map(|k| (c0 + k * cs - t0) / ts));
    if post {
        out.push(1.0);
    }
    // Keep the ends exactly 0 and 1.
    if let Some(f) = out.first_mut() {
        *f = 0.0;
    }
    if let Some(l) = out.last_mut() {
        *l = 1.0;
    }
    (out, pre, post)
}

/// `items` with three more copies of the first / last one at the front (`pre`) / back (`post`).
fn pad<T: Clone>(items: &[T], pre: bool, post: bool) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity(items.len() + 6);
    if pre {
        out.extend(std::iter::repeat_n(items.first()?.clone(), 3));
    }
    out.extend_from_slice(items);
    if post {
        out.extend(std::iter::repeat_n(items.last()?.clone(), 3));
    }
    Some(out)
}

/// A stored smart-object warp from `mesh` (points in source space) whose knots span the source
/// box `c`: the knots are re-expressed over the frame `hull(c, b)` (`b` = the warp box's image in
/// source space), with a degenerate patch padding every side where the frame extends past `c`.
/// The surface over `c` is exactly the mesh's (#4113).
fn content_frame_warp(mesh: &BezierMesh, c: [f64; 4], b: [f64; 4]) -> Option<Warp> {
    let t = [c[0].min(b[0]), c[1].min(b[1]), c[2].max(b[2]), c[3].max(b[3])];
    let (cw, ch) = (c[2] - c[0], c[3] - c[1]);
    if !(cw > 0.0 && ch > 0.0 && t.iter().all(|v| v.is_finite())) {
        return None;
    }
    let (us, left, right) = reframe_knots(&mesh.us, c[0], cw, t[0], t[2] - t[0]);
    let (vs, top, bottom) = reframe_knots(&mesh.vs, c[1], ch, t[1], t[3] - t[1]);
    let rows: Vec<Vec<[f64; 2]>> = mesh.points.chunks(mesh.nx()).map(|r| pad(r, left, right)).collect::<Option<_>>()?;
    let rows = pad(&rows, top, bottom)?;
    let m = BezierMesh { us, vs, points: rows.into_iter().flatten().collect() };
    m.is_valid().then(|| Warp::custom(m, t))
}

/// Largest warp frame side: far above any real layer, far below what would exhaust memory.
const MAX_WARP_SIDE: u32 = 100_000;

fn target(s: &Session, cmd: &str, p: &Value) -> Result<(LayerId, Rect)> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = crate::commands::layer_param(s, p)?;
    let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let rect = match p.get("rect").and_then(Value::as_array) {
        Some(r) if r.len() == 4 => {
            let v: Vec<i32> = r.iter().map(|x| x.as_f64().unwrap_or(0.0).round() as i32).collect();
            Rect::new(v[0], v[1], v[2], v[3])
        }
        _ => warp_bounds(&st.doc, layer),
    };
    if rect.is_empty() {
        return Err(bad(cmd, "nothing to warp"));
    }
    let (w, h) = (rect.width(), rect.height());
    if w > MAX_WARP_SIDE || h > MAX_WARP_SIDE {
        return Err(bad(cmd, format!("rect too large for warp: {w} x {h} (max {MAX_WARP_SIDE} per side)")));
    }
    Ok((id, rect))
}

/// The Warp Text settings a transform warp gives a type layer: a preset style (or none) keeps the
/// type editable, as Photoshop's Edit › Transform › Warp on type does (#3004).
fn type_warp(cmd: &str, w: &Warp) -> Result<Option<photocraft_doc::text::TextWarp>> {
    let clamp = |v: f64| if v.is_finite() { v.clamp(-100.0, 100.0) as f32 } else { 0.0 };
    match w.style {
        // A style with no bend or distortion is no Warp Text (#12499): over type the bar offers no
        // None, so Bend, H and V at 0 is how a stored Warp Text is taken off.
        WarpStyle::None => Ok(None),
        _ if w.is_identity() => Ok(None),
        WarpStyle::Custom => Err(bad(cmd, "type can only take a warp style (arc, flag, …); a custom mesh needs rasterized type")),
        WarpStyle::Cylinder => Err(bad(cmd, "type can only take a warp style (arc, flag, …); a cylinder needs rasterized type")),
        s => Ok(Some(photocraft_doc::text::TextWarp {
            style: s.psd_name().into(),
            value: clamp(w.bend),
            horizontal_distortion: clamp(w.h_distort),
            vertical_distortion: clamp(w.v_distort),
            horizontal: !w.vertical,
        })),
    }
}

/// Warp on a type layer sets its Warp Text style: one history step, and the type stays editable.
fn warp_type_layer(s: &mut Session, cmd: &str, id: LayerId, w: &Warp, label: &str) -> Result<Value> {
    let tw = type_warp(cmd, w)?;
    let unchanged = s.active().and_then(|d| d.doc.layer(id)).is_some_and(|l| matches!(&l.content, LayerContent::Text(t) if t.warp == tw));
    if unchanged {
        return Ok(json!({"layer": id.0, "changed": false}));
    }
    s.edit(label, |doc, _| {
        let group = crate::transform_cmds::group_locks(doc, id);
        let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let locks = l.locks.union(group);
        if locks.position || locks.all {
            return Err(EngineError::Other(format!("layer \"{}\" is locked", l.name)));
        }
        let LayerContent::Text(t) = &mut l.content else { return Err(EngineError::Other("not a type layer".into())) };
        t.warp = tw.clone();
        crate::type_cmds::refresh_at(dpi, format, t);
        Ok(())
    })?;
    Ok(json!({"layer": id.0, "changed": true, "warp": tw}))
}

/// The History step a warp makes: "Warp" (Edit › Transform › Warp), or "Free Transform" for a
/// warp committed from a Free Transform session's warp toggle (#17579). Any other name is refused.
fn step_name(cmd: &str, p: &Value) -> Result<&'static str> {
    match p.get("stepName") {
        None | Some(Value::Null) => Ok("Warp"),
        Some(Value::String(n)) if n == "Warp" => Ok("Warp"),
        Some(Value::String(n)) if n == "Free Transform" => Ok("Free Transform"),
        Some(_) => Err(bad(cmd, "`stepName` must be \"Warp\" or \"Free Transform\"")),
    }
}

fn apply(s: &mut Session, p: &Value, cmd: &str) -> Result<Value> {
    let label = step_name(cmd, p)?;
    let (id, rect) = target(s, cmd, p)?;
    let w = warp_from_params(cmd, p, rect_f(rect))?;
    if matches!(s.active().and_then(|d| d.doc.layer(id)).map(|l| &l.content), Some(LayerContent::Text(_))) {
        return warp_type_layer(s, cmd, id, &w, label);
    }
    let is_smart = matches!(s.active().and_then(|d| d.doc.layer(id)).map(|l| &l.content), Some(LayerContent::Smart(_)));
    if w.is_identity() && !is_smart {
        return Ok(json!({"layer": id.0, "changed": false}));
    }
    // An untouched cylinder (Warp mode, then Enter) stays as it is, with no history step.
    if p.get("mesh").is_none() && s.active().and_then(|d| d.doc.layer(id)).is_some_and(|l| is_stored_cylinder(l, &w)) {
        return Ok(json!({"layer": id.0, "changed": false}));
    }
    let interp = Interp::parse(p.get("interpolation").and_then(Value::as_str).unwrap_or("bicubic"));
    // Preferences › General › Image Interpolation at Nearest Neighbor turns off the antialiasing of
    // the warped outline (measured), whatever `interpolation` the warp samples with.
    let outline = if s.prefs().general.image_interpolation == crate::prefs::Interpolation::Nearest { Outline::Hard } else { Outline::Antialiased };
    let content_knots = p.get("mesh").is_some() && p.get("warp").is_none();
    // A background job when started with `Session::start` (as Free Transform, #4218): the warp of
    // a large layer runs on a worker with progress, and can be cancelled.
    crate::jobs::edit_job(
        s,
        label,
        move |doc, _, ctx| ctx.stage(0.0, 1.0, "Warping", |ctl| warp_doc(doc, id, &w, rect, (interp, outline), content_knots, ctl)),
        move |()| json!({"layer": id.0, "changed": true, "rect": [rect.x0, rect.y0, rect.x1, rect.y1]}),
    )
}

/// The edit of [`apply`]: the layer and the selection outline.
fn warp_doc(doc: &mut Document, id: LayerId, w: &Warp, rect: Rect, look: (Interp, Outline), content_knots: bool, ctl: &Interrupt) -> Result<()> {
    let sel = doc.selection.clone();
    let frames = content_knots.then(|| {
        let mut f = Frames::new();
        if let Some(l) = doc.layer(id) {
            source_frames(doc, l, &mut f);
        }
        f
    });
    let is_group = doc.layer(id).is_some_and(Layer::is_group);
    let carries = crate::transform_cmds::carries_selection(doc, &[id]);
    let group = crate::transform_cmds::group_locks(doc, id);
    crate::extra_cmds::background_to_layer(doc, id);
    let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
    warp_layer(if is_group { None } else { sel.as_ref() }, group, l, w, rect, look, frames.as_ref(), ctl)?;
    let snapshot = doc.clone();
    if let Some(l) = doc.layer_mut(id) {
        crate::transform_cmds::refresh_text(&snapshot, l);
    }
    if let Some(sel) = doc.selection.as_ref().filter(|_| carries) {
        doc.selection = Some(warp_mesh_gray_with(sel, &|x, y| w.map(x, y), Fold::IN_PLACE, Interp::Bilinear)).filter(|s| !s.content_bounds().is_empty());
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub enum Split {
    Crosswise,
    Horizontal,
    Vertical,
    Remove,
}

/// The default warp draws rule-of-thirds guides on its single patch. Make those real sections
/// before a split, so the cut divides the grid on screen instead of replacing it. A one-way split
/// keeps only the thirds across its line and drops the ones it replaces (#12495).
fn commit_default_sections(mesh: &mut BezierMesh, how: Split) {
    if !matches!(how, Split::Vertical) {
        let _ = mesh.split_u(1.0 / 3.0);
        let _ = mesh.split_u(2.0 / 3.0);
    }
    if !matches!(how, Split::Horizontal) {
        let _ = mesh.split_v(1.0 / 3.0);
        let _ = mesh.split_v(2.0 / 3.0);
    }
}

/// Applies a split (or removes the split nearest `at`) on `w`'s mesh (presets become custom).
pub fn split_warp(w: &Warp, at: Option<[f64; 2]>, how: Split) -> Option<Warp> {
    split_warp_inner(w, at, how, None)
}

fn split_warp_inner(w: &Warp, at: Option<[f64; 2]>, how: Split, picked_anchor: Option<usize>) -> Option<Warp> {
    let mut mesh = w.to_mesh(1, 1);
    if !matches!(how, Split::Remove) && w.style == WarpStyle::Custom && mesh.us.len() == 2 && mesh.vs.len() == 2 {
        commit_default_sections(&mut mesh, how);
    }
    let (s, t) = match at {
        Some(p) => mesh.param_at(p),
        None => (0.5, 0.5),
    };
    // Split inside the patch: the middle of the patch containing (s, t) when no point is given.
    let mid = |k: &[f64], v: f64| {
        let i = k.windows(2).position(|w| v <= w[1]).unwrap_or(k.len() - 2);
        (k[i] + k[i + 1]) / 2.0
    };
    let (s, t) = if at.is_some() { (s, t) } else { (mid(&mesh.us, s), mid(&mesh.vs, t)) };
    let ok = match how {
        Split::Crosswise => {
            let a = mesh.split_u(s);
            let b = mesh.split_v(t);
            a || b
        }
        // A horizontal split line divides rows; a vertical one divides columns.
        Split::Horizontal => mesh.split_v(t),
        Split::Vertical => mesh.split_u(s),
        Split::Remove => remove_split(&mut mesh, s, t, if at.is_none() { picked_anchor } else { None }),
    };
    if ok && matches!(how, Split::Remove) {
        restore_default_grid(&mut mesh);
    }
    ok.then(|| Warp::custom(mesh, w.bounds))
}

fn remove_split(mesh: &mut BezierMesh, s: f64, t: f64, picked: Option<usize>) -> bool {
    // Use the anchor's knot directly. Inverting a deformed mesh can land in a different patch.
    if let Some(index) = picked.filter(|&i| i < mesh.points.len()) {
        let (nx, ny) = (mesh.nx(), mesh.ny());
        let (x, y) = (index % nx, index / nx);
        if x.is_multiple_of(3) && y.is_multiple_of(3) {
            let vertical = x > 0 && x < nx - 1;
            let horizontal = y > 0 && y < ny - 1;
            // A one-way split on the Default grid materializes the perpendicular thirds.
            // Its inner anchors still identify only the added line.
            if vertical && (!horizontal || mesh.us.len() == 3 && is_default_thirds(&mesh.vs)) {
                return mesh.remove_split_u(x / 3);
            }
            if horizontal && (!vertical || mesh.vs.len() == 3 && is_default_thirds(&mesh.us)) {
                return mesh.remove_split_v(y / 3);
            }
        }
    }

    let near = |k: &[f64], v: f64| (1..k.len() - 1).min_by(|a, b| (k[*a] - v).abs().total_cmp(&(k[*b] - v).abs()));
    let (iu, iv) = (near(&mesh.us, s), near(&mesh.vs, t));
    let du = iu.map_or(f64::MAX, |i| (mesh.us[i] - s).abs());
    let dv = iv.map_or(f64::MAX, |i| (mesh.vs[i] - t).abs());
    match (iu, iv) {
        (Some(i), _) if du <= dv => mesh.remove_split_u(i),
        (_, Some(i)) => mesh.remove_split_v(i),
        (Some(i), None) => mesh.remove_split_u(i),
        _ => false,
    }
}

fn is_default_thirds(knots: &[f64]) -> bool {
    const THIRDS: [f64; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    knots.len() == THIRDS.len() && knots.iter().zip(THIRDS).all(|(a, b)| (a - b).abs() < 1e-9)
}

/// After a split is removed: when what is left is the Default grid's thirds that a one-way split
/// made real (`commit_default_sections`) and nothing else, merge them back into the Default grid's
/// one patch, which draws them as guides again (#12912). Only when that loses nothing: splitting
/// the merged patch at the thirds must give back the same points, so thirds whose anchors or
/// handles were moved, or any other grid, stay as they are. The mesh doesn't record where its
/// sections came from, so a straight 3 x 1 (or 1 x 3) grid at exactly the thirds made another way
/// merges too; nothing is lost, as the Default grid draws the same lines as guides.
fn restore_default_grid(mesh: &mut BezierMesh) {
    let columns = is_default_thirds(&mesh.us) && mesh.vs == [0.0, 1.0];
    let rows = is_default_thirds(&mesh.vs) && mesh.us == [0.0, 1.0];
    if !(columns || rows) {
        return;
    }
    let mut merged = mesh.clone();
    let removed = if columns { merged.remove_split_u(2) && merged.remove_split_u(1) } else { merged.remove_split_v(2) && merged.remove_split_v(1) };
    if !removed {
        return;
    }
    let mut again = merged.clone();
    let split = if columns { again.split_u(1.0 / 3.0) && again.split_u(2.0 / 3.0) } else { again.split_v(1.0 / 3.0) && again.split_v(2.0 / 3.0) };
    let same = split
        && again.points.len() == mesh.points.len()
        && again.points.iter().zip(&mesh.points).all(|(a, b)| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if same {
        *mesh = merged;
    }
}

fn param_rect(p: &Value) -> [f64; 4] {
    let Some(r) = p.get("rect").and_then(Value::as_array) else {
        return [0.0, 0.0, 1.0, 1.0];
    };
    let at = |i: usize, d: f64| r.get(i).and_then(Value::as_f64).unwrap_or(d);
    [at(0, 0.0), at(1, 0.0), at(2, 1.0), at(3, 1.0)]
}

/// A warp passed inline (`warp`, `mesh` or `style`). `None` means "use the active smart object".
fn inline_warp(cmd: &str, p: &Value) -> Result<Option<Warp>> {
    if p.get("warp").is_none() && p.get("mesh").is_none() && p.get("style").is_none() {
        return Ok(None);
    }
    Ok(Some(warp_from_params(cmd, p, param_rect(p))?))
}

fn split(s: &mut Session, p: &Value, cmd: &str, how: Split) -> Result<Value> {
    let at = p.get("at").and_then(Value::as_array).and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?]));
    if let Some(w) = inline_warp(cmd, p)? {
        // Only the canvas's inline warp uses a grid pick. Commands on a stored smart object
        // continue to take document coordinates.
        let picked = p.get("_pickedAnchor").and_then(Value::as_u64).and_then(|i| usize::try_from(i).ok());
        let out = split_warp_inner(&w, at, how, picked).ok_or_else(|| bad(cmd, "nothing to split or remove there"))?;
        return Ok(json!({"warp": out}));
    }
    if let Some(key) = ["rect", "grid", "bend", "hDistort", "vDistort", "vertical", "values", "_pickedAnchor"].into_iter().find(|key| p.get(*key).is_some()) {
        return Err(bad(cmd, format!("parameter `{key}` requires an inline warp (`warp`, `mesh` or `style`)")));
    }
    // The active smart object's stored warp.
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = st.active_layer.ok_or(EngineError::Other("no active layer".into()))?;
    let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Smart(sm) = &layer.content else {
        return Err(bad(cmd, "pass the warp being edited (`warp`), or select a warped smart object"));
    };
    let w = sm.warp.clone().unwrap_or_else(|| {
        let b = layer.surface().map_or(Rect::EMPTY, Surface::content_bounds);
        let inv = crate::smart_cmds::placement(sm).inverse().unwrap_or(Homography::IDENTITY);
        let c = [hom_apply(&inv, [f64::from(b.x0), f64::from(b.y0)]), hom_apply(&inv, [f64::from(b.x1), f64::from(b.y1)])];
        Warp::none([c[0][0].min(c[1][0]), c[0][1].min(c[1][1]), c[0][0].max(c[1][0]), c[0][1].max(c[1][1])])
    });
    let t = crate::smart_cmds::placement(sm);
    let at_src = at.and_then(|a| t.inverse().map(|inv| hom_apply(&inv, a)));
    let out = split_warp(&w, at_src, how).ok_or_else(|| bad(cmd, "nothing to split or remove there"))?;
    let label = if matches!(how, Split::Remove) { "Remove Warp Split" } else { "Split Warp" };
    s.edit(label, |doc, _| {
        if let Some(Layer { content: LayerContent::Smart(sm), .. }) = doc.layer_mut(id) {
            sm.warp = Some(out.clone());
        }
        crate::smart_cmds::refresh(doc, id).map(|_| ())
    })?;
    Ok(json!({"layer": id.0, "warp": out}))
}

/// Square preset size. `"default"` is 1. Numbers outside 1..=64 are rejected, not clamped.
fn grid_size(cmd: &str, p: &Value) -> Result<usize> {
    let Some(v) = p.get("size").or_else(|| p.get("grid")) else {
        return Err(bad(cmd, "pass `size` (1, 3, 4, 5 or \"default\")"));
    };
    if v.as_array().is_some() {
        return Err(bad(cmd, "pass `size` as a number or \"default\", \"3\", \"4\" or \"5\""));
    }
    let n = match v {
        Value::String(s) => match s.as_str() {
            "default" => 1,
            "3" | "3x3" => 3,
            "4" | "4x4" => 4,
            "5" | "5x5" => 5,
            _ => return Err(bad(cmd, "grid size must be default, 3, 4 or 5")),
        },
        Value::Number(num) => num.as_u64().ok_or_else(|| bad(cmd, "grid size must be a whole number from 1 to 64"))?,
        _ => return Err(bad(cmd, "grid size must be a number or default, 3, 4 or 5")),
    };
    if !(1..=64).contains(&n) {
        return Err(bad(cmd, "grid size must be from 1 to 64"));
    }
    Ok(n as usize)
}

/// Even `n`×`n` patches fitted to `w`. The surface stays; knots sit at `i/n`.
fn resize_warp(w: &Warp, n: usize) -> Warp {
    let mesh = w.to_mesh(1, 1);
    let knots: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
    Warp::custom(BezierMesh::fit(&|s, t| mesh.eval(s, t), knots.clone(), knots), w.bounds)
}

fn grid(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.transform.warpGrid";
    let n = grid_size(CMD, p)?;
    if let Some(w) = inline_warp(CMD, p)? {
        return Ok(json!({"warp": resize_warp(&w, n)}));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = st.active_layer.ok_or(EngineError::Other("no active layer".into()))?;
    let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Smart(sm) = &layer.content else {
        return Err(bad(CMD, "pass the warp being edited (`warp`), or select a smart object"));
    };
    let w = sm.warp.clone().unwrap_or_else(|| {
        let b = layer.surface().map_or(Rect::EMPTY, Surface::content_bounds);
        // The layer's pixels back in source space, through the full placement (affine, or
        // Distort / Perspective).
        let r = rect_f(b);
        let c = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]];
        let c = match crate::smart_cmds::placement(sm).inverse() {
            Some(inv) => c.map(|p| hom_apply(&inv, p)),
            None => c,
        };
        Warp::none(c.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]))
    });
    let out = resize_warp(&w, n);
    s.edit("Warp Grid", |doc, _| {
        if let Some(Layer { content: LayerContent::Smart(sm), .. }) = doc.layer_mut(id) {
            sm.warp = Some(out.clone());
        }
        crate::smart_cmds::refresh(doc, id).map(|_| ())
    })?;
    Ok(json!({"layer": id.0, "warp": out}))
}

pub fn specs() -> Vec<CommandSpec> {
    const P: &str = r##"{"layer":id?,"rect":[x0,y0,x1,y1]? (warp box; default = layer content ∩ selection),"style":"custom|none|arc|arcLower|arcUpper|arch|bulge|shellLower|shellUpper|flag|wave|fish|rise|fisheye|inflate|squeeze|twist|cylinder","bend":%=50,"hDistort":%,"vDistort":%,"vertical":bool,"values":[left,bottom,right,top,topDepth,bottomDepth,wrap]? (cylinder: silhouettes and edges in document px, the ellipses' depths in half-axis units, wrap 0..1; horizontal only),"mesh":{"us":[0,…,1],"vs":[0,…,1],"points":[[x,y]…]} ((3c+1)×(3r+1) control points, row-major, document px; on a smart object `us`/`vs` span the source contents, so points equal to the placement are an identity warp even when it is skewed),"grid":[cols,rows]?,"warp":{full warp object}?,"interpolation":"bicubic|bilinear|nearest","stepName":"Warp|Free Transform"="Warp" (History step name; Free Transform's warp toggle sends "Free Transform"; any other value is refused)} — on a type layer a style (or none) sets its Warp Text and the type stays editable"##;
    const S: &str = r##"{"warp":{…}? (the warp being edited; returned split),"rect":[x0,y0,x1,y1]?,"style":str?,"mesh":{…}?,"grid":[cols,rows]? (with custom style),"bend":%?,"hDistort":%?,"vDistort":%?,"vertical":bool?,"values":[left,bottom,right,top,topDepth,bottomDepth,wrap]? (cylinder),"at":[x,y]? (document point; default = middle of the patch)} — pass only `at` or no options to edit the active smart object's warp; the other options require `warp`, `style` or `mesh`. A 1×1 custom mesh is divided at the thirds first (the guides drawn on the default grid), so splitWarpCrosswise on an identity custom warp returns a 4×4 mesh (knots at 0, 1/3, 1/2, 2/3 and 1), not a 2×2. A preset is fitted as one patch and split without that step."##;
    const G: &str = r##"{"warp":{…}? (the warp being edited; returned with the new mesh),"rect":[x0,y0,x1,y1]?,"size":n|"default"|"3"|"4"|"5" (square patches, 1..=64; 1 and "default" are the single-patch grid)} — without `warp`/`style`/`mesh`, edits the active smart object's warp. The surface is kept and the new lines are real splits at i/n."##;
    vec![
        CommandSpec {
            id: "edit.transform.warp",
            label: "Warp",
            menu: &["Edit", "Transform"],
            shortcut: None,
            params: P,
            enabled: one_warp_target,
            journal: true,
            run: |s, p| apply(s, p, "edit.transform.warp"),
        },
        CommandSpec {
            id: "layer.smartObjects.warp",
            label: "Warp",
            menu: &[],
            shortcut: None,
            params: P,
            enabled: active_smart,
            journal: true,
            run: |s, p| apply(s, p, "layer.smartObjects.warp"),
        },
        CommandSpec {
            id: "edit.transform.splitWarpCrosswise",
            label: "Split Warp Crosswise",
            menu: &["Edit", "Transform"],
            shortcut: None,
            params: S,
            enabled: has_layer,
            journal: true,
            run: |s, p| split(s, p, "edit.transform.splitWarpCrosswise", Split::Crosswise),
        },
        CommandSpec {
            id: "edit.transform.splitWarpHorizontally",
            label: "Split Warp Horizontally",
            menu: &["Edit", "Transform"],
            shortcut: None,
            params: S,
            enabled: has_layer,
            journal: true,
            run: |s, p| split(s, p, "edit.transform.splitWarpHorizontally", Split::Horizontal),
        },
        CommandSpec {
            id: "edit.transform.splitWarpVertically",
            label: "Split Warp Vertically",
            menu: &["Edit", "Transform"],
            shortcut: None,
            params: S,
            enabled: has_layer,
            journal: true,
            run: |s, p| split(s, p, "edit.transform.splitWarpVertically", Split::Vertical),
        },
        CommandSpec {
            id: "edit.transform.removeWarpSplit",
            label: "Remove Warp Split",
            menu: &["Edit", "Transform"],
            shortcut: None,
            params: S,
            enabled: has_layer,
            journal: true,
            run: |s, p| split(s, p, "edit.transform.removeWarpSplit", Split::Remove),
        },
        CommandSpec {
            id: "edit.transform.warpGrid",
            label: "Warp Grid",
            menu: &[],
            shortcut: None,
            params: G,
            enabled: has_layer,
            journal: true,
            run: |s, p| grid(s, p),
        },
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "warp_history_name_tests.rs"]
mod warp_history_name_tests;

#[cfg(test)]
#[path = "warp_split_default_grid_tests.rs"]
mod warp_split_default_grid_tests;

#[cfg(test)]
#[path = "warp_remove_split_default_grid_tests.rs"]
mod warp_remove_split_default_grid_tests;

#[cfg(test)]
#[path = "warp_pref_hard_edge_tests.rs"]
mod warp_pref_hard_edge_tests;

#[cfg(test)]
#[path = "warp_several_targets_refused_tests.rs"]
mod warp_several_targets_refused_tests;
