//! The Perspective Crop tool's commit: `image.perspectiveCrop`.
//!
//! Four corners (TL, TR, BR, BL in document px) mark a quad that is a rectangle seen in perspective
//! (a photographed document, a facade). The whole document is mapped through the homography taking
//! that quad onto an upright W x H rectangle, which becomes the new canvas, in one undo step:
//! every raster layer, layer mask, alpha channel and the Quick Mask is resampled through the map
//! (per destination tile, in parallel, bounded by the new canvas), the Background stays a
//! Background over the background colour where the quad reaches past the image, and pixels outside
//! the quad are deleted (Photoshop's Perspective Crop has no Delete Cropped Pixels option).
//!
//! A document holding a type layer or a smart object anywhere, and a Bitmap mode document, are
//! refused with the tool's alerts ([`UNSUPPORTED_LAYERS_ERROR`] and [`BITMAP_MODE_ERROR`], #11799)
//! before anything is rasterized or warped, so the document stays exactly as it was. When the quad
//! is a rectangle at any angle, whose map is affine, rectangle shape layers and Color Fill layers
//! stay shape and fill layers (#11800); a kept shape's stroke width scales with the mean of the
//! two axis scales, as in Image Size. Other shape and fill layers (other shapes, Gradient and
//! Pattern Fill) are rasterized then, their vector masks included. Any other quad holding a shape
//! or fill layer rasterizes every layer's vector data first, vector masks included, as Rasterize
//! All Layers does. Vector masks that are left (all of them when nothing is rasterized), paths,
//! notes, slices and guides follow the affine map closest to the homography (exact when the quad
//! is a parallelogram).

use photocraft_algo::transform::{
    Homography, Interp, convex_quad_any_winding, quad_free_size, quad_to_rect, warp_surface_clipped_for_crop, warp_surface_clipped_for_crop_in_canvas,
};
use photocraft_color::{ColorMode, PixelFormat};
use photocraft_doc::{Document, Fill, Layer, LayerContent, LayerId, LiveShape, Size};
use photocraft_geom::{Affine, Rect};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub(crate) const CMD: &str = "image.perspectiveCrop";
/// The largest output side (the `file.new`, Canvas Size and Crop limit).
pub(crate) const MAX_SIDE: u32 = 300_000;
/// Corner coordinates beyond this are refused (far past any canvas).
const MAX_COORD: f64 = 1e7;
/// The highest resolution (ppi) the crop may set: the Perspective Crop resolution field's limit
/// (#11977).
pub(crate) const MAX_RESOLUTION: f64 = 29_999.999;

/// The reference's alert when the document holds a layer the tool can't map (#11799): an alert with
/// only an OK button on the tool's first press. The UI shows this text through `tl!` (English is
/// the catalog source); the command returns it as its error.
pub const UNSUPPORTED_LAYERS_ERROR: &str = "Could not use the perspective crop tool because the image contains unsupported layers types.";
/// The reference's alert for a Bitmap mode document (#11799), shown the same way.
pub const BITMAP_MODE_ERROR: &str =
    "Could not use the perspective crop tool because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

/// Does `doc` hold a layer the perspective crop can't map: a type layer or a smart object, anywhere
/// in it - visible or hidden, active or not, also inside a group (#11799)? The alert is about the
/// document, not the targeted layer. Shape, fill, adjustment, pixel and group layers do not refuse
/// it (measured); keeping shape and fill layers live is #11800.
pub fn has_unsupported_layers(doc: &Document) -> bool {
    doc.walk().iter().any(|(_, _, l)| matches!(l.content, LayerContent::Text(_) | LayerContent::Smart(_)))
}

/// The alert `doc` gets instead of a perspective crop, or `None` when the crop can go through
/// (#11799). The text is exactly what `image.perspectiveCrop` answers with, so the tool can refuse
/// the press with what the command would later refuse. Bitmap is checked first: converting to
/// Bitmap flattens the document (`mode_cmds`), so a Bitmap document never holds a type layer or a
/// smart object and the order is not observable.
pub fn refusal(doc: &Document) -> Option<&'static str> {
    if doc.mode == ColorMode::Bitmap {
        return Some(BITMAP_MODE_ERROR);
    }
    has_unsupported_layers(doc).then_some(UNSUPPORTED_LAYERS_ERROR)
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

/// `corners`: four `[x, y]` points, TL, TR, BR, BL, forming a convex quad. Wound counter-clockwise
/// on screen (a box flipped on one axis) it crops mirrored, each corner as it lies (#12489).
fn corners(p: &Value) -> Result<[[f64; 2]; 4]> {
    let shape = || bad("`corners` must be four [x, y] points: top-left, top-right, bottom-right, bottom-left");
    let list = p.get("corners").and_then(Value::as_array).filter(|a| a.len() == 4).ok_or_else(shape)?;
    let mut q = [[0.0; 2]; 4];
    for (slot, c) in q.iter_mut().zip(list) {
        let xy = c.as_array().filter(|a| a.len() == 2).ok_or_else(shape)?;
        let (Some(x), Some(y)) = (xy.first().and_then(Value::as_f64), xy.get(1).and_then(Value::as_f64)) else { return Err(shape()) };
        if !(x.is_finite() && y.is_finite()) || x.abs() > MAX_COORD || y.abs() > MAX_COORD {
            return Err(bad(format!("corner [{x}, {y}] must be finite and within ±{MAX_COORD} px")));
        }
        *slot = [x, y];
    }
    if !convex_quad_any_winding(&q) {
        return Err(bad(
            "the corners must form a convex quadrilateral at least 1 px in area, in order top-left, top-right, bottom-right, bottom-left (counter-clockwise on screen crops mirrored)",
        ));
    }
    Ok(q)
}

pub(crate) fn document_center(doc: &Document) -> [f64; 2] {
    [f64::from(doc.size.width) / 2.0, f64::from(doc.size.height) / 2.0]
}

fn crop_center(p: &Value, doc: Option<&Document>) -> Result<[f64; 2]> {
    let Some(value) = p.get("center").filter(|value| !value.is_null()) else { return Ok(doc.map_or([0.0; 2], document_center)) };
    let invalid = || bad("`center` must be two finite [x, y] coordinates in document pixels");
    let Some([x, y]) = value.as_array().map(Vec::as_slice) else { return Err(invalid()) };
    let (Some(x), Some(y)) = (x.as_f64(), y.as_f64()) else { return Err(invalid()) };
    if !(x.is_finite() && y.is_finite()) {
        return Err(invalid());
    }
    Ok([x, y])
}

/// Output size: `width`/`height` in whole px; neither takes the rectangle the quad shows in
/// perspective around the supplied optical centre ([`quad_free_size`]), and one alone keeps
/// that rectangle's proportions (#18080).
fn out_size(p: &Value, q: &[[f64; 2]; 4], center: [f64; 2]) -> Result<(u32, u32)> {
    let side = |key: &str| -> Result<Option<f64>> {
        match p.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|n| n.is_finite() && (1.0..=f64::from(MAX_SIDE)).contains(&n.round()))
                .map(|n| Some(n.round()))
                .ok_or_else(|| bad(format!("`{key}` = {v} must be a number of pixels from 1 to {MAX_SIDE}"))),
        }
    };
    let (fw, fh) = quad_free_size(q, center);
    let (w, h) = match (side("width")?, side("height")?) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, w * fh / fw),
        (None, Some(h)) => (h * fw / fh, h),
        (None, None) => (fw, fh),
    };
    let px = |v: f64| -> Result<u32> {
        let v = v.round().max(1.0);
        if !v.is_finite() || v > f64::from(MAX_SIDE) {
            return Err(bad(format!("the output would be {v} px on a side; the limit is {MAX_SIDE}")));
        }
        Ok(v as u32)
    };
    Ok((px(w)?, px(h)?))
}

fn resolution(p: &Value, max: f64) -> Result<Option<f32>> {
    match p.get("resolution") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let r = v.as_f64().filter(|r| r.is_finite() && (1.0..=max).contains(r));
            Ok(Some(r.ok_or_else(|| bad(format!("`resolution` = {v} must be a number of pixels per inch from 1 to {max}")))? as f32))
        }
    }
}

fn interpolation(p: &Value) -> Result<Interp> {
    match p.get("interpolation") {
        None | Some(Value::Null) => Ok(Interp::Bicubic),
        Some(Value::String(s)) if ["nearest", "nearestNeighbor", "bilinear", "bicubic"].contains(&s.as_str()) => Ok(Interp::parse(s)),
        Some(v) => Err(bad(format!("`interpolation` = {v} must be \"bicubic\", \"bilinear\" or \"nearest\""))),
    }
}

/// Whether the quad (TL, TR, BR, BL) is a rectangle, at any angle: its map is then affine, so
/// shape and fill layers can follow it as they are. The right-angle test allows for the rounding
/// of the corners to f64, which far from the origin is larger than the angle of a short side.
fn is_rectangle(q: &[[f64; 2]; 4]) -> bool {
    let [tl, tr, br, bl] = *q;
    let (u, v) = ([tr[0] - tl[0], tr[1] - tl[1]], [bl[0] - tl[0], bl[1] - tl[1]]);
    let (lu, lv) = (u[0].hypot(u[1]).max(1e-9), v[0].hypot(v[1]).max(1e-9));
    // Each corner is off by up to half an ulp of the largest coordinate.
    let ulp = q.iter().flatten().fold(1.0_f64, |m, c| m.max(c.abs())) * f64::EPSILON;
    // The corners must close up relative to the short side: the output stretches that side most,
    // so an absolute slack would move the far corner by many output pixels on a thin quad.
    let closure = (tl[0] + br[0] - tr[0] - bl[0]).hypot(tl[1] + br[1] - tr[1] - bl[1]);
    let parallelogram = closure <= 1e-9 * lu.min(lv) + 16.0 * ulp;
    let tolerance = 1e-9 + 4.0 * ulp * (1.0 / lu + 1.0 / lv);
    parallelogram && ((u[0] * v[0] + u[1] * v[1]) / (lu * lv)).abs() < tolerance
}

/// The mean of a rectangle crop's two axis scales: what a kept shape's stroke width is multiplied
/// by, as Image Size does with its mean scale (#8341).
fn stroke_scale(q: &[[f64; 2]; 4], w: f64, h: f64) -> f64 {
    let [tl, tr, _, bl] = *q;
    let (lu, lv) = ((tr[0] - tl[0]).hypot(tr[1] - tl[1]), (bl[0] - tl[0]).hypot(bl[1] - tl[1]));
    if lu > 0.0 && lv > 0.0 { (w / lu + h / lv) / 2.0 } else { 1.0 }
}

/// Multiplies the stroke width of every shape layer (in groups too) by `k`.
fn scale_strokes(layers: &mut [Layer], k: f64) {
    for l in layers {
        match &mut l.content {
            LayerContent::Group(g) => scale_strokes(&mut g.children, k),
            LayerContent::Shape(sh) => {
                if let Some(st) = &mut sh.stroke {
                    st.width = (f64::from(st.width) * k).clamp(0.0, f64::from(f32::MAX)) as f32;
                }
            }
            _ => {}
        }
    }
}

/// The affine map closest to the crop for geometry that can't take a homography (vector masks,
/// paths, notes, guides): the quad's centroid goes to the output's centre and its mean horizontal
/// and vertical edges to the output's sides. Exact when the quad is a parallelogram.
fn nearest_affine(q: &[[f64; 2]; 4], w: f64, h: f64) -> Affine {
    let [tl, tr, br, bl] = *q;
    let u = [(tr[0] - tl[0] + br[0] - bl[0]) / 2.0, (tr[1] - tl[1] + br[1] - bl[1]) / 2.0];
    let v = [(bl[0] - tl[0] + br[0] - tr[0]) / 2.0, (bl[1] - tl[1] + br[1] - tr[1]) / 2.0];
    let det = u[0] * v[1] - v[0] * u[1];
    if !det.is_finite() || det.abs() < 1e-12 {
        return Affine::default();
    }
    let (m00, m01, m10, m11) = (w * v[1] / det, -w * v[0] / det, -h * u[1] / det, h * u[0] / det);
    let c = [(tl[0] + tr[0] + br[0] + bl[0]) / 4.0, (tl[1] + tr[1] + br[1] + bl[1]) / 4.0];
    Affine { m: [m00, m10, m01, m11, w / 2.0 - (m00 * c[0] + m01 * c[1]), h / 2.0 - (m10 * c[0] + m11 * c[1])] }
}

/// A one-channel surface (mask, alpha channel, Quick Mask) through `h`, kept inside `clip`; what
/// the map uncovers takes the surface's default (a mask's reveal or hide).
fn warp_gray(s: &Surface, h: &Homography, interp: Interp, clip: Rect) -> Result<Surface> {
    const WHAT: &str = "a perspective crop of a mask or channel";
    let default = s.default_pixel().first().copied().unwrap_or(0.0);
    let fmt = s.format();
    let mut out = Surface::with_default(fmt, &[default]);
    let src = s.content_bounds();
    if src.is_empty() {
        return Ok(out);
    }
    // Content with alpha 1 over a transparent outside, so the edges blend into the default.
    let v = crate::allocation::read_region(s, src, WHAT)?;
    let mut lifted = crate::allocation::filled(v.len().checked_mul(2).ok_or_else(|| bad("the mask is too large"))?, 1.0, WHAT)?;
    for (g, px) in v.iter().zip(lifted.as_chunks_mut::<2>().0) {
        px[0] = *g;
    }
    let mut tmp = Surface::new(PixelFormat::new(fmt.mode, fmt.sample, true));
    tmp.try_write_region(src, &lifted)?;
    let warped = warp_surface_clipped_for_crop(&tmp, src, h, interp, clip)?;
    let b = warped.content_bounds().intersect(&clip);
    if !b.is_empty() {
        let px = crate::allocation::read_region(&warped, b, WHAT)?;
        let flat: Vec<f32> = px.as_chunks::<2>().0.iter().map(|[g, a]| g * a + default * (1.0 - a)).collect();
        out.try_write_region(b, &flat)?;
    }
    out.prune();
    Ok(out)
}

/// Maps every layer's pixels and masks through `h` into `clip`. A pixel layer that lies inside (or
/// flush with) the document's old `canvas` is warped with it, so a reduction up to a canvas edge
/// repeats that edge instead of losing colour and opacity there (#18072); a layer whose pixels reach
/// past the canvas, masks and channels keep today's behaviour.
/// `background_id` is the id of the document's Background, if it has one.
fn warp_layers(layers: &mut [Layer], h: &Homography, interp: Interp, clip: Rect, canvas: Rect, bg: &[f32], background_id: Option<LayerId>) -> Result<()> {
    for l in layers {
        crate::allocation::checkpoint("a perspective crop")?;
        let background = background_id == Some(l.id);
        match &mut l.content {
            LayerContent::Group(g) => warp_layers(&mut g.children, h, interp, clip, canvas, bg, None)?,
            LayerContent::Raster(surf) => {
                let bounds = surf.content_bounds();
                let warped = if canvas.contains_rect(&bounds) {
                    warp_surface_clipped_for_crop_in_canvas(surf, bounds, h, interp, clip, canvas)?
                } else {
                    warp_surface_clipped_for_crop(surf, bounds, h, interp, clip)?
                };
                *surf = if background {
                    // The Background stays opaque: the mapped pixels over the background colour.
                    let mut base = Surface::new(surf.format());
                    base.fill_rect(clip, bg);
                    crate::transform_cmds::composite_over(&mut base, &warped);
                    base.prune();
                    base
                } else {
                    warped
                };
            }
            // Adjustment layers have no pixels; the rest was rasterized before.
            _ => {}
        }
        if let Some(m) = l.mask.as_mut() {
            m.surface = warp_gray(&m.surface, h, interp, clip)?;
        }
        l.fill_cache = None;
    }
    Ok(())
}

fn apply(doc: &mut Document, q: &[[f64; 2]; 4], h: &Homography, size: (u32, u32), interp: Interp, bg: [f32; 4]) -> Result<()> {
    let (w, ht) = size;
    let clip = Rect::from_xywh(0, 0, w, ht);
    // The Background stays opaque, whatever the background colour's alpha.
    let bg = photocraft_raster::from_rgba(&doc.pixel_format(), [bg[0], bg[1], bg[2], 1.0]);
    let background_id = doc.background().map(|l| l.id);
    // The document's canvas BEFORE the crop, the one a layer's edge pixels repeat up to.
    let canvas = Rect::from_xywh(0, 0, doc.size.width, doc.size.height);
    warp_layers(&mut doc.layers, h, interp, clip, canvas, &bg, background_id)?;
    for ch in doc.channels.iter_mut().chain(doc.quick_mask.as_mut()) {
        ch.surface = warp_gray(&ch.surface, h, interp, clip)?;
    }
    doc.selection = None;
    crate::canvas_geom::transform_perspective_crop_geometry(doc, &nearest_affine(q, f64::from(w), f64::from(ht)), h);
    // Only a rectangle crop keeps shape layers (#11800); every other quad rasterized them.
    scale_strokes(&mut doc.layers, stroke_scale(q, f64::from(w), f64::from(ht)));
    doc.size = Size::new(w, ht);
    crate::canvas_geom::refresh(doc, crate::canvas_geom::Refresh::Shapes);
    Ok(())
}

/// Color Sampler points (pixel indices) through `h`, as Photoshop maps them: each pixel's centre
/// goes where the crop takes it, and the points outside the quad, now off the canvas, are dropped.
fn map_samplers(points: &[[f64; 2]], h: &Homography, (w, ht): (u32, u32)) -> Vec<[f64; 2]> {
    let bounds = Rect::from_xywh(0, 0, w, ht);
    points
        .iter()
        .map(|p| h.apply(p[0] + 0.5, p[1] + 0.5))
        .map(|(x, y)| [x - 0.5, y - 0.5])
        .filter(|p| p[0].is_finite() && p[1].is_finite() && bounds.contains(p[0].floor() as i32, p[1].floor() as i32))
        .collect()
}

fn perspective_crop(s: &mut Session, p: &Value) -> Result<Value> {
    let recorded;
    let (p, max_resolution) = if p.get(crate::atn_cmds::CROP_SOURCE).is_some() {
        if s.recording.playing == 0 {
            return Err(bad("a recorded Perspective Crop descriptor may only run during action playback"));
        }
        let dpi = s.active().ok_or(EngineError::NoDocument)?.doc.resolution_dpi;
        recorded = crate::atn_cmds::crop_playback_params(p, f64::from(dpi)).ok_or_else(|| bad("unsupported recorded Perspective Crop settings"))?;
        (&recorded, crate::atn_cmds::CROP_MAX_RESOLUTION)
    } else {
        (p, MAX_RESOLUTION)
    };
    let q = corners(p)?;
    let center = crop_center(p, s.active().map(|d| d.doc.as_ref()))?;
    let (w, h) = out_size(p, &q, center)?;
    let res = resolution(p, max_resolution)?;
    let interp = interpolation(p)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    // #11799: what the reference answers with an alert, it answers before it touches anything: no
    // rasterization, no warp, no history step. The tool shows the same text on the press.
    if let Some(msg) = refusal(&d.doc) {
        return Err(EngineError::Other(msg.into()));
    }
    crate::image_cmds::check_resample_budget(CMD, &d.doc, w, h, "")?;
    // #11800: a rectangle's map is affine, so rectangle shapes and Color Fills follow it as they
    // are, and only the other shape and fill layers are rasterized. Any other quad keeps Rasterize
    // All Layers, which also turns the vector masks into pixel masks, so they follow the homography
    // too. (Type layers and smart objects can't get here: they are refused above.)
    let keeps_vectors = is_rectangle(&q);
    let rasterize: Vec<LayerId> = d
        .doc
        .walk()
        .iter()
        .filter(|(_, _, l)| match &l.content {
            LayerContent::Shape(sh) => !keeps_vectors || !matches!(sh.live, Some(LiveShape::Rect { .. })),
            LayerContent::Fill(f) => !keeps_vectors || !matches!(f, Fill::Solid(_)),
            _ => false,
        })
        .map(|(_, _, l)| l.id)
        .collect();
    let map = quad_to_rect(&q, f64::from(w), f64::from(h)).ok_or_else(|| bad("the corners don't define a perspective"))?;
    let bg = s.tools.background;
    // The Color Sampler points follow their pixels through the homography, which the edit's
    // affine sampler map can't express: mapped here once the crop has gone through (#7760).
    let samplers = s.active().map(|d| d.color_samplers.clone()).unwrap_or_default();
    let removed = s.samplers_removed;
    crate::analysis_cmds::compound(s, "Perspective Crop", |s| {
        if !rasterize.is_empty() && !keeps_vectors {
            crate::extra_cmds::rasterize_all(s)?;
        } else if !rasterize.is_empty() {
            // One history entry for every layer, as Rasterize All Layers makes.
            let key = crate::extra_cmds::step_key(s, "rasterizeAll");
            for id in rasterize {
                crate::extra_cmds::rasterize_one(s, id, None, &key)?;
            }
        }
        s.edit("Perspective Crop", |doc, _| {
            apply(doc, &q, &map, (w, h), interp, bg)?;
            if let Some(r) = res {
                doc.resolution_dpi = r;
            }
            Ok(())
        })
    })?;
    let kept = map_samplers(&samplers, &map, (w, h));
    s.samplers_removed = removed + (samplers.len() - kept.len());
    if let Some(d) = s.active_mut() {
        d.color_samplers = kept;
    }
    let dpi = s.active().map(|d| d.doc.resolution_dpi);
    Ok(json!({"width": w, "height": h, "resolution": dpi, "corners": q}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Perspective Crop",
        menu: &[],
        shortcut: None,
        params: r##"{"corners":[[x,y],[x,y],[x,y],[x,y]] (top-left, top-right, bottom-right, bottom-left; a convex quad, document px),"width":px,"height":px,"resolution":ppi,"interpolation":"bicubic|bilinear|nearest"="bicubic","center":[x,y]? (optical centre in document px for automatic size; default: document centre)} → {width,height,resolution,corners} (the quad is mapped onto an upright width x height canvas, all layers, one undo step; no width/height: the rectangle the quad shows in perspective, one alone keeps its proportions; when the quad is a rectangle at any angle, rectangle shape layers and Color Fill layers are kept, their stroke widths scaled by the mean axis scale, and other shape and fill layers are rasterized; any other quad holding a shape or fill layer rasterizes every layer's vector data, vector masks included, and without one vector masks follow the closest affine map; refused with the tool's alert, and nothing changes: a document holding a type layer or a smart object anywhere, hidden or inside a group included, answers "Could not use the perspective crop tool because the image contains unsupported layers types.", a Bitmap mode document "Could not use the perspective crop tool because it does not work with Bitmap images (convert image to Grayscale mode to edit).")"##,
        enabled: has_doc,
        run: perspective_crop,
        journal: true,
    }]
}

#[cfg(test)]
#[path = "perspective_crop_artboard_rects_tests.rs"]
mod perspective_crop_artboard_rects_tests;

#[cfg(test)]
#[path = "perspective_crop_size_tests.rs"]
mod perspective_crop_size_tests;

#[cfg(test)]
#[path = "perspective_crop_one_side_tests.rs"]
mod perspective_crop_one_side_tests;

#[cfg(test)]
#[path = "perspective_crop_center_tests.rs"]
mod perspective_crop_center_tests;

#[cfg(test)]
#[path = "perspective_crop_edge_reduction_tests.rs"]
mod perspective_crop_edge_reduction_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::{ColorMode, SampleType};
    use photocraft_doc::Color;

    /// A document whose Background shows a W x H ramp (red = u / W, green = v / H) seen in
    /// perspective through the quad `q`: pixel (x, y) holds the ramp at the rectified point.
    fn skewed_ramp(depth: SampleType, q: &[[f64; 2]; 4], w: f64, h: f64) -> Session {
        let to_doc = Homography::rect_to_quad([0.0, 0.0, w, h], *q).unwrap();
        let to_out = to_doc.inverse().unwrap();
        let mut doc = Document::with_background("ramp", Size::new(160, 120), ColorMode::Rgb, depth, Color::WHITE);
        let fmt = doc.pixel_format();
        let mut px = Vec::new();
        for y in 0..120 {
            for x in 0..160 {
                let (u, v) = to_out.apply(x as f64 + 0.5, y as f64 + 0.5);
                px.extend(photocraft_raster::from_rgba(&fmt, [(u / w).clamp(0.0, 1.0) as f32, (v / h).clamp(0.0, 1.0) as f32, 0.5, 1.0]));
            }
        }
        doc.layers[0].surface_mut().unwrap().write_region(Rect::from_xywh(0, 0, 160, 120), &px);
        let mut s = crate::session();
        s.add_document(doc, None);
        s
    }

    /// The ramp comes out straight: every output pixel holds the ramp value of its own position
    /// (within 1 px), at 8 and 16 bits, and one undo restores the document.
    #[test]
    fn perspective_crop_rectifies_a_skewed_ramp() {
        let q = [[30.0, 12.0], [140.0, 25.0], [128.0, 110.0], [14.0, 95.0]];
        let (w, h) = (100.0, 80.0);
        for depth in [SampleType::U8, SampleType::U16] {
            let mut s = skewed_ramp(depth, &q, w, h);
            let r = s.execute(CMD, json!({"corners": q, "width": w, "height": h})).unwrap();
            assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(100), Some(80)));
            let doc = &s.active().unwrap().doc;
            assert_eq!((doc.size.width, doc.size.height), (100, 80));
            let surf = doc.layers[0].surface().unwrap();
            let (fmt, n) = (surf.format(), surf.channels());
            let out = surf.read_region(Rect::from_xywh(0, 0, 100, 80));
            for y in (2..78).step_by(5) {
                for x in (2..98).step_by(5) {
                    let i = (y * 100 + x) * n;
                    let p = photocraft_raster::to_rgba(&fmt, &out[i..i + n]);
                    let (u, v) = (p[0] as f64 * w, p[1] as f64 * h);
                    assert!((u - (x as f64 + 0.5)).abs() < 1.0 && (v - (y as f64 + 0.5)).abs() < 1.0, "{depth:?} ({x}, {y}) shows ({u:.2}, {v:.2})");
                }
            }
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(s.active().unwrap().doc.size, Size::new(160, 120), "one undo step");
        }
    }

    /// #7760: Color Sampler points move with the image through the crop, as in Photoshop, so they
    /// keep reading the same content; points outside the quad are deleted, also those whose old
    /// coordinates lie inside the smaller new canvas.
    #[test]
    fn color_samplers_follow_the_perspective_crop() {
        let q = [[30.0, 12.0], [140.0, 25.0], [128.0, 110.0], [14.0, 95.0]];
        let (w, h) = (100.0, 80.0);
        let mut s = skewed_ramp(SampleType::U16, &q, w, h);
        s.active_mut().unwrap().color_samplers = vec![[70.0, 60.0], [5.0, 5.0], [120.0, 40.0]];
        s.execute(CMD, json!({"corners": q, "width": w, "height": h})).unwrap();
        let to_out = Homography::rect_to_quad([0.0, 0.0, w, h], q).unwrap().inverse().unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.color_samplers.len(), 2, "(5, 5) lies outside the quad: {:?}", st.color_samplers);
        for (p, old) in st.color_samplers.iter().zip([[70.0, 60.0], [120.0, 40.0]]) {
            let (u, v) = to_out.apply(old[0] + 0.5, old[1] + 0.5);
            assert!((p[0] + 0.5 - u).abs() < 1e-6 && (p[1] + 0.5 - v).abs() < 1e-6, "{old:?} -> {p:?}, want ({u:.2}, {v:.2})");
            let px = st.doc.layers[0].surface().unwrap().rgba(p[0].round() as i32, p[1].round() as i32);
            assert!((f64::from(px[0]) * w - u).abs() < 1.5 && (f64::from(px[1]) * h - v).abs() < 1.5, "{old:?} reads {px:?}");
        }
        assert_eq!(s.take_samplers_removed(), 1);
    }

    /// Corners past the canvas: the uncovered Background is the background colour, opaque even
    /// when that colour has alpha (the Background stays opaque).
    #[test]
    fn uncovered_background_is_opaque() {
        let q = [[-20.0, -20.0], [180.0, -20.0], [180.0, 140.0], [-20.0, 140.0]];
        let mut s = skewed_ramp(SampleType::U8, &q, 100.0, 80.0);
        s.execute("tools.setColors", json!({"background": "#00ff0080"})).unwrap();
        s.execute(CMD, json!({"corners": q, "width": 100, "height": 80})).unwrap();
        let corner = s.active().unwrap().doc.layers[0].surface().unwrap().rgba(0, 0);
        assert_eq!(corner, [0.0, 1.0, 0.0, 1.0]);
    }

    /// #7557: a quad low on a strongly converging photo (its horizon crosses the canvas, with the
    /// canvas centre beyond it) is cropped, not left blank in the background colour.
    #[test]
    fn a_quad_below_a_horizon_across_the_canvas_keeps_its_content() {
        let mut doc = Document::with_background("red", Size::new(100, 100), ColorMode::Rgb, SampleType::U8, Color::WHITE);
        doc.layers[0].surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 100, 100), &[1.0, 0.0, 0.0, 1.0]);
        let mut s = crate::session();
        s.add_document(doc, None);
        s.execute(CMD, json!({"corners": [[40, 70], [60, 70], [90, 95], [10, 95]], "width": 50, "height": 39})).unwrap();
        let px = s.active().unwrap().doc.layers[0].surface().unwrap().rgba(25, 20);
        assert_eq!(px, [1.0, 0.0, 0.0, 1.0]);
    }

    /// Bad quads and params are refused with an error, and the document is untouched.
    #[test]
    fn perspective_crop_rejects_bad_quads() {
        let mut s = skewed_ramp(SampleType::U8, &[[0.0, 0.0], [160.0, 0.0], [160.0, 120.0], [0.0, 120.0]], 160.0, 120.0);
        // A rejected crop leaves the Color Sampler points and the removed count alone.
        let samplers = vec![[5.0, 5.0], [150.0, 110.0]];
        s.active_mut().unwrap().color_samplers = samplers.clone();
        s.samplers_removed = 2;
        for p in [
            json!({}),
            json!({"corners": [[0, 0], [10, 0], [10, 10]]}),
            json!({"corners": [[0, 0], [50, 0], [100, 0], [0, 50]]}),
            json!({"corners": [[0, 0], [50, 50], [50, 0], [0, 50]]}),
            json!({"corners": [[50, 0], [0, 0], [50, 50], [0, 50]]}),
            json!({"corners": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]}),
            json!({"corners": [[0, 0], [1e300, 0], [50, 50], [0, 50]]}),
            json!({"corners": [[0, 0], ["a", 0], [50, 50], [0, 50]]}),
            json!({"corners": [[0, 0], [50, 0], [50, 50], [0, 50]], "width": 0}),
            json!({"corners": [[0, 0], [50, 0], [50, 50], [0, 50]], "width": 1e9, "height": 10}),
            json!({"corners": [[0, 0], [50, 0], [50, 50], [0, 50]], "resolution": -3}),
            json!({"corners": [[0, 0], [50, 0], [50, 50], [0, 50]], "interpolation": 3}),
        ] {
            assert!(s.execute(CMD, p.clone()).is_err(), "{p}");
        }
        assert_eq!(s.active().unwrap().doc.size, Size::new(160, 120));
        assert_eq!(s.active().unwrap().color_samplers, samplers);
        assert_eq!(s.take_samplers_removed(), 2);
    }
}
