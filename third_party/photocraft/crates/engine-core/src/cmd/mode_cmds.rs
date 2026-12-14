//! Image menu remnants: Image Rotation › Arbitrary, and the palette / ink modes — Mode › Indexed
//! Color, Color Table, Bitmap and Duotone.
//!
//! Indexed, Bitmap and Duotone documents keep expanded pixels (RGB 8-bit / Gray 8-bit / Gray, see
//! `Document::pixel_format`): Indexed and Bitmap quantise the flattened image in place and record
//! the palette (`Document::color_table`) or the 1-bit look; Duotone keeps the gray pixels and the
//! inks (`Document::duotone`), which display and flat export render through. Like Photoshop the
//! conversions flatten (Indexed, Bitmap) and require a grayscale source (Bitmap, Duotone).

use crate::color_cmds::ColorExt;
use craft_cms::{ColorSpace, TransformOptions};
use photocraft_algo::quantize::{self, BitmapMethod, Dither, Forced, HalftoneShape, PaletteKind};
use photocraft_algo::transform::{Homography, Interp};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::adjust::CurvePoint;
use photocraft_doc::{ColorIndices, ColorTable, Document, Duotone, DuotoneInk, Layer, LayerContent, LayerId, Size};
use photocraft_geom::{Affine, Rect};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn num(p: &Value, key: &str, default: f32) -> f32 {
    p.get(key).and_then(Value::as_f64).map_or(default, |v| v as f32)
}

/// A finite number param, `default` when absent or null; anything else is a bad-params error.
fn finite_num(p: &Value, cmd: &str, key: &str, default: f64) -> Result<f64> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_f64().filter(|f| f.is_finite()).ok_or_else(|| bad(cmd, format!("`{key}` must be a number"))),
    }
}

fn str_or<'a>(p: &'a Value, key: &str, default: &'a str) -> &'a str {
    p.get(key).and_then(Value::as_str).unwrap_or(default)
}

type Enabled = std::result::Result<(), String>;

fn mode_is(s: &Session, modes: &[ColorMode], what: &str) -> Enabled {
    let d = s.active().ok_or("no document open")?;
    if modes.contains(&d.doc.mode) { Ok(()) } else { Err(format!("{what} (the document is {:?})", d.doc.mode)) }
}

/// #14509, measured: in a Bitmap document only Arbitrary is greyed in the Image Rotation
/// submenu - 180, the two 90 turns and both flips stay available - and a scripted call answers
/// this sentence with the document unchanged. The Crop tool's straighten shares
/// [`rotate_arbitrary_with`] but was not measured in Bitmap, so only this spec's gate names it.
const BITMAP_ROTATE_REFUSAL: &str = "Could not complete the command because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

pub(crate) fn rotate_arbitrary_enabled(s: &Session) -> Enabled {
    let d = s.active().ok_or("no document open")?;
    if d.doc.mode == ColorMode::Bitmap {
        return Err(BITMAP_ROTATE_REFUSAL.into());
    }
    Ok(())
}

// ---------- Image Rotation › Arbitrary ----------

/// Canvas size after rotating `size` by `deg` (the canvas grows to fit, as in Photoshop).
pub fn rotated_size(size: Size, deg: f64) -> Size {
    let (s, c) = deg.to_radians().sin_cos();
    let (w, h) = (f64::from(size.width), f64::from(size.height));
    let nw = (w * c.abs() + h * s.abs() - 1e-6).ceil().max(1.0);
    let nh = (w * s.abs() + h * c.abs() - 1e-6).ceil().max(1.0);
    Size::new(nw as u32, nh as u32)
}

/// #14471, measured for Image Rotation > Arbitrary: the turned image starts at the top-left of its
/// UNROUNDED bounding box, so the pixel that rounding the canvas size up adds lands on the right and
/// bottom instead of half a pixel on every side (359.99 degrees keeps the corner pixel's red square
/// instead of mixing it with the background). Indexed documents and artboard documents were not
/// measured and keep the turn about the middle of the rounded canvas, as do the turned Crop and
/// Straighten.
fn turn_sits_flush(doc: &Document) -> bool {
    doc.mode != ColorMode::Indexed && !doc.has_artboards()
}

/// The map that turns the `old` canvas by `deg` (clockwise on screen, y down: x' = c·x − s·y,
/// y' = s·x + c·y) about its centre onto the `new` canvas. The centre lands on the middle of the
/// `new` canvas, or, when `flush`, on the middle of the unrounded turned box (see [`turn_sits_flush`]).
fn rotation_affine(old: Size, new: Size, deg: f64, flush: bool) -> Affine {
    let (sn, cs) = deg.to_radians().sin_cos();
    let (ow, oh) = (f64::from(old.width), f64::from(old.height));
    let (cx, cy) = (ow / 2.0, oh / 2.0);
    let (nx, ny) = if flush {
        ((ow * cs.abs() + oh * sn.abs()) / 2.0, (ow * sn.abs() + oh * cs.abs()) / 2.0)
    } else {
        (f64::from(new.width) / 2.0, f64::from(new.height) / 2.0)
    };
    Affine { m: [cs, sn, -sn, cs, nx - (cs * cx - sn * cy), ny - (sn * cx + cs * cy)] }
}

pub(crate) fn rotate_arbitrary(s: &mut Session, p: &Value) -> Result<Value> {
    // #14465: with no `interpolation` param the resampling comes from Preferences ›
    // General › Image Interpolation; the preference's own names feed `Interp::parse`, so
    // Nearest Neighbor and Bilinear act as the `nearest`/`bilinear` params do and the
    // *not measured* variants (Bicubic Automatic/Sharper/Smoother, Preserve Details)
    // resample as Bicubic, as today. The param stays for scripts and actions (#7630).
    // The direct callers keep the old default through `rotate_arbitrary_with`: the Crop
    // tool's rotated crop and Straighten pass no param and still rotate Bicubic.
    let mut p = p.as_object().cloned().unwrap_or_default();
    if p.get("interpolation").and_then(Value::as_str).is_none() {
        p.insert("interpolation".into(), json!(s.prefs().general.image_interpolation.name()));
    }
    rotate_arbitrary_with(s, &Value::Object(p), true, true)
}

/// [`rotate_arbitrary`]; `image_rotation` is true on the Image Rotation path and decides two
/// things there: the angle rounds to hundredths of a degree, count points stay where they were (#11762) and the selection is dropped, in the
/// same history step, so one undo brings it back (#14507). The Crop tool's straighten turn and the
/// Ruler's Straighten pass false: they move count points with the image and warp the selection.
/// `keep_guides` turns the guides with the canvas (#14508, measured for Image Rotation > Arbitrary)
/// instead of dropping them, as the turned Crop and the Straighten still do (not measured there).
pub(crate) fn rotate_arbitrary_with(s: &mut Session, p: &Value, image_rotation: bool, keep_guides: bool) -> Result<Value> {
    const CMD: &str = "image.rotation.arbitrary";
    // At full precision: an f32 angle can grow the canvas 1 px past what `rotated_size` gives callers.
    let angle = p.get("angle").and_then(Value::as_f64).unwrap_or(0.0);
    if !angle.is_finite() || angle.abs() > 3600.0 {
        return Err(bad(CMD, "angle out of range"));
    }
    let deg = match str_or(p, "direction", "cw") {
        "cw" => angle,
        "ccw" => -angle,
        d => return Err(bad(CMD, format!("direction `{d}` (cw|ccw)"))),
    };
    let deg = if image_rotation { (deg * 100.0).round() % 36_000.0 / 100.0 } else { deg };
    if deg.rem_euclid(360.0).abs() < 1e-9 {
        return Ok(json!({"width": s.active().map(|d| d.doc.size.width), "height": s.active().map(|d| d.doc.size.height)}));
    }
    use crate::canvas_geom::{self, Turn};
    let turn = match deg.rem_euclid(360.0) {
        90.0 => Some(Turn::Cw90),
        180.0 => Some(Turn::Rotate180),
        270.0 => Some(Turn::Ccw90),
        _ => None,
    };
    if image_rotation
        && let Some(turn) = turn
        && let Some(st) = s.active()
        && !st.doc.has_artboards()
    {
        let a = turn.affine(f64::from(st.doc.size.width), f64::from(st.doc.size.height));
        let half = Affine::translate(0.5, 0.5);
        s.set_canvas_map(a, half.then(&a).then(&Affine::translate(-0.5, -0.5)));
        let size = s.edit("Rotate Canvas", |doc, _| {
            // Clear the selection before the exact turn so it is dropped in the same history step.
            doc.selection = None;
            canvas_geom::keeping_count_points(doc, |doc| canvas_geom::turn_canvas(doc, turn));
            if !keep_guides {
                doc.guides = Default::default();
            }
            Ok(doc.size)
        })?;
        return Ok(json!({"width": size.width, "height": size.height}));
    }
    // The Background stays opaque, whatever the background colour's alpha.
    let bg = [s.tools.background[0], s.tools.background[1], s.tools.background[2], 1.0];
    // Color Sampler points turn with the canvas (the same map the edit applies to the geometry).
    // They are pixel indices, so map the pixel's centre, as the warp samples the pixels.
    {
        let d = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let old = d.size;
        let flush = image_rotation && turn_sits_flush(d);
        let a = rotation_affine(old, rotated_size(old, deg), deg, flush);
        s.set_canvas_map(a, Affine::translate(0.5, 0.5).then(&a).then(&Affine::translate(-0.5, -0.5)));
    }
    let size = s.edit("Rotate Canvas", |doc, _| {
        let old = doc.size;
        let new = rotated_size(old, deg);
        let (sn, cs) = deg.to_radians().sin_cos();
        let (cx, cy) = (f64::from(old.width) / 2.0, f64::from(old.height) / 2.0);
        let a = rotation_affine(old, new, deg, image_rotation && turn_sits_flush(doc));
        let h = Homography([a.m[0], a.m[2], a.m[4], a.m[1], a.m[3], a.m[5], 0.0, 0.0, 1.0]);
        let interp = Interp::parse(str_or(p, "interpolation", "bicubic"));
        doc.size = new;
        let canvas = doc.bounds();
        let fmt = doc.pixel_format();
        let dpi = doc.resolution_dpi;
        let background_id = doc.background().map(|l| l.id);
        // Type in a font that isn't installed turns its own pixels, as it can't re-render (#8860): transform_layer
        // warps them with the layer (#7278).
        for l in doc.layers.iter_mut() {
            let background = Some(l.id) == background_id;
            if background && let Some(surf) = l.surface_mut() {
                // The Background stays a Background: rotated pixels over the background colour.
                let src = surf.content_bounds();
                let mut rotated = photocraft_algo::transform::warp_surface(surf, src, &h, interp)?;
                if interp == Interp::Bicubic {
                    clamp_float_overshoot(surf, &mut rotated, &h);
                }
                let mut base = Surface::new(fmt);
                let fill = photocraft_raster::from_rgba(&fmt, bg);
                // One shared tile per full tile, not a canvas-sized float buffer.
                base.fill_rect(canvas, &fill);
                crate::transform_cmds::composite_over(&mut base, &rotated);
                base.prune();
                *surf = base;
                if let Some(m) = l.mask.as_mut() {
                    m.surface = crate::transform_cmds::warp_gray(&m.surface, &h, interp)?;
                }
            } else {
                let mut before = Vec::new();
                if interp == Interp::Bicubic {
                    pixel_surfaces(l, &mut before);
                }
                // Rotating the whole image moves locked layers too, including inside groups.
                with_released_movement_locks(l, |l| crate::transform_cmds::transform_layer(None, photocraft_doc::Locks::default(), l, &h, Some(a), interp))?;
                clamp_layer_overshoot(l, &before, &h);
                // Free Transform moves only linked masks; the whole image turns them all (#9201).
                warp_unlinked_masks(l, &h, interp)?;
            }
            // What Free Transform leaves alone: unlinked vector masks, gradient angles, artboards…
            crate::canvas_geom::transform_layer_geometry(l, &a, false, dpi);
        }
        let guides_before = doc.guides.clone();
        if image_rotation {
            crate::canvas_geom::keeping_count_points(doc, |doc| crate::canvas_geom::transform_doc_marks(doc, &a));
        } else {
            crate::canvas_geom::transform_doc_marks(doc, &a);
        }
        for ch in doc.channels.iter_mut().chain(doc.quick_mask.as_mut()) {
            ch.surface = crate::transform_cmds::warp_gray(&ch.surface, &h, interp)?;
        }
        if image_rotation {
            doc.selection = None;
        } else if let Some(sel) = &doc.selection {
            doc.selection = Some(crate::transform_cmds::warp_gray(sel, &h, Interp::Bilinear)?).filter(|s| !s.content_bounds().is_empty());
        }
        // Type, shapes and smart objects re-render from their new geometry; type in a missing
        // font keeps its turned pixels.
        crate::canvas_geom::refresh(doc, crate::canvas_geom::Refresh::All);
        // #14508: the turn keeps its guides. A right angle goes through transform_doc_marks
        // above, which swaps orientation and position exactly as the reference measures
        // (90° clockwise: a vertical guide at x=100 becomes a horizontal one at y=100). Any
        // other angle follows the measured rule: each guide's edge point (the vertical guide's
        // point on the top edge, the horizontal one's on the left) turns about the old centre
        // while the UNROUNDED turned bounding box sits flush at the new canvas's origin - on a
        // 400x300 canvas turned 30° that lands x=100 at 236.60 and y=50 at 43.30, both within
        // 0.15 px of the reference's 236.49 and 43.19 (the exact rule is not settled, so no
        // further refinement is guessed). With flush Image Rotation, the pixels share that
        // unrounded origin. Indexed and artboard documents still centre the pixels in the
        // rounded canvas, which can leave a subpixel offset from the guides. Guide colours
        // stay cleared, and off-canvas guides keep their transformed positions. Turned Crop
        // and Straighten with cropping enabled centre the content and drop guides (keep_guides=false).
        if !keep_guides {
            doc.guides = Default::default();
        } else if sn.abs() > 1e-9 && cs.abs() > 1e-9 {
            let (ow, oh) = (f64::from(old.width), f64::from(old.height));
            let gw = ow * cs.abs() + oh * sn.abs();
            let gh = ow * sn.abs() + oh * cs.abs();
            let txf = gw / 2.0 - (cs * cx - sn * cy);
            let tyf = gh / 2.0 - (sn * cx + cs * cy);
            doc.guides.vertical = guides_before.vertical.iter().map(|x| cs * *x + txf).collect();
            doc.guides.horizontal = guides_before.horizontal.iter().map(|y| cs * *y + tyf).collect();
        }
        Ok(new)
    })?;
    Ok(json!({"width": size.width, "height": size.height}))
}

/// The pixel layers of `l` and its descendants as they are before a turn (tiles are shared, not copied).
fn pixel_surfaces(l: &Layer, out: &mut Vec<(LayerId, Surface)>) {
    match &l.content {
        LayerContent::Raster(s) => out.push((l.id, s.clone())),
        LayerContent::Group(g) => g.children.iter().for_each(|c| pixel_surfaces(c, out)),
        _ => {}
    }
}

/// [`clamp_float_overshoot`] for each pixel layer of `l` and its descendants, against its surface in `before`.
fn clamp_layer_overshoot(l: &mut Layer, before: &[(LayerId, Surface)], h: &Homography) {
    let id = l.id;
    match &mut l.content {
        LayerContent::Raster(s) => {
            if let Some((_, src)) = before.iter().find(|(i, _)| *i == id) {
                clamp_float_overshoot(src, s, h);
            }
        }
        LayerContent::Group(g) => g.children.iter_mut().for_each(|c| clamp_layer_overshoot(c, before, h)),
        _ => {}
    }
}

/// Keeps a 32-bit bicubic turn of `src` (by `h`, giving `out`) within the four source pixels around each
/// sample, colour channel by channel (#17681). Integer storage clips the kernel's overshoot on write;
/// float kept it, so a colour edge came out negative or brighter than both its sides. Smooth areas,
/// and values above 1.0 away from edges, keep their values. Transparent source pixels don't count.
fn clamp_float_overshoot(src: &Surface, out: &mut Surface, h: &Homography) {
    if out.format().sample != SampleType::F32 {
        return;
    }
    let Some(inv) = h.inverse() else { return };
    let (n, sn) = (out.channels(), src.channels());
    let src_alpha = src.format().alpha;
    // The warp's result always has alpha, last.
    let colours = (n - 1).min(sn - usize::from(src_alpha)).min(8);
    let src_bounds = src.content_bounds();
    let tiles: Vec<Rect> = out.content_bounds().tiles().filter(|tc| out.tile(*tc).is_some()).map(|tc| tc.rect()).collect();
    for t in tiles {
        let corners = [(t.x0, t.y0), (t.x1, t.y0), (t.x1, t.y1), (t.x0, t.y1)].map(|(x, y)| inv.apply(f64::from(x), f64::from(y)));
        let (u0, u1) = corners.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c.0), hi.max(c.0)));
        let (v0, v1) = corners.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c.1), hi.max(c.1)));
        let foot = Rect::new(u0.floor() as i32 - 2, v0.floor() as i32 - 2, u1.ceil() as i32 + 2, v1.ceil() as i32 + 2).intersect(&src_bounds);
        if foot.is_empty() {
            continue;
        }
        let sp = src.read_region(foot);
        let mut px = out.read_region(t);
        let (tw, fw) = (t.width() as usize, foot.width() as usize);
        for y in t.y0..t.y1 {
            for x in t.x0..t.x1 {
                let o = ((y - t.y0) as usize * tw + (x - t.x0) as usize) * n;
                if px[o + n - 1] <= 0.0 {
                    continue;
                }
                // The warp samples pixel centres: source pixel i covers i..i+1.
                let (u, v) = inv.apply(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let (ix, iy) = ((u - 0.5).floor() as i32, (v - 0.5).floor() as i32);
                let (mut lo, mut hi) = ([f32::INFINITY; 8], [f32::NEG_INFINITY; 8]);
                let mut any = false;
                for (sx, sy) in [(ix, iy), (ix.saturating_add(1), iy), (ix, iy.saturating_add(1)), (ix.saturating_add(1), iy.saturating_add(1))] {
                    if !foot.contains(sx, sy) {
                        continue;
                    }
                    let s = ((sy - foot.y0) as usize * fw + (sx - foot.x0) as usize) * sn;
                    if src_alpha && sp[s + sn - 1] <= 0.0 {
                        continue;
                    }
                    any = true;
                    for c in 0..colours {
                        lo[c] = lo[c].min(sp[s + c]);
                        hi[c] = hi[c].max(sp[s + c]);
                    }
                }
                if !any {
                    continue;
                }
                for c in 0..colours {
                    let v = &mut px[o + c];
                    // Not `clamp`: a NaN source pixel leaves `lo` above `hi`.
                    if *v < lo[c] {
                        *v = lo[c];
                    } else if *v > hi[c] {
                        *v = hi[c];
                    }
                }
            }
        }
        out.write_region(t, &px);
    }
}

/// Warps the unlinked pixel masks of `l` and its descendants, which [`transform_layer`] leaves in
/// place.
///
/// [`transform_layer`]: crate::transform_cmds::transform_layer
fn warp_unlinked_masks(l: &mut Layer, h: &Homography, interp: Interp) -> Result<()> {
    if let Some(m) = l.mask.as_mut()
        && !m.linked
    {
        m.surface = crate::transform_cmds::warp_gray(&m.surface, h, interp)?;
    }
    if let LayerContent::Group(g) = &mut l.content {
        for c in &mut g.children {
            warp_unlinked_masks(c, h, interp)?;
        }
    }
    Ok(())
}

/// Runs `f` with movement locks (`position` and `all`) temporarily released on `l` and all its
/// descendants, so canvas-wide rotation moves every layer, then restores each lock.
fn with_released_movement_locks<R>(l: &mut Layer, f: impl FnOnce(&mut Layer) -> Result<R>) -> Result<R> {
    let mut saved = Vec::new();
    crate::image_cmds::for_each_layer(std::slice::from_mut(l), &mut |x| {
        saved.push(x.locks);
        x.locks.position = false;
        x.locks.all = false;
    });
    let r = f(l);
    let mut saved = saved.into_iter();
    crate::image_cmds::for_each_layer(std::slice::from_mut(l), &mut |x| {
        if let Some(locks) = saved.next() {
            x.locks = locks;
        }
    });
    r
}

// ---------- flatten helpers ----------

/// The flattened image as straight RGBA (over white when `opaque`).
fn composite(doc: &Document, opaque: bool) -> Vec<[f32; 4]> {
    let buf = photocraft_compose::flatten(doc);
    if opaque { buf.over_background([1.0, 1.0, 1.0]).into_px() } else { buf.into_px() }
}

/// Replace the document's layers by one 8-bit layer holding `px` in `mode`'s storage format.
fn single_layer(doc: &mut Document, active: &mut Option<LayerId>, mode: ColorMode, px: &[[f32; 4]], name: &str, background: bool) {
    let fmt = storage_format(mode);
    // Reuse one format-sized pixel buffer instead of allocating a Vec for every pixel.
    let mut pixel = vec![0.0; fmt.channels()];
    let mut data = Vec::new();
    for q in px {
        photocraft_raster::from_rgba_into(&fmt, *q, &mut pixel);
        data.extend_from_slice(&pixel);
    }
    let mut surf = Surface::new(fmt);
    surf.write_region(doc.bounds(), &data);
    single_layer_surface(doc, active, mode, surf, name, background);
}

/// The pixel format of an 8-bit document in `mode`.
fn storage_format(mode: ColorMode) -> PixelFormat {
    Document::pixel_format_for(mode, SampleType::U8)
}

/// [`single_layer`] with the layer's pixels already in a surface of [`storage_format`]`(mode)`.
fn single_layer_surface(doc: &mut Document, active: &mut Option<LayerId>, mode: ColorMode, pixels: Surface, name: &str, background: bool) {
    doc.mode = mode;
    doc.depth = SampleType::U8;
    let mut l = Layer::raster(name, doc.pixel_format());
    if background {
        l.locks.transparency = true;
        l.locks.position = true;
    }
    // A new raster layer always has pixels.
    if let Some(surf) = l.surface_mut() {
        *surf = pixels;
    }
    *active = Some(l.id);
    doc.layers = vec![l].into();
    for ch in doc.channels.iter_mut() {
        let f = PixelFormat::new(ColorMode::Grayscale, SampleType::U8, false);
        ch.surface = ch.surface.convert(PixelFormat { alpha: ch.surface.format().alpha, ..f });
    }
    doc.quick_mask = None;
    doc.color_table = None;
    doc.color_indices = None;
    doc.duotone = None;
}

// ---------- Indexed Color / Color Table ----------

fn parse_forced(s: &str) -> Option<Forced> {
    Some(match s {
        "none" => Forced::None,
        "blackWhite" | "blackAndWhite" => Forced::BlackWhite,
        "primaries" => Forced::Primaries,
        "web" => Forced::Web,
        _ => return None,
    })
}

fn parse_dither(s: &str) -> Option<Dither> {
    Some(match s {
        "none" => Dither::None,
        "diffusion" => Dither::Diffusion,
        "pattern" => Dither::Pattern,
        "noise" => Dither::Noise,
        _ => return None,
    })
}

/// Convert a tool colour from the working RGB space into the samples used by the
/// flattened document. RGB and Indexed documents keep their own document profile;
/// grayscale output is a scalar sample replicated into the flattened RGB view.
fn working_matte_color(s: &Session, doc: &Document, color: [f32; 4]) -> Result<[f32; 3]> {
    let destination = match crate::color_cmds::mode_space(doc.mode) {
        // An untagged RGB or Grayscale document is taken in Color Settings' working space (#14224),
        // which is where the tool colour above already lives.
        ColorSpace::Rgb | ColorSpace::Gray => s.color().document_profile(doc),
        // CMYK and Lab flatten through the compositor's sRGB view on the pinned main path.
        _ => crate::color_cmds::composite_profile(doc),
    };
    let source = s.color().working(ColorMode::Rgb);
    let options = TransformOptions { intent: s.color().settings.intent(), bpc: s.color().settings.bpc, ..Default::default() };
    let transform = craft_cms::transform::cached(&source, &destination, options)
        .map_err(|e| bad("image.mode.indexedColor", format!("cannot convert matte colour: {e}")))?;
    let mut output = [0.0; 16];
    transform.eval(&color[..3], &mut output).map_err(|e| bad("image.mode.indexedColor", format!("cannot convert matte colour: {e}")))?;
    let matte = if destination.color_space == ColorSpace::Gray { [output[0]; 3] } else { [output[0], output[1], output[2]] };
    if matte.iter().any(|v| !v.is_finite()) {
        return Err(bad("image.mode.indexedColor", "cannot convert matte colour to finite document samples"));
    }
    Ok(matte.map(|v| v.clamp(0.0, 1.0)))
}

fn indexed_matte(s: &Session, p: &Value) -> Result<Option<[f32; 3]>> {
    const CMD: &str = "image.mode.indexedColor";
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let matte = match p.get("matte") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(value)) => match value.as_str() {
            "none" => return Ok(None),
            "white" => [1.0; 3],
            "black" => [0.0; 3],
            "gray" => [128.0 / 255.0; 3],
            "netscapeGray" => [192.0 / 255.0; 3],
            "foreground" => working_matte_color(s, doc, s.tools.foreground)?,
            "background" => working_matte_color(s, doc, s.tools.background)?,
            value if value.len() == 7 && value.starts_with('#') => p
                .get("matte")
                .and_then(parse_color)
                .ok_or_else(|| bad(CMD, "matte must be none, foreground, background, white, black, gray, netscapeGray or #rrggbb"))?
                .map(|v| f32::from(v) / 255.0),
            _ => return Err(bad(CMD, "matte must be none, foreground, background, white, black, gray, netscapeGray or #rrggbb")),
        },
        _ => return Err(bad(CMD, "matte must be a colour string")),
    };
    if matte.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
        return Err(bad(CMD, "matte channels must be finite and in 0..=1"));
    }
    Ok(Some(matte))
}

fn indexed_color(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "image.mode.indexedColor";
    let kind = PaletteKind::from_id(str_or(p, "palette", "selective"))
        .ok_or_else(|| bad(CMD, "palette: exact|systemMac|systemWindows|web|uniform|perceptual|selective|adaptive"))?;
    let forced = parse_forced(str_or(p, "forced", "blackWhite")).ok_or_else(|| bad(CMD, "forced: none|blackWhite|primaries|web"))?;
    let dither = parse_dither(str_or(p, "dither", "diffusion")).ok_or_else(|| bad(CMD, "dither: none|diffusion|pattern|noise"))?;
    let colors = match p.get("colors") {
        None => 256,
        Some(value) => {
            let value = value.as_f64().ok_or_else(|| bad(CMD, "colors must be an integer from 2 to 256"))?;
            if !value.is_finite() || value.fract() != 0.0 || !(2.0..=256.0).contains(&value) {
                return Err(bad(CMD, "colors must be an integer from 2 to 256"));
            }
            value as usize
        }
    };
    let amount = num(p, "amount", 75.0).clamp(0.0, 100.0) / 100.0;
    let transparency = p.get("transparency").and_then(Value::as_bool).unwrap_or(true);
    let matte = indexed_matte(s, p)?;
    let (pal_len, transparent) = s.edit("Indexed Color", |doc, active| {
        let mut px = composite(doc, !transparency && matte.is_none());
        if let Some(matte) = matte {
            for pixel in &mut px {
                let alpha = pixel[3].clamp(0.0, 1.0);
                if alpha == 1.0 {
                    continue;
                }
                if !transparency || alpha > 0.0 {
                    for (channel, background) in pixel[..3].iter_mut().zip(matte) {
                        *channel = *channel * alpha + background * (1.0 - alpha);
                    }
                    pixel[3] = 1.0;
                }
            }
        }
        let has_clear = transparency && px.iter().any(|q| q[3] < 0.5);
        let mut pal = quantize::build_palette(&px, kind, if has_clear { colors.saturating_sub(1).max(2) } else { colors }, forced).map_err(|e| bad(CMD, e))?;
        // Exact must reserve one palette slot for clear pixels.
        if kind == PaletteKind::Exact && has_clear && pal.len() >= 256 {
            return Err(bad(CMD, "Exact with transparency needs 255 or fewer opaque palette colours plus one transparent entry"));
        }
        let transparent = if has_clear && pal.len() < 256 {
            pal.push([255, 255, 255]);
            Some(pal.len() - 1)
        } else {
            None
        };
        let w = doc.size.width as usize;
        let indices = quantize::quantize(&mut px, w, &pal, dither, amount, transparent);
        single_layer(doc, active, ColorMode::Indexed, &px, if transparent.is_some() { "Index" } else { "Background" }, transparent.is_none());
        doc.color_table = Some(ColorTable { colors: pal.clone(), transparent: transparent.map(|t| t as u8) });
        // Each pixel's index is known here: keep it for Color Table (#14342).
        let bounds = doc.bounds();
        doc.color_indices = doc.layers.first().and_then(|l| ColorIndices::new(l.id, l.surface()?, bounds, &indices));
        Ok((pal.len(), transparent))
    })?;
    Ok(json!({"colors": pal_len, "transparentIndex": transparent}))
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

fn parse_color(v: &Value) -> Option<[u8; 3]> {
    match v {
        Value::String(s) => {
            let s = s.trim_start_matches('#');
            let b = |i: usize| u8::from_str_radix(s.get(i..i + 2)?, 16).ok();
            Some([b(0)?, b(2)?, b(4)?])
        }
        Value::Array(a) if a.len() >= 3 => {
            let c = |i: usize| a[i].as_f64().map(|x| x.round().clamp(0.0, 255.0) as u8);
            Some([c(0)?, c(1)?, c(2)?])
        }
        _ => None,
    }
}

/// Built-in Color Table presets.
pub fn preset_table(name: &str) -> Option<Vec<[u8; 3]>> {
    let ramp = |f: &dyn Fn(f32) -> [f32; 3]| (0..256).map(|i| f(i as f32 / 255.0).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
    Some(match name {
        "grayscale" => ramp(&|t| [t; 3]),
        // Black → red → yellow → white, the incandescence scale.
        "blackBody" => ramp(&|t| [(t * 3.0).min(1.0), (t * 3.0 - 1.0).clamp(0.0, 1.0), (t * 3.0 - 2.0).clamp(0.0, 1.0)]),
        // From magenta at index 0 down to red at index 255 (#14344).
        "spectrum" => ramp(&|t| {
            let h = (1.0 - t) * 300.0 / 60.0;
            let x = 1.0 - (h % 2.0 - 1.0).abs();
            match h as i32 {
                0 => [1.0, x, 0.0],
                1 => [x, 1.0, 0.0],
                2 => [0.0, 1.0, x],
                3 => [0.0, x, 1.0],
                _ => [x, 0.0, 1.0],
            }
        }),
        "systemMac" | "system" => quantize::mac_palette(),
        "systemWindows" => quantize::windows_palette(),
        "web" => quantize::web_palette(),
        _ => return None,
    })
}

/// Image › Mode › Color Table: replace entries (pixels keep their index, so their colour follows
/// the table, as in Photoshop) and set the transparent entry. No changes: report the table.
fn color_table(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "image.mode.colorTable";
    let cur = s.active().ok_or(EngineError::NoDocument)?.doc.color_table.clone().ok_or_else(|| EngineError::Other("the document has no color table".into()))?;
    let mut table = cur.clone();
    match str_or(p, "table", "custom") {
        "custom" => {}
        name => table.colors = preset_table(name).ok_or_else(|| bad(CMD, format!("unknown table `{name}`")))?,
    }
    if let Some(a) = p.get("colors").and_then(Value::as_array) {
        let c: Option<Vec<[u8; 3]>> = a.iter().map(parse_color).collect();
        let c = c.ok_or_else(|| bad(CMD, "colors: [\"#rrggbb\" | [r, g, b], …]"))?;
        if c.is_empty() || c.len() > 256 {
            return Err(bad(CMD, "a color table has 1 to 256 entries"));
        }
        table.colors = c;
    }
    if let Some(e) = p.get("entries").and_then(Value::as_object) {
        for (k, v) in e {
            let i: usize = k.parse().map_err(|_| bad(CMD, format!("entry index `{k}`")))?;
            let c = parse_color(v).ok_or_else(|| bad(CMD, format!("entry {i}: bad colour")))?;
            if i >= table.colors.len() {
                return Err(bad(CMD, format!("entry {i} is past the table ({} entries)", table.colors.len())));
            }
            table.colors[i] = c;
        }
    }
    match p.get("transparent") {
        Some(Value::Null) => table.transparent = None,
        Some(v) => {
            let len = table.colors.len();
            let i =
                v.as_u64().filter(|&i| i < len as u64).ok_or_else(|| bad(CMD, format!("transparent: an index from 0 to {} or null", len.saturating_sub(1))))?;
            table.transparent = u8::try_from(i).ok();
        }
        // A shrunk table can't keep a transparent entry past its end (#4186).
        None => table.transparent = table.transparent.filter(|&i| usize::from(i) < table.colors.len()),
    }
    let report = |t: &ColorTable| json!({"colors": t.colors.iter().map(|c| hex(*c)).collect::<Vec<_>>(), "transparent": t.transparent});
    if table == cur {
        return Ok(report(&cur));
    }
    let out = report(&table);
    s.edit("Color Table", |doc, _| {
        let old = cur.clone();
        // A pixel keeps its index where it is known, so entries of one colour keep their own
        // pixels; elsewhere it takes the nearest entry (#14342). The indices written here are
        // known afterwards, for the recorded layer (Indexed documents have one).
        let known = doc.color_indices.take();
        let has_pixels = |id: LayerId| doc.layers.iter().any(|l| l.id == id && l.surface().is_some());
        let record = known.as_ref().map(|k| k.layer).filter(|&id| has_pixels(id)).or_else(|| doc.layers.iter().find(|l| l.surface().is_some()).map(|l| l.id));
        for l in doc.layers.iter_mut() {
            let id = l.id;
            let Some(surf) = l.surface_mut() else { continue };
            let r = surf.content_bounds();
            if r.is_empty() {
                continue;
            }
            let fmt = surf.format();
            let n = fmt.channels();
            let mut data = surf.read_region(r);
            let indices = known.as_ref().and_then(|k| k.known(id, surf, r)).unwrap_or_default();
            let mut written = vec![0u8; if record == Some(id) { data.len() / n } else { 0 }];
            for (k, q) in data.chunks_exact_mut(n).enumerate() {
                let c = photocraft_raster::to_rgba(&fmt, q);
                let rgb = [c[0], c[1], c[2]];
                let i = if c[3] <= 0.0 {
                    let Some(i) = old.transparent.map(usize::from) else { continue };
                    if i >= old.colors.len() || old.rgb(i) != rgb {
                        continue;
                    }
                    i
                } else {
                    // A known index past the table stays: its pixel shows black until the table
                    // grows back over it.
                    indices.get(k).map_or_else(|| old.nearest(rgb), |&i| usize::from(i))
                };
                if let Some(w) = written.get_mut(k) {
                    *w = i as u8;
                }
                let alpha = if table.transparent == Some(i as u8) {
                    0.0
                } else if c[3] <= 0.0 {
                    1.0
                } else {
                    c[3]
                };
                // An index past a shrunk table has no colour: black, as in Photoshop (#14342).
                let nc = table.rgb(i);
                let mut enc = [0.0f32; 8];
                let m = photocraft_raster::from_rgba_into(&fmt, [nc[0], nc[1], nc[2], alpha], &mut enc);
                q.copy_from_slice(&enc[..m]);
            }
            surf.write_region(r, &data);
            surf.prune();
            if record == Some(id) {
                doc.color_indices = ColorIndices::new(id, surf, r, &written);
            }
        }
        doc.color_table = Some(table.clone());
        Ok(())
    })?;
    Ok(out)
}

// ---------- Bitmap ----------

/// Bitmap's Output resolution range (ppi): what a new document may have.
const BITMAP_RESOLUTION: std::ops::RangeInclusive<f64> = 1.0..=crate::document_preset_cmds::MAX_RESOLUTION;

/// Bytes per pixel the Bitmap conversion holds besides the document: its 8-bit gray + alpha
/// result. The composite is converted in bands of [`photocraft_compose::BAND_PIXELS`] (#8477).
const BITMAP_WORK_BYTES_PER_PX: u64 = 2;

/// Bitmap's Custom Pattern: a pattern's threshold map (see
/// [`quantize::custom_pattern_thresholds`]) with its width and height.
fn custom_pattern_map(s: &Session, cmd: &str, p: &Value) -> Result<(Vec<f32>, usize, usize)> {
    if p.get("pattern").is_some_and(|v| !v.is_string() && !v.is_null()) {
        return Err(bad(cmd, "`pattern` must be a pattern id or name"));
    }
    let pat = crate::pattern_cmds::resolve_param(s, cmd, p)?;
    // A pattern keeps its own colours: its lightness is what it paints in a Grayscale document,
    // over white where it is transparent.
    if !pat.is_paintable() {
        return Err(bad(cmd, format!("the pattern \"{}\" is empty or too large", pat.display_name())));
    }
    let count = usize::try_from(pat.pixel_count()).map_err(|_| bad(cmd, "the pattern is too large"))?;
    quantize::custom_pattern_working_bytes(count).map_err(|_| bad(cmd, "the pattern's threshold ranking exceeds the 256 MiB workspace limit"))?;
    let mut lightness = Vec::new();
    lightness.try_reserve_exact(count).map_err(|_| bad(cmd, "not enough memory for the pattern's lightness map"))?;
    let mut band = Vec::new();
    for top in (0..pat.height).step_by(photocraft_doc::pattern::BAND_ROWS as usize) {
        photocraft_compose::pattern::pattern_rgba_rows(&pat, ColorMode::Grayscale, top, top + photocraft_doc::pattern::BAND_ROWS, &mut band)
            .ok_or_else(|| bad(cmd, "not enough memory for the pattern's pixel rows"))?;
        lightness.extend(band.iter().map(|q| photocraft_color::convert::rgb_to_gray([q[0], q[1], q[2]]) * q[3] + (1.0 - q[3])));
    }
    // Rank the complete pattern once: band-local ranks would change its thresholds.
    drop(band);
    let map = quantize::custom_pattern_thresholds(&lightness).map_err(|error| bad(cmd, format!("could not rank the pattern: {error}")))?;
    Ok((map, pat.width as usize, pat.height as usize))
}

fn bitmap(s: &mut Session, p: &Value) -> Result<Value> {
    bitmap_in_bands(s, p, 0)
}

/// Convert with the requested compositor band height (zero chooses its normal budget).
fn bitmap_in_bands(s: &mut Session, p: &Value, band_rows: i32) -> Result<Value> {
    const CMD: &str = "image.mode.bitmap";
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let input = f64::from(d.doc.resolution_dpi.max(1.0));
    let (ow, oh) = (d.doc.size.width, d.doc.size.height);
    // Output resolution (ppi): Photoshop resamples the image to it, keeping the print size,
    // before converting, and the document takes it as its resolution.
    let output = finite_num(p, CMD, "resolution", input)?;
    if !BITMAP_RESOLUTION.contains(&output) {
        return Err(bad(CMD, format!("resolution {output} is outside {}..{} pixels/inch", BITMAP_RESOLUTION.start(), BITMAP_RESOLUTION.end())));
    }
    let (nw, nh) = if (output - input).abs() < 1e-6 {
        (ow, oh)
    } else {
        // Keeping the print size can ask for more pixels than a document may have: refuse that
        // rather than clamp, which would change the print size.
        let max = crate::document_preset_cmds::MAX_DIMENSION;
        let side = |v: u32| {
            let n = (f64::from(v) * output / input).round().max(1.0);
            if n > f64::from(max) {
                return Err(bad(CMD, format!("{n} px across at {output} pixels/inch is more than {max} px; choose a lower Output resolution")));
            }
            Ok(n as u32)
        };
        (side(ow)?, side(oh)?)
    };
    // Besides the (resampled) document, the conversion holds its result at the new size: budget
    // both before allocating.
    crate::image_cmds::check_working_budget(CMD, &d.doc, nw, nh, BITMAP_WORK_BYTES_PER_PX, ", or a lower Output resolution")?;
    let dpi = output as f32;
    let mut custom = None;
    let method = match str_or(p, "method", "diffusion") {
        "threshold" | "threshold50" => BitmapMethod::Threshold,
        "pattern" => BitmapMethod::Pattern,
        "diffusion" => BitmapMethod::Diffusion,
        "halftone" => {
            // Photoshop's Halftone Screen: frequency 1..999 lines/inch, angle -180..180 degrees.
            let freq = finite_num(p, CMD, "frequency", 53.0)?.clamp(1.0, 999.0) as f32;
            let angle = finite_num(p, CMD, "angle", 45.0)?;
            if !(-180.0..=180.0).contains(&angle) {
                return Err(bad(CMD, format!("angle {angle} is outside -180..180")));
            }
            let shape = HalftoneShape::from_id(str_or(p, "shape", "round")).ok_or_else(|| bad(CMD, "shape: round|ellipse|line|square|diamond|cross"))?;
            // The screen is laid out at the output resolution.
            BitmapMethod::Halftone { cell: (dpi / freq).max(2.0), angle: angle as f32, shape }
        }
        "customPattern" => {
            custom = Some(custom_pattern_map(s, CMD, p)?);
            BitmapMethod::Threshold
        }
        m => {
            return Err(bad(CMD, format!("method `{m}` (threshold|pattern|diffusion|halftone|customPattern)")));
        }
    };
    if (nw, nh) != (ow, oh) {
        // Color Sampler points scale with the pixels, as in Image Size.
        let (sx, sy) = (f64::from(nw) / f64::from(ow.max(1)), f64::from(nh) / f64::from(oh.max(1)));
        s.set_sampler_map(photocraft_geom::Affine { m: [sx, 0.0, 0.0, sy, 0.0, 0.0] });
    }
    s.edit("Bitmap", |doc, active| {
        if (nw, nh) != (doc.size.width, doc.size.height) {
            crate::image_cmds::resample_doc(doc, CMD, nw, nh, photocraft_algo::resample::Resample::Bicubic)?;
        }
        doc.resolution_dpi = dpi;
        let w = doc.size.width as usize;
        let mut strips = match &custom {
            Some((map, mw, mh)) => quantize::BitmapStrips::custom(w, map, *mw, *mh),
            None => quantize::BitmapStrips::new(w, method),
        };
        // Band by band, top to bottom: a full-canvas f32 composite of a 30000 px square image is
        // 14 GB, and allocating it (and its copies) aborted the app (#8477).
        let fmt = storage_format(ColorMode::Bitmap);
        let n = fmt.channels();
        let mut out = Surface::new(fmt);
        let (mut gray, mut data) = (Vec::new(), Vec::new());
        let _ = photocraft_compose::render_bands(doc, doc.bounds(), band_rows, |band| -> std::result::Result<(), std::convert::Infallible> {
            gray.clear();
            gray.extend(band.px.iter().map(|q| {
                // Over white, as the flattened image.
                let a = q[3];
                photocraft_color::convert::rgb_to_gray([q[0] * a + (1.0 - a), q[1] * a + (1.0 - a), q[2] * a + (1.0 - a)])
            }));
            strips.convert(&mut gray);
            data.resize(gray.len() * n, 0.0);
            for (g, px) in gray.iter().zip(data.chunks_exact_mut(n)) {
                photocraft_raster::from_rgba_into(&fmt, [*g, *g, *g, 1.0], px);
            }
            out.write_region(band.rect, &data);
            Ok(())
        });
        single_layer_surface(doc, active, ColorMode::Bitmap, out, "Background", true);
        Ok(())
    })?;
    let size = s.active().ok_or(EngineError::NoDocument)?.doc.size;
    Ok(json!({"width": size.width, "height": size.height, "resolution": dpi}))
}

// ---------- Duotone ----------

/// Default inks per type: black first, then warm brown, gold and slate blue (generic names;
/// Photoshop ships Pantone presets, which we don't reproduce).
fn default_inks(n: usize) -> Vec<DuotoneInk> {
    let all = [("Black", [0.0, 0.0, 0.0]), ("Warm Brown", [0.62, 0.38, 0.18]), ("Gold", [0.86, 0.68, 0.18]), ("Slate Blue", [0.27, 0.38, 0.58])];
    all.iter().take(n).map(|(name, c)| DuotoneInk::new(*name, *c)).collect()
}

fn parse_inks(cmd: &str, v: &Value, n: usize) -> Result<Vec<DuotoneInk>> {
    let a = v.as_array().ok_or_else(|| bad(cmd, "inks: [{\"name\",\"color\":\"#rrggbb\",\"curve\":[[in,out],…] (0..100)}, …]"))?;
    let defaults = default_inks(n.max(a.len()).min(4));
    let mut out = Vec::new();
    for (i, ink) in a.iter().take(4).enumerate() {
        let mut d = defaults.get(i).cloned().unwrap_or_else(|| DuotoneInk::new(format!("Ink {}", i + 1), [0.0; 3]));
        if let Some(name) = ink.get("name").and_then(Value::as_str) {
            d.name = name.to_string();
        }
        if let Some(c) = ink.get("color").and_then(parse_color) {
            d.color = c.map(|v| f32::from(v) / 255.0);
        }
        if let Some(pts) = ink.get("curve").and_then(Value::as_array) {
            let mut curve: Vec<CurvePoint> =
                pts.iter().filter_map(|p| Some(CurvePoint { input: p.get(0)?.as_f64()? as f32 / 100.0, output: p.get(1)?.as_f64()? as f32 / 100.0 })).collect();
            // 1e39 is a valid JSON number but inf as f32, and a .pcraft with an inf curve can't be saved.
            if curve.iter().any(|p| !p.input.is_finite() || !p.output.is_finite()) {
                return Err(bad(cmd, "curve points must be finite numbers 0..100"));
            }
            curve.sort_by(|a, b| a.input.total_cmp(&b.input));
            if curve.len() >= 2 {
                d.curve = curve;
            }
        }
        out.push(d);
    }
    Ok(out)
}

fn duotone(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "image.mode.duotone";
    let n = match str_or(p, "type", "duotone") {
        "monotone" => 1,
        "duotone" => 2,
        "tritone" => 3,
        "quadtone" => 4,
        t => {
            return Err(bad(CMD, format!("type `{t}` (monotone|duotone|tritone|quadtone)")));
        }
    };
    let mut inks = match p.get("inks") {
        Some(v) => parse_inks(CMD, v, n)?,
        None => default_inks(n),
    };
    if inks.len() < n {
        inks.extend(default_inks(n).into_iter().skip(inks.len()));
    }
    inks.truncate(n);
    let names: Vec<String> = inks.iter().map(|i| i.name.clone()).collect();
    s.edit("Duotone", |doc, _| {
        doc.mode = ColorMode::Duotone;
        doc.duotone = Some(Duotone { inks, psd_raw: None });
        doc.color_table = None;
        Ok(())
    })?;
    Ok(json!({"inks": names}))
}

macro_rules! spec {
    ($id:literal, $label:literal, [$($m:literal),*], $params:literal, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[$($m),*], shortcut: None, params: $params, enabled: $en, run: $run, journal: true }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "image.rotation.arbitrary",
            "Arbitrary…",
            ["Image", "Image Rotation"],
            r##"{"angle":-359.99..359.99=0,"direction":"cw|ccw"="cw","interpolation":"bicubic|bilinear|nearest" (absent: Preferences › General › Image Interpolation; its not-measured variants resample as bicubic)}"##,
            rotate_arbitrary_enabled,
            rotate_arbitrary
        ),
        spec!(
            "image.mode.indexedColor",
            "Indexed Color…",
            ["Image", "Mode"],
            r##"{"palette":"selective|perceptual|adaptive|exact|systemMac|systemWindows|web|uniform"="selective","colors":2..256=256,"forced":"blackWhite|none|primaries|web"="blackWhite","transparency":bool=true,"matte":color,"dither":"diffusion|none|pattern|noise"="diffusion","amount":0..100=75} (flattens; matte: none|foreground|background|white|black|gray|netscapeGray|#rrggbb; gray=50% Gray (#808080), netscapeGray=Netscape Gray (#c0c0c0))"##,
            |s| mode_is(
                s,
                &[ColorMode::Rgb, ColorMode::Grayscale, ColorMode::Indexed, ColorMode::Duotone, ColorMode::Cmyk, ColorMode::Lab],
                "Indexed Color needs an RGB or Grayscale image"
            ),
            indexed_color
        ),
        spec!(
            "image.mode.colorTable",
            "Color Table…",
            ["Image", "Mode"],
            r##"{"table":"custom|blackBody|grayscale|spectrum|systemMac|systemWindows|web"="custom","colors":json,"entries":json,"transparent":json} (colors: ["#rrggbb", …]; entries: {"index": "#rrggbb"}; transparent: index|null)"##,
            |s| mode_is(s, &[ColorMode::Indexed], "Color Table needs an Indexed Color image"),
            color_table
        ),
        spec!(
            "image.mode.bitmap",
            "Bitmap…",
            ["Image", "Mode"],
            r##"{"resolution":1..30000=document,"method":"diffusion|threshold|pattern|halftone|customPattern"="diffusion","frequency":1..999=53,"angle":-180..180=45,"shape":"round|ellipse|line|square|diamond|cross"="round","pattern":id|name=Patterns panel selection} (resolution: Output in pixels/inch, resamples first; frequency/angle/shape: Halftone Screen, frequency in lines/inch; pattern: Custom Pattern; flattens)"##,
            |s| mode_is(s, &[ColorMode::Grayscale], "Bitmap needs a Grayscale image (Image › Mode › Grayscale first)"),
            bitmap
        ),
        spec!(
            "image.mode.duotone",
            "Duotone…",
            ["Image", "Mode"],
            r##"{"type":"duotone|monotone|tritone|quadtone"="duotone","inks":json} (inks: [{"name","color":"#rrggbb","curve":[[in,out],…] in 0..100}, …])"##,
            |s| mode_is(s, &[ColorMode::Grayscale, ColorMode::Duotone], "Duotone needs a Grayscale image (Image › Mode › Grayscale first)"),
            duotone
        ),
    ]
}

/// The gradient-map layer that renders Duotone inks over the gray composite.
pub fn duotone_display_layer(d: &Duotone) -> Layer {
    Layer::new("Duotone", LayerContent::Adjustment(d.display_adjustment()))
}

/// A copy of `doc` that displays like the printed result (Duotone inks), or None when the
/// document displays as stored.
pub fn display_document(doc: &Document) -> Option<Document> {
    let d = doc.duotone.as_ref().filter(|_| doc.mode == ColorMode::Duotone)?;
    let mut out = doc.clone();
    out.layers.push(duotone_display_layer(d));
    Some(out)
}

#[cfg(test)]
#[path = "rotate_canvas_right_angle_tests.rs"]
mod rotate_canvas_right_angle_tests;
#[cfg(test)]
#[path = "rotate_canvas_selection_tests.rs"]
mod rotate_canvas_selection_tests;
#[cfg(test)]
#[path = "rotate_canvas_subpixel_tests.rs"]
mod rotate_canvas_subpixel_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod color_table_index_tests;
#[cfg(test)]
#[path = "rotate_canvas_tiny_angle_tests.rs"]
mod rotate_canvas_tiny_angle_tests;

#[cfg(test)]
mod color_table_presets_tests;
#[cfg(test)]
#[path = "crop_32bit_turn_tests.rs"]
mod crop_32bit_turn_tests;
