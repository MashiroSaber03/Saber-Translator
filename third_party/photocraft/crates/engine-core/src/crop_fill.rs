//! The Crop tool's Fill: Content-Aware Fill (#3823). After a rotated crop or one that extends past
//! the canvas, the area the original image doesn't cover (the corners a rotation uncovers, the
//! strips an extension adds) is filled from its surroundings instead of holding the background
//! colour or transparency.
//!
//! Which layers: the Background and the active pixel layer, each sampled independently. Unmeasured
//! cases (Delete Cropped Pixels off, or a hidden, locked or nonpixel active layer) retain the
//! Background-else-active target. Other layers keep their transparency, as after a plain crop.
//! Each connected piece of the
//! uncovered area (each corner, each edge strip) is filled on its own, with Photoshop's sampling
//! window around that piece, and only pixels the image covers are sampled.
//!
//! Pixels an earlier crop with Delete Cropped Pixels off hid past the canvas edges are still the
//! layer's. Under a turned frame they count as covered, so they are kept (and sampled) rather than
//! filled over; a straight crop fills all of the area past the old canvas, them included, as
//! Photoshop does (#8060).

use photocraft_doc::{Document, LayerId};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use rayon::prelude::*;

use crate::{EngineError, Result};

/// Seed for the patch search, so a crop fills the same way every time.
const SEED: u64 = 1;

/// The largest canvas (pixels) the uncovered area is worked out for: the Content-Aware window cap.
const MAX_PIXELS: u64 = 400_000_000;

/// Limit for the dense native-float input read when reaching beyond the normal sampling window.
const MAX_WIDENED_SAMPLE_BYTES: usize = 512 << 20;

/// Where the cropped canvas came from in the original document.
#[derive(Clone, Debug)]
pub(crate) struct Coverage {
    /// Cropped canvas → original document: `[a, b, c, d, e, f]` with
    /// `x = a·u + b·v + e`, `y = c·u + d·v + f`.
    pub map: [f64; 6],
    /// The original canvas size (px).
    pub width: f64,
    pub height: f64,
    /// Whether the map rotates (its resampled edge is antialiased against the background colour).
    pub rotated: bool,
    /// Each candidate target's pixels before a turned crop (original document px), set by
    /// [`Coverage::holding`]: where they lie past the old canvas they are hidden image, not
    /// uncovered area. A straight crop has none: Photoshop fills over hidden pixels there.
    pub held: Option<Vec<(LayerId, Surface)>>,
}

impl Coverage {
    /// An unrotated crop to `r` (original document px).
    pub fn crop(r: Rect, width: u32, height: u32) -> Self {
        Coverage { map: [1.0, 0.0, 0.0, 1.0, f64::from(r.x0), f64::from(r.y0)], width: f64::from(width), height: f64::from(height), rotated: false, held: None }
    }

    /// Takes the pixels of the layer the fill will go to from `doc` before a turned crop (the
    /// surface is shared, not copied), so hidden pixels past the old canvas count as covered.
    pub fn holding(mut self, doc: &Document, active: Option<LayerId>) -> Self {
        self.held = Some(
            target_layer(doc, active)
                .ok()
                .into_iter()
                .chain(additional_target(doc, active))
                .filter_map(|id| doc.layer(id).and_then(|l| l.surface()).map(|surface| (id, surface.clone())))
                .collect(),
        );
        self
    }

    /// Whether the cropped canvas's pixel (u, v) is the original image's: its centre maps inside
    /// the original canvas by at least half the pixel's projected size (exact for an unrotated
    /// crop); a rotated crop also refills the one-pixel antialiased edge, which the resampling
    /// blended with the background colour.
    fn covered(&self, u: i32, v: i32, margin: f64, held: Option<&Surface>) -> bool {
        let [a, b, c, d, e, f] = self.map;
        let (cu, cv) = (f64::from(u) + 0.5, f64::from(v) + 0.5);
        let (x, y) = (a * cu + b * cv + e, c * cu + d * cv + f);
        (x >= margin && y >= margin && x <= self.width - margin && y <= self.height - margin) || Self::holds(held, x, y)
    }

    /// Whether the layer held an image pixel at original document point (x, y) past the canvas
    /// (#8060): mostly opaque there and one pixel around it too (the turned edge is blended with
    /// the background colour, as at the canvas edge). Without an alpha channel
    /// hidden pixels can't be told from empty ones: nothing is held.
    fn holds(held: Option<&Surface>, x: f64, y: f64) -> bool {
        let Some(surf) = held else { return false };
        let format = surf.format();
        if !(format.alpha && x.is_finite() && y.is_finite()) {
            return false;
        }
        let a = surf.channels().saturating_sub(1);
        let at = |x: f64, y: f64| {
            let (fx, fy) = (x.floor(), y.floor());
            let limit = f64::from(i32::MAX);
            fx.abs() < limit && fy.abs() < limit && surf.sample_channel(fx as i32, fy as i32, a) > 0.5
        };
        const ROUND: [(f64, f64); 5] = [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)];
        ROUND.iter().all(|&(dx, dy)| at(x + dx, y + dy))
    }

    fn margin(&self) -> f64 {
        let [a, b, ..] = self.map;
        0.5 * (a.abs() + b.abs()) + if self.rotated { 1.0 } else { 0.0 }
    }
}

/// Labels of the uncovered pixels: 0 covered, `UNLABELLED` uncovered before labelling, else the
/// component number (1-based).
const UNLABELLED: u32 = u32::MAX;

/// Fills the area of the cropped `doc` that `cov` says the original image doesn't cover (see the
/// module docs). Nothing uncovered: nothing changes. Errors leave `doc` to be rolled back by the
/// caller's history step. Returns whether any uncovered pixels were filled, for the history name.
pub(crate) fn fill_uncovered(doc: &mut Document, active: Option<LayerId>, cov: &Coverage, delete: bool) -> Result<bool> {
    let first = target_layer(doc, active);
    let additional = if delete { additional_target(doc, active) } else { None };
    let mut filled = fill_layer(doc, first, cov, false)?;
    if let Some(id) = additional {
        filled |= fill_layer(doc, Ok(id), cov, true)?;
    }
    Ok(filled)
}

/// One target at a time keeps the label/window allocations bounded to one canvas. The caller's
/// existing edit/compound transaction rolls every target back if a later fill fails.
fn fill_layer(doc: &mut Document, id: Result<LayerId>, cov: &Coverage, own_pixels: bool) -> Result<bool> {
    let canvas = doc.bounds();
    let (w, h) = (canvas.width(), canvas.height());
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(EngineError::Other(format!("the {w} x {h} crop is too large for Content-Aware fill")));
    }
    let (w, h) = (w as usize, h as usize);
    let len = w.checked_mul(h).ok_or_else(|| EngineError::Other("the crop is too large for Content-Aware fill".into()))?;
    if len == 0 {
        return Ok(false);
    }
    let margin = cov.margin();
    let held = id.as_ref().ok().and_then(|id| cov.held.as_ref()?.iter().find(|(held_id, _)| held_id == id).map(|(_, surface)| surface));
    let mut labels = crate::allocation::filled(len, 0u32, "Content-Aware crop fill")?;
    labels.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, l) in row.iter_mut().enumerate() {
            if !cov.covered(x as i32, y as i32, margin, held) {
                *l = UNLABELLED;
            }
        }
    });
    if !labels.contains(&UNLABELLED) {
        return Ok(false);
    }
    if !labels.contains(&0) {
        return if own_pixels {
            Ok(false)
        } else {
            Err(EngineError::Other("Content-Aware fill needs some of the image inside the crop to sample from".into()))
        };
    }
    // Resolve an absent target only after the no-fill/sample checks, preserving the legacy path.
    let id = id?;
    let surf = doc.layer(id).and_then(|l| l.surface()).ok_or_else(|| EngineError::Other("Content-Aware fill needs a pixel layer".into()))?;
    let n = surf.format().channels().max(1);
    let has_alpha = surf.format().alpha;
    let has_pixel = |x, y| !has_alpha || surf.sample_channel(x, y, n - 1) > 0.0;
    let donor_bounds = own_pixels.then(|| if has_alpha { surf.content_bounds().intersect(&canvas) } else { canvas });
    // The added target is optional when it has no covered pixels of its own to sample.
    // This check does not absorb errors from synthesis or allocation.
    if donor_bounds.is_some_and(|bounds| {
        !contains_donor(bounds, |x, y| {
            let at = usize::try_from(y).ok().and_then(|y| y.checked_mul(w)).zip(usize::try_from(x).ok()).and_then(|(r, x)| r.checked_add(x));
            at.and_then(|i| labels.get(i)) == Some(&0) && has_pixel(x, y)
        })
    }) {
        return Ok(false);
    }
    let pieces = label_components(&mut labels, w, h)?;
    let label = |x: i32, y: i32| -> u32 {
        if x < 0 || y < 0 {
            return 0;
        }
        (y as usize).checked_mul(w).and_then(|i| i.checked_add(x as usize)).and_then(|i| labels.get(i)).copied().unwrap_or(0)
    };
    let fill_piece = |(k, bounds): (usize, &Rect)| -> Result<(Rect, Vec<f32>)> {
        let k = k as u32 + 1;
        // A partial active layer can have no donor near a distant turned corner. Only that
        // added target may widen its sampling envelope; its hole and output stay unchanged.
        let usable = |x, y| label(x, y) == 0 && (!own_pixels || has_pixel(x, y));
        let sampling_bounds = if let Some(donor_bounds) = donor_bounds {
            let window = crate::content_sampling::sampling_window(*bounds, canvas).intersect(&donor_bounds);
            if contains_donor(window, usable) { *bounds } else { widened_sampling_bounds(*bounds, donor_bounds, canvas, n)? }
        } else {
            *bounds
        };
        let (window, px) = crate::content_sampling::content_aware_native(
            surf,
            sampling_bounds,
            canvas,
            true,
            SEED,
            |x, y| label(x, y) == k,
            // A partial active layer (EdgeHalf in #10868) must extend its own image, not
            // sample its empty canvas rows into the new strip. Keep legacy sampling intact.
            usable,
        )?;
        // The piece's bounds, its pixels from the fill and the rest as they were.
        let mut out = crate::allocation::read_region(surf, *bounds, "Content-Aware crop output")?;
        let ww = window.width() as usize;
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                if label(x, y) != k || !window.contains(x, y) {
                    continue;
                }
                let src = ((y - window.y0) as usize * ww + (x - window.x0) as usize) * n;
                let dst = ((y - bounds.y0) as usize * bounds.width() as usize + (x - bounds.x0) as usize) * n;
                if let (Some(s), Some(d)) = (px.get(src..src + n), out.get_mut(dst..dst + n)) {
                    d.copy_from_slice(s);
                }
            }
        }
        Ok((*bounds, out))
    };
    let filled: Vec<(Rect, Vec<f32>)> = if own_pixels {
        // A fallback window can span the canvas: keep only one added-target window live.
        pieces.iter().enumerate().map(fill_piece).collect::<Result<_>>()?
    } else {
        pieces.par_iter().enumerate().map(fill_piece).collect::<Result<_>>()?
    };
    let surf = doc.layer_mut(id).and_then(|l| l.surface_mut()).ok_or_else(|| EngineError::Other("Content-Aware fill needs a pixel layer".into()))?;
    for (r, px) in filled {
        surf.write_region(r, &px);
    }
    Ok(true)
}

/// Checks the candidate rectangle for a covered pixel that passes the target's donor policy.
fn contains_donor(bounds: Rect, usable: impl Fn(i32, i32) -> bool) -> bool {
    (bounds.y0..bounds.y1).any(|y| (bounds.x0..bounds.x1).any(|x| usable(x, y)))
}

/// Widens the sampling envelope to include distant donors, after pricing the actual float read.
fn widened_sampling_bounds(piece: Rect, donors: Rect, canvas: Rect, channels: usize) -> Result<Rect> {
    let expanded = piece.union(&donors);
    let window = crate::content_sampling::sampling_window(expanded, canvas);
    let bytes = (window.width() as usize)
        .checked_mul(window.height() as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .and_then(|samples| samples.checked_mul(std::mem::size_of::<f32>()));
    if bytes.is_none_or(|bytes| bytes > MAX_WIDENED_SAMPLE_BYTES) {
        return Err(EngineError::Other("the expanded Content-Aware crop sampling window is too large".into()));
    }
    Ok(expanded)
}

/// Whether a straight crop to `r` (original document px) must stay a plain crop: it grows the canvas
/// past one edge, and a layer the fill doesn't go to has content past the canvas inside the area
/// that adds. Photoshop then synthesises nothing and names the step "Crop", whatever the layer's
/// kind; content past the canvas elsewhere keeps the fill (#17689). The fill targets' own hidden
/// pixels are filled over instead (#8060). A frame growing on several sides keeps the fill: that
/// case wasn't measured.
pub(crate) fn hidden_content_in_added_area(doc: &Document, active: Option<LayerId>, r: Rect, delete: bool) -> bool {
    let canvas = doc.bounds();
    let added = match [r.x0 < canvas.x0, r.y0 < canvas.y0, r.x1 > canvas.x1, r.y1 > canvas.y1] {
        [true, false, false, false] => Rect::new(r.x0, r.y0, canvas.x0.min(r.x1), r.y1),
        [false, true, false, false] => Rect::new(r.x0, r.y0, r.x1, canvas.y0.min(r.y1)),
        [false, false, true, false] => Rect::new(canvas.x1.max(r.x0), r.y0, r.x1, r.y1),
        [false, false, false, true] => Rect::new(r.x0, canvas.y1.max(r.y0), r.x1, r.y1),
        _ => return false,
    };
    let filled = [target_layer(doc, active).ok(), if delete { additional_target(doc, active) } else { None }];
    let sample = doc.pixel_format().sample;
    doc.walk().into_iter().any(|(_, _, layer)| {
        !matches!(layer.content, photocraft_doc::LayerContent::Group(_))
            && !filled.contains(&Some(layer.id))
            && crate::damage::align_bounds(layer, canvas, sample).is_some_and(|bounds| !bounds.intersect(&added).is_empty())
    })
}

/// Only the measured, editable active-raster case adds a target to the Background. Ancestor
/// visibility and locks count too; all unmeasured cases keep the original target selection.
fn additional_target(doc: &Document, active: Option<LayerId>) -> Option<LayerId> {
    let background = doc.background()?.id;
    let id = active.filter(|id| *id != background)?;
    let path = doc.path_of(id)?;
    let layer = doc.layer_at(&path)?;
    (matches!(layer.content, photocraft_doc::LayerContent::Raster(_)) && doc.shown_at(&path) && !doc.locks_at(&path).any()).then_some(id)
}

/// The Background, else the active pixel layer.
fn target_layer(doc: &Document, active: Option<LayerId>) -> Result<LayerId> {
    if let Some(bg) = doc.background() {
        return Ok(bg.id);
    }
    active
        .filter(|id| doc.layer(*id).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_))))
        .ok_or_else(|| EngineError::Other("Content-Aware crop fill needs a Background or an active pixel layer".into()))
}

/// Numbers the 8-connected pieces of `UNLABELLED` pixels 1, 2, … and returns each one's bounds.
fn label_components(labels: &mut [u32], w: usize, h: usize) -> Result<Vec<Rect>> {
    let mut pieces: Vec<Rect> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..labels.len() {
        if labels.get(start) != Some(&UNLABELLED) {
            continue;
        }
        let k = u32::try_from(pieces.len() + 1).ok().filter(|k| *k < UNLABELLED).ok_or_else(|| EngineError::Other("too many uncovered areas".into()))?;
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        if let Some(l) = labels.get_mut(start) {
            *l = k;
        }
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if (dx, dy) == (0, 0) || nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if let Some(l) = labels.get_mut(j)
                        && *l == UNLABELLED
                    {
                        *l = k;
                        stack.push(j);
                    }
                }
            }
        }
        pieces.push(Rect::new(x0 as i32, y0 as i32, x1 as i32 + 1, y1 as i32 + 1));
    }
    Ok(pieces)
}

#[cfg(test)]
#[path = "crop_content_aware_fallback_tests.rs"]
mod fallback_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_8_connected_with_their_bounds() {
        let (w, h) = (6, 4);
        let u = UNLABELLED;
        #[rustfmt::skip]
        let mut l = vec![
            u, 0, 0, 0, 0, u,
            0, u, 0, 0, 0, u,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, u, u, 0,
        ];
        let pieces = label_components(&mut l, w, h).unwrap();
        assert_eq!(pieces, vec![Rect::new(0, 0, 2, 2), Rect::new(5, 0, 6, 2), Rect::new(3, 3, 5, 4)]);
        assert_eq!(l[7], 1);
        assert_eq!(l[11], 2);
        assert_eq!(l[22], 3);
    }

    #[test]
    fn unrotated_coverage_is_exact() {
        let c = Coverage::crop(Rect::new(-2, 0, 8, 4), 5, 4);
        let m = c.margin();
        assert!(!c.covered(1, 0, m, None), "x = -1");
        assert!(c.covered(2, 0, m, None), "x = 0");
        assert!(c.covered(6, 0, m, None), "x = 4");
        assert!(!c.covered(7, 0, m, None), "x = 5");
    }

    /// The active layer is a second fill target only as a visible, unlocked pixel layer with
    /// visible, unlocked ancestors: each unmeasured state keeps the Background alone. Every state
    /// here is a pure function of the layer tree; `crop_content_aware_layers.rs` runs a few of them
    /// through `image.crop`.
    #[test]
    fn only_a_visible_unlocked_active_raster_adds_a_target() {
        use photocraft_doc::{Layer, LayerContent, TextLayer};
        let mut s = crate::session();
        s.execute("file.new", serde_json::json!({"width": 8, "height": 8, "background": "white"})).unwrap();
        let base = (*s.active().unwrap().doc).clone();
        let fmt = base.pixel_format();
        let background = base.background().unwrap().id;
        // The active layer `layer`, at the root or inside a group that `ancestor` edits.
        let with = |layer: Layer, ancestor: Option<fn(&mut Layer)>| {
            let mut d = base.clone();
            let id = layer.id;
            match ancestor {
                None => d.layers.push(layer),
                Some(edit) => {
                    let mut group = Layer::group("Ancestor", vec![layer]);
                    edit(&mut group);
                    d.layers.push(group);
                }
            }
            (additional_target(&d, Some(id)), id)
        };
        let (got, id) = with(Layer::raster("Active", fmt), None);
        assert_eq!(got, Some(id), "a visible, unlocked raster");
        let plain_group: fn(&mut Layer) = |_| {};
        let (got, id) = with(Layer::raster("Active", fmt), Some(plain_group));
        assert_eq!(got, Some(id), "inside a visible, unlocked group");
        let text = Layer::new("T", LayerContent::Text(TextLayer { text: "T".into(), ..Default::default() }));
        assert_eq!(with(text, None).0, None, "a type layer");
        let mut hidden = Layer::raster("Active", fmt);
        hidden.visible = false;
        assert_eq!(with(hidden, None).0, None, "a hidden layer");
        for lock in ["all", "pixels", "transparency", "position", "artboard"] {
            let mut locked = Layer::raster("Active", fmt);
            assert!(locked.locks.set(lock, true));
            assert_eq!(with(locked, None).0, None, "lock {lock}");
        }
        let hidden_group: fn(&mut Layer) = |g| g.visible = false;
        assert_eq!(with(Layer::raster("Active", fmt), Some(hidden_group)).0, None, "a hidden ancestor");
        let locked_group: fn(&mut Layer) = |g| assert!(g.locks.set("pixels", true));
        assert_eq!(with(Layer::raster("Active", fmt), Some(locked_group)).0, None, "a locked ancestor");
        assert_eq!(additional_target(&base, Some(background)), None, "the Background itself");
        assert_eq!(additional_target(&base, None), None, "no active layer");
    }
}
