//! Color Replacement: recolour pixels similar to a sampled colour using a non-separable blend
//! (Hue, Saturation, Color or Luminosity) with the foreground colour.

use photocraft_color::BlendMode;
use photocraft_color::blend::blend_rgb;
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba_into, to_rgba};
use serde::{Deserialize, Serialize};

use crate::Stroke;
use crate::retouch::{Footprint, Region, StrokeTooLarge, apply_dab_stroke, apply_dab_stroke_with_mods};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ReplaceMode {
    Hue,
    Saturation,
    #[default]
    Color,
    Luminosity,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Sampling {
    /// Resample under the brush centre at every dab.
    #[default]
    Continuous,
    /// Sample once, where the stroke starts.
    Once,
    /// Replace only colours near the background swatch.
    BackgroundSwatch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Limits {
    /// Matching pixels anywhere under the brush.
    Discontiguous,
    /// Matching pixels connected to the brush centre.
    #[default]
    Contiguous,
    /// Contiguous, and stop at edges (no soft tolerance falloff).
    FindEdges,
}

/// What the Tolerance follows during a stroke (the brush popup's "Tolerance:" control, #17786).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToleranceControl {
    /// The full Tolerance at every dab.
    #[default]
    Off,
    /// Each dab uses Tolerance x the pen pressure at that dab.
    PenPressure,
    /// Kept at the full Tolerance: only measured without wheel data, where it does that.
    StylusWheel,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ReplaceSettings {
    pub mode: ReplaceMode,
    pub sampling: Sampling,
    pub limits: Limits,
    /// 0..1 (max per-channel RGB distance).
    pub tolerance: f32,
    /// Whether [`ReplaceSettings::tolerance`] follows the pen pressure, dab by dab.
    pub tolerance_control: ToleranceControl,
    pub anti_alias: bool,
    /// Replacement (foreground) colour, straight RGBA.
    pub color: [f32; 4],
    /// The inks [`ReplaceSettings::color`] was picked as, when it was picked as CMYK (#4196, the
    /// same pair a Brush stroke carries, `BrushSettings::color_cmyk`). In a CMYK document the ink
    /// channels of the Color blend come from these rather than from converting `color` again.
    pub color_inks: Option<[f32; 4]>,
    /// Background swatch for [`Sampling::BackgroundSwatch`].
    pub background: [f32; 4],
}

impl Default for ReplaceSettings {
    fn default() -> Self {
        Self {
            mode: ReplaceMode::Color,
            sampling: Sampling::Continuous,
            limits: Limits::Contiguous,
            tolerance: 0.3,
            tolerance_control: ToleranceControl::Off,
            anti_alias: true,
            color: [1.0, 0.0, 0.0, 1.0],
            color_inks: None,
            background: [1.0; 4],
        }
    }
}

#[cfg(test)]
#[path = "replace_tolerance_falloff_tests.rs"]
mod replace_tolerance_falloff_tests;

#[cfg(test)]
#[path = "replace_tolerance_pressure_tests.rs"]
mod replace_tolerance_pressure_tests;

fn dist(a: &[f32; 4], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())
}

/// Replace colours along a stroke. Returns the damaged rectangle, or an error for a stroke too large to run.
pub fn apply_color_replacement(
    target: &mut Surface,
    stroke: &Stroke,
    rs: &ReplaceSettings,
    selection: Option<&Surface>,
    lock_transparency: bool,
) -> Result<Rect, StrokeTooLarge> {
    let effect = color_replacement_effect(target.clone(), rs.clone());
    // Only the Anti-alias-off branch reads a footprint's modulation map (#13160), so only that
    // route pays the second rasterising pass that builds it.
    if rs.anti_alias {
        apply_dab_stroke(target, stroke, selection, lock_transparency, 0, effect)
    } else {
        apply_dab_stroke_with_mods(target, stroke, selection, lock_transparency, 0, effect)
    }
}

/// One Color Replacement dab's edit of a working copy, matching against `pre` (the target before
/// the stroke). Shared by [`apply_color_replacement`] and live previews that run the dabs as they
/// come, so both recolour the same pixels.
pub fn color_replacement_effect(pre: Surface, rs: ReplaceSettings) -> impl FnMut(&mut Region, &Footprint) {
    let fmt = pre.format();
    let n = fmt.channels();
    // The CMYK profile of the document being recoloured, in scope where this effect is built (the
    // engine enters it for the command, as it does for a Brush stroke). Every conversion to and
    // from the RGB blend space goes through it, so the inks mean the document's device colour and
    // not the built-in coated CMYK (#11918). Captured here and re-entered for each dab: a live
    // preview runs this closure after the command that built it has returned. The same scope covers
    // the pre-stroke reads the match is measured on (`pre.rgba`, `pre.read_rgba_into`), so on a
    // document that carries a CMYK profile of its own which pixels fall inside the tolerance can
    // move as well as the inks the dab stores.
    let cmyk = photocraft_color::convert::active_cmyk_space();
    let mode = match rs.mode {
        ReplaceMode::Hue => BlendMode::Hue,
        ReplaceMode::Saturation => BlendMode::Saturation,
        ReplaceMode::Color => BlendMode::Color,
        ReplaceMode::Luminosity => BlendMode::Luminosity,
    };
    let fg = [rs.color[0], rs.color[1], rs.color[2]];
    // In a Lab/8 document Color mode keeps the pixel's L and takes the foreground's a and b, as in
    // the reference application (#11922): the stored a, b channels move straight to its. Lab/16
    // wasn't measured and keeps the RGB blend.
    let lab_color = fmt.mode == photocraft_color::ColorMode::Lab && fmt.sample == photocraft_color::SampleType::U8 && rs.mode == ReplaceMode::Color;
    // In a CMYK/8 document the Color mode works on the document's own ink channels, the rule
    // ISO 32000-1 11.3.5.3 gives for a non-separable blend in a CMYK space (#11918): C, M and Y
    // complemented, blended like RGB - Color is SetLum(source, L(backdrop)) with ClipColor pulling
    // the result back into gamut towards grey, which is what keeps the lightness of the BOTTOM
    // layer - and complemented back, K from the backdrop. No RGB round trip goes through the pixel.
    // CMYK/16 and the other three modes were not measured and keep the RGB blend.
    let cmyk_color = fmt.mode == photocraft_color::ColorMode::Cmyk && fmt.sample == photocraft_color::SampleType::U8 && rs.mode == ReplaceMode::Color;
    let fg_ab = {
        let l = photocraft_color::convert::srgb_to_lab(fg);
        [(l[1] + 128.0) / 255.0, (l[2] + 128.0) / 255.0]
    };
    let full_tol = rs.tolerance.clamp(0.0, 1.0);
    let soft = rs.anti_alias && rs.limits != Limits::FindEdges;
    let mut once: Option<[f32; 3]> = None;
    // The dab's own tolerance: on Pen Pressure the Tolerance times the pen pressure at the dab, as
    // the reference measures (#17786); a mouse reports full pressure, so it keeps the whole Tolerance.
    let dab_tol = move |fp: &Footprint| match rs.tolerance_control {
        ToleranceControl::PenPressure => full_tol * fp.dab.pressure.clamp(0.0, 1.0),
        ToleranceControl::Off | ToleranceControl::StylusWheel => full_tol,
    };
    let match_w = move |d: f32, tol: f32| -> f32 {
        if d > tol {
            0.0
        } else if soft && tol > 0.0 {
            // Soft across the whole tolerance, as the reference measures (#11916): each dab
            // replaces less the further a colour is from the sample. The exponent is fitted to
            // its eight-block table (within 6 levels at Tolerance 10, 30, 50 and 100).
            (1.0 - (d / tol).powf(1.15)).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    let mut dab = move |work: &mut Region, fp: &Footprint| {
        // The foreground's inks for this dab, only where the blend runs on the ink channels: the
        // values it was picked as when it was picked as CMYK, else its RGB through the CMYK profile
        // of the document (the scope this runs in). The `[0.0; 4]` arm is never read: `recolor`
        // only uses `fg_inks` where `cmyk_color` holds.
        let fg_inks = if cmyk_color { rs.color_inks.unwrap_or_else(|| photocraft_color::convert::rgb_to_cmyk(fg)) } else { [0.0; 4] };
        let (cx, cy) = (fp.dab.center.x.floor() as i32, fp.dab.center.y.floor() as i32);
        let sampled = match rs.sampling {
            Sampling::Continuous => {
                let c = pre.rgba(cx, cy);
                [c[0], c[1], c[2]]
            }
            Sampling::Once => *once.get_or_insert_with(|| {
                let c = pre.rgba(cx, cy);
                [c[0], c[1], c[2]]
            }),
            Sampling::BackgroundSwatch => [rs.background[0], rs.background[1], rs.background[2]],
        };
        let r = fp.rect.intersect(&work.rect);
        if r.is_empty() {
            return;
        }
        let tol = dab_tol(fp);
        let (w, h) = (r.width() as usize, r.height() as usize);
        let mut pre_px = vec![[0.0f32; 4]; w * h];
        pre.read_rgba_into(r, &mut pre_px);
        // Per-pixel match weight.
        let mut weight = vec![0.0f32; w * h];
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                if fp.at(x, y) <= 0.0 {
                    continue;
                }
                // Match against the pre-stroke colours, so pixels recoloured by earlier dabs of
                // this stroke still count as the sampled colour.
                let c = pre_px[(y - r.y0) as usize * w + (x - r.x0) as usize];
                if c[3] <= 0.0 {
                    continue;
                }
                weight[(y - r.y0) as usize * w + (x - r.x0) as usize] = match_w(dist(&c, sampled), tol);
            }
        }
        if rs.limits != Limits::Discontiguous {
            // Keep only the region connected to the centre (4-connected flood fill).
            let mut keep = vec![false; w * h];
            let start = (cx.clamp(r.x0, r.x1 - 1), cy.clamp(r.y0, r.y1 - 1));
            let si = (start.1 - r.y0) as usize * w + (start.0 - r.x0) as usize;
            if weight[si] > 0.0 {
                let mut stack = vec![si];
                keep[si] = true;
                while let Some(i) = stack.pop() {
                    let (x, y) = (i % w, i / w);
                    let mut nb = |j: usize| {
                        if !keep[j] && weight[j] > 0.0 {
                            keep[j] = true;
                            stack.push(j);
                        }
                    };
                    if x > 0 {
                        nb(i - 1);
                    }
                    if x + 1 < w {
                        nb(i + 1);
                    }
                    if y > 0 {
                        nb(i - w);
                    }
                    if y + 1 < h {
                        nb(i + w);
                    }
                }
            }
            for (wv, k) in weight.iter_mut().zip(&keep) {
                if !k {
                    *wv = 0.0;
                }
            }
        }
        // A pixel recoloured by `k` (0..1), into `out`.
        let recolor = |px: &[f32], k: f32, out: &mut [f32; 8]| {
            out[..n].copy_from_slice(px);
            if lab_color {
                out[1] += (fg_ab[0] - px[1]) * k;
                out[2] += (fg_ab[1] - px[2]) * k;
                return;
            }
            if cmyk_color {
                // The ink channels themselves, per the comment on `cmyk_color`: complement C, M,
                // Y, blend like RGB, complement back. K (`out[3]`) and the alpha keep the
                // backdrop's values, which is what the standard has Color take from it.
                let cb = [1.0 - px[0], 1.0 - px[1], 1.0 - px[2]];
                let cs = [1.0 - fg_inks[0], 1.0 - fg_inks[1], 1.0 - fg_inks[2]];
                let b = blend_rgb(BlendMode::Color, cb, cs);
                // `cmyk_color` only holds for a CMYK format, whose pixels carry the four inks
                // first, so channels 0..3 of `px` and `out` are C, M, Y and K.
                for i in 0..3 {
                    let ink = (1.0 - b[i]).clamp(0.0, 1.0);
                    out[i] = px[i] + (ink - px[i]) * k;
                }
                return;
            }
            let c = to_rgba(&fmt, px);
            let b = blend_rgb(mode, [c[0], c[1], c[2]], fg);
            let o = [c[0] + (b[0] - c[0]) * k, c[1] + (b[1] - c[1]) * k, c[2] + (b[2] - c[2]) * k, c[3]];
            from_rgba_into(&fmt, o, out);
        };
        // A sample as the document stores it.
        let stored = |v: f32| match fmt.sample {
            photocraft_color::SampleType::U8 => (v.clamp(0.0, 1.0) * 255.0).round(),
            photocraft_color::SampleType::U16 => (v.clamp(0.0, 1.0) * 65535.0).round(),
            photocraft_color::SampleType::F32 => v,
        };
        let mut enc = [0.0f32; 8];
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let wt = weight[(y - r.y0) as usize * w + (x - r.x0) as usize];
                let k = fp.at(x, y) * wt;
                if k <= 0.0 {
                    continue;
                }
                let px = work.px_mut(x, y);
                // With Anti-alias off the tip has a hard edge (#11917): a pixel it reaches takes
                // the dab's full strength (its flow and pressure), not its partial coverage. A soft
                // tip too, over the same reach as with Anti-alias on: the pixels its blended edge
                // would change as stored, not its faint tail past them. Only the tip's edge is
                // hardened that way (#13160): modulations that are not the edge — Wet Edges and
                // per-tip Texture — keep scaling the strength the dab leaves on the pixel.
                let k = if rs.anti_alias {
                    k
                } else {
                    recolor(px, k, &mut enc);
                    if enc[..n].iter().zip(px.iter()).all(|(a, b)| stored(*a) == stored(*b)) {
                        continue;
                    }
                    fp.modulated_at(x, y) * wt
                };
                recolor(px, k, &mut enc);
                px.copy_from_slice(&enc[..n]);
            }
        }
    };
    move |work: &mut Region, fp: &Footprint| photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || dab(work, fp))
}

#[cfg(test)]
#[path = "replace_anti_alias_tests.rs"]
mod replace_anti_alias_tests;

#[cfg(test)]
#[path = "replace_lab_tests.rs"]
mod replace_lab_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BrushSettings, StrokePoint};
    use photocraft_color::PixelFormat;
    use photocraft_color::blend::lum;

    fn setup(fmt: PixelFormat) -> Surface {
        let mut s = Surface::new(fmt);
        // Left: mid green; right: dark blue.
        s.fill_rect(Rect::new(0, 0, 40, 40), &photocraft_raster::from_rgba(&fmt, [0.2, 0.6, 0.2, 1.0]));
        s.fill_rect(Rect::new(40, 0, 80, 40), &photocraft_raster::from_rgba(&fmt, [0.1, 0.1, 0.5, 1.0]));
        s
    }

    fn stroke() -> Stroke {
        Stroke {
            brush: BrushSettings { size: 30.0, hardness: 1.0, spacing: 0.25, pressure_size: false, ..Default::default() },
            points: vec![StrokePoint::new(20.0, 20.0, 1.0), StrokePoint::new(60.0, 20.0, 1.0)],
        }
    }

    #[test]
    fn modes_follow_the_nonseparable_definitions() {
        let fg = [1.0, 0.0, 0.0, 1.0];
        for mode in [ReplaceMode::Hue, ReplaceMode::Saturation, ReplaceMode::Color, ReplaceMode::Luminosity] {
            let mut s = setup(PixelFormat::RGBA32F);
            let rs = ReplaceSettings { mode, sampling: Sampling::Once, limits: Limits::Discontiguous, tolerance: 0.1, color: fg, ..Default::default() };
            apply_color_replacement(&mut s, &stroke(), &rs, None, false).unwrap();
            let c = s.rgba(20, 20);
            let green = [0.2, 0.6, 0.2];
            match mode {
                // Hue/Color keep the luminosity of the original.
                ReplaceMode::Hue | ReplaceMode::Color => {
                    assert!((lum([c[0], c[1], c[2]]) - lum(green)).abs() < 1e-3, "{mode:?} {c:?}");
                    assert!(c[0] > c[1], "{mode:?} turned red-ish {c:?}");
                }
                ReplaceMode::Saturation => assert!((lum([c[0], c[1], c[2]]) - lum(green)).abs() < 1e-3 && c[1] > c[0], "{c:?}"),
                ReplaceMode::Luminosity => assert!((lum([c[0], c[1], c[2]]) - lum([1.0, 0.0, 0.0])).abs() < 1e-3, "{c:?}"),
            }
            // Sampling once on green: the blue half is outside the tolerance and untouched.
            let b = s.rgba(60, 20);
            assert!((b[2] - 0.5).abs() < 1e-3 && (b[0] - 0.1).abs() < 1e-3, "{mode:?} {b:?}");
        }
    }

    #[test]
    fn continuous_sampling_follows_the_cursor_and_swatch_limits() {
        let mut s = setup(PixelFormat::RGBA8);
        let rs = ReplaceSettings {
            mode: ReplaceMode::Color,
            sampling: Sampling::Continuous,
            limits: Limits::Contiguous,
            tolerance: 0.1,
            color: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        apply_color_replacement(&mut s, &stroke(), &rs, None, false).unwrap();
        assert!(s.rgba(20, 20)[0] > 0.3 && s.rgba(70, 20)[0] > s.rgba(70, 20)[1], "both halves recoloured {:?} {:?}", s.rgba(20, 20), s.rgba(70, 20));
        // Background swatch = white: nothing matches.
        let mut s2 = setup(PixelFormat::RGBA8);
        let rs2 = ReplaceSettings { sampling: Sampling::BackgroundSwatch, background: [1.0; 4], ..rs };
        apply_color_replacement(&mut s2, &stroke(), &rs2, None, false).unwrap();
        assert_eq!(s2.rgba(20, 20), setup(PixelFormat::RGBA8).rgba(20, 20));
    }

    #[test]
    fn contiguous_stops_at_disconnected_matches() {
        let fmt = PixelFormat::RGBA32F;
        let mut s = Surface::new(fmt);
        s.fill_rect(Rect::new(0, 0, 60, 40), &[0.2, 0.6, 0.2, 1.0]);
        // A blue wall column separates a green island at x 34..40.
        s.fill_rect(Rect::new(30, 0, 34, 40), &[0.0, 0.0, 1.0, 1.0]);
        let st = Stroke { points: vec![StrokePoint::new(20.0, 20.0, 1.0)], ..stroke() };
        for (limits, island_changed) in [(Limits::Contiguous, false), (Limits::Discontiguous, true)] {
            let mut t = s.clone();
            let rs = ReplaceSettings {
                mode: ReplaceMode::Color,
                sampling: Sampling::Once,
                limits,
                tolerance: 0.05,
                color: [1.0, 0.0, 0.0, 1.0],
                ..Default::default()
            };
            apply_color_replacement(&mut t, &st, &rs, None, false).unwrap();
            let changed = (t.rgba(34, 20)[0] - 0.2).abs() > 0.05;
            assert_eq!(changed, island_changed, "{limits:?}");
            assert!(t.rgba(20, 20)[0] > 0.3);
        }
    }
}
