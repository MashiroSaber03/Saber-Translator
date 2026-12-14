//! Destructive tone and colour adjustments that need more than a per-pixel formula:
//! Shadows/Highlights, Replace Color, Match Color and HDR Toning (Image › Adjustments).
//!
//! All work on straight (non-premultiplied) RGBA buffers in 0..=1, row-major `w × h`, so callers
//! convert any colour model / bit depth to RGBA first (as `Image › Adjustments` does for the
//! per-pixel adjustments). Formulas are documented approximations of Photoshop's behaviour,
//! derived from its manual and observation, not from its implementation; Shadows/Highlights is
//! measured on Photoshop (see [`shadows_highlights()`]).

use photocraft_color::convert::{lab_to_srgb, srgb_to_lab};
use serde::{Deserialize, Serialize};

use crate::fxutil::gauss_blur_n;
use crate::other2::{hsl_to_rgb, rgb_to_hsl};
use crate::photo_util::{par_map, par_rows};

fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// Image › Adjustments › Shadows/Highlights parameters (Photoshop's dialog, percentages as 0..=100).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShadowsHighlights {
    pub shadow_amount: f32,
    pub shadow_tone: f32,
    pub shadow_radius: f32,
    pub highlight_amount: f32,
    pub highlight_tone: f32,
    pub highlight_radius: f32,
    /// Colour (saturation) correction in -100..=100, applied where tones were changed.
    pub color: f32,
    /// Midtone contrast in -100..=100.
    pub midtone: f32,
    /// Percent of pixels clipped to black / white (0..=50).
    pub black_clip: f32,
    pub white_clip: f32,
}

impl Default for ShadowsHighlights {
    fn default() -> Self {
        ShadowsHighlights {
            shadow_amount: 35.0,
            shadow_tone: 50.0,
            shadow_radius: 30.0,
            highlight_amount: 0.0,
            highlight_tone: 50.0,
            highlight_radius: 30.0,
            color: 20.0,
            midtone: 0.0,
            black_clip: 0.01,
            white_clip: 0.01,
        }
    }
}

mod shadows_highlights;
pub use shadows_highlights::shadows_highlights;

/// Image › Adjustments › Replace Color: Color Range-style selection (fuzziness in 0..=200 levels)
/// around `color`, then a hue (±180°), saturation and lightness (±100) shift weighted by it.
/// Returns the selection mask (what the dialog previews).
pub fn replace_color(px: &mut [[f32; 4]], color: [f32; 3], fuzziness: f32, hue: f32, saturation: f32, lightness: f32) -> Vec<f32> {
    let mask = crate::selection::color_range(px, color, fuzziness);
    replace_color_masked(px, &mask, hue, saturation, lightness);
    mask
}

/// Replace Color's Result swatch: `color` after the hue (±180°), saturation and lightness (±100)
/// shift, as a fully matched pixel of that colour becomes.
pub fn replace_color_result(color: [f32; 3], hue: f32, saturation: f32, lightness: f32) -> [f32; 3] {
    let mut px = [[color[0], color[1], color[2], 1.0]];
    replace_color_masked(&mut px, &[1.0], hue, saturation, lightness);
    [px[0][0], px[0][1], px[0][2]]
}

/// The hue (±180°), saturation and lightness (±100) shift that turns `from` into `to`, as
/// Photoshop's Result Color Picker sets the sliders. A shift the sliders can't reach (a grey has
/// no hue to turn, black or white no saturation to give) goes as far as they do.
pub fn replace_color_shift(from: [f32; 3], to: [f32; 3]) -> (f32, f32, f32) {
    let [fh, fs, fl] = rgb_to_hsl(from);
    let [th, ts, tl] = rgb_to_hsl(to);
    // Hue turns the short way round; a grey target keeps the hue where it is.
    let hue = if ts <= 0.0 { 0.0 } else { ((th - fh + 0.5).rem_euclid(1.0) - 0.5) * 360.0 };
    // Inverse of the shift in `replace_color_masked`: up moves toward 1, down toward 0.
    let amount = |from: f32, to: f32| {
        if to >= from {
            if from >= 1.0 { 0.0 } else { (to - from) / (1.0 - from) * 100.0 }
        } else if from <= 0.0 {
            0.0
        } else {
            (to / from - 1.0) * 100.0
        }
    };
    (hue.clamp(-180.0, 180.0), amount(fs, ts).clamp(-100.0, 100.0), amount(fl, tl).clamp(-100.0, 100.0))
}

/// Replace Color's hue, saturation and lightness shift, applied to each pixel as far as `mask`
/// (`0..=1`, one per pixel: the colour match, localized or not) covers it.
pub fn replace_color_masked(px: &mut [[f32; 4]], mask: &[f32], hue: f32, saturation: f32, lightness: f32) {
    for (q, &k) in px.iter_mut().zip(mask) {
        if k <= 0.0 {
            continue;
        }
        let c = [q[0], q[1], q[2]];
        let [hh, ss, ll] = rgb_to_hsl(c);
        let s = if saturation >= 0.0 { ss + (1.0 - ss) * saturation / 100.0 } else { ss * (1.0 + saturation / 100.0) };
        let l = if lightness >= 0.0 { ll + (1.0 - ll) * lightness / 100.0 } else { ll * (1.0 + lightness / 100.0) };
        let o = hsl_to_rgb([(hh + hue / 360.0).rem_euclid(1.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0)]);
        for i in 0..3 {
            q[i] = (c[i] + (o[i] - c[i]) * k).clamp(0.0, 1.0);
        }
    }
}

/// Lab mean and standard deviation of the opaque pixels, `[L, a, b]` each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabStats {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Statistics for Match Color (pixels weighted by alpha × optional mask).
pub fn lab_stats(px: &[[f32; 4]], mask: Option<&[f32]>) -> Option<LabStats> {
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut wsum = 0.0f64;
    for (i, q) in px.iter().enumerate() {
        let w = f64::from(q[3] * mask.map_or(1.0, |m| m.get(i).copied().unwrap_or(0.0)));
        if w <= 0.0 {
            continue;
        }
        let lab = srgb_to_lab([q[0], q[1], q[2]]);
        for k in 0..3 {
            sum[k] += w * f64::from(lab[k]);
            sq[k] += w * f64::from(lab[k]) * f64::from(lab[k]);
        }
        wsum += w;
    }
    if wsum <= 0.0 {
        return None;
    }
    let mean: [f32; 3] = std::array::from_fn(|k| (sum[k] / wsum) as f32);
    let std = std::array::from_fn(|k| ((sq[k] / wsum - (sum[k] / wsum).powi(2)).max(0.0).sqrt()) as f32);
    Some(LabStats { mean, std })
}

/// Image › Adjustments › Match Color options (Photoshop ranges).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchColor {
    /// 1..=200 (100 = matched luminance).
    pub luminance: f32,
    /// Color intensity 1..=200 (100 = matched chroma; 1 ≈ gray).
    pub intensity: f32,
    /// 0..=100: blend back toward the original.
    pub fade: f32,
    /// Remove the colour cast (target a/b means → 0).
    pub neutralize: bool,
}

impl Default for MatchColor {
    fn default() -> Self {
        MatchColor { luminance: 100.0, intensity: 100.0, fade: 0.0, neutralize: false }
    }
}

/// Reinhard-style colour transfer in Lab: shift and scale each channel of `px` (statistics
/// `target`) toward `source`'s statistics; with no source only Neutralize / intensity / luminance
/// act on the image's own statistics.
pub fn match_color(px: &mut [[f32; 4]], target: &LabStats, source: Option<&LabStats>, o: &MatchColor) {
    let src = source.copied().unwrap_or(*target);
    let lum = o.luminance / 100.0;
    let inten = o.intensity / 100.0;
    let fade = (o.fade / 100.0).clamp(0.0, 1.0);
    let scale = |k: usize| {
        if target.std[k] > 1e-4 { src.std[k] / target.std[k] } else { 1.0 }
    };
    let mut dst_mean = src.mean;
    if o.neutralize {
        dst_mean[1] = 0.0;
        dst_mean[2] = 0.0;
    }
    for q in px.iter_mut().filter(|q| q[3] > 0.0) {
        let c = [q[0], q[1], q[2]];
        let lab = srgb_to_lab(c);
        let l = ((lab[0] - target.mean[0]) * scale(0) + dst_mean[0]) * lum;
        let a = ((lab[1] - target.mean[1]) * scale(1) + dst_mean[1]) * inten;
        let b = ((lab[2] - target.mean[2]) * scale(2) + dst_mean[2]) * inten;
        let o = lab_to_srgb([l.clamp(0.0, 100.0), a, b]);
        for i in 0..3 {
            q[i] = (o[i] + (c[i] - o[i]) * fade).clamp(0.0, 1.0);
        }
    }
}

/// Image › Adjustments › HDR Toning ("Local Adaptation" method) parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HdrToning {
    /// Edge glow radius in px (1..=500).
    pub radius: f32,
    /// Edge glow strength 0.1..=4.
    pub strength: f32,
    /// 0.01..=9.99 (1 = neutral; lower = more contrast).
    pub gamma: f32,
    /// -5..=5 stops.
    pub exposure: f32,
    /// -100..=300 %.
    pub detail: f32,
    pub shadow: f32,
    pub highlight: f32,
    /// -100..=100.
    pub vibrance: f32,
    pub saturation: f32,
    /// Toning curve on luminance, (input, output) in 0..=1; empty = identity.
    pub curve: Vec<(f32, f32)>,
}

pub mod auto_levels;
pub mod checked_hdr;

impl Default for HdrToning {
    fn default() -> Self {
        HdrToning {
            // The reference application's factory defaults (#14720).
            radius: 7.68,
            strength: 0.5296,
            gamma: 1.0,
            exposure: 0.0,
            detail: 30.0,
            shadow: 0.0,
            highlight: 0.0,
            vibrance: 0.0,
            saturation: 20.0,
            curve: Vec::new(),
        }
    }
}

fn curve_eval(pts: &[(f32, f32)], x: f32) -> f32 {
    if pts.len() < 2 {
        return x;
    }
    if x <= pts[0].0 {
        return pts[0].1;
    }
    for w in pts.windows(2) {
        if x <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-6);
            return w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / span;
        }
    }
    pts[pts.len() - 1].1
}

/// The tone of a sample whose f32 exposure, gamma and shadow/highlight arithmetic overflowed (a
/// low Gamma or a strong local contrast): the same curve evaluated in f64. A cap beyond every
/// control's polynomial crossover keeps cubing finite; those values saturate at the display
/// clamp. Both HDR Toning paths use it, so they stay equal.
pub(crate) fn wide_range_tone(new_log: f32, exposure: f32, gamma: f32, shadow: f32, highlight: f32) -> f32 {
    let log_value = (f64::from(new_log) + f64::from(exposure) * std::f64::consts::LN_2) / f64::from(gamma);
    let value = log_value.exp().min(1e100);
    let shadow = f64::from(shadow) / 200.;
    let highlight = f64::from(highlight) / 200.;
    let mapped = ((-(shadow + highlight) * value + 3. * shadow) * value + (1. - 3. * shadow)) * value + shadow;
    mapped.clamp(0., 1.) as f32
}

/// Local adaptation tone mapping (Durand–Dorsey style base/detail split in log luminance): the
/// blurred log luminance (radius) is the base layer, compressed by `strength` toward its brightest
/// value, which becomes white, so an ordinary image is stretched to the full range and its dark
/// tones are lifted (#14723); the detail (log luminance less the base, boosted by `detail`) is
/// compressed with it, so a darker tone never comes out brighter on a smooth gradient; then
/// exposure, gamma, shadow/highlight lift, the toning curve, and vibrance/saturation. Like
/// Photoshop the result is a flattened, low-dynamic-range image.
pub fn hdr_toning(px: &mut [[f32; 4]], w: usize, h: usize, p: &HdrToning) {
    local_adaptation(px, w, h, p, Anchor::White);
}

/// Merge to HDR Pro's Local Adaptation until the merge moves to the reference's radiance and
/// [`hdr_toning`] (#14023, #14021): the base is compressed toward its mean, which stays put, and
/// the detail is not compressed. On today's merge radiance this is closer to the reference than
/// the white-anchored map (#14723).
pub(crate) fn hdr_toning_mean_anchored(px: &mut [[f32; 4]], w: usize, h: usize, p: &HdrToning) {
    local_adaptation(px, w, h, p, Anchor::Mean);
}

/// The log luminance a Local Adaptation base is compressed toward.
#[derive(Clone, Copy)]
enum Anchor {
    /// The brightest visible base, which becomes white.
    White,
    /// The mean visible base, which stays put.
    Mean,
}

fn local_adaptation(px: &mut [[f32; 4]], w: usize, h: usize, p: &HdrToning, anchor: Anchor) {
    if px.is_empty() {
        return;
    }
    const EPS: f32 = 1e-4;
    let logl: Vec<f32> = par_map(px.len(), |i| {
        let q = px[i];
        (luma([q[0], q[1], q[2]]).max(0.0) + EPS).ln()
    });
    let mut base = logl.clone();
    gauss_blur_n(&mut base, w, h, 1, p.radius.max(1.0) / 2.0);
    // Only visible pixels are toned, so only they set the anchor.
    let visible = || base.iter().zip(px.iter()).filter(|(_, q)| q[3] > 0.0).map(|(b, _)| *b);
    let (anchor_log, compress) = match anchor {
        // Fitted to the reference application's samples (#14723): Strength 0.5296 compresses the
        // base's log range to about 0.39 of its span.
        Anchor::White => (visible().fold(f32::NEG_INFINITY, f32::max), 1.0 / (1.0 + 3.0 * p.strength.max(0.0))),
        Anchor::Mean => {
            let n = visible().count().max(1) as f64;
            // Match the checked path: narrow sums lose log-luminance samples on large scenes.
            ((visible().map(f64::from).sum::<f64>() / n) as f32, 1.0 / (1.0 + p.strength.max(0.0)))
        }
    };
    let detail = 1.0 + p.detail / 100.0;
    let exposure = 2f32.powf(p.exposure);
    let gamma = p.gamma.clamp(0.01, 9.99);
    let mut sorted = p.curve.clone();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Per-pixel tone map: embarrassingly parallel (base/logl read by index).
    par_rows(px, w, 1, |y, row| {
        for (x, q) in row.iter_mut().enumerate() {
            let i = y * w + x;
            if q[3] <= 0.0 {
                continue;
            }
            let c = [q[0], q[1], q[2]];
            let l0 = luma(c).max(0.0) + EPS;
            let new_log = match anchor {
                Anchor::White => ((base[i] - anchor_log) + (logl[i] - base[i]) * detail) * compress,
                Anchor::Mean => anchor_log + (base[i] - anchor_log) * compress + (logl[i] - base[i]) * detail,
            };
            // The contract is "lower = more contrast", i.e. gamma is the divisor of
            // the exponent, matching the crate's other gamma controls (hdr.rs, proof_sim.rs).
            let mut l1 = (new_log.exp() * exposure).max(0.0).powf(1.0 / gamma);
            l1 += p.shadow / 100.0 * (1.0 - l1).powi(3) * 0.5 - p.highlight / 100.0 * l1.powi(3) * 0.5;
            if !l1.is_finite() {
                l1 = wide_range_tone(new_log, p.exposure, gamma, p.shadow, p.highlight);
            }
            l1 = curve_eval(&sorted, l1.clamp(0.0, 1.0));
            let ratio = l1 / l0;
            let mut out = c.map(|v| v * ratio);
            // Saturation then vibrance (less saturated colours move more), around the new luminance.
            let ll = luma(out);
            let sat_now = {
                let (mx, mn) = (out[0].max(out[1]).max(out[2]), out[0].min(out[1]).min(out[2]));
                if mx > 0.0 { (mx - mn) / mx } else { 0.0 }
            };
            let s = 1.0 + p.saturation / 100.0 + p.vibrance / 100.0 * (1.0 - sat_now);
            out = out.map(|v| ll + (v - ll) * s.max(0.0));
            q[0] = out[0].clamp(0.0, 1.0);
            q[1] = out[1].clamp(0.0, 1.0);
            q[2] = out[2].clamp(0.0, 1.0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #6278: the Result swatch is the sampled colour after the shift, and a picked Result sets
    /// the sliders that give it.
    #[test]
    fn replace_color_result_and_shift_round_trip() {
        let from = [0.8, 0.2, 0.2];
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3);
        assert!(near(replace_color_result(from, 0.0, 0.0, 0.0), from), "no shift, no change");
        for to in [[0.2, 0.3, 0.9], [0.9, 0.85, 0.1], [0.4, 0.1, 0.1], [0.95, 0.6, 0.6], [0.1, 0.6, 0.3]] {
            let (h, s, l) = replace_color_shift(from, to);
            assert!((-180.0..=180.0).contains(&h) && (-100.0..=100.0).contains(&s) && (-100.0..=100.0).contains(&l));
            assert!(near(replace_color_result(from, h, s, l), to), "{to:?}: ({h}, {s}, {l}) gives {:?}", replace_color_result(from, h, s, l));
        }
        // Red to blue turns the short way (−120°, not +240°).
        assert!((replace_color_shift([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]).0 + 120.0).abs() < 0.5);
        // A grey target: saturation all the way down, the hue left alone.
        let (h, s, _) = replace_color_shift(from, [0.5, 0.5, 0.5]);
        assert_eq!((h, s), (0.0, -100.0));
        // Black has no saturation to raise: the slider stays put rather than dividing by zero.
        let (h, s, l) = replace_color_shift([0.0, 0.0, 0.0], [0.2, 0.6, 0.3]);
        assert!(h.is_finite() && s.is_finite() && l > 0.0);
    }

    fn ramp(w: usize, h: usize) -> Vec<[f32; 4]> {
        (0..w * h)
            .map(|i| {
                let x = (i % w) as f32 / (w - 1) as f32;
                [x, x * 0.8, x * 0.6 + 0.1, 1.0]
            })
            .collect()
    }

    #[test]
    fn replace_color_only_touches_matching_pixels() {
        let mut px = vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
        let m = replace_color(&mut px, [1.0, 0.0, 0.0], 40.0, 120.0, 0.0, 0.0);
        assert_eq!(m[1], 0.0);
        assert!(px[0][1] > 0.9 && px[0][0] < 0.1, "{:?}", px[0]);
        assert_eq!(px[1], [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn match_color_moves_statistics_toward_source() {
        let src: Vec<[f32; 4]> = (0..64).map(|i| [0.8, 0.4 + (i % 8) as f32 * 0.02, 0.2, 1.0]).collect();
        let mut tgt: Vec<[f32; 4]> = (0..64).map(|i| [0.2, 0.3, 0.6 + (i % 8) as f32 * 0.03, 1.0]).collect();
        let s = lab_stats(&src, None).unwrap();
        let t = lab_stats(&tgt, None).unwrap();
        match_color(&mut tgt, &t, Some(&s), &MatchColor::default());
        let after = lab_stats(&tgt, None).unwrap();
        for k in 0..3 {
            assert!((after.mean[k] - s.mean[k]).abs() < (t.mean[k] - s.mean[k]).abs() * 0.2 + 1.0, "{k}: {after:?} vs {s:?}");
        }
        // Neutralize with no source: the mean colour goes gray.
        let mut tint: Vec<[f32; 4]> = (0..16).map(|i| [0.7, 0.5, 0.3 + i as f32 * 0.01, 1.0]).collect();
        let t = lab_stats(&tint, None).unwrap();
        match_color(&mut tint, &t, None, &MatchColor { neutralize: true, ..Default::default() });
        let n = lab_stats(&tint, None).unwrap();
        assert!(n.mean[1].abs() < 2.0 && n.mean[2].abs() < 2.0, "{n:?}");
    }

    #[test]
    fn hdr_toning_compresses_range_and_keeps_bounds() {
        let mut px = ramp(40, 10);
        hdr_toning(&mut px, 40, 10, &HdrToning { strength: 2.0, detail: 0.0, saturation: 0.0, ..Default::default() });
        let l0 = luma([px[2][0], px[2][1], px[2][2]]);
        let l1 = luma([px[38][0], px[38][1], px[38][2]]);
        assert!(l1 > l0);
        assert!(px.iter().all(|q| q[..3].iter().all(|v| (0.0..=1.0).contains(v))));
        // A toning curve that inverts luminance flips the order.
        let mut px = ramp(40, 10);
        hdr_toning(&mut px, 40, 10, &HdrToning { strength: 0.0, detail: 0.0, saturation: 0.0, curve: vec![(0.0, 1.0), (1.0, 0.0)], ..Default::default() });
        assert!(luma([px[2][0], px[2][1], px[2][2]]) > luma([px[38][0], px[38][1], px[38][2]]));
    }
}

#[cfg(test)]
mod hdr_toning_range_tests;
