//! Per-pixel and per-dab kernels for the toning and focus retouching tools: Dodge, Burn, Sponge,
//! Blur, Sharpen. The brush engine (`photocraft-paint`) decides *where* and *how strongly* each dab
//! applies; these functions decide *what* happens to the pixels.
//!
//! Tone curves are our own design, chosen to match the observed behaviour of Photoshop's tools:
//! the selected range is affected most, pure black and white stay put for Midtones, and
//! "Protect Tones" works on luminance (scaling RGB so hue and saturation are kept, with gamut
//! compression instead of per-channel clipping).

use serde::{Deserialize, Serialize};

/// Tonal range targeted by Dodge/Burn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ToneRange {
    Shadows,
    #[default]
    Midtones,
    Highlights,
}

/// Rec. 601 luma of a straight RGB triple.
#[inline]
pub fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// The dodge/burn transfer for one value `v` (0..1) with strength `e` (0..1).
#[inline]
pub fn tone_curve(v: f32, e: f32, range: ToneRange, burn: bool) -> f32 {
    let v = v.max(0.0);
    let e = e.clamp(0.0, 1.0);
    match (range, burn) {
        // Gamma bend, weighted to peak at mid-grey: 0 and 1 are fixed points.
        (ToneRange::Midtones, false) => {
            let w = (4.0 * v * (1.0 - v)).clamp(0.0, 1.0);
            v + w * (v.min(1.0).powf(1.0 / (1.0 + e)) - v)
        }
        (ToneRange::Midtones, true) => {
            let w = (4.0 * v * (1.0 - v)).clamp(0.0, 1.0);
            v + w * (v.min(1.0).powf(1.0 + e) - v)
        }
        // Shadows / highlights: `v + e·w·(target − v)` with weight (1−v)² or v², so the chosen end
        // moves most (black lifts when dodging shadows, white drops when burning highlights).
        (ToneRange::Shadows, false) => v + e * (1.0 - v.min(1.0)).powi(2) * (1.0 - v.min(1.0)),
        (ToneRange::Shadows, true) => v - e * (1.0 - v.min(1.0)).powi(2) * v,
        (ToneRange::Highlights, false) => v + e * v.min(1.0).powi(2) * (1.0 - v.min(1.0)),
        (ToneRange::Highlights, true) => v - e * v.min(1.0).powi(2) * v,
    }
}

/// Bring an RGB triple back into 0..1 while keeping its luma (mix toward grey), instead of clipping
/// each channel (which would shift hue).
#[inline]
fn compress_gamut(c: [f32; 3], l: f32) -> [f32; 3] {
    let l = l.clamp(0.0, 1.0);
    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    let mut t = 1.0f32;
    if hi > 1.0 && hi - l > 1e-9 {
        t = t.min((1.0 - l) / (hi - l));
    }
    if lo < 0.0 && l - lo > 1e-9 {
        t = t.min(l / (l - lo));
    }
    [l + (c[0] - l) * t, l + (c[1] - l) * t, l + (c[2] - l) * t]
}

/// Dodge (`burn = false`) or Burn one straight-RGB colour with strength `e` (0..1).
///
/// With `protect_tones`, the curve is applied to luma and the colour scaled to the new luma
/// (hue and saturation preserved, gamut-compressed); otherwise each channel goes through the curve.
pub fn dodge_burn(c: [f32; 3], e: f32, range: ToneRange, burn: bool, protect_tones: bool) -> [f32; 3] {
    if e <= 0.0 {
        return c;
    }
    if protect_tones {
        let l = luma(c);
        let nl = tone_curve(l, e, range, burn);
        let out = if l > 1e-6 { [c[0] * nl / l, c[1] * nl / l, c[2] * nl / l] } else { [nl; 3] };
        compress_gamut(out, nl)
    } else {
        [tone_curve(c[0], e, range, burn), tone_curve(c[1], e, range, burn), tone_curve(c[2], e, range, burn)]
    }
}

/// The default Midtones Dodge (`burn = false`) or Burn of one grey value `v` (0..1) in a Grayscale
/// document or on a layer mask, at Exposure 50 % with Protect Tones on: `v + 0.094·v^0.2·(1 − v)`
/// for Dodge and `v − 0.236·v·(1 − v)^1.15` for Burn. Both are fitted to the reference's 8-bit
/// single-channel results (#12689, #12675), which differ from what an RGB grey gets; each lands
/// within 1 level of the six measured greys. Black and white stay put, tones stay in order, and
/// values outside 0..1 are returned as they are.
#[inline]
pub fn single_channel_midtones(v: f32, burn: bool) -> f32 {
    if !(v > 0.0 && v < 1.0) {
        return v;
    }
    if burn { v - 0.236 * v * (1.0 - v).powf(1.15) } else { v + 0.094 * v.powf(0.2) * (1.0 - v) }
}

/// HSV-style saturation (chroma / max) of an RGB triple.
#[inline]
pub fn saturation(c: [f32; 3]) -> f32 {
    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    if hi <= 1e-6 { 0.0 } else { ((hi - lo) / hi).clamp(0.0, 1.0) }
}

/// Sponge: move a colour away from (`saturate`) or toward its luma grey by `amount` (0..1).
///
/// `vibrance` damps the change where it would clip: saturating affects already-saturated colours
/// less, desaturating affects near-grey colours less (so they never fully collapse to grey in one
/// pass). Saturation is gamut-compressed around luma, never clipped per channel.
pub fn sponge(c: [f32; 3], amount: f32, saturate: bool, vibrance: bool) -> [f32; 3] {
    let mut a = amount.clamp(0.0, 1.0);
    if a <= 0.0 {
        return c;
    }
    let s = saturation(c);
    if vibrance {
        a *= if saturate { 1.0 - s } else { 0.25 + 0.75 * s };
    }
    let l = luma(c);
    let k = if saturate { 1.0 + a } else { 1.0 - a };
    compress_gamut([l + (c[0] - l) * k, l + (c[1] - l) * k, l + (c[2] - l) * k], l)
}

/// The flow the Sponge's single-channel response was measured at (#13034).
pub const SPONGE_SINGLE_CHANNEL_FLOW: f32 = 0.5;

/// The reference's Saturate response on one grey channel at [`SPONGE_SINGLE_CHANNEL_FLOW`]: the
/// change, in 8-bit levels, of each measured grey (#13034). Greys move away from 128, most in
/// the lower and upper quarters, and black and white stay put.
const SPONGE_SATURATE_GREY: [(f32, f32); 12] = [
    (0.0, 0.0),
    (32.0, -6.0),
    (66.0, -7.0),
    (96.0, -5.0),
    (105.0, -4.0),
    (128.0, 0.0),
    (159.0, 5.0),
    (180.0, 6.0),
    (193.0, 6.0),
    (197.0, 6.0),
    (224.0, 5.0),
    (255.0, 0.0),
];

/// Sponge of one grey channel (an 8-bit Grayscale document or a layer mask) by a dab of `coverage`
/// (Flow times the tip's falloff), measured at Flow 50 % with Vibrance on (#13034). A grey has no
/// saturation, so the reference changes its contrast around mid-grey instead: Desaturate moves
/// it toward 128 by `1 − 0.2·coverage` of its distance, Saturate moves it away by the measured
/// amounts, scaled by `coverage` (`SPONGE_SATURATE_GREY`, between the measured greys in a straight line).
/// The result stays inside 0..1 and tones keep their order.
///
/// ```
/// use photocraft_algo::retouch::sponge_single_channel;
/// // Mid-grey stays, darker greys rise and lighter ones fall when desaturating.
/// assert_eq!(sponge_single_channel(128.0 / 255.0, 0.5, false), 128.0 / 255.0);
/// assert!(sponge_single_channel(0.2, 0.5, false) > 0.2);
/// assert!(sponge_single_channel(0.8, 0.5, false) < 0.8);
/// ```
#[inline]
pub fn sponge_single_channel(v: f32, coverage: f32, saturate: bool) -> f32 {
    const MID: f32 = 128.0 / 255.0;
    let k = coverage.clamp(0.0, 1.0);
    if !(0.0..=1.0).contains(&v) || k <= 0.0 {
        return v;
    }
    if !saturate {
        return MID + (v - MID) * (1.0 - 0.2 * k);
    }
    let x = v * 255.0;
    let i = SPONGE_SATURATE_GREY.partition_point(|&(g, _)| g <= x).clamp(1, SPONGE_SATURATE_GREY.len() - 1);
    let ((x0, d0), (x1, d1)) = (SPONGE_SATURATE_GREY[i - 1], SPONGE_SATURATE_GREY[i]);
    let delta = d0 + (d1 - d0) * ((x - x0) / (x1 - x0));
    (v + delta / 255.0 * (k / SPONGE_SINGLE_CHANNEL_FLOW)).clamp(0.0, 1.0)
}

/// The gain on a colour's chroma for a Desaturate dab of `coverage` in a 32-bit or Lab document
/// (#13036), measured at Flow 50 % with Vibrance on: `1 − 0.2·coverage`, the 0.9 that fits every
/// measured colour within about one level in both models.
#[inline]
pub fn sponge_chroma_gain(coverage: f32) -> f32 {
    1.0 - 0.2 * coverage.clamp(0.0, 1.0)
}

/// Desaturate of a linear RGB colour from a 32-bit document (#13036): the chroma of its Oklab
/// colour is scaled by [`sponge_chroma_gain`] and lightness is kept, which fits the reference's
/// six measured colours within one level (read as 8-bit RGB). The weak channels of a colour rise
/// more than in the 8-bit response. Light above white and negative channels are kept, not
/// clipped; a grey is returned as it is.
///
/// ```
/// use photocraft_algo::retouch::sponge_oklab_chroma;
/// assert_eq!(sponge_oklab_chroma([0.5; 3], 0.5), [0.5; 3]);
/// let out = sponge_oklab_chroma([0.6, 0.02, 0.02], 0.5);
/// assert!(out[0] < 0.6 && out[1] > 0.02);
/// ```
pub fn sponge_oklab_chroma(c: [f32; 3], coverage: f32) -> [f32; 3] {
    let [r, g, b] = c;
    let lms = [
        0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_995 * b,
        0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b,
        0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b,
    ]
    .map(f32::cbrt);
    let l = 0.210_454_26 * lms[0] + 0.793_617_8 * lms[1] - 0.004_072_047 * lms[2];
    let a = 1.977_998_5 * lms[0] - 2.428_592_2 * lms[1] + 0.450_593_7 * lms[2];
    let bb = 0.025_904_037 * lms[0] + 0.782_771_77 * lms[1] - 0.808_675_77 * lms[2];
    let chroma = a.hypot(bb);
    if chroma.is_nan() || chroma <= 1e-6 {
        return c;
    }
    let (a, bb) = (a * sponge_chroma_gain(coverage), bb * sponge_chroma_gain(coverage));
    let lms = [l + 0.396_337_78 * a + 0.215_803_76 * bb, l - 0.105_561_346 * a - 0.063_854_17 * bb, l - 0.089_484_18 * a - 1.291_485_5 * bb].map(|v| v * v * v);
    [
        4.076_741_7 * lms[0] - 3.307_711_6 * lms[1] + 0.230_969_93 * lms[2],
        -1.268_438 * lms[0] + 2.609_757_4 * lms[1] - 0.341_319_4 * lms[2],
        -0.004_196_086_3 * lms[0] - 0.703_418_6 * lms[1] + 1.707_614_7 * lms[2],
    ]
}

/// Compound a reference dab's gain, with closed forms for common spacings.
#[inline]
fn sponge_gain(gain: f32, steps: f32) -> f32 {
    match steps {
        0.5 => gain.sqrt(),
        1.0 => gain,
        2.0 => gain * gain,
        4.0 => {
            let squared = gain * gain;
            squared * squared
        }
        _ => gain.powf(steps),
    }
}

/// Sum the local affine response over the dab's fractional number of reference steps.
#[inline]
fn sponge_affine_scale(change: f32, steps: f32) -> f32 {
    let gain = 1.0 + change;
    match steps {
        0.5 => 1.0 / (gain.sqrt() + 1.0),
        2.0 => gain + 1.0,
        4.0 => (gain + 1.0) * (gain * gain + 1.0),
        // The first terms of ((1 + change)^steps - 1) / change avoid cancellation near zero.
        _ if change.abs() < 0.001 => {
            let second = (steps - 1.0) * (steps - 2.0) / 6.0;
            steps * (1.0 + change * (0.5 * (steps - 1.0) + change * second))
        }
        _ => (gain.powf(steps) - 1.0) / change,
    }
}

/// Adjust a normalized RGB dab using the measured RGB Sponge response (#12972, #12973).
/// `coverage` includes Flow and the brush falloff. `spacing` is in brush diameters.
pub fn sponge_rgb(c: [f32; 3], coverage: f32, spacing: f32, saturate: bool, vibrance: bool) -> [f32; 3] {
    let [r, g, b] = c;
    let lo = r.min(g).min(b);
    let hi = r.max(g).max(b);
    let chroma = hi - lo;
    if coverage <= 0.0 || chroma <= f32::EPSILON {
        return c;
    }

    let flow = coverage.min(1.0);
    // The measured dab covers a quarter of a brush diameter along the stroke. Scale its gain
    // multiplicatively so the same distance gets the same strength from more or fewer dabs.
    let steps = 4.0 * spacing.clamp(0.01, 1.0);
    let grey = luma(c);
    if !vibrance {
        let reference_gain = if saturate { 1.0 + 0.4 * flow } else { 1.0 - 0.2 * flow };
        let mut gain = sponge_gain(reference_gain, steps);
        if saturate {
            // Limit the gain before applying it to all three channels, using the same luma pivot.
            let shadow = grey - lo;
            if gain * shadow > grey {
                gain = grey / shadow;
            }
            let highlight = hi - grey;
            if gain * highlight > 1.0 - grey {
                gain = (1.0 - grey) / highlight;
            }
        }
        return c.map(|v| grey + (v - grey) * gain);
    }

    // Vibrance changes the channel extrema asymmetrically. The shadow response tapers near
    // black and near grey. The highlight response is limited by headroom in Saturate and by
    // brightness and chroma in Desaturate. Fit those bounds to the measured single dabs.
    let mid = r.min(g).max(r.max(g).min(b));
    let shadow = (((lo - 0.125).max(0.0) / 12.0) + (mid - lo) * 0.025).min(chroma / 6.0).min(lo);
    let (low, high) = if saturate {
        let highlight = (0.4 * (1.0 - hi)).min(0.5 * (hi - grey));
        ((lo - flow * shadow).max(0.0), hi + flow * highlight)
    } else {
        let weight = (0.5 * lo / hi).max(0.2);
        let highlight = (0.06 * hi + 0.03 * lo).min(weight * (hi - grey));
        (lo + flow * shadow, hi - flow * highlight)
    };
    // Compose the measured affine response for this dab's distance, holding its locally
    // computed coefficients fixed, then cap the endpoints at the RGB gamut.
    let (low, high) = if steps == 1.0 {
        (low, high)
    } else {
        let change = ((high - hi) - (low - lo)) / chroma;
        let scale = sponge_affine_scale(change, steps);
        ((lo + (low - lo) * scale).max(0.0), (hi + (high - hi) * scale).min(1.0))
    };
    // One affine map keeps the intermediate channel in the same position within the span.
    let gain = (high - low).max(0.0) / chroma;
    c.map(|v| low + (v - lo) * gain)
}

/// Gaussian blur of the window `[x0, x1) × [y0, y1)` of an interleaved `w × h × ch` buffer, reading
/// neighbours with edge clamping. With an alpha channel (`alpha = Some(index)`), colour is blurred
/// premultiplied so transparent pixels don't bleed their (meaningless) colour. Returns the window's
/// blurred pixels (`(x1−x0) × (y1−y0) × ch`).
#[allow(clippy::too_many_arguments)]
pub fn local_blur(data: &[f32], w: usize, h: usize, ch: usize, alpha: Option<usize>, win: (usize, usize, usize, usize), sigma: f32) -> Vec<f32> {
    let (x0, y0, x1, y1) = win;
    let (ow, oh) = (x1 - x0, y1 - y0);
    if ow == 0 || oh == 0 || ch == 0 {
        return Vec::new();
    }
    let r = (sigma * 3.0).ceil().max(1.0) as i32;
    let k: Vec<f32> = (-r..=r).map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma).max(1e-6)).exp()).collect();
    let ks: f32 = k.iter().sum();
    let k: Vec<f32> = k.into_iter().map(|v| v / ks).collect();
    // Horizontal pass over the window rows extended vertically by r. Rows are independent, so
    // both passes run them in parallel: a 2500 px Blur dab is ~10⁹ multiply-adds (#5426).
    let th = oh + 2 * r as usize;
    let stride = ow * ch;
    let mut tmp = vec![0.0f32; stride * th];
    let scratch = || vec![0.0f32; (ow + 2 * r as usize) * ch];
    let horizontal = |row: &mut Vec<f32>, (ty, dst): (usize, &mut [f32])| {
        let y = (y0 as i32 + ty as i32 - r).clamp(0, h as i32 - 1) as usize;
        // Clamp and premultiply each source pixel once, rather than once for every kernel tap.
        for (rx, px) in row.chunks_exact_mut(ch).enumerate() {
            let x = (x0 as i32 + rx as i32 - r).clamp(0, w as i32 - 1) as usize;
            let i = (y * w + x) * ch;
            px.copy_from_slice(&data[i..i + ch]);
            if let Some(a) = alpha {
                let av = px[a];
                for (c, v) in px.iter_mut().enumerate() {
                    if c != a {
                        *v *= av;
                    }
                }
            }
        }
        // Contiguous accumulation can be vectorized for any channel layout. Each output still
        // sums the same products in the same kernel order as the scalar convolution.
        for (i, kv) in k.iter().enumerate() {
            for (d, s) in dst.iter_mut().zip(&row[i * ch..i * ch + stride]) {
                *d += s * kv;
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        tmp.par_chunks_mut(stride).enumerate().for_each_init(scratch, horizontal);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut row = scratch();
        tmp.chunks_mut(stride).enumerate().for_each(|item| horizontal(&mut row, item));
    }
    let mut out = vec![0.0f32; ow * oh * ch];
    let vertical = |(oy, dst): (usize, &mut [f32])| {
        for (i, kv) in k.iter().enumerate() {
            for (d, s) in dst.iter_mut().zip(&tmp[(oy + i) * stride..(oy + i + 1) * stride]) {
                *d += s * kv;
            }
        }
        if let Some(a) = alpha {
            for (ox, px) in dst.chunks_exact_mut(ch).enumerate() {
                let av = px[a];
                for (c, v) in px.iter_mut().enumerate() {
                    if c != a {
                        *v = if av > 1e-6 { *v / av } else { data[((y0 + oy) * w + x0 + ox) * ch + c] };
                    }
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(stride).enumerate().for_each(vertical);
    }
    #[cfg(target_arch = "wasm32")]
    {
        out.chunks_mut(stride).enumerate().for_each(vertical);
    }
    out
}

/// The 3x3 binomial blur (`[1 2 1] × [1 2 1] / 16`) of the window `[x0, x1) × [y0, y1)` of an
/// interleaved `w × h × ch` buffer: one Blur tool dab (#12640). Neighbours are read from
/// `bounds` (`[bx0, bx1) × [by0, by1)`, clipped to the buffer), and a neighbour outside it repeats
/// the nearest pixel inside, so the canvas edge repeats its edge pixel. With an alpha channel
/// (`alpha = Some(index)`) colour is blurred premultiplied, as in [`local_blur`]: a pixel whose
/// neighbourhood is fully transparent keeps its colour. Returns the window's blurred pixels
/// (`(x1−x0) × (y1−y0) × ch`), or the window as it is when `bounds` is empty. The window must lie
/// inside the buffer.
///
/// It costs 9 multiply-adds per channel per pixel: about 58,000 for a 40 px RGBA dab.
#[allow(clippy::too_many_arguments)]
pub fn local_blur3x3(
    data: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    alpha: Option<usize>,
    win: (usize, usize, usize, usize),
    bounds: (usize, usize, usize, usize),
) -> Vec<f32> {
    let (x0, y0, x1, y1) = win;
    let (ow, oh) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if ow == 0 || oh == 0 || ch == 0 || x1 > w || y1 > h || data.len() < w * h * ch {
        return Vec::new();
    }
    let stride = ow * ch;
    let (bx0, by0, bx1, by1) = (bounds.0, bounds.1, bounds.2.min(w), bounds.3.min(h));
    if bx0 >= bx1 || by0 >= by1 {
        let mut out = Vec::with_capacity(stride * oh);
        for y in y0..y1 {
            out.extend_from_slice(&data[(y * w + x0) * ch..(y * w + x1) * ch]);
        }
        return out;
    }
    const WEIGHTS: [f32; 3] = [0.25, 0.5, 0.25];
    let mut out = vec![0.0f32; stride * oh];
    let row = |(oy, dst): (usize, &mut [f32])| {
        let y = y0 + oy;
        for (ox, px) in dst.chunks_exact_mut(ch).enumerate() {
            let x = x0 + ox;
            for (dy, wy) in WEIGHTS.iter().enumerate() {
                let sy = (y + dy).saturating_sub(1).clamp(by0, by1 - 1);
                for (dx, wx) in WEIGHTS.iter().enumerate() {
                    let sx = (x + dx).saturating_sub(1).clamp(bx0, bx1 - 1);
                    let i = (sy * w + sx) * ch;
                    let src = &data[i..i + ch];
                    let k = wy * wx;
                    let k = alpha.map_or(k, |a| k * src[a]);
                    for (c, (d, s)) in px.iter_mut().zip(src).enumerate() {
                        // Alpha itself is weighted by the kernel only.
                        *d += if Some(c) == alpha { wy * wx * s } else { k * s };
                    }
                }
            }
            if let Some(a) = alpha {
                let av = px[a];
                let i = (y * w + x) * ch;
                for (c, v) in px.iter_mut().enumerate() {
                    if c != a {
                        *v = if av > 1e-6 { *v / av } else { data[i + c] };
                    }
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(stride).enumerate().for_each(row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        out.chunks_mut(stride).enumerate().for_each(row);
    }
    out
}

/// One Sharpen tool dab with Protect Detail off (#12939), at full strength: each pixel of the
/// window `[x0, x1) × [y0, y1)` moves away from the mean of its 8 neighbours by half the
/// difference, `v + ½ × (v − mean8)`, which is the 3x3 kernel `[-1 -1 -1; -1 24 -1; -1 -1 -1] / 16`.
/// The buffer layout, `bounds` and the edge rule are those of [`local_blur3x3`]. With an alpha
/// channel (`alpha = Some(index)`) the colour mean is taken premultiplied, so transparent
/// neighbours don't pull the colour, and a pixel whose neighbours are all transparent keeps its
/// colour; alpha follows the same rule (#12940). Neither colour nor alpha is clamped: the caller
/// mixes by strength first and clamps after, so an opaque pixel next to a transparent one stays as
/// it is and a partial strength keeps the full step's reach. Returns the window's sharpened
/// pixels, the window as it is when `bounds` is empty, or nothing when the window doesn't lie
/// inside the buffer.
///
/// It costs 9 multiply-adds per channel per pixel, like [`local_blur3x3`].
#[allow(clippy::too_many_arguments)]
pub fn local_sharpen3x3(
    data: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    alpha: Option<usize>,
    win: (usize, usize, usize, usize),
    bounds: (usize, usize, usize, usize),
) -> Vec<f32> {
    let (x0, y0, x1, y1) = win;
    let (ow, oh) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if ow == 0 || oh == 0 || ch == 0 || x1 > w || y1 > h || data.len() < w * h * ch {
        return Vec::new();
    }
    let stride = ow * ch;
    let (bx0, by0, bx1, by1) = (bounds.0, bounds.1, bounds.2.min(w), bounds.3.min(h));
    if bx0 >= bx1 || by0 >= by1 {
        let mut out = Vec::with_capacity(stride * oh);
        for y in y0..y1 {
            out.extend_from_slice(&data[(y * w + x0) * ch..(y * w + x1) * ch]);
        }
        return out;
    }
    let mut out = vec![0.0f32; stride * oh];
    let row = |(oy, dst): (usize, &mut [f32])| {
        let y = y0 + oy;
        for (ox, px) in dst.chunks_exact_mut(ch).enumerate() {
            let x = x0 + ox;
            // `px` sums the 8 neighbours first (colour premultiplied by their alpha).
            for dy in 0..3 {
                let sy = (y + dy).saturating_sub(1).clamp(by0, by1 - 1);
                for dx in 0..3 {
                    if (dx, dy) == (1, 1) {
                        continue;
                    }
                    let sx = (x + dx).saturating_sub(1).clamp(bx0, bx1 - 1);
                    let i = (sy * w + sx) * ch;
                    let src = &data[i..i + ch];
                    let k = alpha.map_or(1.0, |a| src[a]);
                    for (c, (d, s)) in px.iter_mut().zip(src).enumerate() {
                        *d += if Some(c) == alpha { *s } else { k * s };
                    }
                }
            }
            let i = (y * w + x) * ch;
            let own = &data[i..i + ch];
            let weight = alpha.map_or(8.0, |a| px[a]);
            for (c, (v, &o)) in px.iter_mut().zip(own).enumerate() {
                if Some(c) == alpha {
                    *v = o + 0.5 * (o - *v / 8.0);
                } else if weight > 1e-6 {
                    *v = o + 0.5 * (o - *v / weight);
                } else {
                    *v = o;
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(stride).enumerate().for_each(row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        out.chunks_mut(stride).enumerate().for_each(row);
    }
    out
}

/// Gaussian sigma of the Protect Detail sharpen in [`local_sharpen`], in pixels. It reads
/// `ceil(3·sigma)` pixels around each output pixel.
pub const PROTECT_DETAIL_SIGMA: f32 = 2.5;

/// Largest change one Protect Detail pass makes to a pixel (6 levels of 255), approached softly.
const PROTECT_DETAIL_LIMIT: f32 = 6.0 / 255.0;

/// Unsharp-mask sharpen of a window (same layout as [`local_blur`]): `v + amount·d` with
/// `d = v − blur(v)`, against a Gaussian of sigma 1.
///
/// With `protect_detail` (the Sharpen tool's default) it sharpens gently, as the reference
/// application does (#12938): the Gaussian is wider ([`PROTECT_DETAIL_SIGMA`]), so an edge gets a
/// low halo a few pixels wide, and each difference is soft-limited to `L` = 6 levels:
/// `v + amount·d·L/(L + |d|)`. Fine detail is sharpened about as much as without it, while a
/// strong edge or a lone bright pixel moves by less than `L` per pass instead of overshooting.
/// Uniform areas stay exactly as they are.
///
/// Without `protect_detail`, alpha is sharpened by the same rule as colour and clamped to 0..1
/// (#12940): a semi-transparent edge gets crisper while the colour stays, since the colour is
/// blurred premultiplied. An opaque pixel next to a transparent one stays as it is, because the
/// clamp holds both at their limits. With `protect_detail`, alpha is left unchanged (not measured).
#[allow(clippy::too_many_arguments)]
pub fn local_sharpen(
    data: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    alpha: Option<usize>,
    win: (usize, usize, usize, usize),
    amount: f32,
    protect_detail: bool,
) -> Vec<f32> {
    let (x0, y0, x1, y1) = win;
    let (ow, oh) = (x1 - x0, y1 - y0);
    if ow == 0 || oh == 0 || ch == 0 {
        return Vec::new();
    }
    let blur = local_blur(data, w, h, ch, alpha, win, if protect_detail { PROTECT_DETAIL_SIGMA } else { 1.0 });
    let mut out = vec![0.0f32; blur.len()];
    let stride = ow * ch;

    // Rows are independent, so process them in parallel with rayon (#5426).
    let process_row = |(oy, dst): (usize, &mut [f32])| {
        let y = y0 + oy;
        let blur_row = &blur[oy * stride..(oy + 1) * stride];
        for ox in 0..ow {
            let o = ox * ch;
            let i = (y * w + x0 + ox) * ch;
            for c in 0..ch {
                let v = data[i + c];
                if Some(c) == alpha {
                    dst[o + c] = if protect_detail { v } else { (v + amount * (v - blur_row[o + c])).clamp(0.0, 1.0) };
                    continue;
                }
                let d = v - blur_row[o + c];
                // `PROTECT_DETAIL_LIMIT + |d|` is never zero, so this can't divide by zero.
                let d = if protect_detail { d * PROTECT_DETAIL_LIMIT / (PROTECT_DETAIL_LIMIT + d.abs()) } else { d };
                dst[o + c] = v + amount * d;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(stride).enumerate().for_each(process_row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        out.chunks_mut(stride).enumerate().for_each(process_row);
    }

    out
}

#[cfg(test)]
#[path = "retouch_sharpen_protect_detail_tests.rs"]
mod sharpen_protect_detail_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dodge_midtones_affects_midtones_most() {
        let g = |v: f32| dodge_burn([v; 3], 0.5, ToneRange::Midtones, false, true)[0] - v;
        assert!(g(0.5) > 0.1, "{}", g(0.5));
        assert!(g(0.5) > 2.0 * g(0.1));
        assert!(g(0.5) > 2.0 * g(0.95));
        assert_eq!(dodge_burn([0.0; 3], 0.5, ToneRange::Midtones, false, true), [0.0; 3]);
        let b = dodge_burn([0.5; 3], 0.5, ToneRange::Midtones, true, true)[0];
        assert!(b < 0.45);
    }

    #[test]
    fn ranges_target_their_tones() {
        let d = |v: f32, r| tone_curve(v, 0.5, r, false) - v;
        assert!(d(0.1, ToneRange::Shadows) > d(0.9, ToneRange::Shadows));
        assert!(d(0.9, ToneRange::Highlights) > d(0.1, ToneRange::Highlights));
        let b = |v: f32, r| v - tone_curve(v, 0.5, r, true);
        assert!(b(0.9, ToneRange::Highlights) > b(0.2, ToneRange::Highlights));
        assert!(b(0.3, ToneRange::Shadows) / 0.3 > b(0.9, ToneRange::Shadows) / 0.9);
    }

    #[test]
    fn protect_tones_keeps_hue() {
        let c = [0.6, 0.3, 0.2];
        let p = dodge_burn(c, 0.8, ToneRange::Midtones, false, true);
        assert!(p.iter().all(|v| (0.0..=1.0).contains(v)));
        // Ratios (hue) preserved when nothing clips.
        assert!((p[0] / p[1] - c[0] / c[1]).abs() < 0.05, "{p:?}");
    }

    #[test]
    fn sponge_changes_saturation() {
        let c = [0.8, 0.4, 0.3];
        let d = sponge(c, 0.5, false, false);
        assert!(saturation(d) < saturation(c));
        assert!((luma(d) - luma(c)).abs() < 1e-4);
        let s = sponge(c, 0.5, true, false);
        assert!(saturation(s) > saturation(c));
        assert!(s.iter().all(|v| (0.0..=1.0).contains(v)));
        // Vibrance protects already-saturated colours when saturating.
        let v = sponge([1.0, 0.1, 0.1], 0.5, true, true);
        let nv = sponge([1.0, 0.1, 0.1], 0.5, true, false);
        assert!((v[1] - 0.1).abs() <= (nv[1] - 0.1).abs());
        assert_eq!(sponge([0.5; 3], 1.0, false, false), [0.5; 3]);
    }

    #[test]
    fn blur_reduces_variance_and_sharpen_increases_it() {
        let (w, h, ch) = (16, 16, 1);
        let data: Vec<f32> = (0..w * h).map(|i| if (i % w + i / w) % 2 == 0 { 0.2 } else { 0.8 }).collect();
        let var = |v: &[f32]| {
            let m = v.iter().sum::<f32>() / v.len() as f32;
            v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32
        };
        let win = (4, 4, 12, 12);
        let orig: Vec<f32> = (4..12).flat_map(|y| (4..12).map(move |x| (x, y))).map(|(x, y)| data[y * w + x]).collect();
        let b = local_blur(&data, w, h, ch, None, win, 1.5);
        assert!(var(&b) < var(&orig) * 0.2);
        let smooth: Vec<f32> = (0..w * h).map(|i| 0.3 + 0.03 * (i % w) as f32 + if i % w == 8 { 0.2 } else { 0.0 }).collect();
        let s = local_sharpen(&smooth, w, h, ch, None, win, 1.0, false);
        let so: Vec<f32> = (4..12).flat_map(|y| (4..12).map(move |x| (x, y))).map(|(x, y)| smooth[y * w + x]).collect();
        assert!(var(&s) > var(&so));
        // Protect Detail sharpens too, but moves no pixel by more than its limit per unit of amount.
        let sp = local_sharpen(&smooth, w, h, ch, None, win, 4.0, true);
        assert!(var(&sp) > var(&so));
        assert!(sp.iter().zip(&so).all(|(a, b)| (a - b).abs() < 4.0 * PROTECT_DETAIL_LIMIT));
    }

    #[test]
    fn blur_ignores_transparent_colour() {
        // Red opaque next to transparent green: blurred colour stays red.
        let (w, h, ch) = (8, 1, 4);
        let data: Vec<f32> = (0..w).flat_map(|x| if x < 4 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0, 0.0] }).collect();
        let b = local_blur(&data, w, h, ch, Some(3), (2, 0, 6, 1), 1.0);
        for p in b.as_chunks::<4>().0 {
            if p[3] > 0.01 {
                assert!(p[0] > 0.99 && p[1] < 0.01, "{p:?}");
            }
        }
    }
}

#[cfg(test)]
#[path = "retouch_sponge_desaturate_tests.rs"]
mod sponge_desaturate_tests;
#[cfg(test)]
#[path = "retouch_sponge_saturate_tests.rs"]
mod sponge_saturate_tests;
