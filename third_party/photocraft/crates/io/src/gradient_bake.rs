//! Photoshop gradient appearance → dense linear stops.
//!
//! Photoshop interpolates gradient colours with a *Smoothness* setting (0–100 %) and, since the
//! 2023 releases, an interpolation *method* (Smooth / Perceptual / Linear / Classic). The compositors
//! interpolate stops linearly in sRGB, so on import we sample Photoshop's curve into dense stops.
//! The model was fitted to Photoshop's own composites in the test corpus (clean-room, from
//! pixels): Smoothness blends linear interpolation with a Catmull-Rom spline through the stop
//! colours (end tangents at half the chord slope); Perceptual interpolates in Oklab, Linear in
//! linear light, Classic in sRGB. Stop midpoints remap each segment piecewise-linearly.
//! Smooth (Photoshop's default since 2024) goes straight across each segment in Oklab with its own
//! easing, measured on Photoshop 27.11 (scripted gradients, sampled every 8 px on three colour
//! pairs: the same curve for each pair, and Smoothness doesn't change it). The curve fits no simple
//! formula, so it is kept as the measured table [`SMOOTH_EASE`].

use photocraft_color::{Color, ColorMode};

/// Photoshop's gradient interpolation methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Classic,
    Perceptual,
    Linear,
    Smooth,
}

impl Method {
    /// The method a command names (`classic`, `perceptual`, `linear`, `smooth`); `None` otherwise.
    pub fn from_name(name: &str) -> Option<Method> {
        match name.to_ascii_lowercase().as_str() {
            "classic" => Some(Method::Classic),
            "perceptual" => Some(Method::Perceptual),
            "linear" => Some(Method::Linear),
            "smooth" => Some(Method::Smooth),
            _ => None,
        }
    }
    pub(crate) fn from_code(code: Option<&[u8]>) -> Method {
        match code {
            Some(b"Perc") => Method::Perceptual,
            Some(b"Lnr ") => Method::Linear,
            Some(b"Smoo") => Method::Smooth,
            _ => Method::Classic,
        }
    }
}

fn lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
fn enc(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(lin);
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn from_oklab(p: [f32; 3]) -> [f32; 3] {
    let l = (p[0] + 0.396_337_78 * p[1] + 0.215_803_76 * p[2]).powi(3);
    let m = (p[0] - 0.105_561_346 * p[1] - 0.063_854_17 * p[2]).powi(3);
    let s = (p[0] - 0.089_484_18 * p[1] - 1.291_485_5 * p[2]).powi(3);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
    .map(enc)
}

fn into_space(m: Method, rgb: [f32; 3]) -> [f32; 3] {
    match m {
        Method::Classic => rgb,
        Method::Linear => rgb.map(lin),
        Method::Perceptual | Method::Smooth => to_oklab(rgb),
    }
}

fn out_of_space(m: Method, p: [f32; 3]) -> [f32; 3] {
    match m {
        Method::Classic => p.map(|v| v.clamp(0.0, 1.0)),
        Method::Linear => p.map(enc),
        Method::Perceptual | Method::Smooth => from_oklab(p),
    }
}

/// Smooth's progress across a segment at u = 0, 1/16, …, 1 (Photoshop 27.11, measured as the
/// position along the Oklab line between the two stop colours).
const SMOOTH_EASE: [f32; 17] = [0.0, 0.0438, 0.099, 0.1644, 0.2303, 0.2988, 0.3667, 0.433, 0.4974, 0.5642, 0.6302, 0.6985, 0.7656, 0.8333, 0.8945, 0.9517, 1.0];

fn smooth_ease(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0) * 16.0;
    let i = (x.floor() as usize).min(15);
    let (a, b) = (SMOOTH_EASE.get(i).copied().unwrap_or(0.0), SMOOTH_EASE.get(i + 1).copied().unwrap_or(1.0));
    a + (b - a) * (x - i as f32)
}

/// Colour at `t` for sorted stops (positions in 0..1) in `m`'s space.
fn eval(stops: &[(f32, [f32; 3])], mids: &[f32], smooth: f32, t: f32, m: Method) -> [f32; 3] {
    let n = stops.len();
    let (Some(first), Some(last)) = (stops.first(), stops.last()) else { return [0.0; 3] };
    // A lone stop (even at a NaN position, which neither test below catches) is the colour.
    if t <= first.0 || n < 2 {
        return first.1;
    }
    if t >= last.0 {
        return last.1;
    }
    // From here `stops[i + 1]` and the tangents' `n - 2` are in range: `i < n - 1` and `n >= 2`.
    let i = stops.windows(2).position(|w| t >= w[0].0 && t <= w[1].0).unwrap_or(0);
    let (t0, t1) = (stops[i].0, stops[i + 1].0);
    let h = (t1 - t0).max(1e-6);
    let mut u = (t - t0) / h;
    // Midpoint: where the segment reaches 50 % (default 0.5 = identity).
    let mid = mids.get(i).copied().unwrap_or(0.5).clamp(0.05, 0.95);
    u = if u <= mid { 0.5 * u / mid } else { 0.5 + 0.5 * (u - mid) / (1.0 - mid) };
    let (p0, p1) = (stops[i].1, stops[i + 1].1);
    if m == Method::Smooth {
        let e = smooth_ease(u);
        return std::array::from_fn(|c| p0[c] + (p1[c] - p0[c]) * e);
    }
    // Catmull-Rom tangents per unit t; the ends use half the chord slope.
    let tangent = |k: usize| -> [f32; 3] {
        let (a, b) = match k {
            0 => (0, 1),
            k if k == n - 1 => (n - 2, n - 1),
            k => (k - 1, k + 1),
        };
        let d = (stops[b].0 - stops[a].0).max(1e-6);
        let half = if k == 0 || k == n - 1 { 0.5 } else { 1.0 };
        std::array::from_fn(|c| (stops[b].1[c] - stops[a].1[c]) / d * half)
    };
    let (m0, m1) = (tangent(i), tangent(i + 1));
    let (u2, u3) = (u * u, u * u * u);
    let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
    std::array::from_fn(|c| {
        let linear = p0[c] + (p1[c] - p0[c]) * u;
        let spline = h00 * p0[c] + h10 * h * m0[c] + h01 * p1[c] + h11 * h * m1[c];
        let value = linear + (spline - linear) * smooth;
        // Catmull-Rom tangents can overshoot neighboring stops, turning even a flat segment into
        // a dip. Smoothness should bend the ramp without inventing colours outside this segment.
        let (lo, hi) = (p0[c].min(p1[c]), p0[c].max(p1[c]));
        if lo.is_finite() && hi.is_finite() { value.clamp(lo, hi) } else { value }
    })
}

impl Method {
    /// Its name in a [`photocraft_doc::adjust::GradientSource`] and in commands.
    pub fn name(self) -> &'static str {
        match self {
            Method::Classic => "classic",
            Method::Perceptual => "perceptual",
            Method::Linear => "linear",
            Method::Smooth => "smooth",
        }
    }

    /// Its four-character code in a PSD gradient (`None` for Classic, which older blocks imply).
    pub(crate) fn code(self) -> Option<&'static [u8; 4]> {
        match self {
            Method::Classic => None,
            Method::Perceptual => Some(b"Perc"),
            Method::Linear => Some(b"Lnr "),
            Method::Smooth => Some(b"Smoo"),
        }
    }
}

/// A Gradient Map's kept Photoshop gradient (#8351) baked into the dense linear sRGB stops the
/// compositors render. Hostile values (from a file or a command) are clamped: locations and
/// Smoothness to 0..1, midpoints to 0.05..0.95, a missing midpoint is the middle.
pub fn bake_source(src: &photocraft_doc::adjust::GradientSource) -> Vec<(f32, [f32; 3])> {
    let unit = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let mut stops: Vec<(f32, Color)> = src.stops.iter().map(|(t, c)| (unit(*t), Color::rgba(unit(c[0]), unit(c[1]), unit(c[2]), 1.0))).collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mids: Vec<f32> =
        (0..stops.len().saturating_sub(1)).map(|k| src.midpoints.get(k).copied().filter(|m| m.is_finite()).map_or(0.5, |m| m.clamp(0.05, 0.95))).collect();
    let method = Method::from_name(&src.method).unwrap_or(Method::Classic);
    bake(stops, &mids, unit(src.smoothness), method).into_iter().map(|(t, c)| (t, c.to_rgb())).collect()
}

/// Clamps a hostile unit value (from a file or a command) to `0..=1`; NaN is 0.
fn unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// One midpoint per segment between `n` stops: the given ones clamped to `0.05..=0.95`, a
/// missing or non-finite one halfway.
fn segment_mids(mids: &[f32], n: usize) -> Vec<f32> {
    (0..n.saturating_sub(1)).map(|k| mids.get(k).copied().filter(|m| m.is_finite()).map_or(0.5, |m| m.clamp(0.05, 0.95))).collect()
}

/// The [`Method`] a kept gradient names (`None` for an unknown name).
pub fn interpolation_method(src: &photocraft_doc::effects::GradientInterpolation) -> Option<Method> {
    Method::from_name(&src.method)
}

/// A kept Photoshop gradient (Gradient Overlay or Gradient Fill layer, #13557) baked into the
/// dense linear stops the compositors render. Hostile values are clamped: locations to `0..=1`,
/// Smoothness to `0..=100`, midpoints to `0.05..=0.95` (a missing one is halfway); an unknown
/// method is Classic.
pub fn bake_interpolation(src: &photocraft_doc::effects::GradientInterpolation) -> Vec<(f32, Color)> {
    let mut stops: Vec<(f32, Color)> = src.stops.iter().map(|(t, c)| (unit(*t), *c)).collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mids = segment_mids(&src.midpoints, stops.len());
    let smooth = if src.smoothness.is_finite() { src.smoothness.clamp(0.0, 100.0) / 100.0 } else { 0.0 };
    bake(stops, &mids, smooth, interpolation_method(src).unwrap_or(Method::Classic))
}

/// The opacity stops of a kept Photoshop gradient baked as [`bake_interpolation`] bakes its
/// colours; `None` when it records no opacity stops of its own.
pub fn bake_interpolation_opacity(src: &photocraft_doc::effects::GradientInterpolation) -> Option<Vec<(f32, f32)>> {
    if src.opacity_stops.is_empty() {
        return None;
    }
    let mut stops: Vec<(f32, f32)> = src.opacity_stops.iter().map(|(t, o)| (unit(*t), unit(*o))).collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mids = segment_mids(&src.opacity_midpoints, stops.len());
    let smooth = if src.smoothness.is_finite() { src.smoothness.clamp(0.0, 100.0) / 100.0 } else { 0.0 };
    Some(bake_opacity(stops, &mids, smooth, interpolation_method(src).unwrap_or(Method::Classic)))
}

/// Whether `stops` (and `opacity`) are still `src` baked: a writer saves Photoshop's own gradient
/// only then, and the render stops when something replaced them without updating the record.
/// Opacity stops that are all 100 % count as none; a gradient without opacity stops of its own
/// is opaque, so translucent render opacity no longer matches it (a writer would save that
/// opacity under the kept method, and the next read would bake it differently).
pub fn interpolation_matches(src: &photocraft_doc::effects::GradientInterpolation, stops: &[(f32, Color)], opacity: &[(f32, f32)]) -> bool {
    let opaque = |o: &[(f32, f32)]| o.iter().all(|s| s.1 >= 1.0 - 1e-4);
    src.stops.len() >= 2
        && interpolation_method(src).is_some()
        && same_stops(&bake_interpolation(src), stops)
        && bake_interpolation_opacity(src).map_or(opaque(opacity), |o| o == opacity || (opaque(&o) && opaque(opacity)))
        && colour_alpha_round_trips(src)
}

/// Whether the alpha of `src`'s stop colours survives a save under the kept record: without opacity stops of its own,
/// a writer stores that alpha as opacity stops, which the next read bakes with the record's method and Smoothness.
/// The rendered alpha is what [`bake_interpolation`] gives (the nearest stop's for a baked gradient, linear between
/// the stops otherwise); Linear and Perceptual bend the read-back opacity (0.25 comes back near 0.14) and Smooth reads
/// it back linearly, so such a gradient is saved as its render stops instead.
fn colour_alpha_round_trips(src: &photocraft_doc::effects::GradientInterpolation) -> bool {
    if !src.opacity_stops.is_empty() || src.stops.iter().all(|(_, c)| c.alpha >= 1.0 - 1e-4) {
        return true;
    }
    let mut alphas: Vec<(f32, f32)> = src.stops.iter().map(|(t, c)| (unit(*t), unit(c.alpha))).collect();
    alphas.sort_by(|a, b| a.0.total_cmp(&b.0));
    let smooth = if src.smoothness.is_finite() { src.smoothness.clamp(0.0, 100.0) / 100.0 } else { 0.0 };
    let read_back = bake_opacity(alphas, &[], smooth, interpolation_method(src).unwrap_or(Method::Classic));
    let rendered: Vec<(f32, f32)> = bake_interpolation(src).iter().map(|(t, c)| (*t, c.alpha)).collect();
    // Both are read linearly between their points; compare them at every point of either.
    let at = |stops: &[(f32, f32)], t: f32| -> f32 {
        let i = stops.partition_point(|a| a.0 < t);
        match (i.checked_sub(1).and_then(|k| stops.get(k)), stops.get(i)) {
            (Some(a), Some(b)) if b.0 > a.0 => a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0),
            (_, Some(b)) => b.1,
            (Some(a), None) => a.1,
            (None, None) => 1.0,
        }
    };
    read_back.iter().chain(&rendered).all(|(t, _)| (at(&read_back, *t) - at(&rendered, *t)).abs() < 1e-3)
}

/// Whether freshly baked (RGB) stops are `stops`, which a non-RGB document holds converted to its
/// mode (`Color::in_mode` is deterministic, so the comparison stays exact).
fn same_stops(baked: &[(f32, Color)], stops: &[(f32, Color)]) -> bool {
    baked.len() == stops.len() && baked.iter().zip(stops).all(|(b, s)| b.0 == s.0 && b.1.in_mode(s.1.mode) == s.1)
}

/// Dense linear stops reproducing Photoshop's interpolation. Returns the input unchanged when it
/// already interpolates linearly in sRGB.
pub fn bake(stops: Vec<(f32, Color)>, midpoints: &[f32], smoothness: f32, method: Method) -> Vec<(f32, Color)> {
    bake_alpha(stops, midpoints, smoothness, method, false)
}

/// The Gradient tool's explicit linear-opacity opt-in. Colours keep [`bake`]'s interpolation,
/// while alpha interpolates between the supplied stops instead of taking the nearest stop.
/// Importers and kept gradient records continue to use [`bake`]; this does not fit an unmeasured
/// method-specific opacity curve. The existing fixed colour samples also carry the alpha, with
/// no additional stop allocation or input clone.
pub fn bake_with_linear_alpha(stops: Vec<(f32, Color)>, midpoints: &[f32], smoothness: f32, method: Method) -> Vec<(f32, Color)> {
    // Legacy command colours can carry hostile alpha that the raster path handles later. Interpolate
    // only real coverage here; otherwise keep that path instead of redefining its normalization.
    let linear = stops.iter().all(|(t, c)| t.is_finite() && c.alpha.is_finite() && (0.0..=1.0).contains(&c.alpha));
    bake_alpha(stops, midpoints, smoothness, method, linear)
}

fn linear_alpha_at(stops: &[(f32, Color)], t: f32) -> f32 {
    let Some(first) = stops.first() else { return 1.0 };
    if t <= first.0 {
        return first.1.alpha;
    }
    for pair in stops.windows(2) {
        let [(t0, a), (t1, b)] = pair else { continue };
        if t <= *t1 {
            let u = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1.0 };
            return a.alpha + (b.alpha - a.alpha) * u;
        }
    }
    stops.last().map_or(1.0, |stop| stop.1.alpha)
}

fn bake_alpha(stops: Vec<(f32, Color)>, midpoints: &[f32], smoothness: f32, method: Method, linear_alpha: bool) -> Vec<(f32, Color)> {
    let plain_mids = midpoints.iter().all(|m| (m - 0.5).abs() < 1e-3);
    // Classic interpolates in the stops' own model: Lab stops (Lab documents) blend in L*a*b*, which the
    // compositors' sRGB interpolation can't reproduce (psd-tools 4x4_16bit_lab).
    let lab = method == Method::Classic && stops.iter().all(|(_, c)| c.mode == ColorMode::Lab);
    if stops.len() < 2 || (smoothness <= 0.0 && method == Method::Classic && plain_mids && !lab) {
        return stops;
    }
    let mut s = stops;
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    let alpha = |t: f32| -> f32 {
        if linear_alpha {
            return linear_alpha_at(&s, t);
        }
        // Stop colours carry no alpha in Photoshop (opacity has its own stops); keep the nearest.
        s.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).map_or(1.0, |x| x.1.alpha)
    };
    let pts: Vec<(f32, [f32; 3])> = s.iter().map(|(t, c)| (*t, if lab { [c.c[0], c.c[1], c.c[2]] } else { into_space(method, c.to_rgb()) })).collect();
    const N: usize = 96;
    let mut out: Vec<(f32, Color)> = (0..=N)
        .map(|k| {
            let t = k as f32 / N as f32;
            let v = eval(&pts, midpoints, smoothness.clamp(0.0, 1.0), t, method);
            if lab {
                return (t, Color { mode: ColorMode::Lab, c: [v[0].clamp(0.0, 1.0), v[1].clamp(0.0, 1.0), v[2].clamp(0.0, 1.0), 0.0], alpha: alpha(t) });
            }
            let rgb = out_of_space(method, v);
            (t, Color::rgba(rgb[0], rgb[1], rgb[2], alpha(t)))
        })
        .collect();
    out.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
    out
}

#[cfg(test)]
#[path = "gradient_bake_alpha_bands_tests.rs"]
mod alpha_bands_tests;

/// Exponent of Photoshop's opacity response for Perceptual and Linear gradients: the opacity
/// stops enter the method's space as if they were sRGB grey levels (Linear: linear light;
/// Perceptual: Oklab L), and the interpolated linear-light value `y` comes out as opacity
/// `y^0.65`. Fitted on Photoshop (scripted Gradient Overlays and gradient fill layers, which
/// render identical pixels: 100 → 0 % and 100 → 20 → 90 % ramps with Smoothness 0 and 100 and
/// midpoints 25 and 50 %, within 0.015 of every 8-bit sample; a flat 60 % renders as 47 %).
const OPACITY_RESPONSE: f32 = 0.65;

/// Dense linear opacity stops reproducing Photoshop's interpolation of a gradient's transparency
/// (Smoothness, opacity midpoints and the method, see [`OPACITY_RESPONSE`]). Returns the input
/// unchanged when it already interpolates linearly. Smooth keeps Classic's opacity curve here: it
/// was measured only in the Gradient tool at 100 % Smoothness ([`bake_smooth_opacity`]).
pub fn bake_opacity(stops: Vec<(f32, f32)>, midpoints: &[f32], smoothness: f32, method: Method) -> Vec<(f32, f32)> {
    let method = if method == Method::Smooth { Method::Classic } else { method };
    let plain_mids = midpoints.iter().all(|m| (m - 0.5).abs() < 1e-3);
    let smoothness = if smoothness.is_finite() { smoothness.clamp(0.0, 1.0) } else { 0.0 };
    if stops.len() < 2 || (smoothness <= 0.0 && method == Method::Classic && plain_mids) {
        return stops;
    }
    let into = |o: f32| -> f32 {
        let o = if o.is_finite() { o.clamp(0.0, 1.0) } else { 1.0 };
        match method {
            Method::Linear => lin(o),
            Method::Perceptual => lin(o).cbrt(),
            Method::Classic | Method::Smooth => o,
        }
    };
    let out = |v: f32| -> f32 {
        let v = if v.is_finite() { v } else { 1.0 };
        let y = match method {
            Method::Linear => v,
            Method::Perceptual => v.max(0.0).powi(3),
            Method::Classic | Method::Smooth => return v.clamp(0.0, 1.0),
        };
        y.clamp(0.0, 1.0).powf(OPACITY_RESPONSE)
    };
    let mut s = stops;
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pts: Vec<(f32, [f32; 3])> = s.iter().map(|(t, o)| (*t, [into(*o); 3])).collect();
    const N: usize = 96;
    let mut baked: Vec<(f32, f32)> = (0..=N)
        .map(|k| {
            let t = k as f32 / N as f32;
            // Smoothness and midpoints shape the curve as for Classic colours, in the method's space.
            (t, out(eval(&pts, midpoints, smoothness, t, Method::Classic)[0]))
        })
        .collect();
    baked.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
    baked
}

/// Gamma of Smooth's opacity response: the opacity of a fully transparent gradient ramp is the
/// Oklab lightness curve's linear value `y` raised to `1 / 2.2`. Photoshop 27.11, "Foreground to
/// Transparent" dragged over 600 px: alpha 255 / 179 / 100 / 35 / 0 at 50 / 250 / 400 / 550 / 750
/// (#12010). The same ramp as an sRGB grey (`y` encoded with the sRGB curve) gives 30 at the dark
/// end, 5 levels off, where the 2.2 power gives 35.
const SMOOTH_OPACITY_GAMMA: f32 = 2.2;

/// Smooth's transparency ramp: each opacity stop is a grey whose Oklab lightness is
/// `(opacity^2.2)^(1/3)`, which the colours' measured Smooth easing ([`SMOOTH_EASE`]) crosses
/// segment by segment, and the linear value `y = L^3` comes out as opacity `y^(1/2.2)`. Measured
/// in the Gradient tool at 100 % Smoothness with 50 % midpoints, the only case that uses it.
/// Constant opacity comes back as it is, clamped to 0..=1.
pub fn bake_smooth_opacity(stops: Vec<(f32, f32)>, midpoints: &[f32]) -> Vec<(f32, f32)> {
    bake_smooth_opacity_with(stops, midpoints, |o| o.powf(SMOOTH_OPACITY_GAMMA).cbrt(), |l| l.powi(3).powf(1.0 / SMOOTH_OPACITY_GAMMA))
}

/// Smooth's opacity response for the Gradient tool on an 8- or 16-bit layer mask. The same
/// Smooth easing with a lightness response of `L^1.75` fits the measured mask fade (#18670).
pub fn bake_smooth_mask_opacity(stops: Vec<(f32, f32)>, midpoints: &[f32]) -> Vec<(f32, f32)> {
    const MASK_POWER: f32 = 1.75;
    bake_smooth_opacity_with(stops, midpoints, |o| o.powf(1.0 / MASK_POWER), |l| l.powf(MASK_POWER))
}

fn bake_smooth_opacity_with(
    stops: Vec<(f32, f32)>,
    midpoints: &[f32],
    to_lightness: impl Fn(f32) -> f32,
    from_lightness: impl Fn(f32) -> f32,
) -> Vec<(f32, f32)> {
    let clamp = |o: f32| if o.is_finite() { o.clamp(0.0, 1.0) } else { 1.0 };
    if stops.len() < 2 || stops.windows(2).all(|w| w[0].1 == w[1].1) {
        return stops.into_iter().map(|(t, o)| (t, clamp(o))).collect();
    }
    let mut s = stops;
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pts: Vec<(f32, [f32; 3])> = s.iter().map(|(t, o)| (*t, [to_lightness(clamp(*o)); 3])).collect();
    const N: usize = 96;
    let mut baked: Vec<(f32, f32)> = (0..=N)
        .map(|k| {
            let t = k as f32 / N as f32;
            let l = eval(&pts, midpoints, 0.0, t, Method::Smooth)[0];
            (t, if l.is_finite() { from_lightness(l.clamp(0.0, 1.0)) } else { 1.0 })
        })
        .collect();
    baked.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
    baked
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opacity_at(stops: &[(f32, f32)], t: f32) -> f32 {
        let i = stops.windows(2).position(|w| t >= w[0].0 && t <= w[1].0).unwrap();
        let (a, b) = (stops[i], stops[i + 1]);
        a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0)
    }

    /// Photoshop Gradient Overlay samples (black, Normal, over white; a 256 px wide linear
    /// gradient, pixel `x` at t = (x + 0.5) / 256): opacity stops, midpoints, Smoothness, method,
    /// and (x, opacity) pairs read from the composite.
    #[test]
    fn opacity_matches_photoshop_samples() {
        type Case = (&'static [(f32, f32)], &'static [f32], f32, Method, &'static [(f32, f32)]);
        let ramp: &[(f32, f32)] = &[(0.0, 1.0), (1.0, 0.0)];
        let three: &[(f32, f32)] = &[(0.0, 1.0), (0.25, 0.2), (1.0, 0.9)];
        let cases: [Case; 9] = [
            (ramp, &[0.5], 0.0, Method::Linear, &[(64.0, 0.827), (128.0, 0.631), (192.0, 0.400)]),
            (ramp, &[0.5], 0.0, Method::Perceptual, &[(64.0, 0.565), (128.0, 0.255), (192.0, 0.063)]),
            (ramp, &[0.25], 1.0, Method::Classic, &[(32.0, 0.796), (64.0, 0.502), (128.0, 0.298), (192.0, 0.122)]),
            (ramp, &[0.25], 1.0, Method::Linear, &[(32.0, 0.859), (64.0, 0.631), (128.0, 0.447), (192.0, 0.247)]),
            (ramp, &[0.25], 1.0, Method::Perceptual, &[(32.0, 0.639), (64.0, 0.255), (128.0, 0.090), (192.0, 0.016)]),
            (ramp, &[0.5], 1.0, Method::Classic, &[(64.0, 0.796), (128.0, 0.502), (192.0, 0.204)]),
            (three, &[0.5, 0.5], 1.0, Method::Classic, &[(32.0, 0.557), (64.0, 0.200), (160.0, 0.502)]),
            (three, &[0.5, 0.5], 1.0, Method::Perceptual, &[(32.0, 0.392), (64.0, 0.106), (160.0, 0.341)]),
            (three, &[0.5, 0.5], 0.0, Method::Linear, &[(32.0, 0.647), (64.0, 0.106), (160.0, 0.557)]),
        ];
        for (stops, mids, smooth, m, samples) in cases {
            let baked = bake_opacity(stops.to_vec(), mids, smooth, m);
            for (x, want) in samples {
                let got = opacity_at(&baked, (x + 0.5) / 256.0);
                assert!((got - want).abs() < 0.015, "{m:?} smooth {smooth} mids {mids:?} x {x}: {got} vs Photoshop {want}");
            }
        }
        // A flat 60 % renders as 47 % in Linear and Perceptual, 60 % in Classic.
        for (m, want) in [(Method::Linear, 0.471), (Method::Perceptual, 0.471)] {
            let baked = bake_opacity(vec![(0.0, 0.6), (1.0, 0.6)], &[0.5], 0.0, m);
            assert!(baked.iter().all(|o| (o.1 - want).abs() < 0.01), "{m:?}: {baked:?}");
        }
    }

    #[test]
    fn plain_classic_and_smooth_opacity_stay_as_stored() {
        let stops = vec![(1.0, 0.0), (0.0, 1.0)];
        assert_eq!(bake_opacity(stops.clone(), &[0.5], 0.0, Method::Classic), stops);
        assert_eq!(bake_opacity(stops.clone(), &[0.5], 0.0, Method::Smooth), stops);
        assert_eq!(bake_opacity(vec![(0.5, 0.3)], &[], 1.0, Method::Linear), vec![(0.5, 0.3)]);
    }

    #[test]
    fn opacity_bake_survives_hostile_values() {
        for m in [Method::Classic, Method::Perceptual, Method::Linear, Method::Smooth] {
            let baked = bake_opacity(vec![(f32::NAN, f32::INFINITY), (1.0, f32::NAN), (0.5, -3.0)], &[f32::NAN, 2.0], f32::NAN, m);
            assert!(baked.iter().all(|o| (0.0..=1.0).contains(&o.1)), "{m:?}: {baked:?}");
        }
    }

    fn at(stops: &[(f32, Color)], t: f32) -> [f32; 3] {
        let i = stops.windows(2).position(|w| t >= w[0].0 && t <= w[1].0).unwrap();
        let (a, b) = (&stops[i], &stops[i + 1]);
        let u = (t - a.0) / (b.0 - a.0);
        let (x, y) = (a.1.to_rgb(), b.1.to_rgb());
        std::array::from_fn(|c| x[c] + (y[c] - x[c]) * u)
    }

    #[test]
    fn classic_without_smoothness_is_untouched() {
        let s = vec![(0.0, Color::BLACK), (1.0, Color::WHITE)];
        assert_eq!(bake(s.clone(), &[0.5], 0.0, Method::Classic), s);
    }

    #[test]
    fn smoothness_eases_between_two_stops() {
        // Two stops, 100 % smoothness: t + ½(smoothstep(t) − t) (Catmull-Rom with half-slope ends).
        let s = bake(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], &[0.5], 1.0, Method::Classic);
        for t in [0.1f32, 0.25, 0.5, 0.75, 0.9] {
            let ss = t * t * (3.0 - 2.0 * t);
            let want = t + 0.5 * (ss - t);
            assert!((at(&s, t)[0] - want).abs() < 2e-3, "{t}: {} vs {want}", at(&s, t)[0]);
        }
    }

    #[test]
    fn smoothness_does_not_overshoot_a_flat_stop_segment() {
        let gray = |v: f32| Color::rgb(v, v, v);
        let dark = 28.0 / 255.0;
        let stops = vec![(0.0, gray(202.0 / 255.0)), (0.27, gray(dark)), (0.53, gray(dark)), (0.72, gray(148.0 / 255.0))];
        let baked = bake(stops, &[0.5, 0.5, 0.5], 1.0, Method::Classic);
        let sample = at(&baked, 0.4);
        assert!(sample.iter().all(|v| (*v - dark).abs() < 1e-4), "flat segment dipped below its stops: {sample:?}");
    }

    #[test]
    fn perceptual_matches_photoshop_sample() {
        // Measured from Photoshop's composite (ag-psd gradient-mode): orange→blue, Perceptual,
        // 100 % smoothness; at t≈0.491 Photoshop shows (0.592, 0.612, 0.596).
        let s = bake(vec![(0.0, Color::rgb(0.882, 0.602, 0.201)), (1.0, Color::rgb(0.164, 0.568, 0.851))], &[0.5], 1.0, Method::Perceptual);
        let p = at(&s, 0.491);
        for (got, want) in p.iter().zip([0.592f32, 0.612, 0.596]) {
            assert!((got - want).abs() < 0.01, "{p:?}");
        }
        // And near the orange end (t≈0.113 → Photoshop 0.839, 0.608, 0.290).
        let p = at(&s, 0.113);
        for (got, want) in p.iter().zip([0.839f32, 0.608, 0.290]) {
            assert!((got - want).abs() < 0.012, "{p:?}");
        }
    }

    #[test]
    fn smooth_matches_photoshop() {
        // Photoshop 27.11, Gradient tool, Method Smooth, dither off, 256 px wide, every 32 px.
        type Row = (&'static str, [f32; 3], [f32; 3], [[u8; 3]; 8]);
        let measured: [Row; 2] = [
            ("black→white", [0.0; 3], [1.0; 3], [[0; 3], [4; 3], [29; 3], [63; 3], [99; 3], [137; 3], [179; 3], [221; 3]]),
            (
                "red→blue",
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [[255, 0, 0], [232, 51, 67], [202, 71, 105], [171, 81, 136], [140, 83, 162], [109, 80, 188], [76, 69, 213], [41, 49, 236]],
            ),
        ];
        for (name, a, b, want) in measured {
            let s = bake(vec![(0.0, Color::rgb(a[0], a[1], a[2])), (1.0, Color::rgb(b[0], b[1], b[2]))], &[0.5], 1.0, Method::Smooth);
            for (k, w) in want.iter().enumerate() {
                let x = k * 32;
                let got = at(&s, (x as f32 + 0.5) / 256.0).map(|v| (v * 255.0).round() as i32);
                for c in 0..3 {
                    assert!((got[c] - i32::from(w[c])).abs() <= 2, "{name} x {x}: {got:?} vs Photoshop {w:?}");
                }
            }
        }
    }

    #[test]
    fn classic_lab_stops_interpolate_in_lab() {
        // Lab documents blend Classic gradients in L*a*b* (psd-tools 4x4_16bit_lab): the half-way
        // colour is the Lab average, even without smoothness.
        let lab = |l: f32, a: f32, b: f32| Color { mode: ColorMode::Lab, c: [l / 100.0, (a + 128.0) / 255.0, (b + 128.0) / 255.0, 0.0], alpha: 1.0 };
        let s = bake(vec![(0.0, lab(19.07, 52.29, -85.08)), (1.0, lab(54.29, 80.81, 69.91))], &[0.5], 0.0, Method::Classic);
        assert!(s.len() > 2 && s.iter().all(|(_, c)| c.mode == ColorMode::Lab));
        let mid = s.iter().find(|(t, _)| (t - 0.5).abs() < 1e-6).map(|(_, c)| *c).unwrap();
        let want = lab(36.68, 66.55, -7.585);
        for i in 0..3 {
            assert!((mid.c[i] - want.c[i]).abs() < 1e-4, "{mid:?}");
        }
    }

    #[test]
    fn midpoint_shifts_the_half_way_colour() {
        let s = bake(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], &[0.25], 0.0, Method::Classic);
        assert!((at(&s, 0.25)[0] - 0.5).abs() < 0.01);
    }

    #[test]
    fn smooth_opacity_clamps_constant_stops() {
        let flat = vec![(0.0, 0.4), (1.0, 0.4)];
        assert_eq!(bake_smooth_opacity(flat.clone(), &[0.5]), flat);
        assert_eq!(bake_smooth_opacity(vec![(0.0, 2.0), (1.0, 2.0)], &[0.5]), vec![(0.0, 1.0), (1.0, 1.0)]);
        assert_eq!(bake_smooth_opacity(vec![(0.5, f32::NAN)], &[]), vec![(0.5, 1.0)]);
    }

    /// `eval` guards its own stops instead of relying on `bake`'s two-stop check.
    #[test]
    fn eval_with_fewer_than_two_stops_does_not_index_out_of_range() {
        assert_eq!(eval(&[], &[], 1.0, 0.5, Method::Smooth), [0.0; 3]);
        let lone = [(f32::NAN, [0.25, 0.5, 0.75])];
        for m in [Method::Classic, Method::Smooth] {
            assert_eq!(eval(&lone, &[], 1.0, 0.5, m), [0.25, 0.5, 0.75]);
        }
    }
}
