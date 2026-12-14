//! Temperature and Tint of the Vibrance adjustment (#18836).
//!
//! The reference application's Color and vibrance layer warms, cools and tints through a transform that
//! no closed form we fitted reproduces within a few levels: a Bradford white balance around a
//! hue-preserving tone curve matches its greys and darks, but stays 20–30 levels off on saturated
//! colours. So the sliders apply its measured response instead. `temperature_tint.bin` holds, for
//! Temperature alone and Tint alone at 1, 5, 10, 25, 40, 50, 60, 75, 90 and 100 each way, the 8-bit
//! output over a grid of input colours (33 levels per channel at 25, 50 and 100, 17 at the others),
//! measured on 8-bit sRGB documents with Vibrance and Saturation at 0; `scripts/pack_temperature_tint.py`
//! writes it and describes the layout. A slider between two measured values blends their outputs (from
//! the unchanged colour below 1), and Temperature and Tint together run Temperature first, then Tint.
//!
//! One setting becomes one [`TABLE_SIZE`]-level table ([`rows`], kept in [`crate::lut_rows`]), sampled
//! tetrahedrally by [`sample`] on the CPU and by the GPU's Vibrance kernel.

use std::hash::{Hash, Hasher};
use std::io::Read;
use std::sync::OnceLock;

use photocraft_color::{ColorMode, SampleType};

use super::lut3d_sample;
use crate::lut_rows::{ROW_LEN, Rows};

/// The measured responses (see the module docs).
const PACKED: &[u8] = include_bytes!("temperature_tint.bin");

/// Slider values with a measured response, each way of each slider.
const ANCHORS: [u8; 10] = [1, 5, 10, 25, 40, 50, 60, 75, 90, 100];

/// Grid levels per channel of the response measured at slider value `anchor`.
const fn grid(anchor: u8) -> usize {
    if matches!(anchor, 25 | 50 | 100) { 33 } else { 17 }
}

/// Grid levels per channel of a setting's table.
pub const TABLE_SIZE: usize = 33;

/// LUT rows of a setting's table: [`TABLE_SIZE`]³ RGB triplets in .cube order, [`ROW_LEN`] to a row.
pub const TABLE_ROWS: usize = (TABLE_SIZE * TABLE_SIZE * TABLE_SIZE * 3).div_ceil(ROW_LEN);

/// Whether Temperature `temperature` and Tint `tint` change a document's pixels: either is non-zero, in
/// an RGB document of 8 or 16 bits. 32-bit, Grayscale, CMYK, Lab and the other modes weren't measured
/// and keep the Vibrance they had before the sliders existed.
pub fn applies(temperature: f32, tint: f32, depth: Option<SampleType>, mode: ColorMode) -> bool {
    (temperature != 0.0 || tint != 0.0) && depth != Some(SampleType::F32) && mode == ColorMode::Rgb
}

/// Every measured response in file order (Temperature then Tint, + then −, [`ANCHORS`] ascending), as
/// .cube-ordered RGB in 0..1; `None` if the embedded file doesn't decode.
fn responses() -> Option<&'static [Vec<f32>]> {
    static R: OnceLock<Option<Vec<Vec<f32>>>> = OnceLock::new();
    R.get_or_init(decode).as_deref()
}

fn decode() -> Option<Vec<Vec<f32>>> {
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(PACKED).read_to_end(&mut raw).ok()?;
    let mut rest = raw.as_slice();
    let mut out = Vec::with_capacity(4 * ANCHORS.len());
    for _ in 0..4 {
        for a in ANCHORS {
            let n = grid(a);
            let (table, tail) = rest.split_at_checked(n * n * n * 3)?;
            rest = tail;
            // Each byte is the output minus the previous triplet's along red, wrapping.
            let mut values = Vec::with_capacity(table.len());
            for line in table.chunks_exact(n * 3) {
                let mut prev = [0u8; 3];
                for px in line.as_chunks::<3>().0 {
                    for (p, d) in prev.iter_mut().zip(px) {
                        *p = p.wrapping_add(*d);
                        values.push(f32::from(*p) / 255.0);
                    }
                }
            }
            out.push(values);
        }
    }
    rest.is_empty().then_some(out)
}

/// Where `v` (0..1) falls on a measured grid of `n` levels, as the coordinate of a uniform `n`-level
/// table: the grids step 256 / (n − 1) levels and end at 255, so their last step is shorter.
pub(super) fn on_grid(v: f32, n: usize) -> f32 {
    let step = (256 / (n - 1)) as f32;
    let last = (n - 2) as f32 * step;
    let x = v.clamp(0.0, 1.0) * 255.0;
    let pos = if x <= last { x / step } else { (n - 2) as f32 + (x - last) / (255.0 - last) };
    pos / (n - 1) as f32
}

/// `c` through one slider (`axis` 0 Temperature, 1 Tint) at `value` (−100..=100).
fn stage(tables: &[Vec<f32>], axis: usize, value: f32, c: [f32; 3]) -> [f32; 3] {
    let m = value.abs().min(100.0);
    if m.is_nan() || m == 0.0 {
        return c;
    }
    let first = (axis * 2 + usize::from(value < 0.0)) * ANCHORS.len();
    let response = |i: usize| match tables.get(first + i) {
        Some(t) => lut3d_sample(t, grid(ANCHORS[i]), c.map(|v| on_grid(v, grid(ANCHORS[i]))), true),
        None => c,
    };
    let hi = ANCHORS.iter().position(|&a| f32::from(a) >= m).unwrap_or(ANCHORS.len() - 1);
    let (lo_value, lower) = match hi.checked_sub(1) {
        Some(lo) => (f32::from(ANCHORS[lo]), response(lo)),
        None => (0.0, c),
    };
    let upper = response(hi);
    let w = (m - lo_value) / (f32::from(ANCHORS[hi]) - lo_value);
    std::array::from_fn(|k| lower[k] + (upper[k] - lower[k]) * w)
}

/// An encoded colour (0..1) through Temperature `temperature` then Tint `tint` (each −100..=100);
/// unchanged at 0 / 0 or if the responses don't decode.
pub(super) fn through(temperature: f32, tint: f32, c: [f32; 3]) -> [f32; 3] {
    if temperature == 0.0 && tint == 0.0 {
        return c;
    }
    match responses() {
        Some(tables) => stage(tables, 1, tint, stage(tables, 0, temperature, c)),
        None => c,
    }
}

/// The table of Temperature `temperature` then Tint `tint` (each −100..=100) over the
/// [`TABLE_SIZE`]-level measured grid, built without the cache; `None` when both are 0.
fn build(temperature: f32, tint: f32) -> Option<Rows> {
    if temperature == 0.0 && tint == 0.0 {
        return None;
    }
    let tables = responses()?;
    let n = TABLE_SIZE;
    let level = |i: usize| (i * (256 / (n - 1))).min(255) as f32 / 255.0;
    let mut rows = vec![[0.0f32; ROW_LEN]; TABLE_ROWS];
    let flat = rows.as_flattened_mut();
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let c = stage(tables, 1, tint, stage(tables, 0, temperature, [level(r), level(g), level(b)]));
                let i = ((b * n + g) * n + r) * 3;
                flat[i..i + 3].copy_from_slice(&c);
            }
        }
    }
    Some(rows)
}

/// The table of Temperature `temperature` then Tint `tint` as LUT rows, from the shared cache;
/// `None` when both are 0.
pub fn rows(temperature: f32, tint: f32) -> Option<Rows> {
    if temperature == 0.0 && tint == 0.0 {
        return None;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ("vibrance temperature tint", temperature.to_bits(), tint.to_bits()).hash(&mut h);
    let rows = crate::lut_rows::cached(h.finish(), || build(temperature, tint).unwrap_or_default());
    (rows.len() == TABLE_ROWS).then_some(rows)
}

/// An encoded colour (0..1) through a [`rows`] table.
pub fn sample(rows: &Rows, c: [f32; 3]) -> [f32; 3] {
    lut3d_sample(rows.as_flattened(), TABLE_SIZE, c.map(|v| on_grid(v, TABLE_SIZE)), true)
}

/// The White balance eyedropper (#18838): the whole Temperature and Tint (each −100..=100) that turn
/// the sRGB colour `c` (0..1, the pixel below the layer) closest to grey through a Vibrance of
/// `vibrance` and `saturation` (−100..=100) with Use Legacy `use_legacy` (#18837), as an RGB
/// document of sample type `depth` renders it (the current method runs at 8 bits only). Of equally grey
/// results the one nearest 0 / 0 wins, so a grey, black or white click gives 0 / 0. `None` if the
/// embedded responses don't decode.
pub fn white_balance(c: [f32; 3], vibrance: f32, saturation: f32, use_legacy: bool, depth: Option<SampleType>) -> Option<(i32, i32)> {
    let modern = super::vibrance_modern::applies(vibrance, saturation, use_legacy, depth, ColorMode::Rgb);
    let tables = responses()?;
    let (v, s) = ((vibrance / 100.0).clamp(-1.0, 1.0), (saturation / 100.0).clamp(-1.0, 1.0));
    let c = c.map(|x| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 });
    let chroma = |o: [f32; 3]| o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);
    let mut best = (f32::INFINITY, 0, (0, 0));
    for temperature in -100i32..=100 {
        let warmed = stage(tables, 0, temperature as f32, c);
        for tint in -100i32..=100 {
            let tinted = stage(tables, 1, tint as f32, warmed);
            let out =
                if modern { super::vibrance_modern::apply(tinted, vibrance, saturation) } else { super::vibrance_px(tinted, v, s, super::Transfer::Srgb, 1.0) };
            // Under a thousandth of a level apart counts as equally grey.
            let key = ((chroma(out) * 255_000.0).round(), temperature.abs() + tint.abs());
            if key.0 < best.0 || (key.0 == best.0 && key.1 < best.1) {
                best = (key.0, key.1, (temperature, tint));
            }
        }
    }
    Some(best.2)
}
