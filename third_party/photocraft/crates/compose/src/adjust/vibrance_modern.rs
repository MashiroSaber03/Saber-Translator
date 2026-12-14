//! The current Vibrance and Saturation method of the Vibrance adjustment (Use Legacy off, #18837).
//!
//! The reference application's Color and vibrance layer has two methods: Use Legacy on is the older
//! one (the same maths as Image › Adjustments › Vibrance, [`super::vibrance_px`]); Use Legacy off,
//! the default for a new layer, is a newer method that no closed form we fitted reproduces within a
//! few levels (it greys with blue weighted, clips at the gamut edge and shifts hues there). So, as for
//! Temperature and Tint ([`super::temperature_tint`]), the sliders apply its measured response.
//! `vibrance_modern.bin` holds, for Vibrance alone and Saturation alone at each [`POSITIVE`] and
//! [`NEGATIVE`] value, the 8-bit output over the 33-level input grid of Temperature and Tint, measured on 8-bit sRGB
//! documents with Temperature and Tint at 0; `scripts/pack_vibrance_modern.py` writes it and
//! describes the layout. A slider between two measured values blends their outputs (from the
//! unchanged colour below the first). Between the grid's levels the table is interpolated, so colours
//! at the gamut edge, where positive values clip channels sharply, can land some levels off.
//!
//! Only what was measured takes this path ([`applies`]): one of the two sliders at a time, in an 8-bit
//! RGB document. Vibrance and Saturation together, 16 and 32 bits and the other colour modes keep the
//! older maths. Temperature and Tint run first, then the slider, all baked into one
//! [`super::temperature_tint::TABLE_SIZE`]-level table ([`rows`]) that the CPU samples with
//! [`super::temperature_tint::sample`] and the GPU's Vibrance kernel as its Temperature and Tint table.

use std::hash::{Hash, Hasher};
use std::io::Read;
use std::sync::OnceLock;

use photocraft_color::{ColorMode, SampleType};

use super::lut3d_sample;
use super::temperature_tint::{TABLE_ROWS, TABLE_SIZE, on_grid};
use crate::lut_rows::{ROW_LEN, Rows};

/// The measured responses (see the module docs).
const PACKED: &[u8] = include_bytes!("vibrance_modern.bin");

/// Positive slider values with a measured response (denser: the response changes faster there).
pub const POSITIVE: [u8; 17] = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100];

/// Negative slider values (as magnitudes) with a measured response.
pub const NEGATIVE: [u8; 8] = [1, 3, 10, 25, 50, 75, 90, 100];

/// The measured slider values of each run in file order: Vibrance +, Vibrance −, Saturation +,
/// Saturation −.
const RUNS: [&[u8]; 4] = [&POSITIVE, &NEGATIVE, &POSITIVE, &NEGATIVE];

/// Values in one measured table: [`TABLE_SIZE`]³ RGB triplets.
const TABLE_LEN: usize = TABLE_SIZE * TABLE_SIZE * TABLE_SIZE * 3;

/// Whether a Vibrance of `vibrance` and `saturation` with Use Legacy `use_legacy` renders with the
/// current method: Use Legacy off, exactly one of the two sliders non-zero, in an 8-bit RGB document
/// (`depth` `None` reads as 8-bit, as for a single colour). Everything else keeps the older maths.
pub fn applies(vibrance: f32, saturation: f32, use_legacy: bool, depth: Option<SampleType>, mode: ColorMode) -> bool {
    !use_legacy && ((vibrance != 0.0) != (saturation != 0.0)) && matches!(depth, None | Some(SampleType::U8)) && mode == ColorMode::Rgb
}

/// Every measured response, by run ([`RUNS`]) then slider value ascending, as .cube-ordered RGB in
/// 0..1; `None` if the embedded file doesn't decode.
fn responses() -> Option<&'static [Vec<Vec<f32>>; 4]> {
    static R: OnceLock<Option<[Vec<Vec<f32>>; 4]>> = OnceLock::new();
    R.get_or_init(decode).as_ref()
}

fn decode() -> Option<[Vec<Vec<f32>>; 4]> {
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(PACKED).read_to_end(&mut raw).ok()?;
    let count: usize = RUNS.iter().map(|r| r.len()).sum();
    if raw.len() != count * TABLE_LEN {
        return None;
    }
    let mut tables = raw.as_chunks::<TABLE_LEN>().0.iter();
    let mut out: [Vec<Vec<f32>>; 4] = Default::default();
    for (run, values) in out.iter_mut().zip(RUNS) {
        // Each table is stored as its change from the one before (the first: from the input grid),
        // each byte of that minus the previous triplet's along red; see the pack script.
        let mut bytes = identity();
        for _ in values.iter() {
            let table = tables.next()?;
            for (line, diff) in bytes.as_chunks_mut::<{ TABLE_SIZE * 3 }>().0.iter_mut().zip(table.as_chunks::<{ TABLE_SIZE * 3 }>().0) {
                let mut prev = [0u8; 3];
                for (px, d) in line.as_chunks_mut::<3>().0.iter_mut().zip(diff.as_chunks::<3>().0) {
                    for k in 0..3 {
                        prev[k] = prev[k].wrapping_add(d[k]);
                        px[k] = px[k].wrapping_add(prev[k]);
                    }
                }
            }
            run.push(bytes.iter().map(|&b| f32::from(b) / 255.0).collect());
        }
    }
    Some(out)
}

/// The 8-bit input grid in .cube order: levels 0, 8, ..., 248, 255.
fn identity() -> Vec<u8> {
    let n = TABLE_SIZE;
    let level = |i: usize| (i * (256 / (n - 1))).min(255) as u8;
    let mut v = Vec::with_capacity(TABLE_LEN);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                v.extend_from_slice(&[level(r), level(g), level(b)]);
            }
        }
    }
    v
}

/// `c` through one slider (`axis` 0 Vibrance, 1 Saturation) at `value` (−100..=100).
fn stage(tables: &[Vec<Vec<f32>>; 4], axis: usize, value: f32, c: [f32; 3]) -> [f32; 3] {
    let m = value.abs().min(100.0);
    if m.is_nan() || m == 0.0 {
        return c;
    }
    let run = axis * 2 + usize::from(value < 0.0);
    let (values, tables) = (RUNS[run], &tables[run]);
    let at = c.map(|v| on_grid(v, TABLE_SIZE));
    let response = |i: usize| match tables.get(i) {
        Some(t) => lut3d_sample(t, TABLE_SIZE, at, true),
        None => c,
    };
    let hi = values.iter().position(|&a| f32::from(a) >= m).unwrap_or(values.len() - 1);
    let (lo_value, lower) = match hi.checked_sub(1) {
        Some(lo) => (f32::from(values[lo]), response(lo)),
        None => (0.0, c),
    };
    let upper = response(hi);
    let w = (m - lo_value) / (f32::from(values[hi]) - lo_value);
    std::array::from_fn(|k| lower[k] + (upper[k] - lower[k]) * w)
}

/// An encoded colour (0..1) through the current method's Vibrance `vibrance` and Saturation
/// `saturation` (one of them 0), without Temperature and Tint; unchanged if the responses don't
/// decode. For callers that run one colour, like the White balance eyedropper.
pub fn apply(c: [f32; 3], vibrance: f32, saturation: f32) -> [f32; 3] {
    let Some(tables) = responses() else { return c };
    stage(tables, 1, saturation, stage(tables, 0, vibrance, c))
}

/// The table of Temperature `temperature` and Tint `tint` then Vibrance `vibrance` or Saturation
/// `saturation` (each −100..=100) over the [`TABLE_SIZE`]-level grid, built without the cache.
fn build(temperature: f32, tint: f32, vibrance: f32, saturation: f32) -> Option<Rows> {
    let tables = responses()?;
    let n = TABLE_SIZE;
    let level = |i: usize| (i * (256 / (n - 1))).min(255) as f32 / 255.0;
    let mut rows = vec![[0.0f32; ROW_LEN]; TABLE_ROWS];
    let flat = rows.as_flattened_mut();
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let c = super::temperature_tint::through(temperature, tint, [level(r), level(g), level(b)]);
                let c = stage(tables, 1, saturation, stage(tables, 0, vibrance, c));
                let i = ((b * n + g) * n + r) * 3;
                flat[i..i + 3].copy_from_slice(&c);
            }
        }
    }
    Some(rows)
}

/// The table of Temperature `temperature`, Tint `tint`, then Vibrance `vibrance` or Saturation
/// `saturation` with the current method, as LUT rows from the shared cache; `None` if the measured
/// responses don't decode.
pub fn rows(temperature: f32, tint: f32, vibrance: f32, saturation: f32) -> Option<Rows> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ("vibrance current method", temperature.to_bits(), tint.to_bits(), vibrance.to_bits(), saturation.to_bits()).hash(&mut h);
    let rows = crate::lut_rows::cached(h.finish(), || build(temperature, tint, vibrance, saturation).unwrap_or_default());
    (rows.len() == TABLE_ROWS).then_some(rows)
}
