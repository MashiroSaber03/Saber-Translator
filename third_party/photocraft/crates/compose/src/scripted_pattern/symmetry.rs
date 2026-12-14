//! Symmetry Fill (#17433): the pattern tile repeated by one of 33 symmetry types about a centre point (the selection's
//! centre, the canvas centre without one).
//!
//! The tile (the *motif*) sits with its centre moved from the symmetry centre by the two translations, in percent of
//! the scaled tile's width and height; every element of the chosen symmetry places one copy of it. The finite types
//! (1-3) place a few copies, the friezes (10-16) repeat them along a horizontal band through the centre, the 17
//! wallpaper groups (17-33) over a lattice whose rotation centre is the symmetry centre, and the dilations (6-9) scale
//! the copies about the centre. Only types 1 and 33 are measured in the reference application; the others follow the
//! textbook definition of their group:
//!
//! - 4 and 5 repeat along the vertical line of type 1's mirror (5 mirrored about it at every half step);
//! - 6 scales by 1.5 per step, 7 by 1.2 with a 30° turn for twelve steps, 8 by 1.4 with a quarter turn back for eight
//!   steps, 9 by 1.1 with a 20° turn in both directions until the copies are too small or too large to show.
//!
//! The lattice size is 1.5 times the motif's distance from the centre and at least the tile's diagonal, which spaces
//! the 6-fold centres of the default P6M about as far apart as measured (57 px for a 40 x 30 tile at 75 %, 75 %).

use photocraft_geom::Rect;

use super::{Jitter, MAX_LAYERS};
use crate::pattern::Tile;

/// The symmetry types in the Symmetry type list's order; the `symmetryType` value is the 1-based position.
pub const SYMMETRY_TYPES: [&str; 33] = [
    "1: line reflection",
    "2: point reflection",
    "3: rotation symmetry with 4 elements around the center",
    "4: translation symmetry",
    "5: glide reflection",
    "6: dilatation symmetry",
    "7: dilative rotation symmetry",
    "8: a different dilative rotation symmetry",
    "9: infinite dilative rotation symmetry",
    "10: translation frieze",
    "11: glide reflection frieze",
    "12: translation line reflection frieze",
    "13: translation mirror reflection frieze",
    "14: translation point reflection frieze",
    "15: translation double reflection frieze",
    "16: glide reflection rotation frieze",
    "17: wallpaperP1 symmetry",
    "18: wallpaperP2 symmetry",
    "19: wallpaperPM symmetry",
    "20: wallpaperPG symmetry",
    "21: wallpaperPMM symmetry",
    "22: wallpaperCM symmetry",
    "23: wallpaperPMG symmetry",
    "24: wallpaperPGG symmetry",
    "25: wallpaperCMM symmetry",
    "26: wallpaperP4 symmetry",
    "27: wallpaperP4M symmetry",
    "28: wallpaperP4G symmetry",
    "29: wallpaperP3 symmetry",
    "30: wallpaperP3M1 symmetry",
    "31: wallpaperP31M symmetry",
    "32: wallpaperP6 symmetry",
    "33: wallpaperP6M symmetry",
];

/// The factory symmetry type: P6M.
pub const DEFAULT_TYPE: usize = 33;

/// Most copies the dilations place: bounds the work for a tiny tile on a large area.
const MAX_DILATION_STEPS: i64 = 256;

/// Symmetry Fill's values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetryFill {
    /// 1..=33, the position in [`SYMMETRY_TYPES`]; out of range takes the nearest, non-finite the default.
    pub kind: f64,
    /// Tile size as a fraction (0.25..1.25).
    pub scale: f64,
    /// The motif's shift from the centre, right and down, in percent of the scaled tile's width and height.
    pub shift: (f64, f64),
    /// The point the symmetry turns about, in document pixels.
    pub centre: (f64, f64),
    /// The region the layout is made for (the canvas): the copies are the same for every painted area within it.
    pub bounds: Rect,
    pub jitter: Jitter,
}

/// An affine map of the plane relative to the symmetry centre: `p ↦ m·p + t`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Map {
    m: [f64; 4],
    t: (f64, f64),
}

impl Map {
    const IDENTITY: Map = Map { m: [1.0, 0.0, 0.0, 1.0], t: (0.0, 0.0) };

    /// A turn by `deg` about the centre.
    fn turn(deg: f64) -> Map {
        let (s, c) = deg.to_radians().sin_cos();
        Map { m: [c, -s, s, c], t: (0.0, 0.0) }
    }

    /// The mirror image across the line through the centre at `deg` from the x axis (0: horizontal, 90: vertical).
    fn mirror(deg: f64) -> Map {
        let (s, c) = (2.0 * deg).to_radians().sin_cos();
        Map { m: [c, s, s, -c], t: (0.0, 0.0) }
    }

    fn shifted(self, dx: f64, dy: f64) -> Map {
        Map { t: (self.t.0 + dx, self.t.1 + dy), ..self }
    }

    fn scaled(self, k: f64) -> Map {
        Map { m: self.m.map(|v| v * k), t: (self.t.0 * k, self.t.1 * k) }
    }

    fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (self.m[0] * x + self.m[1] * y + self.t.0, self.m[2] * x + self.m[3] * y + self.t.1)
    }

    /// How much the map enlarges lengths.
    fn stretch(&self) -> f64 {
        (self.m[0] * self.m[3] - self.m[1] * self.m[2]).abs().sqrt()
    }

    fn inverse(&self) -> Option<Map> {
        let det = self.m[0] * self.m[3] - self.m[1] * self.m[2];
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let m = [self.m[3] / det, -self.m[1] / det, -self.m[2] / det, self.m[0] / det];
        let t = (-(m[0] * self.t.0 + m[1] * self.t.1), -(m[2] * self.t.0 + m[3] * self.t.1));
        Some(Map { m, t })
    }
}

/// Where the copies go.
enum Layout {
    /// A fixed list of copies, the last on top, each with its own number for the per-copy randomness.
    Copies(Vec<(i64, Map)>),
    /// The copies `reps` repeated over the lattice of `e1` and `e2` (a band along `e1` without `e2`).
    Lattice { e1: (f64, f64), e2: Option<(f64, f64)>, reps: Vec<Map> },
}

/// The copies `maps` numbered in order.
fn numbered(maps: Vec<Map>) -> Layout {
    Layout::Copies((0..).zip(maps).collect())
}

fn turns(n: u32) -> Vec<Map> {
    (0..n).map(|i| Map::turn(f64::from(i) * 360.0 / f64::from(n))).collect()
}

fn mirrors(degrees: &[f64]) -> Vec<Map> {
    degrees.iter().map(|d| Map::mirror(*d)).collect()
}

/// Copies scaled by `k` and turned by `deg` per step about the centre, for the steps `steps`, the largest first; each
/// copy is numbered by its step.
fn dilations(k: f64, deg: f64, steps: std::ops::RangeInclusive<i64>) -> Layout {
    let (lo, hi) = (*steps.start(), *steps.end());
    let lo = lo.max(hi - MAX_DILATION_STEPS + 1);
    Layout::Copies((lo..=hi).rev().map(|n| (n, Map::turn(n as f64 * deg).scaled(k.powf(n as f64)))).collect())
}

/// The layout of `kind` for lattice size `a`; `steps(k)` is the range of dilation steps that can show for ratio `k`.
fn layout(kind: usize, a: f64, steps: impl Fn(f64) -> std::ops::RangeInclusive<i64>) -> Layout {
    let half = a / 2.0;
    let (mx, my, r180) = (Map::mirror(90.0), Map::mirror(0.0), Map::turn(180.0));
    let id = Map::IDENTITY;
    let band = |reps: Vec<Map>| Layout::Lattice { e1: (a, 0.0), e2: None, reps };
    let grid = |e2: (f64, f64), reps: Vec<Map>| Layout::Lattice { e1: (a, 0.0), e2: Some(e2), reps };
    let (oblique, square, centred, hex) = ((0.25 * a, a), (0.0, a), (half, 0.75 * a), (half, a * 3f64.sqrt() / 2.0));
    match kind {
        1 => numbered(vec![id, mx]),
        2 => numbered(vec![id, r180]),
        3 => numbered(turns(4)),
        4 => Layout::Lattice { e1: (0.0, a), e2: None, reps: vec![id] },
        5 => Layout::Lattice { e1: (0.0, a), e2: None, reps: vec![id, mx.shifted(0.0, half)] },
        6 => dilations(1.5, 0.0, steps(1.5)),
        7 => dilations(1.2, 30.0, 0..=11),
        8 => dilations(1.4, -90.0, 0..=7),
        9 => dilations(1.1, 20.0, steps(1.1)),
        10 => band(vec![id]),
        11 => band(vec![id, my.shifted(half, 0.0)]),
        12 => band(vec![id, mx]),
        13 => band(vec![id, my]),
        14 => band(vec![id, r180]),
        15 => band(vec![id, mx, my, r180]),
        16 => band(vec![id, mx, my.shifted(half, 0.0), r180.shifted(half, 0.0)]),
        17 => grid(oblique, vec![id]),
        18 => grid(oblique, vec![id, r180]),
        19 => grid(square, vec![id, mx]),
        20 => grid(square, vec![id, mx.shifted(0.0, half)]),
        21 => grid(square, vec![id, mx, my, r180]),
        22 => grid(centred, vec![id, mx]),
        23 => grid(square, vec![id, r180, mx.shifted(half, 0.0), my.shifted(half, 0.0)]),
        24 => grid(square, vec![id, r180, mx.shifted(half, half), my.shifted(half, half)]),
        25 => grid(centred, vec![id, mx, my, r180]),
        26 => grid(square, turns(4)),
        27 => grid(square, [turns(4), mirrors(&[0.0, 45.0, 90.0, 135.0])].concat()),
        28 => grid(square, [turns(4), mirrors(&[0.0, 45.0, 90.0, 135.0]).into_iter().map(|m| m.shifted(half, half)).collect()].concat()),
        29 => grid(hex, turns(3)),
        30 => grid(hex, [turns(3), mirrors(&[90.0, 30.0, 150.0])].concat()),
        31 => grid(hex, [turns(3), mirrors(&[0.0, 60.0, 120.0])].concat()),
        32 => grid(hex, turns(6)),
        _ => grid(hex, [turns(6), mirrors(&[0.0, 30.0, 60.0, 90.0, 120.0, 150.0])].concat()),
    }
}

/// One copy that may cover a pixel: its place in the drawing order (higher on top), its number for the per-copy
/// randomness, the map from the pixel back to the motif, and how much it enlarges the motif.
#[derive(Clone, Copy)]
struct Candidate {
    order: (i64, i64, usize),
    id: (i64, i64),
    back: Map,
    stretch: f64,
}

impl SymmetryFill {
    /// The type, 1..=33.
    pub fn kind(&self) -> usize {
        if self.kind.is_finite() { self.kind.round().clamp(1.0, SYMMETRY_TYPES.len() as f64) as usize } else { DEFAULT_TYPE }
    }

    /// The copies of a `width` x `height` pattern laid out over `rect` (row-major straight RGBA, transparent where no
    /// copy lies).
    pub fn render(&self, tile: &Tile, width: u32, height: u32, rect: Rect) -> Vec<[f32; 4]> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        let scale = if self.scale.is_finite() && self.scale > 0.0 { self.scale.max(0.01) } else { 1.0 };
        let (w, h) = (f64::from(width), f64::from(height));
        let centre = if self.centre.0.is_finite() && self.centre.1.is_finite() { self.centre } else { (0.0, 0.0) };
        if len == 0 || width == 0 || height == 0 {
            return out;
        }
        let (hw, hh) = (w * scale / 2.0, h * scale / 2.0);
        let pct = |v: f64| if v.is_finite() { v / 100.0 } else { 0.0 };
        let shift = (pct(self.shift.0) * 2.0 * hw, pct(self.shift.1) * 2.0 * hh);
        // The motif's top-left corner on a whole pixel, so the mirrored and quarter-turned copies land on whole pixels
        // too and show the tile's pixels unblended (the measured line reflection: y 207-237 for a corner at 207.5).
        let corner = ((centre.0 + shift.0 - hw + 1e-9).floor() - centre.0, (centre.1 + shift.1 - hh + 1e-9).floor() - centre.1);
        let motif = (corner.0 + hw, corner.1 + hh);
        let radius = hw.hypot(hh);
        let a = (1.5 * shift.0.hypot(shift.1)).max(2.0 * radius).max(1.0);
        // How far the region the layout is made for (and the area) reaches from the centre: the dilations stop once a
        // copy is four times that size, whatever part of it is painted.
        let region = rect.union(&self.bounds);
        let reach = [(region.x0, region.y0), (region.x1, region.y0), (region.x0, region.y1), (region.x1, region.y1)]
            .iter()
            .map(|&(x, y)| (f64::from(x) - centre.0).hypot(f64::from(y) - centre.1))
            .fold(0.0, f64::max);
        let small = w.min(h) * scale;
        let large = w.max(h) * scale;
        let steps = |k: f64| {
            let lo = ((0.5 / large).ln() / k.ln()).floor() as i64;
            let hi = ((4.0 * (reach + 1.0) / small).ln() / k.ln()).ceil().max(0.0) as i64;
            lo.min(hi)..=hi
        };
        let layout = layout(self.kind(), a, steps);
        // The fixed copies with their inverse, centre and reach; the lattice representatives with their inverse.
        let fixed: Vec<(i64, Map, (f64, f64), f64)> = match &layout {
            Layout::Copies(maps) => maps.iter().filter_map(|(n, m)| Some((*n, m.inverse()?, m.apply(motif), radius * m.stretch()))).collect(),
            Layout::Lattice { .. } => Vec::new(),
        };
        let reps: Vec<(Map, (f64, f64))> = match &layout {
            Layout::Lattice { reps, .. } => reps.iter().filter_map(|m| Some((m.inverse()?, m.apply(motif)))).collect(),
            Layout::Copies(_) => Vec::new(),
        };
        let mut found: Vec<Candidate> = Vec::new();
        let mut i = 0;
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let p = (f64::from(x) + 0.5 - centre.0, f64::from(y) + 0.5 - centre.1);
                found.clear();
                match &layout {
                    Layout::Copies(_) => {
                        for (k, (n, back, c, r)) in fixed.iter().enumerate() {
                            if (p.0 - c.0).powi(2) + (p.1 - c.1).powi(2) <= r * r {
                                found.push(Candidate { order: (0, 0, k), id: (0, *n), back: *back, stretch: 1.0 / back.stretch() });
                            }
                        }
                    }
                    Layout::Lattice { e1, e2, .. } => {
                        for (k, (back, c)) in reps.iter().enumerate() {
                            lattice_points(*e1, *e2, (p.0 - c.0, p.1 - c.1), radius, |row, col, off| {
                                if found.len() < MAX_LAYERS {
                                    // Back from the shifted copy: first undo the lattice step, then the representative.
                                    let back = Map { t: back.apply((-off.0, -off.1)), ..*back };
                                    let id = (row, col.wrapping_mul(64).wrapping_add(k as i64));
                                    found.push(Candidate { order: (row, col, k), id, back, stretch: 1.0 });
                                }
                            });
                        }
                    }
                }
                found.sort_unstable_by_key(|c| std::cmp::Reverse(c.order));
                out[i] = self.composite(tile, &found, p, corner, scale, (w, h));
                i += 1;
            }
        }
        out
    }

    /// The copies `found` (topmost first) over the pixel at `p` (relative to the centre), front to back.
    fn composite(&self, tile: &Tile, found: &[Candidate], p: (f64, f64), corner: (f64, f64), scale: f64, (w, h): (f64, f64)) -> [f32; 4] {
        let mut acc = [0.0f32; 4];
        for c in found {
            if acc[3] >= 1.0 {
                break;
            }
            let to_tile = |q: (f64, f64)| ((q.0 - corner.0) / scale, (q.1 - corner.1) / scale);
            let (u, v) = to_tile(c.back.apply(p));
            if !(0.0..w).contains(&u) || !(0.0..h).contains(&v) {
                continue;
            }
            // A copy drawn smaller than the tile averages the tile pixels under the document pixel.
            let taps = if c.stretch * scale < 1.0 { (1.0 / (c.stretch * scale)).ceil().min(4.0) as usize } else { 1 };
            let mut q = [0.0f32; 4];
            for j in 0..taps {
                for t in 0..taps {
                    let off = |n: usize| (n as f64 + 0.5) / taps as f64 - 0.5;
                    let (u, v) = to_tile(c.back.apply((p.0 + off(t), p.1 + off(j))));
                    // Clamped inside the tile: the copies are separate tiles, so no edge blends with the opposite one.
                    let s = tile.sample(u.clamp(0.5, w - 0.5), v.clamp(0.5, h - 0.5));
                    for ch in 0..3 {
                        q[ch] += s[ch] * s[3];
                    }
                    q[3] += s[3];
                }
            }
            if q[3] <= 0.0 {
                continue;
            }
            let mut q = [q[0] / q[3], q[1] / q[3], q[2] / q[3], q[3] / (taps * taps) as f32];
            let d = self.jitter.offsets(c.id.0, c.id.1);
            // Without a drift a copy keeps its exact colour, also a float one past 1.
            for ch in 0..3 {
                if d[ch] != 0.0 {
                    q[ch] = (q[ch] + d[ch]).clamp(0.0, 1.0);
                }
            }
            let k = q[3] * (1.0 - acc[3]);
            for ch in 0..3 {
                acc[ch] += q[ch] * k;
            }
            acc[3] += k;
        }
        if acc[3] > 0.0 { [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3], acc[3].min(1.0)] } else { [0.0; 4] }
    }
}

/// Calls `hit(row, col, point)` for each point `row·e2 + col·e1` of the lattice (the band when `e2` is `None`) within
/// `radius` of `d`.
fn lattice_points(e1: (f64, f64), e2: Option<(f64, f64)>, d: (f64, f64), radius: f64, mut hit: impl FnMut(i64, i64, (f64, f64))) {
    let near = |q: (f64, f64)| (d.0 - q.0).powi(2) + (d.1 - q.1).powi(2) <= radius * radius;
    let Some(e2) = e2 else {
        let len2 = e1.0 * e1.0 + e1.1 * e1.1;
        let along = (d.0 * e1.0 + d.1 * e1.1) / len2;
        let span = radius / len2.sqrt();
        for col in (along - span).ceil() as i64..=(along + span).floor() as i64 {
            let q = (col as f64 * e1.0, col as f64 * e1.1);
            if near(q) {
                hit(0, col, q);
            }
        }
        return;
    };
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    // The rows of the inverse basis: d's lattice coordinates, and how far `radius` reaches in each.
    let inv = [e2.1 / det, -e2.0 / det, -e1.1 / det, e1.0 / det];
    let (fc, fr) = (inv[0] * d.0 + inv[1] * d.1, inv[2] * d.0 + inv[3] * d.1);
    let (sc, sr) = (radius * inv[0].hypot(inv[1]), radius * inv[2].hypot(inv[3]));
    for row in (fr - sr).ceil() as i64..=(fr + sr).floor() as i64 {
        for col in (fc - sc).ceil() as i64..=(fc + sc).floor() as i64 {
            let q = (col as f64 * e1.0 + row as f64 * e2.0, col as f64 * e1.1 + row as f64 * e2.1);
            if near(q) {
                hit(row, col, q);
            }
        }
    }
}
