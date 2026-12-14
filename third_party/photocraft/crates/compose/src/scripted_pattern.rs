//! Scripted patterns: Edit › Fill › Pattern with Script on lays the chosen pattern out as separate tiles instead of a
//! plain repeat. Every script paints: Brick Fill, Cross Weave, Place Along Path, Random Fill, Spiral and Symmetry Fill
//! ([`symmetry`]); each has its own [`controls`] and layout in [`render`].
//!
//! Every script shares the per-tile Color and Brightness randomness ([`Jitter`]): at 0 a tile keeps the pattern's
//! exact colours, above 0 each placed tile drifts by its own random amount. Areas no tile covers stay transparent.

use std::f64::consts::{PI, TAU};

use photocraft_doc::Path;
use photocraft_geom::Rect;
pub use photocraft_vector::flatten::Polyline;
use photocraft_vector::flatten::flatten_path;

use crate::pattern::{Placement, Tile};

pub mod symmetry;

pub use symmetry::{SYMMETRY_TYPES, SymmetryFill};

/// The scripts in the Script list's order: (parameter value, name). The name is also the script dialog's title.
pub const SCRIPTS: [(&str, &str); 6] = [
    ("brickFill", "Brick Fill"),
    ("crossWeave", "Cross Weave"),
    ("placeAlongPath", "Place Along Path"),
    ("randomFill", "Random Fill"),
    ("spiral", "Spiral"),
    ("symmetryFill", "Symmetry Fill"),
];

/// The scripts that paint today; the rest are listed but answer "not supported yet".
pub const SUPPORTED: [&str; 6] = ["brickFill", "crossWeave", "placeAlongPath", "randomFill", "spiral", "symmetryFill"];

/// Whether `script` keeps its tiles near the selected path when there is one.
pub fn uses_path(script: &str) -> bool {
    matches!(script, "placeAlongPath" | "randomFill")
}

/// Whether `script` lays its tiles along the selected path only, and so needs one.
pub fn needs_path(script: &str) -> bool {
    script == "placeAlongPath"
}

/// The parameter value of a script name, matched without regard to case.
pub fn script_key(name: &str) -> Option<&'static str> {
    SCRIPTS.iter().map(|(k, _)| *k).find(|k| k.eq_ignore_ascii_case(name))
}

/// One value of a script dialog: its parameter key, factory value and range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Control {
    pub key: &'static str,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    /// The most digits shown after the decimal mark.
    pub decimals: u32,
    /// A check box: on is 1, off 0.
    pub toggle: bool,
}

impl Control {
    const fn new(key: &'static str, default: f64, min: f64, max: f64, decimals: u32) -> Control {
        Control { key, default, min, max, decimals, toggle: false }
    }

    /// A check box, ticked by default when `on`.
    const fn check(key: &'static str, on: bool) -> Control {
        Control { key, default: if on { 1.0 } else { 0.0 }, min: 0.0, max: 1.0, decimals: 0, toggle: true }
    }

    /// `v` inside the range; a non-finite value takes the factory value.
    pub fn clamp(&self, v: f64) -> f64 {
        if v.is_finite() { v.clamp(self.min, self.max) } else { self.default }
    }
}

/// The Spacing range for a `width` x `height` pattern tile, in pixels: up to three tile widths apart, and overlapping
/// by up to the shorter side less 2 px (the measured -28 to 120 for a 40 x 30 tile). It does not change with the scale.
pub fn spacing_range(width: u32, height: u32) -> (f64, f64) {
    let min = -f64::from(width.min(height).saturating_sub(2));
    (min, 3.0 * f64::from(width))
}

/// The Ring spacing and Pattern spacing range of Spiral for a `width` x `height` tile, in pixels: the same overlap as
/// [`spacing_range`], and up to two and a half tile widths apart (the measured -28 to 100 for a 40 x 30 tile).
pub fn spiral_spacing_range(width: u32, height: u32) -> (f64, f64) {
    (spacing_range(width, height).0, 2.5 * f64::from(width))
}

/// The values of `script` in its dialog's order, for a `width` x `height` pattern; `None` for an unknown script or one
/// that does not paint yet.
pub fn controls(script: &str, width: u32, height: u32) -> Option<Vec<Control>> {
    match script {
        "brickFill" => {
            let (lo, hi) = spacing_range(width, height);
            Some(vec![
                Control::new("patternScale", 1.0, 0.1, 1.25, 2),
                Control::new("spacing", 0.0, lo, hi, 0),
                Control::new("offsetBetweenRows", 50.0, -100.0, 100.0, 0),
                Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
                Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
                Control::new("patternRotateAngle", 0.0, -180.0, 180.0, 0),
            ])
        }
        "crossWeave" => {
            let (lo, hi) = spacing_range(width, height);
            Some(vec![
                Control::new("patternScale", 1.0, 0.1, 1.25, 2),
                Control::new("spacing", 0.0, lo, hi, 0),
                Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
                Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
            ])
        }
        "randomFill" => Some(vec![
            Control::new("density", 2.0, 0.1, 10.0, 1),
            Control::new("minimumScaleFactor", 0.5, 0.1, 3.0, 2),
            Control::new("maximumScaleFactor", 1.0, 0.1, 3.0, 2),
            Control::new("maxDistanceFromPath", 20.0, 0.0, 250.0, 0),
            Control::check("rotatePattern", true),
            Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
            Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
        ]),
        "spiral" => {
            let (lo, hi) = spiral_spacing_range(width, height);
            Some(vec![
                Control::new("patternScale", 1.0, 0.1, 1.25, 2),
                Control::new("ringSpacing", 0.0, lo, hi, 0),
                Control::new("patternSpacing", 0.0, lo, hi, 0),
                Control::check("keepUpright", false),
                Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
                Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
            ])
        }
        "placeAlongPath" => Some(vec![
            Control::new("patternScale", 1.0, 0.1, 1.25, 2),
            Control::new("spacing", 0.0, -50.0, 150.0, 0),
            Control::check("adjustSpacingToFit", false),
            Control::new("angleFromPath", 0.0, -90.0, 90.0, 0),
            Control::new("distanceFromPath", 0.0, 0.0, 200.0, 0),
            Control::check("alternatePatterns", true),
            Control::new("scaleProgression", 100.0, 90.0, 110.0, 0),
            Control::check("skipSymbolRotation", false),
            Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
            Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
        ]),
        "symmetryFill" => Some(vec![
            Control::new("symmetryType", symmetry::DEFAULT_TYPE as f64, 1.0, SYMMETRY_TYPES.len() as f64, 0),
            Control::new("patternScale", 1.0, 0.25, 1.25, 2),
            Control::new("translationAlongWidth", 75.0, -100.0, 100.0, 0),
            Control::new("translationAlongHeight", 75.0, -100.0, 100.0, 0),
            Control::new("colorRandomness", 0.05, 0.0, 1.0, 2),
            Control::new("brightnessRandomness", 0.1, 0.0, 1.0, 2),
        ]),
        _ => None,
    }
}

/// The value that greys `key` while it is ticked, in a script's dialog: Adjust spacing to fit sets the spacing itself and
/// Skip symbol rotation keeps tiles upright, so neither Spacing nor Angle from path applies.
pub fn greyed_by(script: &str, key: &str) -> Option<&'static str> {
    match (script, key) {
        ("placeAlongPath", "spacing") => Some("adjustSpacingToFit"),
        ("placeAlongPath", "angleFromPath") => Some("skipSymbolRotation"),
        _ => None,
    }
}

/// Per-tile colour and brightness drift, both 0..1, repeatable for one `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jitter {
    pub color: f32,
    pub brightness: f32,
    pub seed: u64,
}

/// How far each channel moves at randomness 1: a quarter of the range, so the default 0.05 / 0.1 shift a channel by a
/// few levels (one measured tile: blue 245 instead of 255).
const JITTER_REACH: f32 = 0.25;

impl Jitter {
    /// The change added to each channel of tile `(row, col)`: its own colour offsets plus one shared brightness offset.
    fn offsets(&self, row: i64, col: i64) -> [f32; 3] {
        if self.color <= 0.0 && self.brightness <= 0.0 {
            return [0.0; 3];
        }
        let mut state = self.seed ^ (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (col as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let mut next = || {
            // splitmix64: a well-mixed value per call, in -1..1.
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let light = next() * self.brightness * JITTER_REACH;
        let mut out = [0.0; 3];
        for o in &mut out {
            *o = next() * self.color * JITTER_REACH + light;
        }
        out
    }
}

/// Brick Fill: rows of whole tiles from the canvas origin, every second row shifted by a share of the tile width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickFill {
    /// Tile size as a fraction (0.1..1.25).
    pub scale: f64,
    /// Pixels between neighbouring tiles, across and down; negative overlaps them.
    pub spacing: f64,
    /// Shift of every second row to the left, in percent of the tile width (negative shifts right).
    pub offset: f64,
    /// Rotation of each tile about its centre, degrees counter-clockwise.
    pub angle: f64,
    pub jitter: Jitter,
}

/// Most tiles composited into one pixel, front to back: bounds the work of extreme overlaps. Only a pixel whose
/// frontmost tiles all let some of it through ever reaches it; an opaque tile ends the pixel at once. A tile that is
/// transparent at the pixel does not count, so it cannot use up the limit before the tiles that show there.
const MAX_LAYERS: usize = 1024;

/// Most tiles looked at for one pixel, transparent there or not: the work bound when many overlapping tiles are clear
/// at that pixel (a mostly transparent pattern at the largest overlap).
const MAX_VISITS: usize = 16 * MAX_LAYERS;

/// A repeatable value for tile `(row, col)` from `seed`, independent of the colour drift.
fn tile_bits(seed: u64, row: i64, col: i64) -> u64 {
    let mut z = (seed ^ 0xD6E8_FEB8_6659_FD93)
        .wrapping_add((row as u64).wrapping_mul(0xA076_1D64_78BD_642F))
        .wrapping_add((col as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Adds tile colour `q`, drifted by `d`, behind what `acc` already holds (front to back: what is in front covers it).
fn blend_behind(acc: &mut [f32; 4], mut q: [f32; 4], d: [f32; 3]) {
    // Without a drift a tile keeps its exact colour, also a float one past 1.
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

/// The straight colour of a front-to-back sum; transparent where no tile covered the pixel.
fn finish(acc: [f32; 4]) -> [f32; 4] {
    if acc[3] > 0.0 { [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3], acc[3].min(1.0)] } else { [0.0; 4] }
}

/// The x range where the convex polygon `corners` (in order) meets the line at height `y`, if it does.
fn span(corners: &[(f64, f64); 4], y: f64) -> Option<(f64, f64)> {
    let mut range: Option<(f64, f64)> = None;
    for i in 0..4 {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        if (a.1 - y) * (b.1 - y) > 0.0 {
            continue;
        }
        let x = if a.1 == b.1 { [a.0, b.0] } else { [a.0 + (b.0 - a.0) * (y - a.1) / (b.1 - a.1); 2] };
        for x in x {
            range = Some(range.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
        }
    }
    range
}

impl BrickFill {
    /// The tiles of a `width` x `height` pattern laid out over `rect` (row-major straight RGBA, transparent where no
    /// tile lies). Later tiles (down, then right) lie over earlier ones where they overlap.
    pub fn render(&self, tile: &Tile, width: u32, height: u32, rect: Rect) -> Vec<[f32; 4]> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        // At the f32 precision the placement maps with, so the tile bounds here are the ones it samples.
        let scale = if self.scale.is_finite() && self.scale > 0.0 { f64::from(self.scale as f32) } else { 1.0 };
        let (tw, th) = (f64::from(width) * scale, f64::from(height) * scale);
        if len == 0 || tw <= 0.0 || th <= 0.0 {
            return out;
        }
        let spacing = if self.spacing.is_finite() { self.spacing } else { 0.0 };
        // At least a pixel between tile origins, so every layout ends.
        let (pitch_x, pitch_y) = ((tw + spacing).max(1.0), (th + spacing).max(1.0));
        let shift = if self.offset.is_finite() { self.offset / 100.0 * tw } else { 0.0 };
        let angle = if self.angle.is_finite() { self.angle } else { 0.0 };
        let (c, s) = (angle.to_radians().cos(), angle.to_radians().sin());
        // The tile centres that put a pixel inside their tile form the turned tile rectangle around the pixel: its
        // corners, relative to the pixel, and how far it reaches down.
        let (a, b) = (tw / 2.0, th / 2.0);
        let corners = [(a, b), (a, -b), (-a, -b), (-a, b)].map(|(hx, hy)| (hx * c + hy * s, -hx * s + hy * c));
        let reach_y = s.abs() * a + c.abs() * b;
        let placement = |row: i64, col: i64| {
            let x0 = col as f64 * pitch_x - if row.rem_euclid(2) == 1 { shift } else { 0.0 };
            let y0 = row as f64 * pitch_y;
            let (cx, cy) = (x0 + tw / 2.0, y0 + th / 2.0);
            // The corner the tile's (0, 0) lands on once it is turned about its centre (y down, counter-clockwise).
            let (hx, hy) = (-tw / 2.0, -th / 2.0);
            let origin = (cx + hx * c + hy * s, cy - hx * s + hy * c);
            Placement::anchored(origin, true, (0.0, 0.0), scale as f32, angle as f32)
        };
        let mut i = 0;
        for y in rect.y0..rect.y1 {
            let py = f64::from(y) + 0.5;
            // Rows whose tiles can reach this line, the last drawn (topmost) first.
            let top_row = ((py + reach_y - th / 2.0) / pitch_y).floor() as i64;
            let low_row = ((py - reach_y - th / 2.0) / pitch_y).ceil() as i64;
            for x in rect.x0..rect.x1 {
                let px = f64::from(x) + 0.5;
                let mut acc = [0.0f32; 4];
                let (mut layers, mut visits) = (0, 0);
                'rows: for row in (low_row..=top_row).rev() {
                    // Only the tiles of this row whose centre lies in the turned rectangle around the pixel cover it.
                    let Some((lo, hi)) = span(&corners, row as f64 * pitch_y + th / 2.0 - py) else { continue };
                    let row_shift = if row.rem_euclid(2) == 1 { shift } else { 0.0 };
                    let right = ((px + hi + row_shift - tw / 2.0) / pitch_x).floor() as i64;
                    let left = ((px + lo + row_shift - tw / 2.0) / pitch_x).ceil() as i64;
                    for col in (left..=right).rev() {
                        if layers >= MAX_LAYERS || visits >= MAX_VISITS || acc[3] >= 1.0 {
                            break 'rows;
                        }
                        let place = placement(row, col);
                        let (u, v) = place.map(px, py);
                        if !(0.0..f64::from(width)).contains(&u) || !(0.0..f64::from(height)).contains(&v) {
                            continue;
                        }
                        visits += 1;
                        let q = tile.sample_area(&place, px, py);
                        if q[3] <= 0.0 {
                            continue;
                        }
                        layers += 1;
                        blend_behind(&mut acc, q, self.jitter.offsets(row, col));
                    }
                }
                out[i] = finish(acc);
                i += 1;
            }
        }
        out
    }
}

/// Cross Weave: a basket weave on a square grid of cells, each as wide as the mean of the tile's sides plus the spacing.
/// The cells alternate like a checkerboard between the tile lying flat and the tile turned a quarter (the origin cell),
/// every tile centred half its longer side right of and below its cell's corner, so a 40 x 30 tile leaves a 5 x 5 hole
/// at every 35 px grid point. Each tile is also turned half way or not at random (flat ones lie at 0° or 180°, upright
/// ones at 90° either way), as in the reference result with no colour randomness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossWeave {
    /// Tile size as a fraction (0.1..1.25).
    pub scale: f64,
    /// Pixels between neighbouring tiles; negative overlaps them.
    pub spacing: f64,
    pub jitter: Jitter,
}

impl CrossWeave {
    /// Whether cell `(row, col)` holds the tile turned a quarter.
    pub fn upright(row: i64, col: i64) -> bool {
        (row + col).rem_euclid(2) == 0
    }

    /// The tiles of a `width` x `height` pattern woven over `rect` (row-major straight RGBA, transparent in the holes).
    /// Later tiles (down, then right) lie over earlier ones where they overlap.
    pub fn render(&self, tile: &Tile, width: u32, height: u32, rect: Rect) -> Vec<[f32; 4]> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        // At the f32 precision the placement maps with, so the tile bounds here are the ones it samples.
        let scale = if self.scale.is_finite() && self.scale > 0.0 { f64::from(self.scale as f32) } else { 1.0 };
        let (tw, th) = (f64::from(width) * scale, f64::from(height) * scale);
        if len == 0 || tw <= 0.0 || th <= 0.0 {
            return out;
        }
        let spacing = if self.spacing.is_finite() { self.spacing } else { 0.0 };
        // At least a pixel between cells, so every layout ends.
        let pitch = ((tw + th) / 2.0 + spacing).max(1.0);
        // A tile's centre lies this far right of and below its cell's corner, and reaches at most this far from it.
        let reach = tw.max(th) / 2.0;
        let centre = |i: i64| i as f64 * pitch + reach;
        let placement = |row: i64, col: i64| {
            let quarter = if Self::upright(row, col) { 90.0 } else { 0.0 };
            let angle: f64 = quarter + if tile_bits(self.jitter.seed, row, col) & 1 == 1 { 180.0 } else { 0.0 };
            let (c, s) = (angle.to_radians().cos(), angle.to_radians().sin());
            // The corner the tile's (0, 0) lands on once it is turned about its centre (y down, counter-clockwise).
            let (hx, hy) = (-tw / 2.0, -th / 2.0);
            let origin = (centre(col) + hx * c + hy * s, centre(row) - hx * s + hy * c);
            Placement::anchored(origin, true, (0.0, 0.0), scale as f32, angle as f32)
        };
        let mut i = 0;
        for y in rect.y0..rect.y1 {
            let py = f64::from(y) + 0.5;
            // Rows and columns whose tiles can reach this pixel, the last drawn (topmost) first.
            let top_row = (py / pitch).floor() as i64;
            let low_row = ((py - 2.0 * reach) / pitch).ceil() as i64;
            for x in rect.x0..rect.x1 {
                let px = f64::from(x) + 0.5;
                let right = (px / pitch).floor() as i64;
                let left = ((px - 2.0 * reach) / pitch).ceil() as i64;
                let mut acc = [0.0f32; 4];
                let (mut layers, mut visits) = (0, 0);
                'rows: for row in (low_row..=top_row).rev() {
                    for col in (left..=right).rev() {
                        if layers >= MAX_LAYERS || visits >= MAX_VISITS || acc[3] >= 1.0 {
                            break 'rows;
                        }
                        // A flat tile reaches half its width across and half its height down; an upright one the other way.
                        let (ax, ay) = if Self::upright(row, col) { (th / 2.0, tw / 2.0) } else { (tw / 2.0, th / 2.0) };
                        if (px - centre(col)).abs() > ax || (py - centre(row)).abs() > ay {
                            continue;
                        }
                        let place = placement(row, col);
                        let (u, v) = place.map(px, py);
                        if !(0.0..f64::from(width)).contains(&u) || !(0.0..f64::from(height)).contains(&v) {
                            continue;
                        }
                        visits += 1;
                        let q = tile.sample_area(&place, px, py);
                        if q[3] <= 0.0 {
                            continue;
                        }
                        layers += 1;
                        blend_behind(&mut acc, q, self.jitter.offsets(row, col));
                    }
                }
                out[i] = finish(acc);
                i += 1;
            }
        }
        out
    }
}

/// Where a scripted pattern goes: the `rect` it paints, the document `canvas` (its bounds), the `centre` a symmetry
/// turns about and, for a script that [`uses_path`], the selected `path` when there is one.
#[derive(Clone, Copy, Debug)]
pub struct Area<'a> {
    pub rect: Rect,
    pub canvas: Rect,
    pub centre: (f64, f64),
    pub path: Option<&'a [Polyline]>,
}

/// Why a scripted pattern painted nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptError {
    /// The script does not paint yet.
    Unsupported,
    /// Place Along Path would lay more than [`MAX_PATH_TILES`] tiles within reach of the area.
    TooManyTiles,
}

/// The tiles of `script` laid out over `area` for the `size` (width, height) pattern `tile`: the script's values come
/// from `value` (by [`Control`] key) and the per-tile randomness from `seed`. An error for a script that does not paint
/// yet, or a layout past its limits.
pub fn render(script: &str, value: &dyn Fn(&str) -> f64, seed: u64, tile: &Tile, size: (u32, u32), area: Area) -> Result<Vec<[f32; 4]>, ScriptError> {
    let Area { rect, canvas, centre, path } = area;
    let jitter = Jitter { color: value("colorRandomness") as f32, brightness: value("brightnessRandomness") as f32, seed };
    let (width, height) = size;
    match script {
        "brickFill" => {
            let brick = BrickFill {
                scale: value("patternScale"),
                spacing: value("spacing"),
                offset: value("offsetBetweenRows"),
                angle: value("patternRotateAngle"),
                jitter,
            };
            Ok(brick.render(tile, width, height, rect))
        }
        "crossWeave" => Ok(CrossWeave { scale: value("patternScale"), spacing: value("spacing"), jitter }.render(tile, width, height, rect)),
        "randomFill" => {
            let random = RandomFill {
                density: value("density"),
                min_scale: value("minimumScaleFactor"),
                max_scale: value("maximumScaleFactor"),
                max_distance: value("maxDistanceFromPath"),
                rotate: value("rotatePattern") >= 0.5,
                jitter,
            };
            Ok(random.render(tile, size, rect, path))
        }
        "spiral" => {
            let spiral = Spiral {
                scale: value("patternScale"),
                ring_spacing: value("ringSpacing"),
                pattern_spacing: value("patternSpacing"),
                upright: value("keepUpright") >= 0.5,
                centre: ((f64::from(canvas.x0) + f64::from(canvas.x1)) / 2.0, (f64::from(canvas.y0) + f64::from(canvas.y1)) / 2.0),
                jitter,
            };
            Ok(spiral.render(tile, width, height, rect))
        }
        "placeAlongPath" => {
            let on = |k: &str| value(k) >= 0.5;
            let layout = PlaceAlongPath {
                scale: value("patternScale"),
                spacing: value("spacing"),
                fit: on("adjustSpacingToFit"),
                angle: value("angleFromPath"),
                distance: value("distanceFromPath"),
                alternate: on("alternatePatterns"),
                progression: value("scaleProgression"),
                upright: on("skipSymbolRotation"),
                jitter,
            };
            layout.render(tile, width, height, path.unwrap_or_default(), rect)
        }
        "symmetryFill" => {
            let fill = SymmetryFill {
                kind: value("symmetryType"),
                scale: value("patternScale"),
                shift: (value("translationAlongWidth"), value("translationAlongHeight")),
                centre,
                bounds: canvas,
                jitter,
            };
            Ok(fill.render(tile, width, height, rect))
        }
        _ => Err(ScriptError::Unsupported),
    }
}

/// The polylines of `path` that a script lays its tiles along, flattened finely enough for Place Along Path's tile
/// positions.
pub fn path_lines(path: &Path) -> Vec<Polyline> {
    flatten_path(path, 0.1)
}

/// The built-in curve the dialog previews a path script on: one wave across a `side` x `side` sample area.
pub fn sample_curve(side: u32) -> Vec<Polyline> {
    let side = f64::from(side);
    let pts: Vec<(f64, f64)> =
        (0..=32).map(|i| f64::from(i) / 32.0).map(|t| (side * (0.1 + 0.8 * t), side * (0.5 - 0.25 * (t * std::f64::consts::TAU).sin()))).collect();
    let knot = vec![false; pts.len()];
    vec![Polyline { pts, knot, closed: false }]
}

/// The share of the area the tiles add up to per unit of Density. With their overlaps, the factory Density of 2 leaves
/// about a quarter uncovered (the measured 73 % coverage).
const RANDOM_COVER: f64 = 0.655;

/// Most tiles one Random Fill places, so the work stays bounded for a tiny pattern on a large area.
const MAX_RANDOM_TILES: f64 = 200_000.0;

/// A small repeatable random source (splitmix64).
struct Rng(u64);

impl Rng {
    /// The next value in 0..1.
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Random Fill: tiles at random places, each with its own scale between the two scale factors and, with Rotate pattern
/// on, its own angle. Without a path they spread over the whole area; with one, their centres lie within Max distance
/// from path of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomFill {
    /// How thickly the tiles lie (0.1..10).
    pub density: f64,
    /// The two ends of the scale range, taken in either order.
    pub min_scale: f64,
    pub max_scale: f64,
    /// Pixels a tile centre may lie from the path.
    pub max_distance: f64,
    /// Each tile turned by a random angle; off keeps them upright.
    pub rotate: bool,
    pub jitter: Jitter,
}

/// One placed tile: its centre, scale and angle (degrees counter-clockwise).
struct Placed {
    centre: (f64, f64),
    scale: f64,
    angle: f64,
}

/// One straight piece of a path: its start, its end and its length.
type Segment = ((f64, f64), (f64, f64), f64);

/// The straight pieces of `lines` with their lengths, closed lines closing back to their start.
fn segments(lines: &[Polyline]) -> Vec<Segment> {
    let mut out = Vec::new();
    for line in lines {
        let closing = if line.closed { line.pts.last().zip(line.pts.first()).map(|(a, b)| (*a, *b)) } else { None };
        for (p, q) in line.pts.windows(2).map(|w| (w[0], w[1])).chain(closing) {
            let len = (q.0 - p.0).hypot(q.1 - p.1);
            if len.is_finite() && len > 0.0 {
                out.push((p, q, len));
            }
        }
    }
    out
}

/// The part of `piece` inside the box `(x0, y0, x1, y1)`, if it has a length there.
fn clip(piece: Segment, (x0, y0, x1, y1): (f64, f64, f64, f64)) -> Option<Segment> {
    let ((px, py), (qx, qy), _) = piece;
    let (dx, dy) = (qx - px, qy - py);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    if t0.is_nan() || t1.is_nan() || t0 >= t1 {
        return None;
    }
    // Kept inside the box: far from it the blend loses the box edge's digits.
    let at = |t: f64| {
        let (x, y) = if t <= 0.0 {
            (px, py)
        } else if t >= 1.0 {
            (qx, qy)
        } else {
            (px + dx * t, py + dy * t)
        };
        (x.clamp(x0, x1), y.clamp(y0, y1))
    };
    let (a, b) = (at(t0), at(t1));
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    (len.is_finite() && len > 0.0).then_some((a, b, len))
}

impl RandomFill {
    /// The tiles of the `size` (width, height) pattern `tile` scattered over `rect` (row-major straight RGBA,
    /// transparent where no tile lies), or near `path` when there is one (none for a path without length). Later tiles
    /// lie over earlier ones.
    pub fn render(&self, tile: &Tile, size: (u32, u32), rect: Rect, path: Option<&[Polyline]>) -> Vec<[f32; 4]> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        if len == 0 || size.0 == 0 || size.1 == 0 {
            return out;
        }
        for (i, t) in self.placements(size, rect, path).enumerate() {
            self.paint(tile, size, rect, (i, &t), &mut out);
        }
        out
    }

    /// Generate each tile in drawing order without retaining the full layout.
    fn placements(&self, size: (u32, u32), rect: Rect, path: Option<&[Polyline]>) -> impl Iterator<Item = Placed> + use<> {
        let finite = |v: f64, d: f64| if v.is_finite() { v } else { d };
        // At the f32 precision the placement maps with; anything below the 0.1 limit takes the limit.
        let scale = |v: f64, d: f64| f64::from(finite(v, d).max(0.1) as f32);
        let (a, b) = (scale(self.min_scale, 0.5), scale(self.max_scale, 1.0));
        let (lo, hi) = (a.min(b), a.max(b));
        let density = finite(self.density, 2.0).max(0.0);
        let distance = finite(self.max_distance, 20.0).max(0.0);
        let (w, h) = (f64::from(size.0), f64::from(size.1));
        // The mean tile area over the scale range.
        let mean_sq = if hi - lo > 1e-12 { (hi.powi(3) - lo.powi(3)) / (3.0 * (hi - lo)) } else { lo * lo };
        let mean_area = w * h * mean_sq;
        let mut rng = Rng(self.jitter.seed ^ 0xA076_1D64_78BD_642F);
        // Half the largest tile's diagonal: how far a tile reaches from its centre.
        let margin = 0.5 * w.hypot(h) * hi;
        // The path's pieces near enough the area for their tiles to reach it: the rest would only take tiles from it.
        let pad = distance + margin;
        let near = (f64::from(rect.x0) - pad, f64::from(rect.y0) - pad, f64::from(rect.x1) + pad, f64::from(rect.y1) + pad);
        let pieces: Vec<Segment> = segments(path.unwrap_or_default()).into_iter().filter_map(|s| clip(s, near)).collect();
        let length: f64 = pieces.iter().map(|s| s.2).sum();
        let on_path = path.is_some();
        // The region the centres spread over: a band along the path (none for a path without length), or the area with
        // a margin of `margin`, so tiles reach its edges as thickly as its middle.
        let (rw, rh) = (f64::from(rect.width()) + 2.0 * margin, f64::from(rect.height()) + 2.0 * margin);
        let region = if on_path { length * (2.0 * distance + mean_area.sqrt()) } else { rw * rh };
        let region = if pieces.is_empty() && on_path { 0.0 } else { region };
        let wanted = RANDOM_COVER * density * region / mean_area;
        let wanted = if wanted.is_finite() { wanted.clamp(0.0, MAX_RANDOM_TILES) } else { 0.0 };
        // The fraction rounds by chance, so a small area still gets a tile now and then.
        let count = (wanted.floor() + if rng.unit() < wanted.fract() { 1.0 } else { 0.0 }) as usize;
        let mut ends = Vec::with_capacity(pieces.len());
        let mut sum = 0.0;
        for s in &pieces {
            sum += s.2;
            ends.push(sum);
        }
        let rotate = self.rotate;
        (0..count).map(move |_| {
            let centre = if on_path {
                let at = rng.unit() * length;
                let i = ends.partition_point(|e| *e < at).min(pieces.len() - 1);
                let (p, q, l) = pieces[i];
                let t = ((at - (ends[i] - l)) / l).clamp(0.0, 1.0);
                // Uniform over the disc of Max distance around the point on the path.
                let (r, phi) = (distance * rng.unit().sqrt(), rng.unit() * std::f64::consts::TAU);
                (p.0 + (q.0 - p.0) * t + r * phi.cos(), p.1 + (q.1 - p.1) * t + r * phi.sin())
            } else {
                (f64::from(rect.x0) - margin + rng.unit() * rw, f64::from(rect.y0) - margin + rng.unit() * rh)
            };
            let scale = f64::from((lo + rng.unit() * (hi - lo)) as f32);
            let angle = if rotate { f64::from((rng.unit() * 360.0 - 180.0) as f32) } else { 0.0 };
            Placed { centre, scale, angle }
        })
    }

    /// Composites tile number `index`, placed as `t`, over `out`.
    fn paint(&self, tile: &Tile, size: (u32, u32), rect: Rect, (index, t): (usize, &Placed), out: &mut [[f32; 4]]) {
        let (w, h) = (f64::from(size.0), f64::from(size.1));
        let (tw, th) = (w * t.scale, h * t.scale);
        let (c, s) = (t.angle.to_radians().cos(), t.angle.to_radians().sin());
        let (cx, cy) = t.centre;
        // The turned tile's corners around its centre (y down, counter-clockwise), as Brick Fill turns its tiles.
        let turn = |(hx, hy): (f64, f64)| (hx * c + hy * s, -hx * s + hy * c);
        let corners = [(tw, th), (tw, -th), (-tw, -th), (-tw, th)].map(|(x, y)| turn((x / 2.0, y / 2.0)));
        let (ox, oy) = turn((-tw / 2.0, -th / 2.0));
        let place = Placement::anchored((cx + ox, cy + oy), true, (0.0, 0.0), t.scale as f32, t.angle as f32);
        let reach_y = s.abs() * tw / 2.0 + c.abs() * th / 2.0;
        let y0 = ((cy - reach_y - 0.5).floor() as i64).max(i64::from(rect.y0));
        let y1 = ((cy + reach_y + 0.5).ceil() as i64).min(i64::from(rect.y1));
        let d = self.jitter.offsets(index as i64, 0);
        let row_len = rect.width() as usize;
        for y in y0..y1 {
            let py = y as f64 + 0.5;
            let Some((lo, hi)) = span(&corners, py - cy) else { continue };
            let x0 = ((cx + lo - 0.5).floor() as i64).max(i64::from(rect.x0));
            let x1 = ((cx + hi + 0.5).ceil() as i64).min(i64::from(rect.x1));
            let row = (y - i64::from(rect.y0)) as usize * row_len;
            for x in x0..x1 {
                let px = x as f64 + 0.5;
                let (u, v) = place.map(px, py);
                if !(0.0..w).contains(&u) || !(0.0..h).contains(&v) {
                    continue;
                }
                let mut q = tile.sample_area(&place, px, py);
                for ch in 0..3 {
                    if d[ch] != 0.0 {
                        q[ch] = (q[ch] + d[ch]).clamp(0.0, 1.0);
                    }
                }
                let Some(o) = out.get_mut(row + (x - i64::from(rect.x0)) as usize) else { continue };
                // This tile over what the earlier ones left.
                let back = o[3] * (1.0 - q[3]);
                let alpha = q[3] + back;
                if alpha > 0.0 {
                    for ch in 0..3 {
                        o[ch] = (q[ch] * q[3] + o[ch] * back) / alpha;
                    }
                    o[3] = alpha.min(1.0);
                }
            }
        }
    }
}

/// Spiral: tiles one after another along a spiral that starts at `centre` and winds outwards counter-clockwise, its rings
/// one tile height plus the Ring spacing apart and its tiles one tile width plus the Pattern spacing apart along the
/// curve. Each tile turns with the curve (its top towards the centre) unless kept upright. Later, outer tiles lie over
/// earlier ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spiral {
    /// Tile size as a fraction (0.1..1.25).
    pub scale: f64,
    /// Pixels between neighbouring rings; negative overlaps them.
    pub ring_spacing: f64,
    /// Pixels between neighbouring tiles along the curve; negative overlaps them.
    pub pattern_spacing: f64,
    /// Keep every tile upright instead of turning it with the curve.
    pub upright: bool,
    /// Where the spiral starts, in document pixels.
    pub centre: (f64, f64),
    pub jitter: Jitter,
}

/// Most tile positions worked out once per fill; a layout with more works each one out where a pixel needs it.
const MAX_TABLE: usize = 1 << 20;

/// Most tiles tried for one pixel, covering it or not: bounds the work of layouts packed far tighter than a tile. Each
/// turn offers only the tiles within reach of the pixel, so a covering tile is found long before this in any layout
/// the controls allow for patterns up to a few thousand pixels.
const MAX_TRIES: usize = 1 << 16;

/// The angle either side of the pixel's direction within which the curve at a radius in `near..=far` can lie within
/// `reach` of a pixel at radius `r`; `None` when no point of that band is in reach. By the law of cosines a point at
/// radius ρ and angle δ from the pixel is in reach when cos δ ≥ (r² + ρ² − reach²) / (2 r ρ); this takes the least
/// bound over the band (at its ends or at ρ = √(r² − reach²), where it is smallest).
fn turn_window(r: f64, reach: f64, near: f64, far: f64) -> Option<f64> {
    let near = near.max(1e-9);
    if r <= 0.0 || far < near {
        return Some(PI);
    }
    let bound = |rho: f64| (r * r + rho * rho - reach * reach) / (2.0 * r * rho);
    let low = (r * r - reach * reach).max(0.0).sqrt().clamp(near, far);
    let least = bound(near).min(bound(far)).min(bound(low));
    if least.is_nan() || least <= -1.0 {
        Some(PI)
    } else if least > 1.0 {
        None
    } else {
        Some(least.acos())
    }
}

/// The spiral r = `b` θ, θ from 0 at the centre.
#[derive(Clone, Copy)]
struct Curve {
    b: f64,
}

impl Curve {
    /// The length of the curve from the centre to angle `t`.
    fn arc(self, t: f64) -> f64 {
        0.5 * self.b * (t * (1.0 + t * t).sqrt() + t.asinh())
    }

    /// The angle at curve length `s`. Starts above the answer (the length grows at least as fast as `b` t and as `b` t²/2),
    /// from where Newton's steps on the convex length fall towards it without passing it.
    fn angle_at(self, s: f64) -> f64 {
        if s.is_nan() || s <= 0.0 {
            return 0.0;
        }
        let mut t = (s / self.b).min((2.0 * s / self.b).sqrt());
        for _ in 0..64 {
            let next = (t - (self.arc(t) - s) / (self.b * (1.0 + t * t).sqrt())).max(0.0);
            let done = (t - next).abs() <= 1e-12 * (1.0 + t);
            t = next;
            if done {
                break;
            }
        }
        t
    }
}

impl Spiral {
    /// The tiles of a `width` x `height` pattern laid along the spiral over `rect` (row-major straight RGBA, transparent
    /// where no tile lies).
    pub fn render(&self, tile: &Tile, width: u32, height: u32, rect: Rect) -> Vec<[f32; 4]> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        // At the f32 precision the placement maps with, so the tile bounds here are the ones it samples.
        let scale = if self.scale.is_finite() && self.scale > 0.0 { f64::from(self.scale as f32) } else { 1.0 };
        let (tw, th) = (f64::from(width) * scale, f64::from(height) * scale);
        let (cx, cy) = self.centre;
        if len == 0 || tw <= 0.0 || th <= 0.0 || !cx.is_finite() || !cy.is_finite() {
            return out;
        }
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        // At least a pixel between rings and between tiles, so every layout ends.
        let ring = (th + finite(self.ring_spacing)).max(1.0);
        let pitch = (tw + finite(self.pattern_spacing)).max(1.0);
        let curve = Curve { b: ring / TAU };
        // A tile can cover a pixel only when its centre lies within half its diagonal.
        let reach = tw.hypot(th) / 2.0;
        let far = [(rect.x0, rect.y0), (rect.x1, rect.y0), (rect.x0, rect.y1), (rect.x1, rect.y1)]
            .iter()
            .map(|&(x, y)| (f64::from(x) - cx).hypot(f64::from(y) - cy))
            .fold(0.0, f64::max);
        let last = (curve.arc((far + reach) / curve.b) / pitch).ceil();
        // Each tile's angle on the curve, worked out once when the layout is small enough.
        let table: Vec<f64> = if last < MAX_TABLE as f64 { (0..=last as usize).map(|n| curve.angle_at(n as f64 * pitch)).collect() } else { Vec::new() };
        let angle_of = |n: i64| table.get(n as usize).copied().unwrap_or_else(|| curve.angle_at(n as f64 * pitch));
        let placement = |n: i64| {
            let t = angle_of(n);
            let r = curve.b * t;
            let (sin, cos) = t.sin_cos();
            // The centre on the curve (y down) and the direction the curve runs there, counter-clockwise.
            let (x, y) = (cx + r * cos, cy - r * sin);
            let angle = if self.upright { 0.0 } else { (curve.b * sin + r * cos).atan2(curve.b * cos - r * sin).to_degrees() };
            let (c, s) = (angle.to_radians().cos(), angle.to_radians().sin());
            // The corner the tile's (0, 0) lands on once it is turned about its centre (y down, counter-clockwise).
            let (hx, hy) = (-tw / 2.0, -th / 2.0);
            Placement::anchored((x + hx * c + hy * s, y - hx * s + hy * c), true, (0.0, 0.0), scale as f32, angle as f32)
        };
        // A tile whose centre lies within half its shorter side of a pixel covers it, however it is turned: the topmost
        // such tile, searched like the others but with that smaller reach, which finds it after a few tries.
        let inner = tw.min(th) / 2.0;
        let sure_cover = |px: f64, py: f64, r: f64, phi: f64| -> Option<i64> {
            let (lo, hi) = (((r - inner) / curve.b).max(0.0), (r + inner) / curve.b);
            let first = ((lo - PI - phi) / TAU).ceil() as i64;
            let turns = ((hi + PI - phi) / TAU).floor() as i64;
            let mut tried = 0;
            for k in (first..=turns).rev() {
                let t = phi + TAU * k as f64;
                let Some(half) = turn_window(r, inner, curve.b * (t - PI), curve.b * (t + PI)) else { continue };
                let (a, b) = ((t - half).max(lo), (t + half).min(hi));
                if a > b {
                    continue;
                }
                let (n0, n1) = ((curve.arc(a) / pitch).floor().max(0.0) as i64, (curve.arc(b) / pitch).ceil() as i64);
                for n in (n0..=n1).rev() {
                    tried += 1;
                    if tried > MAX_TRIES {
                        return None;
                    }
                    let t = angle_of(n);
                    let (sin, cos) = t.sin_cos();
                    if (cx + curve.b * t * cos - px).hypot(cy - curve.b * t * sin - py) <= inner {
                        return Some(n);
                    }
                }
            }
            None
        };
        let mut i = 0;
        for y in rect.y0..rect.y1 {
            let py = f64::from(y) + 0.5;
            for x in rect.x0..rect.x1 {
                let px = f64::from(x) + 0.5;
                let (dx, dy) = (px - cx, cy - py);
                let r = dx.hypot(dy);
                let phi = dy.atan2(dx).rem_euclid(TAU);
                // The curve within reach lies between these angles. Each turn, the outermost (topmost) first, offers the
                // tiles within reach of the pixel's own direction; a turn's tiles all lie after the next turn in.
                let (lo, hi) = (((r - reach) / curve.b).max(0.0), (r + reach) / curve.b);
                let first = ((lo - PI - phi) / TAU).ceil() as i64;
                let turns = ((hi + PI - phi) / TAU).floor() as i64;
                let mut acc = [0.0f32; 4];
                let (mut layers, mut visits, mut tried) = (0, 0, 0);
                let mut below = i64::MAX;
                'tiles: for k in (first..=turns).rev() {
                    let t = phi + TAU * k as f64;
                    let Some(half) = turn_window(r, reach, curve.b * (t - PI), curve.b * (t + PI)) else { continue };
                    let (a, b) = ((t - half).max(lo), (t + half).min(hi));
                    if a > b {
                        continue;
                    }
                    let n0 = (curve.arc(a) / pitch).floor().max(0.0) as i64;
                    let n1 = ((curve.arc(b) / pitch).ceil() as i64).min(below.saturating_sub(1));
                    below = below.min(n0);
                    for n in (n0..=n1).rev() {
                        tried += 1;
                        if layers >= MAX_LAYERS || visits >= MAX_VISITS || tried > MAX_TRIES || acc[3] >= 1.0 {
                            break 'tiles;
                        }
                        let place = placement(n);
                        let (u, v) = place.map(px, py);
                        if !(0.0..f64::from(width)).contains(&u) || !(0.0..f64::from(height)).contains(&v) {
                            continue;
                        }
                        visits += 1;
                        let q = tile.sample_area(&place, px, py);
                        if q[3] <= 0.0 {
                            continue;
                        }
                        layers += 1;
                        blend_behind(&mut acc, q, self.jitter.offsets(n, 0));
                    }
                }
                // Past the try limit the tiles that show may not have been reached: the topmost sure cover stands in for them.
                if tried > MAX_TRIES
                    && acc[3] < 1.0
                    && let Some(n) = sure_cover(px, py, r, phi)
                {
                    let place = placement(n);
                    let q = tile.sample_area(&place, px, py);
                    if q[3] > 0.0 {
                        blend_behind(&mut acc, q, self.jitter.offsets(n, 0));
                    }
                }
                out[i] = finish(acc);
                i += 1;
            }
        }
        out
    }
}

/// Place Along Path: tiles one after another along each subpath of the selected path, the first centred on the start
/// point and each turned with the path; a tile is placed only while it ends before the path does. Later tiles lie over
/// earlier ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceAlongPath {
    /// Tile size as a fraction (0.1..1.25).
    pub scale: f64,
    /// Pixels added to the step between tile centres (the tile's shorter side); negative packs them closer.
    pub spacing: f64,
    /// Stretch the steps so the last tile ends at the path's end (as far as every tile still ends at or before it when the
    /// tiles shrink); Spacing does not apply.
    pub fit: bool,
    /// Turn of each tile against the path direction, degrees counter-clockwise.
    pub angle: f64,
    /// How far the tiles sit off the path, in pixels, to the left of its direction.
    pub distance: f64,
    /// Every other tile mirrored top to bottom, starting with the first (measured with one pattern).
    pub alternate: bool,
    /// Each tile's size against the one before, in percent.
    pub progression: f64,
    /// Tiles stay upright instead of following the path direction; Angle from path does not apply.
    pub upright: bool,
    pub jitter: Jitter,
}

/// Most tiles one fill lays along its paths within reach of the painted area: bounds the work of a huge path at the
/// tightest step.
pub const MAX_PATH_TILES: usize = 100_000;

/// Most steps one fill takes along its paths, drawn or skipped: bounds the walk past a path's long runs outside the
/// painted area where the tile size changes from step to step (at a steady size such a run is passed in one jump).
const MAX_PATH_STEPS: usize = 10_000_000;

/// What is left of a fill's tile and step limits.
struct PathBudget {
    tiles: usize,
    steps: usize,
}

impl PathBudget {
    /// Takes one step, or fails once the steps are used up.
    fn step(&mut self) -> Result<(), ScriptError> {
        self.steps = self.steps.checked_sub(1).ok_or(ScriptError::TooManyTiles)?;
        Ok(())
    }
}

/// One tile on the path: its centre on the path, the path's unit direction there, its scale, and (subpath, index).
#[derive(Clone, Copy, Debug)]
struct OnPath {
    point: (f64, f64),
    dir: (f64, f64),
    scale: f64,
    id: (i64, i64),
}

/// A tile laid along one subpath: its number on the subpath, the arc length of its centre and its scale.
type Laid = (i64, f64, f64);

/// The walk from tile to tile along a subpath: the centre's arc length, the scale and the tile's number.
#[derive(Clone, Copy)]
struct Walk {
    at: f64,
    k: f64,
    index: i64,
}

/// The points of a polyline by increasing arc length.
struct Cursor {
    pieces: Vec<Segment>,
    i: usize,
    start: f64,
}

impl Cursor {
    fn new(line: &Polyline) -> Self {
        Cursor { pieces: segments(std::slice::from_ref(line)), i: 0, start: 0.0 }
    }

    /// The point `s` along the line (`s` not below the last request), clamped to its ends; none without length.
    fn point(&mut self, s: f64) -> Option<(f64, f64)> {
        while self.i + 1 < self.pieces.len() && s > self.start + self.pieces[self.i].2 {
            self.start += self.pieces[self.i].2;
            self.i += 1;
        }
        let &(a, b, l) = self.pieces.get(self.i)?;
        let t = ((s - self.start) / l).clamp(0.0, 1.0);
        Some(if t >= 1.0 { b } else { (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t) })
    }
}

impl PlaceAlongPath {
    /// The tiles of a `w` x `h` pattern at `scale` along `line` that can reach `rect`, in order. Tiles out of reach are
    /// skipped but keep their number and place, so spacing, scale progression and mirroring stay as on the whole path.
    /// More than `budget` allows (taken from it) is an error rather than a path laid only part of the way.
    fn positions(&self, line: &Polyline, (w, h): (f64, f64), scale: f64, rect: Rect, budget: &mut PathBudget) -> Result<Vec<Laid>, ScriptError> {
        let len = line.length();
        let progression = if self.progression.is_finite() && self.progression > 0.0 { self.progression / 100.0 } else { 1.0 };
        let spacing = if self.fit || !self.spacing.is_finite() { 0.0 } else { self.spacing };
        // How far a tile at scale `k` reaches along the path from its centre: an upright tile against the direction the
        // path ends in, a turning one by its Angle from path.
        let (ca, sa) = if self.upright {
            let end = line.sample(&[len]).first().map_or((1.0, 0.0), |p| p.1);
            (end.0.abs(), end.1.abs())
        } else {
            let turn = if self.angle.is_finite() { self.angle.to_radians() } else { 0.0 };
            (turn.cos().abs(), turn.sin().abs())
        };
        let half = |k: f64| k * (ca * w + sa * h) / 2.0;
        // At least a pixel between tile centres, so every layout ends.
        let step = |k: f64| (w.min(h) * k + spacing).max(1.0);
        // The first tile always sits on the start point; the others only while they end before the path does.
        let lies = |t: &Walk| t.k.is_finite() && t.k >= crate::pattern::MIN_PLACEMENT_SCALE && (t.index == 0 || t.at + half(t.k) <= len + 1e-9);
        let next = |t: Walk| Walk { at: t.at + step(t.k), k: f64::from((t.k * progression) as f32), index: t.index + 1 };
        let steady = |k: f64| f64::from((k * progression) as f32) == k;
        let first = Walk { at: 0.0, k: scale, index: 0 };
        // Fit: the steps stretch as far as they can with every tile still ending at or before the path's end.
        let mut stretch = 1.0f64;
        if self.fit {
            let mut most = f64::INFINITY;
            let mut t = first;
            while lies(&t) {
                budget.step()?;
                if t.at > 0.0 && steady(t.k) {
                    // All the rest alike: the last one stretches least.
                    t.at += ((len + 1e-9 - half(t.k) - t.at) / step(t.k)).floor().max(0.0) * step(t.k);
                }
                if t.at > 0.0 {
                    most = most.min((len - half(t.k)).max(0.0) / t.at);
                }
                if t.at > 0.0 && steady(t.k) {
                    break;
                }
                t = next(t);
            }
            if most.is_finite() {
                stretch = most;
            }
        }
        // A tile reaches its half diagonal (and a pixel) from its centre, which lies Distance from path off the path.
        let lift = if self.distance.is_finite() { self.distance.abs() } else { 0.0 };
        let gap = |(x, y): (f64, f64)| {
            let dx = (f64::from(rect.x0) - x).max(x - f64::from(rect.x1)).max(0.0);
            let dy = (f64::from(rect.y0) - y).max(y - f64::from(rect.y1)).max(0.0);
            dx.hypot(dy)
        };
        let mut cursor = Cursor::new(line);
        let mut out = Vec::new();
        let mut t = first;
        while lies(&t) {
            budget.step()?;
            let s = t.at * stretch;
            let reach = lift + t.k * w.hypot(h) / 2.0 + 1.0;
            let far = cursor.point(s).map_or(0.0, gap) - reach;
            if far <= 0.0 {
                budget.tiles = budget.tiles.checked_sub(1).ok_or(ScriptError::TooManyTiles)?;
                out.push((t.index, s, t.k));
            } else if steady(t.k) {
                // The centre moves at most a pixel per pixel along the path, so the tiles in the next `far` all miss.
                let n = (far / (step(t.k) * stretch)).floor();
                if n >= 1.0 {
                    t.at += n * step(t.k);
                    t.index = t.index.saturating_add(n as i64);
                    continue;
                }
            }
            t = next(t);
        }
        Ok(out)
    }

    /// The tiles of a `width` x `height` pattern laid along `lines` over `rect` (row-major straight RGBA, transparent
    /// where no tile lies); an error when that takes more than [`MAX_PATH_TILES`] tiles.
    pub fn render(&self, tile: &Tile, width: u32, height: u32, lines: &[Polyline], rect: Rect) -> Result<Vec<[f32; 4]>, ScriptError> {
        let len = rect.width() as usize * rect.height() as usize;
        let mut out = vec![[0.0f32; 4]; len];
        if len == 0 || width == 0 || height == 0 {
            return Ok(out);
        }
        // At the f32 precision the placement maps with, so the tile bounds here are the ones it samples.
        let scale = if self.scale.is_finite() && self.scale > 0.0 { f64::from(self.scale as f32) } else { 1.0 };
        let size = (f64::from(width), f64::from(height));
        let mut budget = PathBudget { tiles: MAX_PATH_TILES, steps: MAX_PATH_STEPS };
        for (n, line) in lines.iter().enumerate() {
            let places = self.positions(line, size, scale, rect, &mut budget)?;
            let at: Vec<f64> = places.iter().map(|p| p.1).collect();
            for ((point, dir), &(k, _, scale)) in line.sample(&at).into_iter().zip(&places) {
                self.draw(tile, size, OnPath { point, dir, scale, id: (n as i64, k) }, rect, &mut out);
            }
        }
        Ok(out)
    }

    /// Draws tile `on` of a `size` pattern over what `out` (laid over `rect`) holds.
    fn draw(&self, tile: &Tile, size: (f64, f64), on: OnPath, rect: Rect, out: &mut [[f32; 4]]) {
        let (tw, th) = (size.0 * on.scale, size.1 * on.scale);
        let turn = if self.angle.is_finite() { self.angle } else { 0.0 };
        // Counter-clockwise on screen (y down) is against the path's own turn.
        let angle = if self.upright { 0.0 } else { -on.dir.1.atan2(on.dir.0).to_degrees() + turn };
        let distance = if self.distance.is_finite() { self.distance } else { 0.0 };
        let centre = (on.point.0 + on.dir.1 * distance, on.point.1 - on.dir.0 * distance);
        let (c, s) = (angle.to_radians().cos(), angle.to_radians().sin());
        let (hx, hy) = (-tw / 2.0, -th / 2.0);
        let origin = (centre.0 + hx * c + hy * s, centre.1 - hx * s + hy * c);
        let place = Placement::anchored(origin, true, (0.0, 0.0), on.scale as f32, angle as f32);
        // The pixels the turned tile can reach, inside `rect`.
        let (ex, ey) = (c.abs() * tw / 2.0 + s.abs() * th / 2.0, s.abs() * tw / 2.0 + c.abs() * th / 2.0);
        let clamp = |v: f64, lo: i32, hi: i32| if v.is_nan() { lo } else { v.clamp(f64::from(lo), f64::from(hi)) as i32 };
        let (x0, x1) = (clamp((centre.0 - ex).floor(), rect.x0, rect.x1), clamp((centre.0 + ex).ceil(), rect.x0, rect.x1));
        let (y0, y1) = (clamp((centre.1 - ey).floor(), rect.y0, rect.y1), clamp((centre.1 + ey).ceil(), rect.y0, rect.y1));
        // Mirrored top to bottom: each pixel is read from its reflection across the tile's middle line.
        let mirror = self.alternate && on.id.1 % 2 == 0;
        let axis = (c, -s);
        let stride = rect.width() as usize;
        let d = self.jitter.offsets(on.id.0, on.id.1);
        for y in y0..y1 {
            for x in x0..x1 {
                let (mut px, mut py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                if mirror {
                    let (dx, dy) = (px - centre.0, py - centre.1);
                    let along = dx * axis.0 + dy * axis.1;
                    (px, py) = (centre.0 + 2.0 * along * axis.0 - dx, centre.1 + 2.0 * along * axis.1 - dy);
                }
                let (u, v) = place.map(px, py);
                if !(0.0..size.0).contains(&u) || !(0.0..size.1).contains(&v) {
                    continue;
                }
                let mut q = tile.sample_area(&place, px, py);
                for ch in 0..3 {
                    if d[ch] != 0.0 {
                        q[ch] = (q[ch] + d[ch]).clamp(0.0, 1.0);
                    }
                }
                // The new tile over what lies under it.
                let i = (y - rect.y0) as usize * stride + (x - rect.x0) as usize;
                let under = out[i];
                let a = q[3] + under[3] * (1.0 - q[3]);
                if a > 0.0 {
                    let mut mixed = [0.0f32; 4];
                    for ch in 0..3 {
                        mixed[ch] = (q[ch] * q[3] + under[ch] * under[3] * (1.0 - q[3])) / a;
                    }
                    mixed[3] = a.min(1.0);
                    out[i] = mixed;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_keeps_every_shrinking_tile_inside_the_path() {
        // A long thin tile shrinking a tenth a step: the steps cannot stretch as far as the small last tile allows, or
        // the wide ones before it would reach past the path's end.
        let jitter = Jitter { color: 0.0, brightness: 0.0, seed: 1 };
        let layout =
            PlaceAlongPath { scale: 1.0, spacing: 0.0, fit: true, angle: 0.0, distance: 0.0, alternate: false, progression: 90.0, upright: false, jitter };
        let line = Polyline { pts: vec![(0.0, 0.0), (184.0, 0.0)], knot: vec![true; 2], closed: false };
        let mut budget = PathBudget { tiles: MAX_PATH_TILES, steps: MAX_PATH_STEPS };
        let laid = layout.positions(&line, (400.0, 4.0), 1.0, Rect::new(0, -10, 200, 10), &mut budget).unwrap();
        assert!(laid.len() > 2, "{laid:?}");
        // The first tile always sits on the start point; every later one ends at or before the path's end.
        for &(n, at, k) in &laid[1..] {
            assert!(at + 200.0 * k <= 184.0 + 1e-6, "tile {n} ends at {}", at + 200.0 * k);
        }
    }
}
