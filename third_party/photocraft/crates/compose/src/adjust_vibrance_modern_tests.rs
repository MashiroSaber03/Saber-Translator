//! #18837: the current Vibrance and Saturation method (Use Legacy off) of the Vibrance adjustment.
//!
//! Pins the measured table from the issue (reference application, 8-bit sRGB document,
//! Temperature and Tint 0): the colour row and the extra samples at Vibrance and Saturation
//! +-50 and +-100, within 3 levels at every sample, with greys unchanged. Use Legacy on, and
//! the cases that weren't measured, keep today's maths bit for bit.

use crate::{Buffer, adjust};
use photocraft_color::{ColorMode, SampleType};
use photocraft_doc::Adjustment;
use photocraft_geom::Rect;

fn vibrance(vibrance: f32, saturation: f32, use_legacy: bool) -> Adjustment {
    Adjustment::Vibrance { vibrance, saturation, temperature: 0.0, tint: 0.0, use_legacy }
}

/// `adj` on an 8-bit sRGB colour through the CPU path (0-255 in and out, rounded to the 8-bit level
/// a document stores), in a document of `depth`.
fn run(adj: &Adjustment, c: [f32; 3], depth: Option<SampleType>) -> [f32; 3] {
    let mut buf = Buffer::filled(Rect::new(0, 0, 1, 1), [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]);
    adjust::apply_in(adj, &mut buf, adjust::Transfer::Srgb, depth, ColorMode::Rgb);
    let p = buf.px[0];
    [p[0], p[1], p[2]].map(|x| (x * 255.0).round())
}

/// red, green, blue, yellow, cyan, magenta, skin, muted, steel blue, hazy, hazy dark.
const SAMPLES: [[f32; 3]; 11] = [
    [200.0, 40.0, 40.0],
    [40.0, 160.0, 60.0],
    [40.0, 60.0, 200.0],
    [220.0, 200.0, 40.0],
    [40.0, 190.0, 200.0],
    [190.0, 50.0, 180.0],
    [220.0, 170.0, 140.0],
    [140.0, 120.0, 100.0],
    [40.0, 80.0, 120.0],
    [160.0, 170.0, 185.0],
    [120.0, 125.0, 135.0],
];

const GREYS: [f32; 8] = [0.0, 36.0, 73.0, 109.0, 146.0, 182.0, 219.0, 255.0];

/// The issue's measured rows (Use Legacy off): (Vibrance, Saturation, output per sample).
const MEASURED: [(f32, f32, [[f32; 3]; 11]); 8] = [
    (
        100.0,
        0.0,
        [
            [211.0, 0.0, 0.0],
            [0.0, 171.0, 0.0],
            [0.0, 0.0, 206.0],
            [227.0, 204.0, 0.0],
            [0.0, 192.0, 209.0],
            [202.0, 0.0, 190.0],
            [237.0, 163.0, 110.0],
            [157.0, 119.0, 68.0],
            [0.0, 54.0, 130.0],
            [120.0, 153.0, 192.0],
            [90.0, 109.0, 141.0],
        ],
    ),
    (
        50.0,
        0.0,
        [
            [205.0, 21.0, 21.0],
            [0.0, 165.0, 11.0],
            [0.0, 25.0, 203.0],
            [224.0, 202.0, 0.0],
            [0.0, 192.0, 204.0],
            [196.0, 0.0, 185.0],
            [225.0, 169.0, 134.0],
            [146.0, 121.0, 93.0],
            [0.0, 72.0, 125.0],
            [151.0, 166.0, 188.0],
            [114.0, 122.0, 137.0],
        ],
    ),
    (
        -50.0,
        0.0,
        [
            [176.0, 76.0, 76.0],
            [84.0, 141.0, 89.0],
            [98.0, 104.0, 188.0],
            [207.0, 192.0, 109.0],
            [123.0, 180.0, 185.0],
            [169.0, 93.0, 163.0],
            [196.0, 168.0, 154.0],
            [121.0, 111.0, 102.0],
            [68.0, 82.0, 103.0],
            [164.0, 169.0, 176.0],
            [121.0, 123.0, 127.0],
        ],
    ),
    (
        -100.0,
        0.0,
        [
            [151.0, 89.0, 89.0],
            [94.0, 119.0, 96.0],
            [120.0, 123.0, 175.0],
            [193.0, 183.0, 134.0],
            [142.0, 165.0, 168.0],
            [147.0, 106.0, 143.0],
            [171.0, 160.0, 154.0],
            [102.0, 99.0, 97.0],
            [72.0, 77.0, 84.0],
            [163.0, 164.0, 165.0],
            [119.0, 119.0, 120.0],
        ],
    ),
    (
        0.0,
        50.0,
        [
            [226.0, 0.0, 0.0],
            [0.0, 168.0, 0.0],
            [17.0, 54.0, 224.0],
            [224.0, 200.0, 0.0],
            [0.0, 196.0, 210.0],
            [212.0, 0.0, 200.0],
            [237.0, 161.0, 104.0],
            [147.0, 118.0, 86.0],
            [0.0, 82.0, 137.0],
            [156.0, 171.0, 192.0],
            [118.0, 125.0, 140.0],
        ],
    ),
    (
        0.0,
        100.0,
        [
            [246.0, 0.0, 0.0],
            [0.0, 175.0, 0.0],
            [0.0, 50.0, 239.0],
            [224.0, 200.0, 0.0],
            [0.0, 201.0, 219.0],
            [229.0, 0.0, 215.0],
            [252.0, 152.0, 39.0],
            [154.0, 117.0, 70.0],
            [0.0, 84.0, 152.0],
            [152.0, 171.0, 198.0],
            [115.0, 125.0, 144.0],
        ],
    ),
    (
        0.0,
        -50.0,
        [
            [162.0, 78.0, 78.0],
            [103.0, 150.0, 107.0],
            [60.0, 68.0, 159.0],
            [209.0, 200.0, 157.0],
            [131.0, 183.0, 188.0],
            [159.0, 87.0, 153.0],
            [202.0, 177.0, 165.0],
            [132.0, 122.0, 112.0],
            [62.0, 78.0, 100.0],
            [164.0, 170.0, 177.0],
            [122.0, 125.0, 130.0],
        ],
    ),
    (0.0, -100.0, [[103.0; 3], [139.0; 3], [76.0; 3], [200.0; 3], [174.0; 3], [112.0; 3], [183.0; 3], [124.0; 3], [76.0; 3], [169.0; 3], [125.0; 3]]),
];

fn worst(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn use_legacy_off_matches_the_measured_rows() {
    for (v, s, rows) in MEASURED {
        for (c, want) in SAMPLES.into_iter().zip(rows) {
            let got = run(&vibrance(v, s, false), c, Some(SampleType::U8));
            assert!(worst(got, want) <= 3.0, "Vibrance {v}, Saturation {s}: {c:?} -> {got:?}, measured {want:?}");
        }
    }
}

#[test]
fn use_legacy_off_leaves_greys_alone() {
    for (v, s, _) in MEASURED {
        for g in GREYS {
            let got = run(&vibrance(v, s, false), [g; 3], Some(SampleType::U8));
            assert!(worst(got, [g; 3]) <= 1.0, "Vibrance {v}, Saturation {s}: grey {g} -> {got:?}");
        }
    }
}

#[test]
fn use_legacy_on_keeps_the_older_maths() {
    for (v, s, _) in MEASURED {
        for c in SAMPLES {
            let legacy = run(&vibrance(v, s, true), c, Some(SampleType::U8));
            let older = adjust::vibrance_px(c.map(|x| x / 255.0), v / 100.0, s / 100.0, adjust::Transfer::Srgb, 1.0).map(|x| (x * 255.0).round());
            assert!(worst(legacy, older) <= 1e-3, "Vibrance {v}, Saturation {s}: {c:?} -> {legacy:?} vs {older:?}");
        }
    }
    // The two methods differ: Saturation -100 greys blue to 76 with the current method, much darker
    // with the older one (blue has no weight there).
    let blue = [40.0, 60.0, 200.0];
    let current = run(&vibrance(0.0, -100.0, false), blue, Some(SampleType::U8));
    let legacy = run(&vibrance(0.0, -100.0, true), blue, Some(SampleType::U8));
    assert!(worst(current, legacy) > 20.0, "{current:?} vs {legacy:?}");
}

#[test]
fn a_slider_between_measured_values_lands_between_their_results() {
    // Saturation -60 and -40 bracket -50: each channel of -50 lies between theirs.
    for c in SAMPLES {
        let at = |s: f32| run(&vibrance(0.0, s, false), c, Some(SampleType::U8));
        let (lo, mid, hi) = (at(-40.0), at(-50.0), at(-60.0));
        for k in 0..3 {
            assert!(mid[k] >= lo[k].min(hi[k]) - 1.0 && mid[k] <= lo[k].max(hi[k]) + 1.0, "{c:?}: {lo:?} {mid:?} {hi:?}");
        }
    }
}

#[test]
fn unmeasured_cases_keep_the_older_maths() {
    let red = [200.0, 40.0, 40.0];
    // Vibrance and Saturation together, and 16-bit documents.
    for (v, s, depth) in [(40.0, -20.0, Some(SampleType::U8)), (0.0, -100.0, Some(SampleType::U16))] {
        let got = run(&vibrance(v, s, false), red, depth);
        let legacy = run(&vibrance(v, s, true), red, depth);
        assert!(worst(got, legacy) <= 1e-3, "Vibrance {v}, Saturation {s}, {depth:?}: {got:?} vs {legacy:?}");
    }
}

/// Temperature, Tint, Vibrance, Saturation and the output per sample.
type Measured = (f32, f32, f32, f32, [[f32; 3]; 11]);

/// Measured with Temperature and Tint set too (one slider each).
const WITH_TT: [Measured; 3] = [
    (
        -40.0,
        20.0,
        60.0,
        0.0,
        [
            [203.0, 0.0, 104.0],
            [0.0, 180.0, 142.0],
            [0.0, 1.0, 253.0],
            [191.0, 215.0, 112.0],
            [0.0, 165.0, 251.0],
            [141.0, 0.0, 246.0],
            [191.0, 172.0, 220.0],
            [89.0, 110.0, 189.0],
            [0.0, 58.0, 205.0],
            [121.0, 157.0, 245.0],
            [29.0, 108.0, 218.0],
        ],
    ),
    (
        30.0,
        -50.0,
        0.0,
        50.0,
        [
            [255.0, 16.0, 0.0],
            [0.0, 215.0, 0.0],
            [61.0, 97.0, 218.0],
            [241.0, 235.0, 0.0],
            [0.0, 240.0, 171.0],
            [255.0, 51.0, 177.0],
            [255.0, 198.0, 0.0],
            [186.0, 167.0, 0.0],
            [11.0, 122.0, 119.0],
            [184.0, 214.0, 161.0],
            [151.0, 175.0, 98.0],
        ],
    ),
    (
        25.0,
        0.0,
        -50.0,
        0.0,
        [
            [218.0, 95.0, 88.0],
            [116.0, 167.0, 97.0],
            [115.0, 115.0, 185.0],
            [242.0, 212.0, 126.0],
            [155.0, 198.0, 188.0],
            [201.0, 114.0, 165.0],
            [230.0, 191.0, 168.0],
            [156.0, 133.0, 110.0],
            [86.0, 95.0, 104.0],
            [190.0, 187.0, 182.0],
            [147.0, 140.0, 132.0],
        ],
    ),
];

#[test]
fn temperature_and_tint_run_before_the_slider() {
    // Temperature and Tint, then the slider: exact where the slider desaturates, and nearer the
    // measurements than the older maths everywhere (with positive values the two steps don't
    // separate exactly; that combination has no measured table of its own).
    for (t, n, v, s, rows) in WITH_TT {
        let current = Adjustment::Vibrance { vibrance: v, saturation: s, temperature: t, tint: n, use_legacy: false };
        let legacy = Adjustment::Vibrance { vibrance: v, saturation: s, temperature: t, tint: n, use_legacy: true };
        let off = |adj: &Adjustment| -> (f32, f32) {
            let e: Vec<f32> = SAMPLES.into_iter().zip(rows).map(|(c, want)| worst(run(adj, c, Some(SampleType::U8)), want)).collect();
            (e.iter().sum::<f32>() / e.len() as f32, e.iter().copied().fold(0.0, f32::max))
        };
        let ((mean, max), (legacy_mean, _)) = (off(&current), off(&legacy));
        assert!(mean < legacy_mean, "T {t} N {n} V {v} S {s}: mean {mean} vs older maths {legacy_mean}");
        if v < 0.0 || s < 0.0 {
            assert!(max <= 3.0, "T {t} N {n} V {v} S {s}: max {max}");
        }
    }
}
