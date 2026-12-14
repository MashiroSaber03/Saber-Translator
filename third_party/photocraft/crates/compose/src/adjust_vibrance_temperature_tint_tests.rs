//! #18836: Temperature and Tint on the Vibrance ("Color and vibrance") adjustment.
//!
//! Pins the measured pixel table from the issue (reference application, 8-bit sRGB document,
//! Vibrance and Saturation at 0): grey row, colour row and the extra samples at
//! Temperature and Tint +-50 and +-100, within 3 levels at every sample. The neutral
//! sliders must reproduce today's Vibrance output bit for bit.

use crate::{Buffer, adjust};
use photocraft_doc::Adjustment;
use photocraft_geom::Rect;

/// Vibrance of an 8-bit sRGB colour through the CPU path (0-255 in and out).
fn vibrance_255(c: [f32; 3], vibrance: f32, saturation: f32, temperature: f32, tint: f32) -> [f32; 3] {
    let mut buf = Buffer::filled(Rect::new(0, 0, 1, 1), [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]);
    adjust::apply(&Adjustment::Vibrance { vibrance, saturation, temperature, tint, use_legacy: true }, &mut buf);
    let p = buf.px[0];
    [p[0] * 255.0, p[1] * 255.0, p[2] * 255.0]
}

fn assert_table(c: [f32; 3], temperature: f32, tint: f32, want: [f32; 3], what: &str) {
    let got = vibrance_255(c, 0.0, 0.0, temperature, tint);
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 3.0),
        "{what}: input {c:?} at temperature {temperature} tint {tint}: got {got:?}, measured {want:?}"
    );
}

const GREYS: [f32; 6] = [36.0, 73.0, 109.0, 146.0, 182.0, 219.0];

/// The measured grey rows (the 0 and 255 entries are pinned by `pure_black_and_white_stay_put`).
const TEMP_GREYS: [(f32, [[f32; 3]; 6]); 4] = [
    (50.0, [[71.0, 56.0, 31.0], [130.0, 106.0, 66.0], [182.0, 151.0, 100.0], [217.0, 186.0, 139.0], [240.0, 214.0, 177.0], [255.0, 238.0, 216.0]]),
    (100.0, [[96.0, 72.0, 25.0], [169.0, 130.0, 57.0], [220.0, 173.0, 95.0], [246.0, 202.0, 137.0], [255.0, 224.0, 177.0], [255.0, 242.0, 216.0]]),
    (-50.0, [[2.0, 44.0, 82.0], [28.0, 87.0, 147.0], [74.0, 126.0, 194.0], [127.0, 163.0, 222.0], [172.0, 196.0, 240.0], [214.0, 226.0, 251.0]]),
    (-100.0, [[0.0, 54.0, 200.0], [38.0, 110.0, 247.0], [129.0, 158.0, 255.0], [178.0, 193.0, 255.0], [211.0, 219.0, 255.0], [240.0, 243.0, 255.0]]),
];
const TINT_GREYS: [(f32, [[f32; 3]; 6]); 4] = [
    (50.0, [[43.0, 35.0, 49.0], [85.0, 71.0, 94.0], [125.0, 106.0, 138.0], [163.0, 143.0, 176.0], [197.0, 180.0, 208.0], [229.0, 218.0, 237.0]]),
    (100.0, [[54.0, 29.0, 86.0], [101.0, 64.0, 152.0], [141.0, 102.0, 200.0], [174.0, 144.0, 227.0], [203.0, 182.0, 243.0], [230.0, 218.0, 253.0]]),
    (-50.0, [[36.0, 47.0, 34.0], [73.0, 92.0, 70.0], [109.0, 135.0, 105.0], [146.0, 173.0, 143.0], [182.0, 206.0, 179.0], [220.0, 236.0, 217.0]]),
    (-100.0, [[11.0, 71.0, 29.0], [38.0, 130.0, 63.0], [73.0, 179.0, 98.0], [121.0, 212.0, 139.0], [166.0, 234.0, 178.0], [210.0, 250.0, 216.0]]),
];

const COLOURS: [[f32; 3]; 8] = [
    [200.0, 40.0, 40.0],
    [40.0, 160.0, 60.0],
    [40.0, 60.0, 200.0],
    [220.0, 200.0, 40.0],
    [40.0, 190.0, 200.0],
    [190.0, 50.0, 180.0],
    [220.0, 170.0, 140.0],
    [140.0, 120.0, 100.0],
];
/// grey 128, steel blue, hazy, hazy dark.
const OTHERS: [[f32; 3]; 4] = [[128.0, 128.0, 128.0], [40.0, 80.0, 120.0], [160.0, 170.0, 185.0], [120.0, 125.0, 135.0]];

const TEMP_COLOURS: [(f32, [[f32; 3]; 12]); 4] = [
    (
        50.0,
        [
            [255.0, 64.0, 19.0],
            [134.0, 203.0, 39.0],
            [107.0, 96.0, 197.0],
            [255.0, 218.0, 36.0],
            [164.0, 225.0, 192.0],
            [254.0, 98.0, 168.0],
            [255.0, 196.0, 139.0],
            [214.0, 160.0, 90.0],
            [202.0, 170.0, 120.0],
            [104.0, 115.0, 116.0],
            [225.0, 207.0, 179.0],
            [194.0, 168.0, 128.0],
        ],
    ),
    (
        100.0,
        [
            [255.0, 77.0, 21.0],
            [170.0, 223.0, 30.0],
            [143.0, 120.0, 195.0],
            [255.0, 221.0, 56.0],
            [194.0, 237.0, 193.0],
            [255.0, 132.0, 166.0],
            [255.0, 204.0, 143.0],
            [246.0, 178.0, 86.0],
            [235.0, 189.0, 117.0],
            [142.0, 140.0, 112.0],
            [248.0, 220.0, 178.0],
            [229.0, 188.0, 124.0],
        ],
    ),
    (
        -50.0,
        [
            [195.0, 53.0, 110.0],
            [0.0, 181.0, 145.0],
            [45.0, 82.0, 252.0],
            [182.0, 217.0, 147.0],
            [112.0, 189.0, 249.0],
            [154.0, 91.0, 244.0],
            [193.0, 192.0, 218.0],
            [112.0, 139.0, 186.0],
            [102.0, 146.0, 211.0],
            [0.0, 92.0, 204.0],
            [156.0, 184.0, 242.0],
            [96.0, 142.0, 215.0],
        ],
    ),
    (
        -100.0,
        [
            [166.0, 94.0, 228.0],
            [0.0, 182.0, 246.0],
            [118.0, 129.0, 255.0],
            [170.0, 227.0, 242.0],
            [212.0, 221.0, 255.0],
            [144.0, 140.0, 255.0],
            [205.0, 214.0, 255.0],
            [143.0, 169.0, 255.0],
            [157.0, 177.0, 255.0],
            [91.0, 125.0, 255.0],
            [203.0, 211.0, 255.0],
            [155.0, 175.0, 255.0],
        ],
    ),
];
const TINT_COLOURS: [(f32, [[f32; 3]; 12]); 4] = [
    (
        50.0,
        [
            [212.0, 27.0, 62.0],
            [81.0, 158.0, 88.0],
            [56.0, 58.0, 224.0],
            [238.0, 194.0, 79.0],
            [114.0, 184.0, 223.0],
            [195.0, 46.0, 208.0],
            [229.0, 170.0, 170.0],
            [157.0, 117.0, 128.0],
            [145.0, 125.0, 158.0],
            [56.0, 77.0, 149.0],
            [176.0, 168.0, 211.0],
            [137.0, 122.0, 165.0],
        ],
    ),
    (
        100.0,
        [
            [226.0, 0.0, 113.0],
            [119.0, 154.0, 152.0],
            [75.0, 69.0, 254.0],
            [247.0, 188.0, 153.0],
            [167.0, 184.0, 249.0],
            [179.0, 73.0, 247.0],
            [237.0, 169.0, 222.0],
            [172.0, 113.0, 192.0],
            [159.0, 124.0, 215.0],
            [73.0, 71.0, 208.0],
            [186.0, 170.0, 245.0],
            [151.0, 122.0, 220.0],
        ],
    ),
    (
        -50.0,
        [
            [216.0, 63.0, 31.0],
            [0.0, 187.0, 51.0],
            [35.0, 81.0, 199.0],
            [214.0, 224.0, 29.0],
            [0.0, 217.0, 194.0],
            [205.0, 75.0, 177.0],
            [224.0, 195.0, 136.0],
            [144.0, 147.0, 95.0],
            [128.0, 155.0, 124.0],
            [22.0, 100.0, 118.0],
            [160.0, 195.0, 181.0],
            [119.0, 152.0, 131.0],
        ],
    ),
    (
        -100.0,
        [
            [233.0, 100.0, 6.0],
            [0.0, 225.0, 40.0],
            [0.0, 118.0, 196.0],
            [169.0, 249.0, 65.0],
            [0.0, 245.0, 176.0],
            [217.0, 122.0, 172.0],
            [203.0, 230.0, 135.0],
            [121.0, 191.0, 88.0],
            [98.0, 198.0, 120.0],
            [0.0, 140.0, 115.0],
            [144.0, 227.0, 178.0],
            [87.0, 195.0, 126.0],
        ],
    ),
];

#[test]
fn temperature_grey_rows_match_measured() {
    for (temp, wants) in TEMP_GREYS {
        for (c, w) in GREYS.iter().zip(wants) {
            let g = [*c, *c, *c];
            assert_table(g, temp, 0.0, w, "temperature grey row");
        }
    }
}

#[test]
fn tint_grey_rows_match_measured() {
    for (tint, wants) in TINT_GREYS {
        for (c, w) in GREYS.iter().zip(wants) {
            let g = [*c, *c, *c];
            assert_table(g, 0.0, tint, w, "tint grey row");
        }
    }
}

#[test]
fn temperature_colour_rows_match_measured() {
    for (temp, wants) in TEMP_COLOURS {
        for (c, w) in COLOURS.iter().chain(OTHERS.iter()).zip(wants) {
            assert_table(*c, temp, 0.0, w, "temperature colour row");
        }
    }
}

#[test]
fn tint_colour_rows_match_measured() {
    for (tint, wants) in TINT_COLOURS {
        for (c, w) in COLOURS.iter().chain(OTHERS.iter()).zip(wants) {
            assert_table(*c, 0.0, tint, w, "tint colour row");
        }
    }
}

/// "0 and 255 stay put for every setting": pure black and pure white never move.
#[test]
fn pure_black_and_white_stay_put_at_every_setting() {
    for (temp, tint) in
        [(50.0, 0.0), (100.0, 0.0), (-50.0, 0.0), (-100.0, 0.0), (0.0, 50.0), (0.0, 100.0), (0.0, -50.0), (0.0, -100.0), (100.0, -100.0), (-100.0, 100.0)]
    {
        assert_table([0.0, 0.0, 0.0], temp, tint, [0.0, 0.0, 0.0], "pure black");
        assert_table([255.0, 255.0, 255.0], temp, tint, [255.0, 255.0, 255.0], "pure white");
    }
}

/// "Temperature 0 and Tint 0 give exactly today's output": the goldens of the current
/// Vibrance tests (crates/compose/src/tests.rs) must not move when the new sliders exist.
#[test]
fn neutral_temperature_and_tint_reproduce_todays_vibrance() {
    for (c, v, want) in [
        ([255.0, 0.0, 0.0], -100.0, [255.0, 137.0, 137.0]),
        ([128.0, 0.0, 0.0], -100.0, [128.0, 65.7, 65.7]),
        ([224.0, 176.0, 144.0], -100.0, [213.2, 197.4, 188.8]),
        ([64.0, 128.0, 192.0], -100.0, [124.4, 149.0, 185.0]),
        ([255.0, 128.0, 0.0], -50.0, [255.0, 152.0, 99.1]),
        ([251.0, 201.0, 0.0], -50.0, [251.0, 208.1, 97.4]),
    ] {
        let got = vibrance_255(c, v, 0.0, 0.0, 0.0);
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 0.6), "today's vibrance {c:?} at {v}: got {got:?}, want {want:?}");
    }
    for (c, s, want) in [
        ([255.0, 128.0, 0.0], -50.0, [220.7, 155.2, 129.4]),
        ([224.0, 176.0, 144.0], -50.0, [208.6, 183.9, 169.9]),
        ([64.0, 128.0, 192.0], 50.0, [0.0, 134.3, 218.7]),
        ([224.0, 176.0, 144.0], 100.0, [251.3, 158.5, 51.7]),
    ] {
        let got = vibrance_255(c, 0.0, s, 0.0, 0.0);
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 0.5), "today's saturation {c:?} at {s}: got {got:?}, want {want:?}");
    }
    // Vibrance and Saturation still apply around the neutral sliders.
    assert!(
        {
            let a = vibrance_255([64.0, 128.0, 192.0], 50.0, -50.0, 0.0, 0.0);
            (a[0] - 86.5).abs() <= 3.0 && (a[1] - 117.8).abs() <= 3.0 && (a[2] - 158.4).abs() <= 3.0
        },
        "vibrance then saturation unchanged"
    );
}

/// A slider between two measured values (Temperature 45, between the measured 40 and 50) lands
/// between their outputs: the response blends, it doesn't snap to either.
#[test]
fn a_slider_between_measured_values_lands_between_them() {
    for c in COLOURS.iter().chain(OTHERS.iter()) {
        let (lo, mid, hi) = (vibrance_255(*c, 0.0, 0.0, 40.0, 0.0), vibrance_255(*c, 0.0, 0.0, 45.0, 0.0), vibrance_255(*c, 0.0, 0.0, 50.0, 0.0));
        for (k, ((l, m), h)) in lo.iter().zip(mid).zip(hi).enumerate() {
            assert!(m >= l.min(h) - 0.5 && m <= l.max(h) + 0.5, "{c:?} channel {k}: 45 gives {mid:?}, 40 {lo:?}, 50 {hi:?}");
        }
        assert!(lo != hi, "{c:?}: 40 and 50 differ");
    }
}
