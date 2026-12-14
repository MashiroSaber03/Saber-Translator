//! #14950 — BUG-LAYER-STYLE-OUTER-GLOW-SIZE-ONE.
//!
//! Measured on the issue's test document: 400 × 300 px, 72 ppi, RGB 8 bit, white Background, an
//! orange (255, 128, 0) pixel layer covering x 100..299, y 75..224. Outer Glow black, Normal,
//! Opacity 100 %, Noise 0, Technique Softer, Spread 0, Contour Linear, Range 50. The issue's
//! table is the R channel of the flattened image read outwards from a layer edge: 255 is the white
//! backdrop (no glow), 0 is a full black glow. The layer itself is not covered by its glow: it
//! paints over it.

use super::*;

const DOC_W: usize = 400;
const DOC_H: usize = 300;

/// The layer's alpha over the whole document: solid over x 100..=299, y 75..=224.
fn document_shape() -> Map {
    let mut m = Map::new(DOC_W, DOC_H, 0.0);
    for y in 75..=224 {
        for x in 100..=299 {
            m.v[y * DOC_W + x] = 1.0;
        }
    }
    m
}

/// The issue's Outer Glow settings: black, Normal, 100 %, Softer, Spread `spread`, Range 50 %.
fn glow(size: f32, spread: f32) -> Glow {
    Glow {
        common: photocraft_doc::FxCommon::new(BlendMode::Normal, 1.0),
        paint: FxPaint::Color(photocraft_color::Color::BLACK),
        technique: GlowTechnique::Softer,
        spread,
        size,
        contour: Contour::Linear,
        anti_alias: false,
        range: 0.5,
        jitter: 0.0,
        noise: 0.0,
        source: GlowSource::Edge,
    }
}

fn map(size: f32, spread: f32) -> Map {
    glow_map(&document_shape(), &glow(size, spread), false, (0, 0))
}

/// What `glow_map` paints for an outer Softer glow through the plain box blur, the path every
/// glow but Size 1 / Spread 0 takes, with today's Range transfer. The guards below compare with
/// it instead of pinned numbers, so they follow this PR's gate and not the transfer, which main
/// retunes on its own (#15871).
fn plain_blur_map(shape: &Map, g: &Glow) -> Map {
    let (r, bw) = spread_split(g.size, g.spread);
    let mut m = dilate(shape, r);
    blur(&mut m, bw);
    super::paint::apply_lut(m, glow_paint_lut(g, false))
}

/// The Size 1 map: the published taps, then the same Range transfer.
fn size_one_map(shape: &Map, g: &Glow) -> Map {
    let mut m = shape.clone();
    super::blur::size_one_blur(&mut m);
    super::paint::apply_lut(m, glow_paint_lut(g, false))
}

/// The R channel of the white backdrop under a black Normal outer glow of coverage `c`.
fn r(c: f32) -> f32 {
    255.0 * (1.0 - c)
}

/// The twelve R values outwards from each of the four edges, in the order the issue reads them:
/// top = column x 200 from y 74 up, left = row y 150 from x 99 left, bottom = column x 200 from
/// y 225 down, right = row y 150 from x 300 right.
fn ramps(m: &Map) -> [Vec<f32>; 4] {
    let line = |first: (i64, i64), step: (i64, i64)| (0..12).map(|k| r(m.get(first.0 + k * step.0, first.1 + k * step.1))).collect();
    [line((200, 74), (0, -1)), line((99, 150), (-1, 0)), line((200, 225), (0, 1)), line((300, 150), (1, 0))]
}

/// Assert the R ramp of every edge against `want`, within 2.5 levels (the issue measures these
/// profiles to 2 levels; the widest gap today is 2.1, from the Range LUT's 4096-step table).
fn assert_edges(m: &Map, want: &[f32], what: &str) {
    let [top, left, bottom, right] = ramps(m);
    for (side, g) in ["top", "left", "bottom", "right"].iter().zip([top.as_slice(), left.as_slice(), bottom.as_slice(), right.as_slice()]) {
        for (d, w) in want.iter().enumerate() {
            assert!((g[d] - *w).abs() <= 2.5, "{what}, {side} edge, {d} px out: {} vs measured {w}", g[d]);
        }
    }
}

/// Done when: Size 1 puts R 128 (within 2 levels) on the first pixel outside every edge and leaves
/// the second one at the backdrop's own 255. Today `glow_map` blurs the layer alpha with a width-1
/// box, which is the identity, so the glow stays the hard alpha and never reaches past the edge:
/// every pixel outside stays 255.
#[test]
fn size_one_draws_the_measured_ring() {
    let m = map(1.0, 0.0);
    assert_edges(&m, &[128.0, 255.0], "Size 1");
    // The pixels the issue names: (200, 74), (200, 225), (99, 150), (300, 150), and the ones after.
    for (x, y) in [(200i64, 74), (200, 225), (99, 150), (300, 150)] {
        assert!((r(m.get(x, y)) - 128.0).abs() <= 2.0, "({x},{y}): {} vs measured 128", r(m.get(x, y)));
    }
    for (x, y) in [(200i64, 73), (200, 226), (98, 150), (301, 150)] {
        assert!((r(m.get(x, y)) - 255.0).abs() <= 2.0, "({x},{y}): {} vs measured 255", r(m.get(x, y)));
    }
    // Nothing lands on the backdrop beyond the glow's one pixel.
    assert_eq!(m.get(200, 70), 0.0, "the ring is one pixel wide");
}

/// Done when: Size 0, 3 and 10 keep the measured profiles (they already match today). The widest
/// gap here is 2.1 levels at Size 10, two pixels out — the Range LUT is a 4096-step table — so the
/// tolerance is 2.5 rather than the issue's 2.
#[test]
fn sizes_zero_three_and_ten_keep_the_measured_profiles() {
    let table: [(f32, &[f32]); 3] =
        [(0.0, &[255.0]), (3.0, &[86.0, 199.0, 255.0]), (10.0, &[26.0, 72.0, 113.0, 148.0, 179.0, 204.0, 225.0, 240.0, 250.0, 255.0])];
    for (size, want) in table {
        assert_edges(&map(size, 0.0), want, &format!("Size {size}"));
    }
}

/// Every other case keeps its map: the Size 1 kernel is taken only by the Softer Outer Glow of
/// Size 1 with Spread 0. Sizes 0, 0.5, 1.5, 2, 3, 10, 20 and 250 still take the plain blur, and
/// the Precise technique at Size 1, a Size 1 glow with Spread 50 % and the Inner Glow of Size 1
/// (main's #14924 arm, re-pinned below) keep the maps `glow_map` gave on main before the fix.
#[test]
fn other_cases_are_unchanged() {
    for size in [0.0, 0.5, 1.5, 2.0, 3.0, 10.0, 20.0, 250.0] {
        let want = plain_blur_map(&document_shape(), &glow(size, 0.0));
        assert_eq!(bit_hash(&map(size, 0.0)), bit_hash(&want), "the Size {size} outer glow left the plain blur");
    }
    // Below Size 1 the blur is still the identity: nothing reaches past the edge.
    for size in [0.0, 0.5] {
        assert_eq!(map(size, 0.0).get(200, 74), 0.0, "Size {size} reaches no pixel outside the layer");
    }
    // The Precise technique at Size 1 is not measured: today it still ends at the layer edge.
    let precise = glow_map(&document_shape(), &Glow { technique: GlowTechnique::Precise, ..glow(1.0, 0.0) }, false, (0, 0));
    assert_eq!(precise.get(200, 74), 0.5, "Precise Size 1 keeps its measured 0.5 at the edge");
    assert_eq!(precise.get(200, 73), 0.0, "and nothing beyond it");
    assert_eq!(bit_hash(&precise), 0x6a8e_83ba_430a_c571, "the Precise Size 1 map moved");
    assert_eq!(
        bit_hash(&glow_map(&document_shape(), &Glow { technique: GlowTechnique::Precise, ..glow(10.0, 0.0) }, false, (0, 0))),
        0xeb92_52e0_0904_52f1,
        "the Precise Size 10 map moved"
    );
    // Size 1 with Spread 50 % is not measured either: today a hard 1 px ring.
    let spread = map(1.0, 0.5);
    assert_eq!(spread.get(200, 74), 1.0, "a spread Size 1 glow keeps its hard ring");
    assert_eq!(spread.get(200, 73), 0.0);
    assert_eq!(bit_hash(&spread), 0xac14_bc4f_e034_6225, "the spread Size 1 map moved");
    // The Inner Glow of Size 1 (#14924) landed on main after these pins were written: its Softer
    // Edge arm now takes the same Size 1 taps, a quarter coverage on the first pixel inside the
    // edge that Range 50 % doubles to a half. Re-pinned to main's map; this branch's `!inner`
    // gate must not move it from there.
    let inner = glow_map(&document_shape(), &glow(1.0, 0.0), true, (0, 0));
    assert_eq!(inner.get(200, 75), 0.5, "the inner glow of Size 1 keeps main's #14924 ring");
    assert_eq!(bit_hash(&inner), 0x257e_c850_ed34_6225, "the Size 1 inner glow map moved off main's #14924 map");
    assert_eq!(bit_hash(&glow_map(&document_shape(), &glow(7.0, 0.0), true, (0, 0))), 0x8af6_374a_dbf8_ef49, "the Size 7 inner glow map moved");
}

/// The issue's rectangle at a constant alpha other than 1: the reviewer's input is the same
/// rectangle with alpha 0.5 (a semi-transparent layer), and `aa_rect` is the anti-aliased variant
/// with half-alpha edge columns.
fn alpha_rect(alpha: f32) -> Map {
    let mut m = Map::new(DOC_W, DOC_H, 0.0);
    for y in 75..=224 {
        for x in 100..=299 {
            m.v[y * DOC_W + x] = alpha;
        }
    }
    m
}

/// The issue's rectangle with anti-aliased left and right edges: half-alpha columns at x 100 and
/// x 299, solid between.
fn aa_rect() -> Map {
    let mut m = Map::new(DOC_W, DOC_H, 0.0);
    for y in 75..=224 {
        m.v[y * DOC_W + 100] = 0.5;
        m.v[y * DOC_W + 299] = 0.5;
        for x in 101..=298 {
            m.v[y * DOC_W + x] = 1.0;
        }
    }
    m
}

/// Assert a coverage within 1e-6: the Range transfer is a 4096-step table, so a value can land a
/// fraction of a step away from its exact number.
fn assert_cov(got: f32, want: f32, what: &str) {
    assert!((got - want).abs() <= 1e-6, "{what}: {got:.8} vs {want:.8}");
}

/// Assert a relation between two coverages within 1e-3: both go through the 4096-step Range
/// table, whose interpolation keeps a ratio only to a fraction of a step.
fn assert_near(got: f32, want: f32, what: &str) {
    assert!((got - want).abs() <= 1e-3, "{what}: {got:.8} vs {want:.8}");
}

/// The review thread on this PR names its input and its two numbers: the issue's rectangle with
/// alpha 0.5 at the gated Size 1 / Spread 0. The first pixel outside the edge was coverage 0
/// before this PR, the 1/4-1/2-1/4 convolution puts 0.125 there, and the default Range 50 %
/// doubles it to 0.25. All three are exact here, so the deviation from the issue's "not measured:
/// Size 1 on semi-transparent or anti-aliased pixels ... keep today's behaviour" line is pinned in
/// one place: a later source-alpha gate in either compositor turns this test red.
///
/// Today's values, measured in this worktree with the Size 1 branch of `glow_map` disabled (so the
/// width-1 blur ran): half-alpha rectangle (200, 74) = 0.0, (200, 75) = 0.99987793, map hash
/// 0xd0e6bf61d9737225; anti-aliased rectangle (99, 150) = 0.0, (200, 74) = 0.0, map hash
/// 0xf9ae492cac9e7225. The `other_sizes` test below pins those same maps where this PR does not
/// reach them.
#[test]
fn size_one_at_half_alpha_adds_the_quarter_ramp_of_the_review() {
    let mut raw = alpha_rect(0.5);
    super::blur::size_one_blur(&mut raw);
    assert_eq!(raw.get(200, 74), 0.125, "one quarter of the 0.5 alpha, one pixel above the edge");
    assert_eq!(raw.get(199, 74), 0.125, "the same at another top-edge pixel");
    assert_eq!(raw.get(200, 75), 0.375, "the edge pixel itself loses a quarter of its own alpha");

    let solid_ring = map(1.0, 0.0).get(200, 74);
    let m = glow_map(&alpha_rect(0.5), &glow(1.0, 0.0), false, (0, 0));
    assert_eq!(bit_hash(&m), bit_hash(&size_one_map(&alpha_rect(0.5), &glow(1.0, 0.0))), "the half-alpha map is the Size 1 taps through Range");
    assert_near(m.get(200, 74), 0.5 * solid_ring, "half-alpha rectangle, 1 px out: half the solid layer's ring");
    assert_cov(m.get(200, 73), 0.0, "half-alpha rectangle, 2 px out");
    assert_near(m.get(200, 75), 3.0 * m.get(200, 74), "half-alpha rectangle, the edge pixel: three times the pixel outside");

    // Anti-aliased edges: the half-alpha column lights the pixel outside it, while the solid part
    // of the same layer keeps the measured ring (0.25 raw, about 0.5 after Range).
    let aa = glow_map(&aa_rect(), &glow(1.0, 0.0), false, (0, 0));
    assert_eq!(bit_hash(&aa), bit_hash(&size_one_map(&aa_rect(), &glow(1.0, 0.0))), "the anti-aliased map is the Size 1 taps through Range");
    assert_near(aa.get(99, 150), 0.5 * solid_ring, "anti-aliased column, 1 px out");
    assert_cov(aa.get(98, 150), 0.0, "anti-aliased column, 2 px out");
    assert_eq!(aa.get(200, 74), solid_ring, "the solid top edge of the same layer");
}

/// The Size 1 branch is the only line this PR reads those inputs: the same semi-transparent and
/// anti-aliased shapes keep the plain blur at every other Size.
#[test]
fn half_alpha_and_anti_aliased_input_keeps_todays_maps_at_other_sizes() {
    let soft = alpha_rect(0.5);
    for size in [0.5, 1.5, 3.0, 10.0] {
        let want = plain_blur_map(&soft, &glow(size, 0.0));
        assert_eq!(bit_hash(&glow_map(&soft, &glow(size, 0.0), false, (0, 0))), bit_hash(&want), "the Size {size} half-alpha map left the plain blur");
    }
    let aa = aa_rect();
    for size in [0.5, 3.0] {
        let want = plain_blur_map(&aa, &glow(size, 0.0));
        assert_eq!(bit_hash(&glow_map(&aa, &glow(size, 0.0), false, (0, 0))), bit_hash(&want), "the Size {size} anti-aliased map left the plain blur");
    }
    // The falloff these inputs get at Size 3 is the tent's, not the Size 1 ramp: it still reaches
    // two pixels out, where the Size 1 taps stop after one.
    let three = glow_map(&soft, &glow(3.0, 0.0), false, (0, 0));
    assert!(three.get(200, 73) > 0.0, "Size 3, half alpha, 2 px out still glows");
    assert!(three.get(200, 74) > three.get(200, 73), "Size 3, half alpha, falls off outwards");
    let aa_three = glow_map(&aa, &glow(3.0, 0.0), false, (0, 0));
    assert!(aa_three.get(98, 150) > 0.0, "Size 3, anti-aliased column, 2 px out still glows");
}

/// A hash over every coverage value of a map: the map is bit-for-bit unchanged iff this is.
fn bit_hash(m: &Map) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in &m.v {
        h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
