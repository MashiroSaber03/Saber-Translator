//! The stack result's alpha (#18296): opaque wherever at least one layer has a pixel,
//! transparent where none has.

use super::*;

const MODES: [Stat; 11] = [
    Stat::Entropy,
    Stat::Kurtosis,
    Stat::Maximum,
    Stat::Mean,
    Stat::Median,
    Stat::Minimum,
    Stat::Range,
    Stat::Skewness,
    Stat::StandardDeviation,
    Stat::Summation,
    Stat::Variance,
];

/// Five layers over two pixels: the first is grey 200 at `alpha` on every layer, the second
/// is empty on every layer.
fn five_layers(alpha: f32) -> Vec<Vec<[f32; 4]>> {
    let grey = 200.0 / 255.0;
    (0..5).map(|_| vec![[grey, grey, grey, alpha], [0.0; 4]]).collect()
}

#[test]
fn half_transparent_samples_give_an_opaque_result_with_the_opaque_colour() {
    let half = five_layers(128.0 / 255.0);
    let opaque = five_layers(1.0);
    for mode in MODES {
        let out = combine(&half, mode);
        assert_eq!(out[0][3], 1.0, "{mode:?}");
        // Partly transparent samples count at full weight: the colour is what the same
        // samples give when opaque.
        assert_eq!(out[0], combine(&opaque, mode)[0], "{mode:?}");
        assert_eq!(out[1], [0.0; 4], "{mode:?}: a pixel empty on every layer stays transparent");
    }
}

#[test]
fn one_faint_sample_among_empty_layers_is_enough_for_an_opaque_result() {
    let layers = vec![vec![[0.0; 4]], vec![[0.25, 0.5, 0.75, 0.1]], vec![]];
    for mode in MODES {
        assert_eq!(combine(&layers, mode)[0][3], 1.0, "{mode:?}");
    }
    assert_eq!(combine(&layers, Stat::Mean)[0], [0.25, 0.5, 0.75, 1.0]);
}
