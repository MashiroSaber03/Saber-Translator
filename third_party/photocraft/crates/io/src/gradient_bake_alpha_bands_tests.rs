//! #17546: the Gradient tool opts into a continuous opacity ramp without changing other bakes.
use super::{Method, bake, bake_with_linear_alpha};
use photocraft_color::Color;

const METHODS: [Method; 3] = [Method::Classic, Method::Perceptual, Method::Linear];

fn opacity_at(stops: &[(f32, Color)], t: f32) -> f32 {
    if t <= stops.first().unwrap().0 {
        return stops.first().unwrap().1.alpha;
    }
    for pair in stops.windows(2) {
        let [(t0, a), (t1, b)] = pair else { continue };
        if t <= *t1 {
            return a.alpha + (b.alpha - a.alpha) * (t - t0) / (t1 - t0);
        }
    }
    stops.last().unwrap().1.alpha
}

#[test]
fn tool_alpha_fades_without_nearest_stop_bands() {
    // The command's opacity merger materializes four intervals before the method bake.
    let ramp: Vec<_> = (0..=4).map(|i| (i as f32 / 4.0, Color::rgba(0.0, 0.0, 0.0, 1.0 - i as f32 / 4.0))).collect();
    for method in METHODS {
        for smoothness in [0.0, 0.5, 1.0] {
            let baked = bake_with_linear_alpha(ramp.clone(), &[], smoothness, method);
            let row: Vec<_> = (0..=20).map(|i| ((1.0 - opacity_at(&baked, i as f32 / 20.0)) * 255.0).round() as i32).collect();
            assert!(row.windows(2).all(|pair| pair[1] > pair[0] && pair[1] - pair[0] <= 40), "{method:?}, smoothness {smoothness}: {row:?}");
        }
    }
}

#[test]
fn the_opt_in_preserves_opaque_colours_and_the_legacy_bake() {
    let positions = [0.0, 0.3, 1.0];
    let colours = [[0.9, 0.1, 0.2], [0.2, 0.8, 0.1], [0.1, 0.3, 0.9]];
    for method in [Method::Classic, Method::Perceptual, Method::Linear, Method::Smooth] {
        for smoothness in [0.0, 0.5, 1.0] {
            let opaque: Vec<_> = positions.into_iter().zip(colours).map(|(t, [r, g, b])| (t, Color::rgba(r, g, b, 1.0))).collect();
            assert_eq!(bake_with_linear_alpha(opaque.clone(), &[0.25, 0.75], smoothness, method), bake(opaque, &[0.25, 0.75], smoothness, method));

            let translucent: Vec<_> = positions.into_iter().zip(colours).zip([1.0, 0.4, 0.0]).map(|((t, [r, g, b]), a)| (t, Color::rgba(r, g, b, a))).collect();
            let old = bake(translucent.clone(), &[0.25, 0.75], smoothness, method);
            let new = bake_with_linear_alpha(translucent, &[0.25, 0.75], smoothness, method);
            assert_eq!(old.len(), new.len());
            for ((old_t, old), (new_t, new)) in old.iter().zip(&new) {
                assert_eq!(old_t, new_t);
                assert_eq!((old.mode, old.c), (new.mode, new.c), "only alpha changes");
                assert!([1.0, 0.4, 0.0].contains(&old.alpha), "the legacy bake still takes a supplied stop's alpha");
            }
        }
    }
}

#[test]
fn direct_alpha_keeps_independent_positions_and_constant_opacity() {
    for method in METHODS {
        let stops = vec![(0.0, Color::rgba(0.9, 0.1, 0.2, 1.0)), (0.37, Color::rgba(0.2, 0.8, 0.1, 0.2)), (1.0, Color::rgba(0.1, 0.3, 0.9, 0.6))];
        let baked = bake_with_linear_alpha(stops, &[0.2, 0.8], 1.0, method);
        for (t, colour) in &baked {
            let expected = if *t <= 0.37 { 1.0 - 0.8 * t / 0.37 } else { 0.2 + 0.4 * (t - 0.37) / 0.63 };
            assert!((colour.alpha - expected).abs() < 1e-6, "{method:?}, {t}: {} vs {expected}", colour.alpha);
        }
        let flat = bake_with_linear_alpha(vec![(0.0, Color::rgba(0.1, 0.2, 0.3, 0.4)), (1.0, Color::rgba(0.7, 0.8, 0.9, 0.4))], &[], 1.0, method);
        assert!(flat.iter().all(|(_, c)| c.alpha == 0.4));
    }
}

#[test]
fn empty_single_and_duplicate_stops_stay_bounded() {
    for method in METHODS {
        assert!(bake_with_linear_alpha(Vec::new(), &[], 1.0, method).is_empty());
        let lone = vec![(0.5, Color::rgba(0.2, 0.3, 0.4, 0.6))];
        assert_eq!(bake_with_linear_alpha(lone.clone(), &[], 1.0, method), lone);
        let duplicate = vec![
            (0.0, Color::rgba(0.0, 0.0, 0.0, 1.0)),
            (0.5, Color::rgba(0.0, 0.0, 0.0, 0.6)),
            (0.5, Color::rgba(0.0, 0.0, 0.0, 0.2)),
            (1.0, Color::rgba(0.0, 0.0, 0.0, 0.0)),
        ];
        let baked = bake_with_linear_alpha(duplicate, &[], 1.0, method);
        assert!(baked.len() <= 97);
        assert!(baked.iter().all(|(_, c)| c.alpha.is_finite() && (0.0..=1.0).contains(&c.alpha)));
    }
}

#[test]
fn hostile_legacy_coverage_keeps_the_existing_bake() {
    for method in METHODS {
        for (position, alpha) in [(0.0, f32::NAN), (0.0, f32::INFINITY), (0.0, -0.5), (0.0, 1.5), (f32::NAN, 0.5), (f32::INFINITY, 0.5)] {
            let stops = vec![(position, Color::rgba(0.1, 0.2, 0.3, alpha)), (1.0, Color::rgba(0.7, 0.8, 0.9, 0.0))];
            let old = bake(stops.clone(), &[], 1.0, method);
            let new = bake_with_linear_alpha(stops, &[], 1.0, method);
            assert_eq!(old.len(), new.len());
            for ((old_t, old), (new_t, new)) in old.iter().zip(&new) {
                assert_eq!(old_t.to_bits(), new_t.to_bits());
                assert_eq!(old.mode, new.mode);
                assert_eq!(old.c.map(f32::to_bits), new.c.map(f32::to_bits));
                assert_eq!(old.alpha.to_bits(), new.alpha.to_bits());
            }
        }
    }
}
