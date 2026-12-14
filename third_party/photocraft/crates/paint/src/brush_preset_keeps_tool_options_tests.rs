//! #17599: ordinary preset picks replace brush settings, preserving options-bar tool settings.

use super::{BrushPreset, BrushSettings, PresetCaptures, Smoothing};
use photocraft_color::BlendMode;

#[test]
fn ordinary_builtin_picks_keep_tool_options_and_replace_unlocked_brush_settings() {
    let presets = crate::presets::builtin_shared();
    for name in ["Grass", "Hard Round", "Chalk"] {
        let preset = crate::presets::find(&presets, name).unwrap();
        for pressure in [false, true] {
            let current = BrushSettings {
                size: 83.0,
                mode: BlendMode::Multiply,
                opacity: 0.5,
                flow: 0.6,
                pressure_size: pressure,
                pressure_opacity: !pressure,
                smoothing: Smoothing { enabled: true, amount: 0.37, pulled_string: true, ..Default::default() },
                noise: true,
                wet_edges: true,
                ..Default::default()
            };
            let mut expected = preset.brush.clone();
            expected.mode = current.mode;
            expected.opacity = current.opacity;
            expected.flow = current.flow;
            expected.pressure_size = current.pressure_size;
            expected.pressure_opacity = current.pressure_opacity;
            expected.smoothing = current.smoothing.clone();
            // #19307's basic round presets keep diameter; other presets restore theirs.
            if !preset.captures.size {
                expected.resize_with_dual_brush(current.size);
            }
            let picked = preset.picked_over(&current);
            assert_eq!(picked, expected, "{name}, pressure size {pressure}");
            assert_eq!(preset.picked_over(&picked), expected, "reselecting retains the same semantics");
        }
    }
}

#[test]
fn explicit_tool_capture_and_older_saved_presets_keep_applying_stored_options() {
    let preset = crate::presets::find(&crate::presets::builtin_shared(), "Grass").unwrap().clone();
    let current = BrushSettings { mode: BlendMode::Multiply, opacity: 0.5, flow: 0.6, pressure_size: true, pressure_opacity: true, ..Default::default() };
    let mut saved = serde_json::to_value(&preset).unwrap();
    saved.as_object_mut().unwrap().remove("captures");
    let legacy: BrushPreset = serde_json::from_value(saved).unwrap();
    let explicit = BrushPreset { captures: PresetCaptures { tool_settings: true, ..Default::default() }, ..preset.clone() };
    for preset in [legacy, explicit] {
        let picked = preset.picked_over(&current);
        let stored = &preset.brush;
        assert_eq!(
            (picked.mode, picked.opacity, picked.flow, picked.pressure_size, picked.pressure_opacity),
            (stored.mode, stored.opacity, stored.flow, stored.pressure_size, stored.pressure_opacity)
        );
    }
    let round_trip: BrushPreset = serde_json::from_value(serde_json::to_value(&preset).unwrap()).unwrap();
    assert_eq!(round_trip.picked_over(&current), preset.picked_over(&current), "explicit ordinary capture survives persistence");
}
