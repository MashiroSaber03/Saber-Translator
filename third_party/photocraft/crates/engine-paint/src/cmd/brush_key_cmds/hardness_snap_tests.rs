//! #17694: ⇧[ / ⇧] from a hardness between two quarters go to the next quarter in the key's
//! direction, instead of first rounding to the nearest quarter and then skipping one.

use serde_json::json;

fn pressed(hardness: f32, command: &str) -> f32 {
    let mut s = crate::session();
    s.execute("tools.setBrush", json!({"brush": {"hardness": hardness}})).unwrap();
    s.execute(command, json!({})).unwrap();
    s.tools.brush.hardness
}

const DOWN: &str = "tools.decreaseBrushHardness";
const UP: &str = "tools.increaseBrushHardness";

#[test]
fn between_quarters_the_keys_go_to_the_next_quarter_in_their_direction() {
    for (hardness, command, want) in [(0.87, DOWN, 0.75), (0.63, UP, 0.75), (0.6, DOWN, 0.5), (0.1, UP, 0.25), (0.13, DOWN, 0.0), (0.99, UP, 1.0)] {
        assert_eq!(pressed(hardness, command), want, "{command} from {hardness}");
    }
}

#[test]
fn from_a_quarter_the_keys_step_one_quarter_and_clamp() {
    for (hardness, command, want) in [(0.75, UP, 1.0), (1.0, DOWN, 0.75), (0.0, UP, 0.25), (0.0, DOWN, 0.0), (1.0, UP, 1.0), (0.5, DOWN, 0.25), (0.25, UP, 0.5)]
    {
        assert_eq!(pressed(hardness, command), want, "{command} from {hardness}");
    }
}

/// A hardness typed as a whole percentage that lands a hair off a quarter still counts as that
/// quarter, so the key moves a whole quarter rather than to the quarter it already shows.
#[test]
fn a_quarter_typed_as_a_percentage_still_steps_a_whole_quarter() {
    for percent in [25.0f32, 50.0, 75.0] {
        let quarter = percent / 100.0;
        for nearly in [quarter - 1e-6, quarter + 1e-6] {
            assert_eq!(pressed(nearly, DOWN), quarter - 0.25, "{DOWN} from {nearly}");
            assert_eq!(pressed(nearly, UP), quarter + 0.25, "{UP} from {nearly}");
        }
    }
}
