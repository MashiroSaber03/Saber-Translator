//! #17946: the options bar's lead (Home, the tool icon and its arrow) stands on the bar's line, centred like the
//! tool's options after it, not at the top of the bar.

use egui::Rect;
use egui_kittest::kittest::Queryable;

use crate::options_bar_mode_wheel_tests::{harness, mode_dropdown};
use crate::state::Tool;

#[test]
fn home_and_the_tool_icon_share_the_bars_centre_line() {
    let h = harness(Tool::Brush);
    let mode = mode_dropdown(&h);
    let home = h.get_by_label("Home").rect();
    // The toolbar has a Brush Tool button too; the options bar's is the one above the canvas.
    let tool = h.query_all_by_label("Brush Tool").map(|n| n.rect()).filter(|r| r.top() < mode.bottom()).collect::<Vec<Rect>>();
    let [tool] = tool[..] else { panic!("one Brush Tool icon in the options bar, got {tool:?}") };
    for (name, rect) in [("Home", home), ("tool icon", tool)] {
        assert!((rect.center().y - mode.center().y).abs() < 0.5, "{name} centre {} vs Mode {}", rect.center().y, mode.center().y);
    }
}
