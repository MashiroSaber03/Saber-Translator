//! Guide context menus use the existing selection without changing it.

use super::{AppHarness, centred_guide_app, click, guide_on_screen, harness, right_click, selected};
use crate::canvas_tool_menu::{GUIDE_CLEAR, GUIDE_EDIT, MenuKind, entry_enabled};
use serde_json::json;

fn right_click_guide(h: &mut AppHarness) {
    let at = guide_on_screen(h);
    right_click(h, at);
    let menu = h.state().ui.canvas_tool_menu.as_ref().expect("the right-click opens a menu");
    assert_eq!(menu.kind, MenuKind::Guide);
}

fn selected_rows_are_enabled(h: &AppHarness, expected: bool) {
    let app = h.state();
    let menu = app.ui.canvas_tool_menu.as_ref().expect("the guide menu is open");
    for row in [GUIDE_EDIT, GUIDE_CLEAR] {
        assert_eq!(entry_enabled(app, menu, row), expected, "{row}");
    }
}

#[test]
fn right_clicking_an_unselected_guide_does_not_enable_selection_actions() {
    let mut h = harness(centred_guide_app());
    assert_eq!(selected(h.state()), None);
    right_click_guide(&mut h);
    assert_eq!(selected(h.state()), None);
    selected_rows_are_enabled(&h, false);
}

#[test]
fn guide_menu_keeps_the_current_selection_on_each_guide() {
    let mut h = harness(centred_guide_app());
    click(h.state_mut(), 100.0, 70.0);
    assert_eq!(selected(h.state()), Some((true, 0)));
    right_click_guide(&mut h);
    assert_eq!(selected(h.state()), Some((true, 0)));
    selected_rows_are_enabled(&h, true);

    let mut app = centred_guide_app();
    app.run("view.newGuide", json!({"orientation": "horizontal", "position": 30})).unwrap();
    let mut h = harness(app);
    click(h.state_mut(), 60.0, 30.0);
    assert_eq!(selected(h.state()), Some((false, 0)));
    right_click_guide(&mut h);
    assert_eq!(selected(h.state()), Some((false, 0)));
    selected_rows_are_enabled(&h, true);
}
