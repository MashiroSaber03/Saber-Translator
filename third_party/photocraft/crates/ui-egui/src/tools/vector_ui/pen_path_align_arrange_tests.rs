//! #12901: the Pen, Freeform Pen and Curvature Pen options bar shows the Path alignment and Path arrangement buttons
//! right after Path Operations. Their menus list the reference's entries in order, and every entry is greyed: with no
//! path, with a single component, and with several (the Pen tools select no components, so nothing would act).

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::test_input::harness;
use crate::PhotocraftApp;
use crate::state::Tool;

const PENS: [Tool; 3] = [Tool::Pen, Tool::FreeformPen, Tool::CurvaturePen];
const ALIGN: [&str; 6] =
    ["Align Left Edges", "Align Horizontal Centers", "Align Right Edges", "Align Top Edges", "Align Vertical Centers", "Align Bottom Edges"];
const DISTRIBUTE: [&str; 6] = [
    "Distribute Left Edges",
    "Distribute Horizontal Centers",
    "Distribute Right Edges",
    "Distribute Top Edges",
    "Distribute Vertical Centers",
    "Distribute Bottom Edges",
];
const SPACING: [&str; 2] = ["Distribute Horizontally", "Distribute Vertically"];
const ARRANGE: [&str; 4] = ["Bring Shape To Front", "Bring Shape Forward", "Send Shape Backward", "Send Shape To Back"];

/// The Work Path with `n` closed triangles side by side (`n` = 0: no path).
fn work_path(h: &mut Harness<'static, Box<PhotocraftApp>>, n: usize) {
    if n == 0 {
        return;
    }
    let subpaths: Vec<_> = (0..n)
        .map(|i| {
            let x = 10.0 + 50.0 * i as f64;
            json!({"closed": true, "knots": [[x, 10.0], [x + 40.0, 10.0], [x + 20.0, 60.0]]})
        })
        .collect();
    h.state_mut().run("path.set", json!({"name": "work", "path": {"subpaths": subpaths}})).unwrap();
    h.run_steps(3);
}

/// The vertical centre and the left and right edges of the bar button labelled `label`.
fn button(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> (f32, f32, f32) {
    let r = h.get_by_label(label).rect();
    (r.center().y, r.left(), r.right())
}

#[test]
fn the_two_buttons_follow_path_operations_on_every_pen() {
    for tool in PENS {
        let h = harness(tool);
        let (ops_y, _, ops_right) = button(&h, "Path operations");
        let (align_y, align_left, align_right) = button(&h, "Path alignment");
        let (arrange_y, arrange_left, _) = button(&h, "Path arrangement");
        assert!(ops_right <= align_left && align_right <= arrange_left, "{tool:?}: operations, alignment, arrangement in order");
        assert!((align_y - ops_y).abs() < 4.0 && (arrange_y - ops_y).abs() < 4.0, "{tool:?}: on the bar's row");
    }
}

#[test]
fn the_alignment_menu_lists_the_entries_in_order_all_greyed() {
    for tool in PENS {
        let mut h = harness(tool);
        for components in [0, 1, 2] {
            if components != 0 {
                h.key_press(egui::Key::Escape);
                h.run_steps(4);
                assert!(h.query_by_label("Align Left Edges").is_none(), "{tool:?}: the previous menu closed");
            }
            work_path(&mut h, components);
            h.get_by_label("Path alignment").click();
            h.run_steps(4);
            let mut last = f32::MIN;
            for heading in ["Align:", "Distribute:", "Distribute Spacing:"] {
                let y = h.get_by_label(heading).rect().top();
                assert!(y > last, "{tool:?}, {components}: {heading} after the one before");
                last = y;
            }
            let mut previous: Option<egui::Rect> = None;
            for name in ALIGN.iter().chain(&DISTRIBUTE).chain(&SPACING) {
                let node = h.get_by_label(name);
                assert!(node.accesskit_node().is_disabled(), "{tool:?}, {components} components: {name} greyed");
                let rect = node.rect();
                if let Some(p) = previous {
                    assert!(rect.top() >= p.top(), "{tool:?}: {name} in order");
                }
                previous = Some(rect);
            }
            assert!(h.query_by_label("Align To:").is_some(), "{tool:?}: Align To:");
        }
    }
}

#[test]
fn the_arrangement_menu_lists_the_four_entries_in_order_all_greyed() {
    for tool in PENS {
        let mut h = harness(tool);
        for components in [0, 1, 2] {
            if components != 0 {
                h.key_press(egui::Key::Escape);
                h.run_steps(4);
                assert!(h.query_by_label("Bring Shape To Front").is_none(), "{tool:?}: the previous menu closed");
            }
            work_path(&mut h, components);
            h.get_by_label("Path arrangement").click();
            h.run_steps(4);
            let mut last = f32::MIN;
            for name in ARRANGE {
                let node = h.get_by_label(name);
                assert!(node.accesskit_node().is_disabled(), "{tool:?}, {components} components: {name} greyed");
                assert!(node.rect().top() > last, "{tool:?}: {name} in order");
                last = node.rect().top();
            }
        }
    }
}

#[test]
fn a_click_on_a_greyed_entry_changes_nothing() {
    let mut h = harness(Tool::Pen);
    work_path(&mut h, 2);
    let before = h.state().session.active().unwrap().history.past_len();
    h.get_by_label("Path arrangement").click();
    h.run_steps(4);
    h.get_by_label("Bring Shape To Front").click();
    h.run_steps(4);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), before, "no History step");
    assert_eq!(h.state().ui.tool, Tool::Pen);
}
