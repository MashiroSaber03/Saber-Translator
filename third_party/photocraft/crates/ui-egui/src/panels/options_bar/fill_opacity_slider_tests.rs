//! #17741: the Paint Bucket's Opacity field has the arrow that opens a 1..100 % slider; dragging it sets the field
//! live and adds no history state.

use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};

use crate::options_bar_mode_wheel_tests::harness;
use crate::state::Tool;

#[test]
fn the_opacity_arrow_opens_a_slider_that_sets_the_field_without_a_history_step() {
    let mut h = harness(Tool::PaintBucket);
    h.run_steps(4);
    // The options bar's Opacity field is the highest one; the Layers panel has its own further down. The arrow sits inside its frame.
    let field = h
        .query_all_by_role(Role::SpinButton)
        .filter(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Opacity"))
        .map(|n| n.rect())
        .min_by(|a, b| a.top().total_cmp(&b.top()))
        .expect("the Paint Bucket bar has an Opacity field");
    let sliders = h.query_all_by_role(Role::Slider).count();
    let arrow = h
        .query_all_by_role_and_label(Role::Button, "Slider")
        .map(|n| n.rect())
        .find(|r| field.contains_rect(*r))
        .expect("the Opacity field has the slider arrow beside it");
    h.hover_at(arrow.center());
    h.drag_at(arrow.center());
    h.drop_at(arrow.center());
    h.run_steps(4);
    assert_eq!(h.query_all_by_role(Role::Slider).count(), sliders + 1, "the arrow opens the slider");
    let past = h.state().session.active().unwrap().history.past_len();
    let before = h.state().ui.tool_options.fill_opacity;
    let track = h.query_all_by_role(Role::Slider).map(|n| n.rect()).min_by(|a, b| a.top().total_cmp(&b.top())).unwrap();
    let at = egui::pos2(track.left() + track.width() * 0.25, track.center().y);
    h.hover_at(at);
    h.drag_at(at);
    h.run_steps(2);
    h.drop_at(at);
    h.run_steps(2);
    let after = h.state().ui.tool_options.fill_opacity;
    assert!(after < before && (1.0..=100.0).contains(&after), "dragging left lowers the field from {before}, got {after}");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), past, "no history state");
}
