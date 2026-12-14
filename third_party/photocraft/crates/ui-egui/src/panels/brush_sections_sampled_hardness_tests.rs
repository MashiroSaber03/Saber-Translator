//! #17600: Brush Settings › Brush Tip Shape › Hardness applies to a computed round tip only. With a sampled tip the
//! row is disabled, its field is empty and its slider has no value, and the stored hardness is kept for a round tip.

use super::*;
use crate::theme::AppTheme;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use photocraft_engine::paint::GrayTile;

const TIP_SHAPE: usize = 0;

struct State {
    app: Box<PhotocraftApp>,
    brush: BrushSettings,
}

fn harness(brush: BrushSettings) -> Harness<'static, State> {
    let mut ready = false;
    let state = State { app: PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default()), brush };
    let mut h = Harness::builder().with_context(state.app.ctx().clone()).with_size(vec2(340.0, 1400.0)).build_ui_state(
        move |ui, state: &mut State| {
            if !ready {
                PhotocraftApp::setup_context(ui.ctx(), AppTheme::pro_medium());
                ready = true;
                return;
            }
            section_body(&mut state.app, ui, &mut state.brush, TIP_SHAPE, Tool::Brush);
        },
        state,
    );
    h.run_steps(3);
    h
}

fn sampled() -> TipShape {
    TipShape::Sampled(GrayTile::from_fn(12, 10, |x, y| ((x + y) % 3) as f32 / 2.0))
}

fn brush(tip: TipShape, hardness: f32) -> BrushSettings {
    let mut b = BrushSettings { hardness, ..BrushSettings::default() };
    b.tip = tip.into();
    b
}

/// The Hardness row's control of `role`: its disabled state and the value it shows.
fn hardness(h: &Harness<'static, State>, role: Role) -> (bool, Option<f64>) {
    let node = h
        .query_all_by_role(role)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Hardness")))
        .unwrap_or_else(|| panic!("a {role:?} named Hardness"));
    let node = node.accesskit_node();
    (node.is_disabled(), node.numeric_value())
}

#[test]
fn a_sampled_tip_shows_a_disabled_hardness_row_without_a_value() {
    let h = harness(brush(sampled(), 0.37));
    for role in [Role::SpinButton, Role::Slider] {
        let (disabled, value) = hardness(&h, role);
        assert!(disabled, "{role:?} is disabled for a sampled tip");
        assert_eq!(value, None, "{role:?} shows no value for a sampled tip");
    }
}

#[test]
fn a_round_tip_shows_a_live_hardness_row_with_its_value() {
    let h = harness(brush(TipShape::Round, 0.37));
    for role in [Role::SpinButton, Role::Slider] {
        let (disabled, value) = hardness(&h, role);
        assert!(!disabled, "{role:?} is live for a round tip");
        assert_eq!(value, Some(37.0), "{role:?} shows the round tip's hardness");
    }
}

#[test]
fn showing_a_sampled_tip_keeps_the_stored_hardness_for_a_later_round_tip() {
    let mut h = harness(brush(sampled(), 0.37));
    h.run_steps(3);
    assert_eq!(h.state().brush.hardness, 0.37, "showing a sampled tip leaves the stored hardness alone");
    h.state_mut().brush.tip = TipShape::Round.into();
    h.run_steps(3);
    assert_eq!(hardness(&h, Role::SpinButton), (false, Some(37.0)), "the round tip shows the kept hardness again");
}
