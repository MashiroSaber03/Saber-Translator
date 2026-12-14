//! #19801: while the active layer's mask is shown alone in black and white (`view.layerMask
//! {mode:"gray"}`, Alt+click on the mask thumbnail), the Layers panel's blend mode, Opacity and
//! Fill are greyed out and refuse input, as in Photoshop. The normal and overlay views leave them
//! live, and leaving the black and white view makes them live again.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, state::Tool};

/// A document with a Background and a pixel layer that has a layer mask, that layer active, the
/// Move tool active, in the real window.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.run("layer.new.layer", json!({"name": "Green"})).unwrap();
        app.run("layer.layerMask.revealAll", json!({})).unwrap();
        app.ui.tool = Tool::Move;
        app
    });
    h.run_steps(8);
    h
}

/// The Layers panel's three fields (the ones in its top two rows), by their accessible names.
const FIELDS: [(Role, &str); 3] = [(Role::ComboBox, "Blend Mode"), (Role::SpinButton, "Opacity"), (Role::SpinButton, "Fill")];

/// Whether each field is disabled, as assistive technology reads it.
fn disabled(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<(&'static str, bool)> {
    FIELDS
        .iter()
        .map(|(role, name)| {
            let node = h.get_by_role_and_label(*role, name);
            (*name, node.accesskit_node().is_disabled())
        })
        .collect()
}

fn assert_all(h: &Harness<'_, Box<PhotocraftApp>>, want: bool, when: &str) {
    for (name, is_disabled) in disabled(h) {
        assert_eq!(is_disabled, want, "{name} {when}");
    }
}

fn view(h: &mut Harness<'_, Box<PhotocraftApp>>, mode: &str) {
    h.state_mut().run("view.layerMask", json!({"mode": mode})).unwrap();
    h.run_steps(3);
}

#[test]
fn the_black_and_white_mask_view_greys_blend_opacity_and_fill() {
    let mut h = harness();
    assert_all(&h, false, "in the normal view");

    view(&mut h, "gray");
    assert_all(&h, true, "while the mask is shown alone in black and white");

    // The view's own state: the layer is not the Background, so it is the view that greys them.
    let st = h.state().session.active().unwrap();
    assert!(!st.doc.is_background(st.active_layer.unwrap()), "the active layer is an ordinary layer");
}

#[test]
fn the_overlay_view_leaves_the_fields_live() {
    let mut h = harness();
    view(&mut h, "overlay");
    assert_all(&h, false, "in the overlay view");
}

#[test]
fn leaving_the_black_and_white_view_makes_the_fields_live_again() {
    // `\` from the black and white view returns to the normal composite.
    let mut h = harness();
    view(&mut h, "gray");
    assert_all(&h, true, "in the black and white view");
    h.state_mut().run("layer.toggleMaskOverlay", json!({})).unwrap();
    h.run_steps(3);
    assert_all(&h, false, "after `\\` left the black and white view");

    // Clicking another layer (the Background) leaves the view too; its fields stay greyed because
    // it is the Background, which is today's behaviour.
    view(&mut h, "gray");
    let background = h.state().session.active().unwrap().doc.layers[0].id;
    h.state_mut().run("layer.select", json!({"layer": background.0})).unwrap();
    h.run_steps(3);
    let shown = h.state().session.active().and_then(photocraft_engine::mask_view_cmds::current);
    assert!(shown.is_none(), "selecting another layer leaves the black and white view");
}

/// The layer's opacity and the history's length, the two things an edit of the Opacity field changes.
fn opacity_and_steps(h: &Harness<'_, Box<PhotocraftApp>>) -> (f32, usize) {
    let st = h.state().session.active().unwrap();
    let opacity = st.doc.layer(st.active_layer.unwrap()).unwrap().opacity;
    (opacity, st.history.past_len())
}

/// Focus the Layers panel's Opacity field and press the Down arrow (a step of the field's own).
fn step_opacity_up(h: &mut Harness<'_, Box<PhotocraftApp>>) {
    h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
    h.run_steps(2);
    h.key_press(egui::Key::ArrowDown);
    h.run_steps(4);
}

#[test]
fn the_greyed_fields_refuse_input() {
    // In the black and white view the Opacity field takes no step from the Down arrow: the layer's
    // opacity is unchanged and no history step is added.
    let mut h = harness();
    view(&mut h, "gray");
    let before = opacity_and_steps(&h);
    step_opacity_up(&mut h);
    let after = opacity_and_steps(&h);
    assert_eq!(after.0, before.0, "the greyed Opacity keeps the layer's opacity");
    assert_eq!(after.1, before.1, "no edit happened");
}

#[test]
fn the_live_opacity_field_still_takes_the_step() {
    // The same key in the normal view does step the field, so the test above is about the greyed
    // field and not about the key going missing.
    let mut h = harness();
    let before = opacity_and_steps(&h);
    step_opacity_up(&mut h);
    let after = opacity_and_steps(&h);
    assert!(after.0 < before.0, "the Down arrow lowers the opacity: {} then {}", before.0, after.0);
    assert_eq!(after.1, before.1 + 1, "the step is one history step");
}

#[test]
fn a_group_mask_in_the_black_and_white_view_leaves_the_fields_live() {
    // Not measured (#19801): a group's mask shown alone keeps today's behaviour, the group's
    // blend mode, Opacity and Fill stay editable.
    let mut h = harness();
    h.state_mut().run("layer.new.group", json!({})).unwrap();
    h.state_mut().run("layer.layerMask.revealAll", json!({})).unwrap();
    h.run_steps(3);
    let st = h.state().session.active().unwrap();
    assert!(st.doc.layer(st.active_layer.unwrap()).is_some_and(|l| l.is_group() && l.mask.is_some()), "the active layer is a group with a mask");
    view(&mut h, "gray");
    let shown = h.state().session.active().and_then(photocraft_engine::mask_view_cmds::current);
    assert!(shown.is_some(), "the group's mask is shown alone");
    assert_all(&h, false, "while a group's mask is shown alone in black and white");
}

/// The active layer, the pixel layer with the mask.
fn masked_layer(h: &Harness<'_, Box<PhotocraftApp>>) -> u64 {
    h.state().session.active().unwrap().active_layer.unwrap().0
}

/// Enable or disable the active layer's mask.
fn set_mask_enabled(h: &mut Harness<'_, Box<PhotocraftApp>>, enabled: bool) {
    let layer = masked_layer(h);
    h.state_mut().run("layer.layerMask.enabled", json!({"layer": layer, "enabled": enabled})).unwrap();
    h.run_steps(3);
}

#[test]
fn a_disabled_mask_in_the_black_and_white_view_leaves_the_fields_live() {
    // Not measured (#19801): a disabled mask shown alone keeps today's behaviour, the blend mode,
    // Opacity and Fill stay editable. The view takes a disabled mask, so the fields follow it.
    let mut h = harness();
    set_mask_enabled(&mut h, false);
    view(&mut h, "gray");
    let shown = h.state().session.active().and_then(photocraft_engine::mask_view_cmds::current);
    assert!(shown.is_some(), "the disabled mask is shown alone");
    assert_all(&h, false, "while a disabled mask is shown alone in black and white");
    // Live means editable: the Down arrow steps the Opacity field.
    let before = opacity_and_steps(&h);
    step_opacity_up(&mut h);
    let after = opacity_and_steps(&h);
    assert!(after.0 < before.0, "the live Opacity takes the step: {} then {}", before.0, after.0);
}

#[test]
fn the_fields_follow_the_mask_s_enabled_state_while_it_is_shown_alone() {
    // Disabling the mask while it is shown alone makes the fields live, as a disabled mask was not
    // measured to grey them; enabling it again greys them, as the measured mask does.
    let mut h = harness();
    view(&mut h, "gray");
    assert_all(&h, true, "with the mask shown alone in black and white");
    set_mask_enabled(&mut h, false);
    let shown = h.state().session.active().and_then(photocraft_engine::mask_view_cmds::current);
    assert!(shown.is_some(), "the mask is still shown alone");
    assert_all(&h, false, "once the shown mask is disabled");
    set_mask_enabled(&mut h, true);
    assert_all(&h, true, "once it is enabled again");
}
