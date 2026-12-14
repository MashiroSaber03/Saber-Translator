use super::*;

#[test]
fn pencil_leaves_saved_flow_jitter_editable_on_brush() {
    let mut h = harness(6, transfer_mixer_brush(), Tool::Pencil);
    let saved = h.state().brush.transfer.flow;

    assert!(spin(&h, 27.0).accesskit_node().is_disabled(), "Pencil must disable Flow Jitter");
    step(&mut h, 27.0, egui::Key::ArrowUp);
    assert_eq!(h.state().brush.transfer.flow, saved);

    h.state_mut().tool = Tool::Brush;
    h.run_steps(2);
    step(&mut h, 27.0, egui::Key::ArrowUp);
    assert!(h.state().brush.transfer.flow.jitter > saved.jitter, "Brush can edit the saved Flow Jitter");
}
