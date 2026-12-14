use craft::layers::ui::tree::LayerPart;
use egui::Modifiers;
use egui_kittest::Harness;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{click, thumb};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn setup(filled: bool) -> (AppHarness, LayerId, Option<LayerId>, LayerId) {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 160, "height": 120})).unwrap();
    let content = if filled {
        let id = session.execute("layer.new.layer", json!({"name": "Content"})).unwrap()["layer"].as_u64().unwrap();
        session.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
        Some(id)
    } else {
        None
    };
    let frame = LayerId(session.execute("layer.new.frame", json!({"x": 20, "y": 18, "width": 90, "height": 68})).unwrap()["layer"].as_u64().unwrap());
    session.execute("layer.setProps", json!({"layer": frame.0, "name": "Frame fixture"})).unwrap();
    if let Some(content) = content {
        session.execute("layer.frame.setContent", json!({"layer": frame.0, "content": content})).unwrap();
    }
    let child = session.active().unwrap().doc.layer(frame).unwrap().children().and_then(|children| children.first()).map(|layer| layer.id);
    assert_eq!(child.is_some(), filled, "the frame fixture's content");
    let top = LayerId(session.execute("layer.new.layer", json!({"name": "Other"})).unwrap()["layer"].as_u64().unwrap());
    let mut harness = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), session, crate::Services::default())
    });
    let ctx = harness.ctx.clone();
    let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(harness.state_mut(), &ctx, &request);
    harness.run_steps(8);
    (harness, frame, child, top)
}

fn click_cell(harness: &mut AppHarness, part: LayerPart, modifiers: Modifiers) {
    let at = thumb(harness, "Frame fixture", part).center();
    click(harness, at, modifiers);
}

#[test]
fn a_plain_frame_content_click_keeps_the_child_as_the_active_layer() {
    let (mut harness, frame, child, _) = setup(true);
    let before = harness.state().session.active().unwrap().history.past_len();
    click_cell(&mut harness, LayerPart::FrameContent, Modifiers::NONE);
    let state = harness.state().session.active().unwrap();
    assert_eq!(state.active_layer, child);
    assert_eq!(state.selected_layers(), &[child.unwrap()]);
    assert_eq!(state.history.past_len(), before);

    click_cell(&mut harness, LayerPart::FrameShape, Modifiers::NONE);
    let state = harness.state().session.active().unwrap();
    assert_eq!(state.active_layer, Some(frame));
    assert_eq!(state.history.past_len(), before);
}

#[test]
fn a_control_frame_content_click_adds_both_layers_without_touching_pixels_or_history() {
    let (mut harness, frame, child, top) = setup(true);
    harness.state_mut().run("select.rect", json!({"x": 4, "y": 3, "width": 10, "height": 8})).unwrap();
    harness.run_steps(2);
    let state = harness.state().session.active().unwrap();
    let pixels = state.doc.selection.clone();
    let before = state.history.past_len();
    assert!(pixels.is_some());
    let delay = harness.ctx.options(|options| options.input_options.max_double_click_delay);
    let frames = (delay * 60.0).ceil() as usize + 1;
    for click_number in 1..=2 {
        click_cell(&mut harness, LayerPart::FrameContent, Modifiers::COMMAND);
        let state = harness.state().session.active().unwrap();
        assert_eq!(state.selected_layers().len(), 3, "single click {click_number}");
        for id in [frame, child.unwrap(), top] {
            assert!(state.selected_layers().contains(&id), "layer {id:?} stays selected");
        }
        assert_eq!(state.doc.selection, pixels);
        assert_eq!(state.history.past_len(), before);
        // The panel treats a double-click as thumbnail activation, a different gesture.
        harness.run_steps(frames);
    }
}

#[test]
fn an_empty_content_cell_and_the_frame_shape_keep_their_existing_control_clicks() {
    let (mut harness, _, _, top) = setup(false);
    let before = harness.state().session.active().unwrap().history.past_len();
    click_cell(&mut harness, LayerPart::FrameContent, Modifiers::COMMAND);
    let state = harness.state().session.active().unwrap();
    assert_eq!(state.selected_layers(), &[top]);
    assert!(state.doc.selection.is_none());
    assert_eq!(state.history.past_len(), before);

    click_cell(&mut harness, LayerPart::FrameShape, Modifiers::COMMAND);
    let state = harness.state().session.active().unwrap();
    assert_eq!(state.selected_layers(), &[top]);
    assert!(state.doc.selection.is_some());
    assert_eq!(state.history.undo_label(), Some("Selection Change"));
    assert_eq!(state.history.past_len(), before + 1);
}
