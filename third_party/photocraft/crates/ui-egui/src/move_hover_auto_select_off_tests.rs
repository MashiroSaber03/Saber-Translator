use egui::{Event, Modifiers, PointerButton};
use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

pub(super) fn paint(app: &mut PhotocraftApp, bounds: Rect) -> LayerId {
    let layer = LayerId(app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    app.session
        .edit("Paint fixture", |doc, _| {
            doc.layer_mut(layer).unwrap().surface_mut().unwrap().fill_rect(bounds, &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    layer
}

#[test]
fn hover_with_transform_controls_and_auto_select_off_does_not_select_on_click() {
    let mut h = harness(Tool::Move);
    let app = h.state_mut();
    let bounds = Rect::new(90, 110, 130, 145);
    let painted = paint(app, bounds);
    paint(app, Rect::new(290, 90, 335, 140));
    app.ui.tool_options.move_auto_select = false;
    app.ui.tool_options.move_show_transform = true;
    h.run_steps(2);

    hover(&mut h, 110.0, 125.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, Some(painted));
    assert_eq!(super::target(h.state_mut(), Some([110.0, 125.0]), false, false), Some(bounds));
    let st = h.state().session.active().unwrap();
    let (before, active, history) = (st.doc.clone(), st.active_layer, st.history.past_len());
    assert_ne!(active, Some(painted));
    let pos = screen(&h, 110.0, 125.0);
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(2);
    }
    let st = h.state().session.active().unwrap();
    assert_eq!(st.doc, before);
    assert_eq!(st.active_layer, active);
    assert_eq!(st.history.past_len(), history);

    h.state_mut().ui.tool_options.move_show_transform = false;
    hover(&mut h, 110.0, 125.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, None);
    hover(&mut h, 110.0, 125.0, Modifiers::COMMAND);
    assert_eq!(h.state().canvas_hover_layer, Some(painted));

    h.state_mut().ui.tool_options.move_auto_select = true;
    hover(&mut h, 110.0, 125.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, Some(painted));
    hover(&mut h, 110.0, 125.0, Modifiers::COMMAND);
    assert_eq!(h.state().canvas_hover_layer, None);
}
