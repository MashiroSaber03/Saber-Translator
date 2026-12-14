//! #18162: the Move tool's layer marquee shows its W and H beside the pointer while it is dragged, as a layer drag
//! shows its distances, and adds no history step.

use serde_json::json;

use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// A white document whose only layer is the locked Background, with the Move tool and Auto-Select on: a press
/// anywhere on the canvas starts the layer marquee.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = true;
    app
}

/// The readout rows of the pass that moves the pointer to `to`, as label and value text.
fn readout(app: &mut PhotocraftApp, to: [f64; 2]) -> Vec<(String, String)> {
    tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, egui::Modifiers::NONE)
        .readout
        .expect("the layer marquee has a readout")
        .rows
        .into_iter()
        .map(|(label, value)| (label.as_str().to_owned(), value))
        .collect()
}

/// The number a readout value shows ("42 px" reads 42).
fn number(value: &str) -> f64 {
    value.trim_end_matches("px").trim().parse().unwrap_or_else(|_| panic!("a pixel value: {value:?}"))
}

#[test]
fn the_layer_marquee_reads_its_width_and_height_as_it_grows() {
    let mut app = app();
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, egui::Modifiers::NONE);
    let first = readout(&mut app, [60.0, 50.0]);
    assert!(app.layer_box.is_some(), "the press started the layer marquee");
    let [(w_label, w), (h_label, h)] = first.as_slice() else { panic!("two rows, W and H: {first:?}") };
    assert!(w_label.starts_with('W') && h_label.starts_with('H'), "{first:?}");
    assert!(w.ends_with("px") && h.ends_with("px"), "{first:?}");
    assert!(number(w) > 0.0 && number(h) > 0.0, "{first:?}");

    let wider = readout(&mut app, [120.0, 50.0]);
    assert!(number(&wider[0].1) > number(w), "a wider drag reads a larger W: {first:?} then {wider:?}");
    assert_eq!(wider[1].1, *h, "H stays while only the width changes");

    let taller = readout(&mut app, [120.0, 110.0]);
    assert!(number(&taller[1].1) > number(&wider[1].1), "a taller drag reads a larger H: {wider:?} then {taller:?}");

    // Up and to the left of the press, the box reads its size, not a negative one.
    let back = readout(&mut app, [5.0, 10.0]);
    assert!(number(&back[0].1) > 0.0 && number(&back[1].1) > 0.0, "{back:?}");
}

#[test]
fn the_layer_marquee_adds_no_history_step_and_leaves_the_background() {
    let mut app = app();
    let (steps, bg, bounds) = {
        let st = app.session.active().unwrap();
        let bg = st.active_layer.unwrap();
        (st.history.past_len(), bg, st.doc.layer(bg).unwrap().surface().unwrap().content_bounds())
    };
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, egui::Modifiers::NONE);
    assert!(!readout(&mut app, [90.0, 70.0]).is_empty());
    tool_event(&mut app, ToolEvent::Up { x: 90.0, y: 70.0 }, egui::Modifiers::NONE);
    let st = app.session.active().unwrap();
    assert_eq!(st.history.past_len(), steps, "no history step");
    assert_eq!(st.doc.layer(bg).unwrap().surface().unwrap().content_bounds(), bounds, "the Background did not move");
    assert!(app.layer_box.is_none());
}
