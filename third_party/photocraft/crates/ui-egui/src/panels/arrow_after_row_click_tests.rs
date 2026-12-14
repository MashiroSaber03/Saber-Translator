//! With the Move tool, an arrow key after a click on Layers panel rows nudges the selected layers, as with the canvas
//! focused: the click gives the rows key focus, which used to take the arrows to move the panel's selection instead.

use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use photocraft_engine::layer_multi_cmds::layer_bounds;
use serde_json::json;

use crate::state::Tool;
use crate::{PhotocraftApp, Services};

type Window = Harness<'static, Box<PhotocraftApp>>;

/// The whole window on a document with two filled pixel layers, A and B, and the Move tool.
fn window() -> Window {
    let mut w = Harness::builder().with_size(vec2(1400.0, 900.0)).with_pixels_per_point(1.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Services::default());
        app.background_jobs = false;
        app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
        for (name, x) in [("A", 20), ("B", 200)] {
            app.run("layer.new.layer", json!({"name": name})).unwrap();
            app.run("select.rect", json!({"x": x, "y": 20, "width": 40, "height": 40})).unwrap();
            app.run("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
            app.run("select.deselect", json!({})).unwrap();
        }
        app.ui.tool = Tool::Move;
        app
    });
    w.run_steps(8);
    w
}

fn press_right(w: &mut Window) {
    for pressed in [true, false] {
        w.event(Event::Key { key: egui::Key::ArrowRight, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
        w.step();
    }
    w.run_steps(3);
}

/// The left edge of layer `name`'s pixels.
fn left(w: &Window, name: &str) -> i32 {
    let st = w.state().session.active().unwrap();
    layer_bounds(st.doc.layers.iter().find(|l| l.name == name).unwrap()).unwrap().x0
}

#[test]
fn an_arrow_after_a_click_on_layer_rows_nudges_the_selected_layers() {
    for picked in [&["A"][..], &["A", "B"]] {
        let mut w = window();
        for (at, name) in picked.iter().enumerate() {
            let row = crate::layers_panel_nodes::name_point(&w, name);
            crate::layers_panel_nodes::click(&mut w, row, if at == 0 { Modifiers::NONE } else { Modifiers::COMMAND });
        }
        let selected = w.state().session.active().unwrap().selected_layers().to_vec();
        assert_eq!(selected.len(), picked.len(), "{picked:?}: the clicks select the rows");
        let before: Vec<i32> = ["A", "B"].iter().map(|n| left(&w, n)).collect();
        press_right(&mut w);
        assert_eq!(w.state().session.active().unwrap().selected_layers(), selected.as_slice(), "{picked:?}: the arrow keeps the panel's selection");
        for (name, was) in ["A", "B"].iter().zip(before) {
            let moved = left(&w, name) > was;
            assert_eq!(moved, picked.contains(name), "{picked:?}: {name} moves exactly when it is selected");
        }
    }
}

/// A click on another row and an arrow that arrive in one input batch: the click selects its row first, and the arrow
/// nudges the layer it selects, not the one it deselects.
#[test]
fn an_arrow_in_the_same_batch_as_a_row_click_nudges_the_row_it_selects() {
    let mut w = window();
    let a = crate::layers_panel_nodes::name_point(&w, "A");
    crate::layers_panel_nodes::click(&mut w, a, Modifiers::NONE);
    let b = crate::layers_panel_nodes::name_point(&w, "B");
    w.event(Event::PointerMoved(b));
    w.step();
    let before: Vec<i32> = ["A", "B"].iter().map(|n| left(&w, n)).collect();
    // `Harness::event` runs a frame per event: put the four in one frame's input, as a busy window gets them.
    for pressed in [true, false] {
        w.input_mut().events.push(Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    for pressed in [true, false] {
        w.input_mut().events.push(Event::Key { key: egui::Key::ArrowRight, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
    }
    w.step();
    w.run_steps(12);
    let st = w.state().session.active().unwrap();
    let picked: Vec<&str> = st.selected_layers().iter().filter_map(|id| st.doc.layer(*id)).map(|l| l.name.as_str()).collect();
    assert_eq!(picked, ["B"], "the click selects its row, and the arrow keeps it selected");
    assert_eq!(left(&w, "A"), before[0], "the layer selected before the click stays put");
    assert!(left(&w, "B") > before[1], "the clicked row's layer takes the nudge");
}

/// With a Free Transform box open, an arrow after a row click leaves the layer's pixels where they are: the nudge
/// would commit a move outside the box.
#[test]
fn an_arrow_after_a_row_click_does_not_move_the_layer_under_an_open_transform() {
    let mut w = window();
    let a = crate::layers_panel_nodes::name_point(&w, "A");
    crate::layers_panel_nodes::click(&mut w, a, Modifiers::NONE);
    let ctx = w.ctx.clone();
    crate::menus::invoke(w.state_mut(), &ctx, "edit.freeTransform", json!({})).unwrap();
    w.run_steps(4);
    assert!(w.state().ui.transform.is_some(), "the transform box is open");
    let before = left(&w, "A");
    press_right(&mut w);
    assert_eq!(left(&w, "A"), before, "the arrow does not commit a nudge under the box");
}

/// With the rows focused by a click on A, a canvas click on B (Auto-Select) and an arrow in one input batch: the canvas
/// click selects B first, and the arrow nudges B, not A, which the click deselects.
#[test]
fn an_arrow_in_the_same_batch_as_a_canvas_click_nudges_the_layer_it_selects() {
    let mut w = window();
    w.state_mut().ui.tool_options.move_auto_select = true;
    let a = crate::layers_panel_nodes::name_point(&w, "A");
    crate::layers_panel_nodes::click(&mut w, a, Modifiers::NONE);
    let view = crate::canvas::document_display::active_view(w.state()).expect("a canvas view");
    let at = view.to_screen(craft::behavior::kurbo::Point::new(220.0, 40.0));
    let b = egui::pos2(at.x, at.y);
    w.event(Event::PointerMoved(b));
    w.step();
    let before: Vec<i32> = ["A", "B"].iter().map(|n| left(&w, n)).collect();
    for pressed in [true, false] {
        w.input_mut().events.push(Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    for pressed in [true, false] {
        w.input_mut().events.push(Event::Key { key: egui::Key::ArrowRight, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
    }
    w.step();
    w.run_steps(12);
    let st = w.state().session.active().unwrap();
    let picked: Vec<&str> = st.selected_layers().iter().filter_map(|id| st.doc.layer(*id)).map(|l| l.name.as_str()).collect();
    assert_eq!(picked, ["B"], "the canvas click selects B");
    assert_eq!(left(&w, "A"), before[0], "the layer the canvas click deselects stays put");
    assert!(left(&w, "B") > before[1], "the clicked layer takes the nudge");
}
