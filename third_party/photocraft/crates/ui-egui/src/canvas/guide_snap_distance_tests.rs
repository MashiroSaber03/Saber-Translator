//! #19583: a guide dragged out of a ruler, or an existing guide dragged, snaps onto a target from up to 7 screen
//! pixels away and not from 8; the reach is in screen pixels, so at 200 % it is 3 document pixels and 4 do not snap.
//! Layer edges, other guides and the document centre are all targets.

use egui::{Modifiers, Pos2, pos2, vec2};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

type AppHarness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

/// A's bottom edge, the layer-edge target.
const A_BOTTOM: f64 = 260.0;

/// The issue's test document in the real canvas: 1000 x 800, white Background, pixel layer A at (100,100)-(300,260),
/// the Background selected, rulers on, View > Snap on, the Move tool; the view at `zoom` centred on `center`.
fn harness(zoom: f32, center: [f32; 2]) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({"name": "A"})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 160})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    // The Background is the selected layer, so A is a target: the Move tool leaves the layers it would move out.
    let background = app.session.active().unwrap().doc.layers[0].id;
    app.run("layer.select", json!({"layer": background.0})).unwrap();
    app.ui.extras.rulers = true;
    app.ui.extras.snap = true;
    app.ui.tool = Tool::Move;
    let mut h = egui_kittest::Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1000.0, 700.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            egui::CentralPanel::default().show(ui, |ui| testing::document_area(app, ui));
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    (v.zoom, v.center) = (zoom, center);
    v.clear_pending();
    h.run_steps(2);
    h
}

fn canvas_at(h: &AppHarness, x: f64, y: f64) -> Pos2 {
    testing::to_screen(h.state(), [x, y])
}

/// A point on the top ruler (`top`) or the left one, level with document point `(x, y)`.
fn ruler_at(h: &AppHarness, top: bool, x: f64, y: f64) -> Pos2 {
    let rect = testing::view(h.state()).expect("the canvas showed").rect;
    let at = canvas_at(h, x, y);
    if top { pos2(at.x, rect.top() - 4.0) } else { pos2(rect.left() - 4.0, at.y) }
}

/// Presses at `from`, moves to `to` in steps past the drag threshold and lets go there.
fn drag(h: &mut AppHarness, from: Pos2, to: Pos2) {
    h.event(egui::Event::PointerMoved(from));
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    for i in 1..=4 {
        h.event(egui::Event::PointerMoved(from + (to - from) * (i as f32 / 4.0)));
        h.run_steps(2);
    }
    h.event(egui::Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

/// (vertical, horizontal) guide positions of the document.
fn guides(app: &PhotocraftApp) -> (Vec<f64>, Vec<f64>) {
    let g = &app.session.active().unwrap().doc.guides;
    (g.vertical.clone(), g.horizontal.clone())
}

/// Where a horizontal guide dragged out of the top ruler and released at document y `y` lands, at `zoom`.
fn new_horizontal_guide_at(zoom: f32, center: [f32; 2], y: f64) -> f64 {
    let mut h = harness(zoom, center);
    let (from, to) = (ruler_at(&h, true, 200.0, y), canvas_at(&h, 200.0, y));
    drag(&mut h, from, to);
    assert_eq!(h.state().ui.views[0].zoom, zoom, "the view stayed at the zoom under test");
    let horizontal = guides(h.state()).1;
    assert_eq!(horizontal.len(), 1, "one guide placed for a release at {y}, got {horizontal:?}");
    horizontal[0]
}

/// Asserts a release at each of `snaps` lands on `target` and one at each of `stays` lands where it was released.
fn assert_reach(place: impl Fn(f64) -> f64, target: f64, snaps: &[f64], stays: &[f64]) {
    for &at in snaps {
        assert_eq!(place(at), target, "released at {at}, the guide snaps onto {target}");
    }
    for &at in stays {
        let landed = place(at);
        assert!((landed - at).abs() < 0.5, "released at {at}, the guide stays there, got {landed}");
    }
}

#[test]
fn at_100_percent_a_ruler_guide_snaps_to_a_layer_edge_from_seven_pixels_and_not_eight() {
    let center = [300.0, 300.0];
    assert_reach(|y| new_horizontal_guide_at(1.0, center, y), A_BOTTOM, &[267.0, 253.0], &[268.0, 252.0]);
}

#[test]
fn at_200_percent_the_reach_stays_seven_screen_pixels() {
    // 3 document pixels are 6 screen pixels and snap; 4 are 8 and do not.
    let center = [300.0, 260.0];
    assert_reach(|y| new_horizontal_guide_at(2.0, center, y), A_BOTTOM, &[263.0, 257.0], &[264.0, 256.0]);
}

#[test]
fn a_ruler_guide_snaps_to_another_guide_and_a_dragged_guide_to_the_document_centre() {
    let center = [500.0, 300.0];
    // Another guide is a target: a new vertical guide from the left ruler is pulled onto the one at 600.
    let near_guide = |x: f64| {
        let mut h = harness(1.0, center);
        h.state_mut().run("view.newGuide", json!({"orientation": "vertical", "position": 600})).unwrap();
        h.run_steps(2);
        let (from, to) = (ruler_at(&h, false, x, 300.0), canvas_at(&h, x, 300.0));
        drag(&mut h, from, to);
        let vertical = guides(h.state()).0;
        assert_eq!(vertical.len(), 2, "a second guide placed for a release at {x}, got {vertical:?}");
        vertical[1]
    };
    assert_reach(near_guide, 600.0, &[607.0, 593.0], &[608.0, 592.0]);

    // The document centre is a target: an existing vertical guide at 400 dragged near x 500 lands on it.
    let moved = |x: f64| {
        let mut h = harness(1.0, center);
        h.state_mut().run("view.newGuide", json!({"orientation": "vertical", "position": 400})).unwrap();
        h.run_steps(2);
        let (from, to) = (canvas_at(&h, 400.0, 300.0), canvas_at(&h, x, 300.0));
        drag(&mut h, from, to);
        let vertical = guides(h.state()).0;
        assert_eq!(vertical.len(), 1, "the guide moved, not copied, for a release at {x}, got {vertical:?}");
        vertical[0]
    };
    assert_reach(moved, 500.0, &[507.0, 493.0], &[508.0, 492.0]);
}
