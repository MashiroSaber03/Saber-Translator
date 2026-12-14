//! #19582: a guide released on the pasteboard, outside the canvas, is kept there; only a release over a ruler drops
//! it.

use egui::{Modifiers, Pos2, pos2, vec2};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

type AppHarness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

const SIZE: [u32; 2] = [200, 150];

/// The real canvas on a small document at 100 % in a large window, so pasteboard shows on every side; rulers on,
/// snapping off, the Move tool.
fn harness() -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": SIZE[0], "height": SIZE[1], "background": "transparent"})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = true;
    app.ui.extras.snap = false;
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
    (v.zoom, v.center) = (1.0, [SIZE[0] as f32 / 2.0, SIZE[1] as f32 / 2.0]);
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

fn undo(h: &mut AppHarness) {
    h.state_mut().run("edit.undo", json!({})).unwrap();
    h.run_steps(2);
}

/// A ruler drag released on the pasteboard above, below, left or right of the canvas places a guide there, as one
/// undo step.
#[test]
fn a_ruler_drag_released_on_the_pasteboard_places_a_guide() {
    let (w, ht) = (f64::from(SIZE[0]), f64::from(SIZE[1]));
    type Outside = fn(f64) -> bool;
    let below: Outside = |p| p > 150.0;
    let above: Outside = |p| p < 0.0;
    let right: Outside = |p| p > 200.0;
    let left: Outside = |p| p < 0.0;
    let cases: [(&str, bool, [f64; 2], Outside); 4] = [
        ("below", true, [w / 2.0, ht + 30.0], below),
        ("above", true, [w / 2.0, -30.0], above),
        ("right", false, [w + 30.0, ht / 2.0], right),
        ("left", false, [-30.0, ht / 2.0], left),
    ];
    for (name, top, [x, y], outside) in cases {
        let mut h = harness();
        let before = guides(h.state());
        let (from, to) = (ruler_at(&h, top, x, y), canvas_at(&h, x, y));
        drag(&mut h, from, to);
        let (vertical, horizontal) = guides(h.state());
        let placed = if top { &horizontal } else { &vertical };
        assert!(placed.len() == 1 && outside(placed[0]), "{name}: one guide outside the canvas, got {placed:?}");
        undo(&mut h);
        assert_eq!(guides(h.state()), before, "{name}: one undo step");
    }
}

/// An existing guide dragged onto the pasteboard moves there (one step) instead of being deleted, and it can be
/// picked there and moved again; dropped on a ruler it still goes.
#[test]
fn a_guide_dragged_onto_the_pasteboard_moves_and_stays_movable() {
    let ht = f64::from(SIZE[1]);
    let mut h = harness();
    h.state_mut().run("view.newGuide", json!({"orientation": "horizontal", "position": 40})).unwrap();
    h.run_steps(2);
    let before = guides(h.state());

    let (from, to) = (canvas_at(&h, 100.0, 40.0), canvas_at(&h, 100.0, ht + 30.0));
    drag(&mut h, from, to);
    let first = guides(h.state()).1;
    assert!(first.len() == 1 && first[0] > ht, "the guide moved below the canvas: {first:?}");

    // Picked again on the pasteboard, to the right of the canvas, and moved further out.
    let off = first[0];
    let (from, to) = (canvas_at(&h, 260.0, off), canvas_at(&h, 260.0, off + 20.0));
    drag(&mut h, from, to);
    let second = guides(h.state()).1;
    assert!(second.len() == 1 && second[0] > off, "the guide outside the canvas moved again: {second:?}");

    undo(&mut h);
    assert_eq!(guides(h.state()).1, first, "each move is one undo step");
    undo(&mut h);
    assert_eq!(guides(h.state()), before);

    // A guide on the pasteboard dropped on the top ruler is deleted.
    h.state_mut().run("view.moveGuide", json!({"orientation": "horizontal", "index": 0, "position": ht + 30.0})).unwrap();
    h.run_steps(2);
    let (from, to) = (canvas_at(&h, 260.0, ht + 30.0), ruler_at(&h, true, 260.0, ht + 30.0));
    drag(&mut h, from, to);
    assert!(guides(h.state()).1.is_empty(), "a release over a ruler deletes the guide");
}
