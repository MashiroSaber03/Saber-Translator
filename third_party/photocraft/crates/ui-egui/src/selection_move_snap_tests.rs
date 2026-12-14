//! #16863: a selection outline dragged with a selection tool snaps by its bounds to guides and the canvas edges, not
//! to other layers' edges (the reference application leaves a selection dragged 4 px right of a layer's left edge at
//! 4 px). Driven through the real canvas with View > Snap on, as a fresh app has it.

use crate::app::framework::BuildApp as _;
use egui::{Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The tools that drag a selection outline with a plain press inside it.
const TOOLS: [Tool; 4] = [Tool::RectMarquee, Tool::EllipseMarquee, Tool::Lasso, Tool::MagicWand];

/// A 400 x 300 white document with pixel layer A filled over 100,100 to 300,260 (active), 50 x 40 selected at 150,20
/// (clear of every snap target), `tool` chosen, 100 % zoom, Snap on.
fn harness(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 160})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.rect", json!({"x": 150, "y": 20, "width": 50, "height": 40})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = tool;
    assert!(app.ui.extras.snap, "a fresh app snaps");
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1000.0, 700.0)).with_step_dt(0.25).build_app(
        |ui, app: &mut PhotocraftApp| {
            let ctx = ui.ctx().clone();
            if !ctx.fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    // 100 %: one document pixel per point, so drags land on whole pixels.
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    h.run_steps(2);
    h
}

fn screen(h: &H, x: f32, y: f32) -> Pos2 {
    crate::canvas::testing::to_screen(h.state(), [f64::from(x), f64::from(y)])
}

fn move_to(h: &mut H, x: f32, y: f32) {
    let p = screen(h, x, y);
    h.event(egui::Event::PointerMoved(p));
    h.run_steps(2);
}

fn button(h: &mut H, x: f32, y: f32, down: bool) {
    let pos = screen(h, x, y);
    h.event(egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: down, modifiers: Modifiers::NONE });
    h.run_steps(1);
}

/// Drags from the selection's middle by `dx` in a few moves and releases.
fn drag_by(h: &mut H, dx: f32) {
    let from = [175.0, 40.0];
    move_to(h, from[0], from[1]);
    button(h, from[0], from[1], true);
    for i in 1..=6 {
        move_to(h, from[0] + dx * i as f32 / 6.0, from[1]);
    }
    button(h, from[0] + dx, from[1], false);
    h.run_steps(2);
}

fn selection(h: &H) -> Rect {
    h.state().session.active().unwrap().doc.selection.as_ref().map_or(Rect::EMPTY, |s| s.content_bounds())
}

fn last_step(h: &H) -> String {
    h.state().session.active().unwrap().history.entries().last().map(|e| e.to_string()).unwrap_or_default()
}

#[test]
fn a_dragged_selection_stays_4_px_from_a_layer_edge() {
    for tool in TOOLS {
        let mut h = harness(tool);
        // Left edge from 150 to 104, 4 px right of A's left edge at 100.
        drag_by(&mut h, -46.0);
        assert_eq!(selection(&h), Rect::new(104, 20, 154, 60), "{tool:?}: the outline stays where it was dropped");
        assert_eq!(last_step(&h), "Move Selection", "{tool:?}");
    }
}

#[test]
fn a_dragged_selection_snaps_to_a_guide_past_a_nearer_layer_edge() {
    for tool in TOOLS {
        let mut h = harness(tool);
        h.state_mut().run("view.newGuide", json!({"orientation": "vertical", "position": 106})).unwrap();
        h.run_steps(2);
        // Left edge to 102: 2 px from A's edge at 100, 4 px from the guide at 106.
        drag_by(&mut h, -48.0);
        assert_eq!(selection(&h), Rect::new(106, 20, 156, 60), "{tool:?}: the guide takes the outline");
    }
}

#[test]
fn a_dragged_selection_still_snaps_to_the_canvas_edge() {
    for tool in TOOLS {
        let mut h = harness(tool);
        // Left edge from 150 to 4, 4 px from the canvas's left edge.
        drag_by(&mut h, -146.0);
        assert_eq!(selection(&h), Rect::new(0, 20, 50, 60), "{tool:?}: the canvas edge takes the outline");
    }
}
