use craft::behavior::kurbo::Point;
use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::canvas::{CanvasHost, arranged_cells, canvas_view, testing::to_screen};
use crate::perspective_crop_ui;
use crate::theme::AppTheme;
use crate::{PhotocraftApp, Tool};

type App = Harness<'static, Box<PhotocraftApp>>;

fn press(h: &mut App, pos: Pos2, pressed: bool) {
    h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.run_steps(1);
}

fn hover(h: &mut App, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    h.run_steps(1);
}

/// The entire quad is one of the interactive parts declared only when the frame, grid and handles are shown.
fn quad_centres(h: &App) -> Vec<Pos2> {
    let quads = h.query_all_by_role(Role::Button).filter(|node| node.accesskit_node().label().as_deref() == Some("Whole perspective crop"));
    quads.map(|node| node.rect().center()).collect()
}

#[test]
fn a_perspective_crop_quad_is_drawn_only_in_its_own_tile() -> Result<(), String> {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, AppTheme::pro());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default())
    });
    let app = h.state_mut();
    for name in ["Reference", "Perspective"] {
        app.run("file.new", json!({"width": 400, "height": 300, "name": name}))?;
    }
    h.run_steps(4);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.arrange.twoUpVertical", json!({}))?;
    h.state_mut().ui.tool = Tool::PerspectiveCrop;
    h.state_mut().ui.extras.snap = false;
    h.run_steps(8);
    assert_eq!(h.state().session.active_index(), Some(1));

    let from = to_screen(h.state(), [110.0, 90.0]);
    let to = to_screen(h.state(), [285.0, 217.0]);
    hover(&mut h, from);
    press(&mut h, from, true);
    hover(&mut h, to);
    press(&mut h, to, false);
    h.run_steps(3);
    assert!(perspective_crop_ui::quad(h.state()).is_some(), "the drag made a quad");

    let panes = arranged_cells(h.state(), h.state().last_canvas_rect).ok_or("the two documents should have separate panes")?;
    let pane = |index| panes.iter().find(|(idx, _)| *idx == index).map(|(_, rect)| *rect).ok_or("missing document pane");
    let active = pane(1)?;
    let other = pane(0)?;
    let centres = quad_centres(&h);
    assert_eq!(centres.len(), 1, "the other document has no duplicate quad");
    assert!(centres.iter().all(|at| active.contains(*at)));

    let at = other.center();
    hover(&mut h, at);
    press(&mut h, at, true);
    press(&mut h, at, false);
    h.run_steps(3);
    assert_eq!(h.state().session.active_index(), Some(0));
    assert!(!perspective_crop_ui::pending(h.state()), "activation drops the old quad without starting a corner");
    assert!(quad_centres(&h).is_empty());
    Ok(())
}

#[test]
fn a_second_view_of_the_same_document_has_no_perspective_crop_quad() -> Result<(), String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "name": "Perspective"}))?;
    app.sync_views();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "window.arrange.newWindowForDocument", json!({}))?;
    let window = app.ui.window_views.keys().next().copied().ok_or("missing the secondary view created by New Window for Document")?;
    let primary = CanvasHost::main(0);
    let secondary = CanvasHost { idx: 0, window: Some(window) };
    app.ui.tool = Tool::PerspectiveCrop;
    app.canvas_tools.perspective.tool.set(Some([Point::new(110.0, 90.0), Point::new(285.0, 90.0), Point::new(285.0, 217.0), Point::new(110.0, 217.0)]));

    let own = Rect::from_min_size(pos2(20.0, 20.0), vec2(440.0, 340.0));
    let copy = own.translate(vec2(480.0, 0.0));
    let mut h = Harness::builder().with_size(vec2(960.0, 400.0)).with_context(ctx).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
                let own_view = app.ui.views[0].clone();
                let copy_view = app.ui.window_views[&window].clone();
                canvas_view(app, ui, primary, own, own_view, true);
                canvas_view(app, ui, secondary, copy, copy_view, true);
            });
        },
        app,
    );
    h.run_steps(4);
    let centres = quad_centres(&h);
    assert_eq!(centres.len(), 1, "the secondary view has no duplicate quad");
    assert!(centres.iter().all(|at| own.contains(*at)));
    Ok(())
}
