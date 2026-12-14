use craft::behavior::CanvasView;
use craft::behavior::kurbo::{Point, Rect as DocRect, Size};
use craft::ui::canvas::{CanvasSpace, ToolHost, ViewCommands};
use egui::{Pos2, Rect, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::canvas::document_display::{CanvasHost, active_view};
use crate::{PhotocraftApp, Services};

type H = Harness<'static, Box<PhotocraftApp>>;

const MATCH_LOCATION: &str = "window.arrange.matchLocation";
const MATCH_ALL: &str = "window.arrange.matchAll";
const ACTIONS: [&str; 2] = [MATCH_LOCATION, MATCH_ALL];

fn harness(height: u32) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    for _ in 0..2 {
        app.run("file.new", json!({"width": 2000, "height": height, "background": "transparent"})).unwrap();
    }
    app.session.prefs.edit(|prefs| {
        prefs.general.animated_zoom = false;
        prefs.tools.overscroll = true;
    });
    app.session.set_active(0);
    app.ui.extras.rulers = true;
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(vec2(1920.0, 1080.0)).with_context(ctx).with_pixels_per_point(1.0).build_eframe(move |_| app);
    h.run_steps(8);
    h
}

fn menu(h: &mut H, command: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap();
}

fn set_camera(h: &mut H, tab: usize, center: [f32; 2], zoom: f32) {
    let view = &mut h.state_mut().ui.views[tab];
    view.center = center;
    view.zoom = zoom;
    view.clear_pending();
}

fn picture(view: CanvasView, height: f64) -> Rect {
    Rect::from_points(&view.quad(DocRect::from_origin_size(Point::ZERO, Size::new(2000.0, height))))
}

fn near(actual: f32, expected: f32) {
    assert!((actual - expected).abs() <= 1.0, "expected {expected}, got {actual}");
}

#[test]
fn match_location_and_all_stop_at_both_large_image_edges_on_a_hidden_tab() {
    for action in ACTIONS {
        let mut h = harness(1500);
        let room = active_view(h.state()).unwrap().rect;
        assert_ne!(room, h.state().last_canvas_rect, "rulers make the actual scroll body smaller than the outer canvas");
        assert!(ToolHost::shown_space(&h.ctx, CanvasHost::main(1).canvas_id()).is_none(), "the destination tab has never drawn");
        let before: Vec<_> = h.state().session.documents().iter().map(|doc| (doc.revision, doc.history.past_len())).collect();
        for (requested, high) in [([497.0, 352.0], false), ([1519.0, 1161.0], true)] {
            menu(&mut h, "window.document.0");
            set_camera(&mut h, 0, requested, 1.0);
            set_camera(&mut h, 1, [1000.0, 750.0], if action == MATCH_ALL { 0.6 } else { 1.0 });
            h.run_steps(4);
            h.state_mut().ui.views[0].request(ViewCommands::ActualPixels);
            let source = h.state().ui.views[0].clone();
            let room = active_view(h.state()).unwrap().rect;
            assert!(room.width() / 2.0 > 497.0 && room.height() / 2.0 > 352.0, "the actual body must exercise both scroll limits");

            menu(&mut h, action);
            assert_eq!(h.state().ui.views[0], source, "{action}: the active camera stays unchanged");
            assert_eq!(h.state().session.active_index(), Some(0));
            menu(&mut h, "window.document.1");
            h.run_steps(4);

            let shown = active_view(h.state()).unwrap();
            assert_eq!(shown.rect, room);
            assert!((shown.zoom - 1.0).abs() < 0.001, "{action}: use the target's final 100% zoom");
            let image = picture(shown, 1500.0);
            if high {
                near(image.right(), room.right());
                near(image.bottom(), room.bottom());
            } else {
                near(image.left(), room.left());
                near(image.top(), room.top());
            }
        }
        assert!(h.state().session.documents().iter().map(|doc| (doc.revision, doc.history.past_len())).eq(before));
    }
}

#[test]
fn match_location_and_all_keep_a_fully_visible_small_image_off_center() {
    for action in ACTIONS {
        let mut h = harness(1500);
        set_camera(&mut h, 0, [500.0, 750.0], 1.0 / 3.0);
        set_camera(&mut h, 1, [1000.0, 750.0], if action == MATCH_ALL { 1.0 } else { 1.0 / 3.0 });
        h.run_steps(4);
        let source = h.state().ui.views[0].clone();

        menu(&mut h, action);
        assert_eq!(h.state().ui.views[0], source);
        assert_eq!(h.state().ui.views[1].center, source.center);
        menu(&mut h, "window.document.1");
        h.run_steps(4);

        let shown = active_view(h.state()).unwrap();
        let image = picture(shown, 1500.0);
        assert!(shown.rect.contains_rect(image), "{action}: the smaller image stays fully visible");
        assert!(image.center().x - shown.rect.center().x > 100.0, "{action}: the image does not snap to the middle");
    }
}

#[test]
fn match_location_clamps_only_the_overflowing_axis_of_a_fully_visible_strip() {
    let mut h = harness(450);
    set_camera(&mut h, 0, [497.0, 100.0], 1.0);
    set_camera(&mut h, 1, [1000.0, 225.0], 1.0);
    h.run_steps(4);
    let source = h.state().ui.views[0].clone();
    menu(&mut h, MATCH_LOCATION);
    near(h.state().ui.views[1].center[1], source.center[1]);
    menu(&mut h, "window.document.1");
    h.run_steps(4);

    let shown = active_view(h.state()).unwrap();
    let image = picture(shown, 450.0);
    near(image.left(), shown.rect.left());
    assert!(image.top() >= shown.rect.top() && image.bottom() <= shown.rect.bottom());
    assert!(image.center().y - shown.rect.center().y > 90.0, "the fitting axis keeps its offset");
}

#[test]
fn matched_location_preserves_the_fitting_screen_axis_when_rotated() {
    let room = Rect::from_min_size(Pos2::ZERO, vec2(950.0, 600.0));
    let size = Size::new(2000.0, 450.0);
    let mut view = crate::state::View { center: [100.0, 150.0], zoom: 1.0, rotation: 90.0, ..Default::default() };
    let proposed = view.canvas_view(room, 1.0, false, 1.0);
    let original = picture(proposed, 450.0);
    super::clamp_matched_location(&mut view, size, CanvasSpace::new(proposed, 1.0), 1.0);
    let image = picture(view.canvas_view(room, 1.0, false, 1.0), 450.0);
    near(image.top(), room.top());
    near(image.left(), original.left());
    near(image.right(), original.right());
}
