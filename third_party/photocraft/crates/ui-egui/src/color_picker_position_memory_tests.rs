//! The foreground and background Color Pickers share one remembered place: the next of them opens where the last was
//! closed with OK or Cancel, pulled back inside a smaller window; pickers for other colours keep their placement
//! (#19689).

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Vec2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::color_picker_ui::title_for;

type H = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> H {
    let mut h = Harness::builder().with_size(vec2(1400.0, 1000.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
        app
    });
    h.run_steps(4);
    h
}

fn open(h: &mut H, target: &str) -> String {
    crate::color_picker_ui::open(h.state_mut(), target);
    h.run_steps(8);
    title_for(if target == "background" { "Background Color" } else { "Foreground Color" })
}

fn picker(h: &H, title: &str) -> Rect {
    h.get_by_role_and_label(Role::Dialog, title).rect()
}

/// Drags the picker titled `title` by its top strip by `by` and returns where it ended.
fn drag(h: &mut H, title: &str, by: Vec2) -> Rect {
    let before = picker(h, title);
    let at = before.min + vec2(before.width() / 2.0, 6.0);
    let press = |pressed, pos| Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
    let events = [Event::PointerMoved(at), press(true, at), Event::PointerMoved(at + by * 0.5), Event::PointerMoved(at + by), press(false, at + by)];
    for event in events {
        h.event(event);
        h.run_steps(2);
    }
    let moved = picker(h, title);
    assert!((moved.min - before.min - by).length() < 1.0, "the drag moves the picker: {before:?} to {moved:?}");
    moved
}

fn close(h: &mut H, button: &str) {
    h.get_by_role_and_label(Role::Button, button).click();
    h.run_steps(8);
}

fn near(a: Pos2, b: Pos2) -> bool {
    a.distance(b) < 1.0
}

#[test]
fn the_foreground_and_background_pickers_open_where_the_last_one_was_closed() {
    let mut h = harness();
    let title = open(&mut h, "foreground");
    let first = picker(&h, &title);
    let moved = drag(&mut h, &title, vec2(140.0, 90.0));
    close(&mut h, "OK");

    let title = open(&mut h, "background");
    assert!(near(picker(&h, &title).min, moved.min), "the background picker opens where OK left the foreground one");
    let moved = drag(&mut h, &title, vec2(-60.0, 50.0));
    close(&mut h, "Cancel");

    let title = open(&mut h, "foreground");
    let reopened = picker(&h, &title);
    assert!(near(reopened.min, moved.min), "the foreground picker opens where Cancel left the background one");
    assert!(!near(reopened.min, first.min), "the place changed from the first opening");
}

#[test]
fn a_picker_for_another_colour_keeps_its_own_placement() {
    let mut h = harness();
    let title = open(&mut h, "foreground");
    let first = picker(&h, &title);
    drag(&mut h, &title, vec2(150.0, 100.0));
    close(&mut h, "OK");

    let stop = "Color Picker (Preset Stop)";
    crate::color_picker_ui::open_for_command(h.state_mut(), stop, [0.0; 3], "gradient.presets.stop", json!({"layer": 1}));
    h.run_steps(8);
    let other = picker(&h, stop);
    assert!(near(other.center(), first.center()), "a gradient stop picker opens where it always did: {other:?}, first {first:?}");
}

#[test]
fn a_remembered_place_outside_a_smaller_window_is_pulled_back_inside() {
    let mut h = harness();
    let title = open(&mut h, "foreground");
    let moved = drag(&mut h, &title, vec2(250.0, 150.0));
    close(&mut h, "Cancel");

    let window = moved.max.to_vec2() - vec2(80.0, 60.0);
    h.set_size(window);
    h.run_steps(4);
    let title = open(&mut h, "background");
    let shown = picker(&h, &title);
    assert!(shown.min.x >= 0.0 && shown.min.y >= 0.0 && shown.max.x <= window.x + 1.0 && shown.max.y <= window.y + 1.0, "{shown:?} in {window:?}");
    assert!((shown.size() - moved.size()).length() < 1.0, "pulling the picker back keeps its size");
    // Pulled back from the remembered place, not opened at the default one: it stays against the edges it crossed.
    assert!(shown.max.x > window.x - 20.0 && shown.max.y > window.y - 20.0, "the picker stays near the remembered place: {shown:?} in {window:?}");
}
