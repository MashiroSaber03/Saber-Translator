//! #17614: the Brush's Alt+right-drag (Ctrl+Alt+drag) judges each pointer movement on its own, as the reference
//! application does. A movement at least twice as wide as tall changes only the diameter, one more than three times as
//! tall as wide only the hardness, anything in between nothing. The hardness adds up per movement and is clamped at 0
//! and 100 % on the way, so travel past a limit is lost.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use serde_json::json;

use super::*;

use crate::canvas::testing;

/// A 200 x 100 white document with the Brush active, a 13 px brush of `hardness` and full opacity.
fn brush(hardness: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 13, "hardness": hardness, "opacity": 1.0}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    // The Ctrl+Alt chord is a Mac gesture: off macOS the window host reports Ctrl as the command key.
    testing::on_a_mac(&app);
    app
}

fn chord() -> Mods {
    Mods { cmd: false, ctrl: true, alt: true, shift: false }
}

/// Runs frames until the window host has delivered the queued input.
fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the injected input was not taken");
}

/// A resize drag in screen points: each [`step`](Self::step) is one pointer movement event.
struct Drag {
    host: WindowHost,
    at: egui::Pos2,
}

impl Drag {
    /// Presses the chord over the document point 100,50.
    fn press(app: &mut PhotocraftApp) -> Self {
        testing::shown(app);
        let host = WindowHost::of(&testing::ctx(app));
        let at = testing::to_screen(app, [100.0, 50.0]);
        host.inject_click(egui::ViewportId::ROOT, at, PointerButton::Primary, 1, chord(), true);
        settle(app, &host);
        Drag { host, at }
    }

    /// One movement of `dx`, `dy` screen points.
    fn step(&mut self, app: &mut PhotocraftApp, dx: f32, dy: f32) {
        self.at += egui::vec2(dx, dy);
        self.host.inject_move(egui::ViewportId::ROOT, self.at, chord(), 0.0);
        settle(app, &self.host);
    }

    /// `n` movements of `dx`, `dy` each.
    fn steps(&mut self, app: &mut PhotocraftApp, n: usize, dx: f32, dy: f32) {
        for _ in 0..n {
            self.step(app, dx, dy);
        }
    }

    fn release(self, app: &mut PhotocraftApp) {
        self.host.inject_release(egui::ViewportId::ROOT, Some(self.at), Released::Button(PointerButton::Primary));
        settle(app, &self.host);
    }
}

fn size(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.size
}

/// The brush's hardness as a whole percent.
fn hardness(app: &PhotocraftApp) -> i32 {
    (app.session.tools.brush.hardness * 100.0).round() as i32
}

/// The view's zoom: the diameter moves 2 document pixels per screen point over it.
fn zoom(app: &PhotocraftApp) -> f32 {
    testing::view(app).expect("the canvas shows the document").zoom as f32
}

/// Done when 1: each movement is classified by its own offset, with the reference's boundaries.
#[test]
fn each_movement_changes_one_value_or_none_by_its_own_direction() {
    let cases: [(&str, f32, f32, bool, bool); 10] = [
        ("(10,5) is 2:1, the diameter", 10.0, 5.0, true, false),
        ("(2,1) is 2:1, the diameter", 2.0, 1.0, true, false),
        ("(3,10) is over 3:1, the hardness", 3.0, 10.0, false, true),
        ("(6,20) is over 3:1, the hardness", 6.0, 20.0, false, true),
        ("(4,12) is exactly 3:1, nothing", 4.0, 12.0, false, false),
        ("(10,6) is in between, nothing", 10.0, 6.0, false, false),
        ("(10,10) is in between, nothing", 10.0, 10.0, false, false),
        ("(5,10) is in between, nothing", 5.0, 10.0, false, false),
        ("(-10,-10) up-left is in between, nothing", -10.0, -10.0, false, false),
        ("(10,-10) up-right is in between, nothing", 10.0, -10.0, false, false),
    ];
    for (what, dx, dy, diameter, level) in cases {
        let mut a = brush(0.5);
        let mut drag = Drag::press(&mut a);
        // Five of them, so a change of under a whole percent per movement still shows.
        drag.steps(&mut a, 5, dx, dy);
        assert_eq!(size(&a) != 13.0, diameter, "{what}: diameter {}", size(&a));
        assert_eq!(hardness(&a) != 50, level, "{what}: hardness {}", hardness(&a));
        drag.release(&mut a);
    }
}

/// Done when 2: ten (10,10) movements change nothing; ten (10,4) ones grow the diameter by 200 screen points' worth
/// and leave the hardness, where measuring from the press would have changed both.
#[test]
fn diagonal_movements_change_nothing_and_flat_ones_only_the_diameter() {
    let mut a = brush(0.0);
    let mut drag = Drag::press(&mut a);
    drag.steps(&mut a, 10, 10.0, 10.0);
    assert_eq!((size(&a), hardness(&a)), (13.0, 0), "ten (10,10) movements");
    drag.steps(&mut a, 10, 10.0, 4.0);
    let grown = 13.0 + 200.0 / zoom(&a);
    assert!((size(&a) - grown).abs() <= 1.0, "ten (10,4) movements: diameter {} for {grown}", size(&a));
    assert_eq!(hardness(&a), 0, "ten (10,4) movements leave the hardness");
    drag.release(&mut a);
    assert_eq!(hardness(&a), 0, "the release keeps it");
}

/// Done when 3: the hardness is clamped at each limit as the drag goes, so the travel past it is lost.
#[test]
fn travel_past_a_hardness_limit_is_lost() {
    // (start, first direction, the hardness after going 100 points that way and 100 back)
    for (start, first, back_at) in [(0.0, -1.0, 25), (1.0, 1.0, 75)] {
        let mut a = brush(start);
        let mut drag = Drag::press(&mut a);
        drag.steps(&mut a, 4, 0.0, 25.0 * first);
        assert_eq!(hardness(&a), (start * 100.0) as i32, "from {start}: held at the limit");
        drag.steps(&mut a, 4, 0.0, -25.0 * first);
        assert_eq!(hardness(&a), back_at, "from {start}: back at the press point");
        drag.release(&mut a);
        assert_eq!(hardness(&a), back_at, "from {start}: the release keeps it");
    }
}

/// Done when 4: without touching a limit a drag back to the press point returns to the start value, and the rate
/// stays 0.25 % per screen point, also in 1-point movements.
#[test]
fn a_drag_back_without_touching_a_limit_returns_to_the_start() {
    let mut a = brush(0.0);
    let mut drag = Drag::press(&mut a);
    drag.steps(&mut a, 4, 0.0, 25.0);
    assert_eq!(hardness(&a), 25, "100 points down from 0 %");
    drag.steps(&mut a, 4, 0.0, -25.0);
    assert_eq!(hardness(&a), 0, "and back");
    drag.release(&mut a);

    let mut a = brush(0.5);
    let mut drag = Drag::press(&mut a);
    drag.steps(&mut a, 100, 0.0, -1.0);
    assert_eq!(hardness(&a), 25, "100 movements of 1 point up from 50 %");
    drag.steps(&mut a, 100, 1.0, 0.0);
    let grown = 13.0 + 200.0 / zoom(&a);
    assert!((size(&a) - grown).abs() <= 1.0, "100 movements of 1 point right: diameter {} for {grown}", size(&a));
    drag.release(&mut a);
}

/// Neighbour: a tool the item did not measure, the Pencil, still measures both values from the press.
#[test]
fn the_pencil_keeps_measuring_from_the_press() {
    let mut a = brush(0.0);
    a.ui.tool = Tool::Pencil;
    let mut drag = Drag::press(&mut a);
    drag.steps(&mut a, 10, 10.0, 10.0);
    assert!(size(&a) > 13.0, "the diagonal grew the Pencil's brush");
    assert!(hardness(&a) > 0, "and raised its hardness");
    drag.release(&mut a);
}
