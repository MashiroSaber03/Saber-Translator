//! #11807: while a Perspective Crop quad is pending, Undo's key and the tool letters run nothing, as in Photoshop: the
//! history and the tool stay until the quad is applied or cancelled. Corners still being clicked keep both keys, and so
//! does Redo. Keys and buttons go in as window events, so they reach the runtime and come back as fired commands.

use egui::{Event, Key, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;

use super::*;
use crate::canvas::testing;

type App = Harness<'static, Box<PhotocraftApp>>;

/// A 400 × 300 document with one step in its history (a new layer), shown at 100 %, with the Perspective Crop tool.
fn harness() -> App {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.run("layer.new.layer", json!({"name": "sentinel"})).unwrap();
        app.ui.tool = Tool::PerspectiveCrop;
        app.ui.extras.snap = false;
        app
    });
    h.run_steps(8);
    tap(&mut h, Key::Num0, Modifiers::COMMAND | Modifiers::ALT);
    h.run_steps(2);
    h
}

/// The platform's modifiers for `Cmd` (⌘ on the Mac, Ctrl elsewhere), as egui-winit reports them.
fn platform(m: Modifiers) -> Modifiers {
    let mut out = Modifiers { alt: m.alt, shift: m.shift, ctrl: m.ctrl, ..Default::default() };
    if m.command {
        out.command = true;
        if cfg!(target_os = "macos") {
            out.mac_cmd = true;
        } else {
            out.ctrl = true;
        }
    }
    out
}

/// A quick press and release in one frame (a tool letter held across frames springs, #2672).
fn tap(h: &mut App, k: Key, m: Modifiers) {
    let m = platform(m);
    h.input_mut().events.extend([
        Event::ModifiersChanged(m),
        Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: m },
        Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: m },
    ]);
    h.run_steps(1);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    // The runtime takes the key in the first frame and the app runs the command it fired in the next.
    h.run_steps(2);
}

/// A letter held over several frames, with key repeats, then let go.
fn hold(h: &mut App, k: Key) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    for _ in 0..3 {
        h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: true, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn screen(h: &App, p: [f64; 2]) -> Pos2 {
    testing::to_screen(h.state(), p)
}

fn press(h: &mut App, p: [f64; 2], pressed: bool) {
    let pos = screen(h, p);
    h.event(Event::PointerMoved(pos));
    h.run_steps(1);
    h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.run_steps(1);
}

/// A drag from `from` to `to` in document px.
fn drag(h: &mut App, from: [f64; 2], to: [f64; 2]) {
    press(h, from, true);
    for t in [0.25, 0.5, 0.75, 1.0] {
        let p = [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
        h.event(Event::PointerMoved(screen(h, p)));
        h.run_steps(1);
    }
    press(h, to, false);
    h.run_steps(2);
}

/// A click at `p`: one corner of a clicked quad.
fn click(h: &mut App, p: [f64; 2]) {
    press(h, p, true);
    press(h, p, false);
    h.run_steps(2);
}

/// Drags a box: a pending quad.
fn draw_quad(h: &mut App) {
    drag(h, [40.0, 30.0], [360.0, 270.0]);
    assert!(quad(h.state()).is_some(), "the drag made a quad");
}

fn steps(h: &App) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn size(h: &App) -> photocraft_doc::Size {
    h.state().session.active().unwrap().doc.size
}

#[test]
fn a_pending_quad_keeps_undo_from_the_document() {
    let mut h = harness();
    draw_quad(&mut h);
    let (before, q) = (steps(&h), quad(h.state()));
    tap(&mut h, Key::Z, Modifiers::COMMAND);
    assert_eq!(steps(&h), before, "the history is unchanged");
    assert_eq!(quad(h.state()), q, "the quad stays as it was");
}

#[test]
fn a_pending_quad_keeps_the_tool_letters() {
    let mut h = harness();
    draw_quad(&mut h);
    for k in [Key::V, Key::M, Key::B, Key::E, Key::I] {
        tap(&mut h, k, Modifiers::NONE);
        assert_eq!(h.state().ui.tool, Tool::PerspectiveCrop, "{k:?} leaves the tool");
        assert!(quad(h.state()).is_some(), "{k:?} leaves the quad");
    }
    // The Crop group's own letter, plain and with Shift, with either Use Shift Key for Tool Switch setting.
    for shift_switch in [true, false] {
        h.state_mut().session.edit_prefs(|p| p.tools.use_shift_key_for_tool_switch = shift_switch);
        tap(&mut h, Key::C, Modifiers::SHIFT);
        tap(&mut h, Key::C, Modifiers::NONE);
        assert_eq!(h.state().ui.tool, Tool::PerspectiveCrop);
        assert!(quad(h.state()).is_some());
    }
    // A held letter (the spring-loaded tool) changes nothing either, nor after it is let go.
    hold(&mut h, Key::V);
    assert_eq!(h.state().ui.tool, Tool::PerspectiveCrop);
    assert!(h.state().ui.spring.is_none(), "no temporary tool");
    assert!(quad(h.state()).is_some());
}

#[test]
fn redo_still_runs_during_a_quad() {
    let mut h = harness();
    h.state_mut().run("edit.undo", json!({})).unwrap();
    let before = steps(&h);
    assert!(h.state().session.active().unwrap().history.redo_labels().next().is_some(), "a step to redo");
    draw_quad(&mut h);
    tap(&mut h, Key::Z, Modifiers::COMMAND | Modifiers::SHIFT);
    assert!(steps(&h) > before, "Redo ran");
    assert!(quad(h.state()).is_some());
}

#[test]
fn corners_still_being_clicked_keep_undo_and_the_tool_letters() {
    let mut h = harness();
    click(&mut h, [40.0, 30.0]);
    click(&mut h, [360.0, 30.0]);
    assert!(pending(h.state()) && quad(h.state()).is_none(), "two corners, no quad yet");
    let before = steps(&h);
    tap(&mut h, Key::Z, Modifiers::COMMAND);
    assert!(steps(&h) < before, "Undo ran");
    tap(&mut h, Key::V, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::Move, "V picked the Move tool");
}

#[test]
fn a_cancelled_quad_gives_the_keys_back() {
    let mut h = harness();
    draw_quad(&mut h);
    cancel(h.state_mut());
    h.run_steps(2);
    let before = steps(&h);
    tap(&mut h, Key::Z, Modifiers::COMMAND);
    assert!(steps(&h) < before, "Undo ran");
    tap(&mut h, Key::V, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::Move);
}

#[test]
fn an_applied_quad_gives_the_keys_back() {
    let mut h = harness();
    let uncropped = size(&h);
    draw_quad(&mut h);
    apply(h.state_mut());
    h.run_steps(2);
    assert_ne!(size(&h), uncropped, "the crop was applied");
    tap(&mut h, Key::Z, Modifiers::COMMAND);
    assert_eq!(size(&h), uncropped, "one Undo restores the uncropped document");
    tap(&mut h, Key::V, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::Move);
}
