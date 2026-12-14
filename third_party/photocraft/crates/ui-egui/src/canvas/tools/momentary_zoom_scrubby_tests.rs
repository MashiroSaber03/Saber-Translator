//! Real canvas key and pointer input for the temporary Zoom tool.

use egui::{Event, Key, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::active_view;
use crate::state::Tool;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness(scrubby: bool) -> AppHarness {
    let mut h = Harness::builder().with_size(vec2(1000.0, 700.0)).with_pixels_per_point(1.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({"width": 1200, "height": 1000})).unwrap();
        app.run("prefs.set", json!({"path": "general.animatedZoom", "value": false})).unwrap();
        app.ui.tool = Tool::Move;
        app.ui.tool_options.zoom_scrubby = scrubby;
        app
    });
    h.run_steps(4);
    actual_pixels(&mut h);
    h
}

fn actual_pixels(h: &mut AppHarness) {
    h.state_mut().run("view.actualPixels", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(zoom(h), 1.0);
}

fn zoom(h: &AppHarness) -> f64 {
    active_view(h.state()).expect("the document canvas is shown").zoom
}

fn primary() -> Modifiers {
    let macos = cfg!(target_os = "macos");
    Modifiers { command: true, mac_cmd: macos, ctrl: !macos, ..Modifiers::NONE }
}

fn key(h: &mut AppHarness, key: Key, pressed: bool, modifiers: Modifiers) {
    h.event(Event::ModifiersChanged(modifiers));
    h.event_modifiers(Event::Key { key, physical_key: Some(key), pressed, repeat: false, modifiers }, modifiers);
    h.step();
}

fn button(h: &mut AppHarness, pos: Pos2, pressed: bool, modifiers: Modifiers) {
    h.event_modifiers(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers }, modifiers);
    h.step();
}

fn pointer(h: &mut AppHarness, pos: Pos2, modifiers: Modifiers) {
    h.event_modifiers(Event::PointerMoved(pos), modifiers);
    h.step();
}

fn start_drag(h: &mut AppHarness, held: Key, mods: Modifiers) -> Pos2 {
    let from = active_view(h.state()).unwrap().rect.center() - vec2(100.0, 70.0);
    pointer(h, from, Modifiers::NONE);
    key(h, held, true, mods);
    button(h, from, true, mods);
    from
}

#[test]
fn temporary_zoom_marquee_survives_releasing_space_and_command_during_the_drag() {
    let mut h = harness(false);
    let before = active_view(h.state()).unwrap();
    let revision = h.state().session.active().unwrap().revision;
    let mods = primary();
    let from = start_drag(&mut h, Key::Space, mods);
    pointer(&mut h, from + vec2(70.0, 35.0), mods);
    assert_eq!(zoom(&h), before.zoom, "the marquee leaves the zoom alone until pointer up");

    key(&mut h, Key::Space, false, Modifiers::NONE);
    let to = from + vec2(120.0, 60.0);
    pointer(&mut h, to, Modifiers::NONE);
    assert_eq!(zoom(&h), before.zoom, "releasing the shortcut mid-drag keeps the marquee");

    button(&mut h, to, false, Modifiers::NONE);
    h.run_steps(2);
    let shown = active_view(h.state()).unwrap();
    let expected_zoom = f64::from((before.rect.width() / 120.0).min(before.rect.height() / 60.0));
    let expected_center = before.to_doc(from.lerp(to, 0.5));
    assert!((shown.zoom - expected_zoom).abs() < 0.01, "the final rectangle fits on release: {}", shown.zoom);
    assert!((shown.center - expected_center).hypot() < 1.0, "the rectangle centre becomes the view centre");
    assert_eq!(h.state().ui.tool, Tool::Move);
    assert_eq!(h.state().session.active().unwrap().revision, revision, "zoom does not add an edit");
}

#[test]
fn temporary_zoom_preserves_scrubbing_alt_space_and_clicks() {
    let mut h = harness(true);
    for mods in [primary(), Modifiers::ALT] {
        let from = start_drag(&mut h, Key::Space, mods);
        // The first move 12 points out starts the scrub and zooms nothing; the next one scrubs.
        pointer(&mut h, from + vec2(20.0, 10.0), mods);
        assert_eq!(zoom(&h), 1.0, "the move that starts the scrub leaves the zoom");
        let to = from + vec2(100.0, 50.0);
        pointer(&mut h, to, mods);
        let old_zoom = zoom(&h);
        assert!(old_zoom > 1.0, "the original gesture scrubs before release");
        button(&mut h, to, false, mods);
        key(&mut h, Key::Space, false, Modifiers::NONE);
        actual_pixels(&mut h);

        if mods == Modifiers::ALT {
            h.state_mut().ui.tool_options.zoom_scrubby = false;
            let from = start_drag(&mut h, Key::Space, mods);
            pointer(&mut h, from + vec2(20.0, 10.0), mods);
            let to = from + vec2(100.0, 50.0);
            pointer(&mut h, to, mods);
            assert!((zoom(&h) - old_zoom).abs() < 1e-6, "Alt+Space keeps its existing drag behavior");
            button(&mut h, to, false, mods);
            key(&mut h, Key::Space, false, Modifiers::NONE);
            actual_pixels(&mut h);
        }
    }

    let mods = primary();
    let at = start_drag(&mut h, Key::Space, mods);
    button(&mut h, at, false, mods);
    key(&mut h, Key::Space, false, Modifiers::NONE);
    h.run_steps(2);
    assert!(zoom(&h) > 1.0, "with Scrubby off a click still steps zoom in");
    assert_eq!(h.state().ui.tool, Tool::Move);
}

#[test]
fn held_z_still_uses_the_selected_zoom_tool_options() {
    let mut h = harness(false);
    let from = start_drag(&mut h, Key::Z, Modifiers::NONE);
    let to = from + vec2(120.0, 60.0);
    pointer(&mut h, to, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::Zoom);
    assert_eq!(zoom(&h), 1.0, "held Z still draws a marquee with Scrubby off");
    button(&mut h, to, false, Modifiers::NONE);
    key(&mut h, Key::Z, false, Modifiers::NONE);
    h.run_steps(2);
    assert!(zoom(&h) > 2.0);
    assert_eq!(h.state().ui.tool, Tool::Move);
}
