//! #17608: Escape during a Brush stroke keeps the stroke and adds one Brush Tool history state.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{click, key, move_to, press, release};
use crate::state::Tool;

const NONE: Modifiers = Modifiers::NONE;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 200, "height": 150, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 30.0, "hardness": 1.0, "opacity": 1.0, "smoothing": {"amount": 0.0}}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    app
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn alpha(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().map_or(0.0, |s| s.rgba(x, y)[3])
}

fn last_name(app: &PhotocraftApp) -> String {
    app.session.active().unwrap().history.undo_label().unwrap_or_default().to_string()
}

#[test]
fn escape_mid_stroke_keeps_the_brush_stroke() {
    let mut app = app();
    let before = steps(&app);
    press(&mut app, [50.0, 70.0], NONE);
    move_to(&mut app, [150.0, 70.0], NONE);
    assert_eq!(steps(&app), before, "nothing committed while dragging");
    key(&mut app, egui::Key::Escape, NONE);
    assert_eq!(steps(&app), before + 1, "Escape commits one Brush Tool state");
    assert_eq!(last_name(&app), "Brush Tool");
    assert!(alpha(&app, 100, 70) > 0.5, "paint stays on the layer");
    move_to(&mut app, [180.0, 70.0], NONE);
    release(&mut app, [180.0, 70.0], NONE);
    assert_eq!(steps(&app), before + 1, "release after Escape adds no state");
}

#[test]
fn escape_right_after_press_keeps_the_dab() {
    let mut app = app();
    let before = steps(&app);
    press(&mut app, [80.0, 60.0], NONE);
    key(&mut app, egui::Key::Escape, NONE);
    assert_eq!(steps(&app), before + 1);
    assert_eq!(last_name(&app), "Brush Tool");
    assert!(alpha(&app, 80, 60) > 0.5, "the press dab stays");
}

#[test]
fn mixer_escape_still_discards() {
    let mut app = app();
    app.ui.tool = Tool::MixerBrush;
    app.sync_views();
    let before = steps(&app);
    press(&mut app, [50.0, 70.0], NONE);
    move_to(&mut app, [120.0, 70.0], NONE);
    key(&mut app, egui::Key::Escape, NONE);
    release(&mut app, [120.0, 70.0], NONE);
    assert_eq!(steps(&app), before, "Mixer Escape keeps today's discard");
}

/// The painted alpha along row `y` of the active layer, for comparing two ways of ending the same stroke.
fn row(app: &PhotocraftApp, y: i32) -> Vec<f32> {
    (0..200).map(|x| alpha(app, x, y)).collect()
}

/// The (left, top, right, bottom) of the painted pixels, as the issue measures a stroke by its layer bounds.
fn painted_bounds(app: &PhotocraftApp) -> (i32, i32, i32, i32) {
    let mut b = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for y in 0..150 {
        for x in 0..200 {
            if alpha(app, x, y) > 0.0 {
                b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
            }
        }
    }
    b
}

/// A first stroke ending at (50, 70), then a Shift-press at (150, 70): the Shift-click line's second end.
fn shift_click(app: &mut PhotocraftApp) {
    press(app, [20.0, 70.0], NONE);
    move_to(app, [50.0, 70.0], NONE);
    release(app, [50.0, 70.0], NONE);
    press(app, [150.0, 70.0], Modifiers::SHIFT);
}

#[test]
fn escape_after_a_shift_click_keeps_the_connecting_line() {
    let mut escaped = app();
    shift_click(&mut escaped);
    let before = steps(&escaped);
    key(&mut escaped, egui::Key::Escape, Modifiers::SHIFT);
    assert_eq!(steps(&escaped), before + 1, "Escape commits the line as one state");
    assert!(alpha(&escaped, 100, 70) > 0.5, "the line between the two clicks stays");

    let mut released = app();
    shift_click(&mut released);
    release(&mut released, [150.0, 70.0], Modifiers::SHIFT);
    assert_eq!(row(&escaped, 70), row(&released, 70), "Escape ends the Shift-click as a release at the same point does");
}

#[test]
fn a_press_after_an_escaped_shift_click_starts_a_new_stroke_without_the_stale_line() {
    let mut app = app();
    shift_click(&mut app);
    key(&mut app, egui::Key::Escape, Modifiers::SHIFT);
    let before = steps(&app);
    press(&mut app, [60.0, 20.0], NONE);
    release(&mut app, [60.0, 20.0], NONE);
    assert_eq!(steps(&app), before + 1, "the next press paints one new stroke");
    assert!(alpha(&app, 60, 20) > 0.5);
    assert!(alpha(&app, 100, 45) < 0.1, "no line is drawn from the old end to the new press");
}

#[test]
fn escape_keeps_the_selection_and_clips_the_kept_stroke_to_it() {
    let mut app = app();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 150})).unwrap();
    let selection = app.session.active().unwrap().doc.selection.clone();
    assert!(selection.is_some());
    press(&mut app, [20.0, 70.0], NONE);
    move_to(&mut app, [160.0, 70.0], NONE);
    key(&mut app, egui::Key::Escape, NONE);
    let st = app.session.active().unwrap();
    assert_eq!(st.doc.selection.as_ref().map(|s| s.content_bounds()), selection.as_ref().map(|s| s.content_bounds()), "Escape leaves the selection");
    assert!(alpha(&app, 60, 70) > 0.5, "painted inside");
    assert!(alpha(&app, 140, 70) < 0.1, "clipped outside the selection");
}

#[test]
fn escape_with_smoothing_matches_a_release_at_the_same_point_with_catch_up_on_and_off() {
    for catch_up in [false, true] {
        let stroke = |end: fn(&mut PhotocraftApp)| {
            let mut app = app();
            let smoothing = json!({"amount": 10.0, "catchUpOnEnd": catch_up});
            app.run("tools.setBrush", json!({"brush": {"size": 30.0, "hardness": 1.0, "opacity": 1.0, "smoothing": smoothing}})).unwrap();
            press(&mut app, [30.0, 40.0], NONE);
            for x in (40..=160).step_by(10) {
                move_to(&mut app, [f64::from(x), 40.0 + f64::from(x - 30) / 3.0], NONE);
            }
            end(&mut app);
            painted_bounds(&app)
        };
        // `release` first moves to the release point; the Escape run does the same so both see the same frames.
        let escaped = stroke(|app| {
            move_to(app, [160.0, 40.0 + 130.0 / 3.0], NONE);
            key(app, egui::Key::Escape, NONE);
        });
        let released = stroke(|app| release(app, [160.0, 40.0 + 130.0 / 3.0], NONE));
        assert_eq!(escaped, released, "catch-up {catch_up}: Escape and a release at the same point give the same layer bounds");
    }
}

/// #17608: a Shift+click after an Escaped stroke draws from where Escape ended it, not where the button came up.
#[test]
fn shift_click_after_an_escaped_stroke_starts_where_escape_ended_it() {
    let mut app = app();
    press(&mut app, [50.0, 30.0], NONE);
    move_to(&mut app, [90.0, 30.0], NONE);
    key(&mut app, egui::Key::Escape, NONE);
    move_to(&mut app, [170.0, 30.0], NONE);
    release(&mut app, [170.0, 30.0], NONE);
    assert!(alpha(&app, 140, 30) < 0.1, "moves after Escape paint nothing");
    click(&mut app, [90.0, 120.0], Modifiers::SHIFT);
    assert!(alpha(&app, 90, 75) > 0.5, "the line runs up to where Escape ended the stroke");
    assert!(alpha(&app, 170, 75) < 0.1 && alpha(&app, 130, 75) < 0.1, "nothing is drawn from the release point");
}

/// #17608 "not measured": Airbrush keeps today's behaviour (the stroke is dropped).
#[test]
fn escape_with_airbrush_still_discards() {
    let mut app = app();
    app.session.tools.brush.build_up = true;
    let before = steps(&app);
    press(&mut app, [50.0, 70.0], NONE);
    move_to(&mut app, [150.0, 70.0], NONE);
    key(&mut app, egui::Key::Escape, NONE);
    release(&mut app, [150.0, 70.0], NONE);
    assert_eq!(steps(&app), before, "Airbrush Escape keeps today's discard");
    assert!(alpha(&app, 100, 70) < 0.1);
}

/// The kept stroke commits with the live stroke's seed, as a release does: a textured stroke ended by Escape and one
/// ended by a release at the same point leave the same pixels.
#[test]
fn escape_commits_with_the_live_strokes_seed_like_a_release() {
    let stroke = |end: fn(&mut PhotocraftApp)| {
        let mut app = app();
        app.run(
            "tools.setBrush",
            json!({"brush": {"size": 30.0, "hardness": 0.3, "opacity": 1.0, "scattering": {"enabled": true, "scatter": {"jitter": 1.0}}, "smoothing": {"amount": 0.0}}}),
        )
        .unwrap();
        press(&mut app, [30.0, 70.0], NONE);
        move_to(&mut app, [150.0, 70.0], NONE);
        end(&mut app);
        (0..150).flat_map(|y| row(&app, y)).collect::<Vec<_>>()
    };
    let escaped = stroke(|app| key(app, egui::Key::Escape, NONE));
    let released = stroke(|app| release(app, [150.0, 70.0], NONE));
    assert_eq!(escaped, released, "Escape and a release at the same point commit the same stroke");
}

/// A last move too small to add a point (a quarter pixel or less) still ends the stroke where the pointer is, as the
/// release does, so a later Shift+click draws from there.
#[test]
fn escape_ends_the_stroke_at_the_pointer_after_a_move_too_small_for_a_point() {
    let end = |finish: fn(&mut PhotocraftApp)| {
        let mut app = app();
        press(&mut app, [50.0, 70.0], NONE);
        move_to(&mut app, [100.0, 70.0], NONE);
        move_to(&mut app, [100.2, 70.0], NONE);
        finish(&mut app);
        app.last_stroke_end.map(|(_, p)| [p[0], p[1]])
    };
    let escaped = end(|app| key(app, egui::Key::Escape, NONE));
    let released = end(|app| release(app, [100.2, 70.0], NONE));
    assert!(escaped.is_some_and(|p| p[0] > 100.0), "Escape ends the stroke past the last point, at the pointer: {escaped:?}");
    assert_eq!(escaped, released, "Escape ends the stroke where a release there would");
}

/// #17608 "not measured": Escape during a pen stroke keeps today's discard. The pen is told by the pointer's kind, so a
/// pen through Windows Ink, where the tablet feed reads nothing, is a pen too.
#[test]
fn escape_during_a_pen_stroke_still_discards() {
    use craft::behavior::PointerSample;
    use craft::ui::runtime::windows::{InjectedPointer, WindowHost};
    let mut app = app();
    let before = steps(&app);
    crate::canvas::testing::shown(&mut app);
    let host = WindowHost::of(&crate::canvas::testing::ctx(&app));
    let at = |app: &PhotocraftApp, x: f64| crate::canvas::testing::to_screen(app, [x, 70.0]);
    let pen = Some(PointerSample::new(0.8));
    let mods = craft::keymap::Mods::NONE;
    let settle = |app: &mut PhotocraftApp, host: &WindowHost| {
        for _ in 0..64 {
            crate::canvas::testing::frame(app);
            if host.injected_idle() {
                return;
            }
        }
        panic!("the injected input was not taken");
    };
    host.inject_pointer(egui::ViewportId::ROOT, InjectedPointer::down(craft::behavior::PointerButton::Primary, at(&app, 50.0), mods, pen));
    settle(&mut app, &host);
    for x in [80.0, 110.0, 150.0] {
        host.inject_pointer(egui::ViewportId::ROOT, InjectedPointer::move_to(at(&app, x), mods, pen));
        settle(&mut app, &host);
    }
    assert!(app.stylus.feed.get().is_none(), "no tablet feed: the pen comes only through the pointer, as with Windows Ink");
    key(&mut app, egui::Key::Escape, NONE);
    host.inject_pointer(egui::ViewportId::ROOT, InjectedPointer::up(at(&app, 150.0), mods));
    settle(&mut app, &host);
    assert_eq!(steps(&app), before, "Escape drops the pen stroke");
    assert!(alpha(&app, 100, 70) < 0.1, "nothing stays on the layer");
}
