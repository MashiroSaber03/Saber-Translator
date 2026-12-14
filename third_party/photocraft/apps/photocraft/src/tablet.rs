//! Pen tablet pressure, tilt, rotation and eraser end on macOS and Linux (X11 and Wayland, issue #79), and
//! barrel button (#5905) and eraser end (#2285) on Windows.
//!
//! craft-libs' `craft_tablet::egui::Tablet` starts the reader that fits the window (XInput2, Wayland tablet-v2, the
//! AppKit monitor, the Windows pointer hooks, or WinTab when Preferences > Tools > Pen Tablet > Tablet input is set
//! to WinTab) and, on native Wayland, turns the pen's moves and presses into the window's input (#639). This module
//! is PhotoCraft's side: each sample goes into the UI's [`StylusFeed`], where the canvas reads it exactly like the
//! web runner's Pointer Events and automation's simulated pen, and the Windows barrel button and pen end reach the
//! UI as services.

use craft_tablet::Sample;
use photocraft_ui_egui::stylus::{PenSample, StylusFeed};

/// A tablet sample (radians) as the UI's pen sample (degrees, rotation 0..360 clockwise).
pub fn pen_sample(s: Sample) -> PenSample {
    PenSample {
        pressure: s.pressure,
        tilt_x: s.tilt[0].to_degrees(),
        tilt_y: s.tilt[1].to_degrees(),
        rotation: s.rotation.to_degrees().rem_euclid(360.0),
        eraser: s.eraser,
    }
    .sanitized()
}

/// Writes tablet samples into `feed` (`None` = a mouse).
pub fn sink(feed: StylusFeed) -> impl Fn(Option<Sample>) + Send + Sync + 'static {
    move |s| feed.set(s.map(pen_sample))
}

/// Starts the pen reader for the main window, writing into `feed`; `wintab` is the WinTab preference (Windows).
/// The canvas reads pressure from the feed, so the adapter hands the frame none. Keep the result until the
/// event loop returns and call its `raw_input_hook` before each frame's input is processed.
pub fn start(cc: &eframe::CreationContext<'_>, feed: &StylusFeed, wintab: bool) -> craft_tablet::egui::Tablet {
    let options = craft_tablet::egui::Options::new("photocraft").frame_force(false).wintab(wintab).sink(sink(feed.clone()));
    craft_tablet::egui::Tablet::start(&cc.egui_ctx, cc.winit_window().cloned(), options)
}

/// Stylus barrel button down check (Windows). The right mouse button is left to egui, which
/// reports the logical secondary button (swapped buttons included) for the app's own window only.
#[cfg(target_os = "windows")]
pub fn right_button_service() -> Option<photocraft_ui_egui::RightButtonDownFn> {
    Some(Box::new(craft_tablet::windows_ink::is_barrel_button_down))
}

#[cfg(not(target_os = "windows"))]
pub fn right_button_service() -> Option<photocraft_ui_egui::RightButtonDownFn> {
    None
}

/// Which end of the pen is in use (Windows): flipping the pen to its eraser end selects the
/// Eraser (#2285). Elsewhere the end arrives with the samples in the stylus feed.
#[cfg(target_os = "windows")]
pub fn pen_end_service() -> Option<photocraft_ui_egui::PenEndFn> {
    Some(Box::new(craft_tablet::windows_ink::take_pen_end))
}

#[cfg(not(target_os = "windows"))]
pub fn pen_end_service() -> Option<photocraft_ui_egui::PenEndFn> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_tablet::pen::Update;
    use craft_tablet::{appkit, pen, xi};

    /// A reading in degrees (rotation clockwise) as a tablet sample.
    fn degrees(pressure: f32, tilt_x: f32, tilt_y: f32, rotation: f32, eraser: bool) -> Sample {
        Sample { pressure, tilt: [tilt_x.to_radians(), tilt_y.to_radians()], rotation: rotation.to_radians(), eraser, wheel: None }
    }

    /// Equal within the rounding of a degree/radian round trip.
    fn close(a: PenSample, b: PenSample) -> bool {
        let near = |x: f32, y: f32| (x - y).abs() < 1e-3;
        near(a.pressure, b.pressure) && near(a.tilt_x, b.tilt_x) && near(a.tilt_y, b.tilt_y) && near(a.rotation, b.rotation) && a.eraser == b.eraser
    }
    use photocraft_ui_egui::PhotocraftApp;
    use photocraft_ui_egui::state::Tool;
    use serde_json::{Value, json};

    #[test]
    fn samples_map_and_sanitize() {
        let p = pen_sample(degrees(0.25, 30.0, -10.0, 90.0, true));
        assert!(close(p, PenSample { pressure: 0.25, tilt_x: 30.0, tilt_y: -10.0, rotation: 90.0, eraser: true }), "{p:?}");
        let p = pen_sample(degrees(f32::NAN, 500.0, f32::NEG_INFINITY, -45.0, false));
        assert!(close(p, PenSample { pressure: 1.0, tilt_x: 90.0, tilt_y: 0.0, rotation: 315.0, eraser: false }), "{p:?}");
        let feed = StylusFeed::default();
        let f = sink(feed.clone());
        f(Some(Sample { pressure: 0.5, ..Default::default() }));
        assert_eq!(feed.get().map(|p| p.pressure), Some(0.5));
        f(None);
        assert_eq!(feed.get(), None);
    }

    /// The platform path end to end, minus the OS: raw AppKit / XInput2 values → the crate's
    /// mapping → this module's sink → the stylus feed → window pointer input on the whole app → `paint.stroke`.
    /// A light-to-heavy pen stroke must paint thin and faint at the light end and wide and opaque
    /// at the heavy end (Size and Opacity on Pen Pressure); a mouse paints full strength.
    fn pressure_stroke(mut next: impl FnMut(f32) -> Option<Sample>) -> (f64, f64, f64, f64) {
        use egui_kittest::Harness;
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({"width": 240, "height": 80, "background": "white"})).unwrap();
        // The app shares the harness's context, which is where the window's pointer input arrives.
        let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_max_steps(64).build_eframe(move |cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            PhotocraftApp::with_context(cc.egui_ctx.clone(), session, Default::default())
        });
        let sink = sink(h.state().stylus.feed.clone());
        // PLAN: assumed `PhotocraftApp::sync_views`, `last_canvas_rect` and `ui.views[..]` are public, as the app's own tests read them.
        h.state_mut().sync_views();
        h.run_steps(4);
        // The tool first: each tool keeps its own brush, so the brush below is the Brush's.
        h.state_mut().ui.tool = Tool::Brush;
        h.run_steps(2);
        h.state_mut().session.execute("tools.setColors", json!({"foreground": [0.0, 0.0, 0.0, 1.0]})).unwrap();
        let brush = json!({"size": 30, "hardness": 1.0, "spacing": 0.05, "pressureSize": true, "pressureOpacity": true, "smoothing": {"amount": 0}});
        h.state_mut().session.execute("tools.setBrush", json!({ "brush": brush })).unwrap();
        {
            let v = &mut h.state_mut().ui.views[0];
            v.zoom = 1.0;
            v.center = [120.0, 40.0];
            v.clear_pending();
        }
        h.run_steps(2);
        // The document point (x, y) on screen, with the view at 100 % centred on (120, 40).
        let at = |h: &Harness<'_, Box<PhotocraftApp>>, x: f64, y: f64| h.state().last_canvas_rect.center() + egui::vec2((x - 120.0) as f32, (y - 40.0) as f32);
        let n = 20;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            sink(next(0.1 + 0.9 * t));
            let p = at(&h, 20.0 + 200.0 * f64::from(t), 40.0);
            h.event(egui::Event::PointerMoved(p));
            h.run_steps(1);
            if i == 0 {
                h.event(egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
                h.run_steps(1);
            }
        }
        let end = at(&h, 220.0, 40.0);
        h.event(egui::Event::PointerButton { pos: end, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
        h.run_steps(3);
        sink(None);
        let app = h.state_mut();
        // Darkness (1 - luma) along x = 50 (light end) and x = 200 (heavy end), and the painted
        // half-width there.
        let mut dark = |x: i32, y: i32| -> f64 {
            let px: Value = app.session.execute("document.pixel", json!({"x": x, "y": y})).unwrap();
            1.0 - px[0].as_f64().unwrap()
        };
        let (light, heavy) = (dark(50, 40), dark(200, 40));
        let light_w = (0..40).take_while(|d| dark(50, 40 + d) > 0.02).count() as f64;
        let heavy_w = (0..40).take_while(|d| dark(200, 40 + d) > 0.02).count() as f64;
        (light, light_w, heavy, heavy_w)
    }

    #[test]
    fn appkit_tablet_pressure_drives_stroke_width_and_opacity() {
        let mut st = appkit::State::default();
        let (light_dark, light_w, heavy_dark, heavy_w) = pressure_stroke(|p| {
            let e = {
                let mut e = appkit::RawEvent::default();
                e.kind = appkit::event_type::LEFT_MOUSE_DRAGGED;
                e.subtype = appkit::subtype::TABLET_POINT;
                e.pressure = p;
                e
            };
            match st.handle(&e) {
                Update::Set(s) => s,
                Update::Keep => None,
            }
        });
        assert!(heavy_w > light_w * 2.0, "width responds: {light_w} → {heavy_w}");
        assert!(heavy_dark > light_dark + 0.3, "opacity responds: {light_dark} → {heavy_dark}");
        assert!(heavy_dark > 0.9, "full pressure paints (nearly) opaque: {heavy_dark}");

        // A mouse (non-tablet subtype) through the same path: full size and opacity throughout.
        let mut st = appkit::State::default();
        let (m_dark, m_w, _, _) = pressure_stroke(|p| {
            let e = {
                let mut e = appkit::RawEvent::default();
                e.kind = appkit::event_type::LEFT_MOUSE_DRAGGED;
                e.subtype = appkit::subtype::MOUSE;
                e.pressure = p;
                e
            };
            match st.handle(&e) {
                Update::Set(s) => s,
                Update::Keep => None,
            }
        });
        assert!(m_dark > 0.9 && m_w >= heavy_w - 1.0, "mouse = pressure 1: {m_dark}, {m_w}");
    }

    /// Replay #10460's reported values through the public mapper, real feed and brush consumer.
    /// The master/slave ordering is a control, not an asserted recording of the reporter's app.
    #[test]
    fn intuos_pressure_reaches_brush_with_sparse_axes_and_master_events() {
        use egui_kittest::Harness;

        /// One raw event as craft-tablet's X11 reader reads it: keyed by its source, and a master's copy of the
        /// event before it skipped.
        fn read(state: &mut pen::State, copies: &mut xi::RawCopies, device: u16, source: u16, time: u32, valuators: &[(u16, f64)]) -> Update {
            if copies.is_copy(device, source, time, 0) {
                return Update::Keep;
            }
            state.handle_raw(source, valuators.iter().map(|&(n, v)| (n, v, v)))
        }

        for master_first in [false, true] {
            let mut state = pen::State::default();
            let mut copies = xi::RawCopies::default();
            let mut time = 0;
            state.set_devices([
                pen::Device::new(19, "Wacom Intuos3 6x11 Pen stylus", None, [(2, "Abs Pressure".into(), 0.0, 65536.0)]),
                pen::Device::new(12, "Mouse", None, [(0, "Rel X".into(), -1.0, -1.0)]),
            ]);
            // Drive the current primary canvas through window pointer input, not the removed
            // direct ToolEvent dispatcher. The app and harness share the real input context.
            let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
                PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
                PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
            });
            let app = h.state_mut();
            app.session.execute("file.new", json!({"width": 120, "height": 80})).unwrap();
            app.session.execute("layer.new.layer", json!({})).unwrap();
            app.ui.tool = Tool::Brush;
            app.sync_views();
            let feed = app.stylus.feed.clone();
            let send = sink(feed);
            let dispatch = |update| {
                if let Update::Set(sample) = update {
                    send(sample);
                }
            };
            h.run_steps(4);
            // Record the dispatched samples without timed stationary points from smoothing catch-up.
            h.state_mut().session.execute("tools.setBrush", json!({"brush": {"smoothing": {"amount": 0}}})).unwrap();
            {
                let view = &mut h.state_mut().ui.views[0];
                view.zoom = 1.0;
                view.center = [60.0, 40.0];
                view.clear_pending();
            }
            h.run_steps(2);
            let at = |h: &Harness<'_, Box<PhotocraftApp>>, x: f64| h.state().last_canvas_rect.center() + egui::vec2((x - 60.0) as f32, -20.0);
            let raw = [53107.0, 50289.0, 17296.0];
            for (index, value) in raw.into_iter().enumerate() {
                // The pen's event and its master's copy (device 2, the pen as source), in either order.
                time += 1;
                for device in if master_first { [2, 19] } else { [19, 2] } {
                    dispatch(read(&mut state, &mut copies, device, 19, time, &[(2, value)]));
                }
                // A sparse motion that carries no pressure, and an unknown device.
                time += 1;
                for device in [19, 2] {
                    dispatch(read(&mut state, &mut copies, device, 19, time, &[(0, 10.0)]));
                }
                time += 1;
                dispatch(read(&mut state, &mut copies, 99, 99, time, &[(2, value)]));
                let x = 10.0 + index as f64 * 40.0;
                let pos = at(&h, x);
                h.event(egui::Event::PointerMoved(pos));
                h.run_steps(1);
                if index == 0 {
                    h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
                    h.run_steps(1);
                }
                let pressure = h.state().stylus.pressure();
                assert!((f64::from(pressure) - value / 65536.0).abs() < 1e-6);
            }
            dispatch(read(&mut state, &mut copies, 19, 19, time + 1, &[(2, 0.0)]));
            dispatch(read(&mut state, &mut copies, 19, 19, time + 2, &[]));
            let pos = at(&h, 90.0);
            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
            h.run_steps(4);
            assert_eq!(h.state().stylus.pressure(), 0.0, "a lift is not mouse pressure");
            let app = h.state_mut();
            let (_, stroke) = app.session.journal.iter().rev().find(|(id, _)| id == "paint.stroke").unwrap();
            for (index, value) in raw.into_iter().enumerate() {
                assert_eq!(stroke["points"][index][2], json!((value / 65536.0) as f32 as f64));
            }
            dispatch(read(&mut state, &mut copies, 12, 12, time + 3, &[(0, 1.0)]));
            let pos = at(&h, 10.0);
            h.event(egui::Event::PointerMoved(pos));
            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
            h.run_steps(1);
            assert_eq!(h.state().stylus.pressure(), 1.0, "a genuine mouse remains full strength");
            h.state_mut().session.execute("prefs.set", json!({"path": "tools.useTabletPressure", "value": false})).unwrap();
            dispatch(read(&mut state, &mut copies, 19, 19, time + 4, &[(2, 53107.0)]));
            let pos = at(&h, 50.0);
            h.event(egui::Event::PointerMoved(pos));
            h.run_steps(1);
            assert_eq!(h.state().stylus.pressure(), 1.0, "the preference still disables pressure");
            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
            h.run_steps(1);
        }
    }

    /// The Wayland path end to end, minus the compositor: tool events → the crate's mapping → each move's sample into
    /// this module's sink before the move reaches the window → the whole app → `paint.stroke` with the pen's pressure.
    #[test]
    fn wayland_tool_events_paint_with_pressure() {
        use craft_tablet::wayland::pointer::{Action, Button, Tool as WlTool, ToolEvent};
        use egui_kittest::Harness;
        let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
        });
        let app = h.state_mut();
        app.session.execute("file.new", json!({"width": 120, "height": 80})).unwrap();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.ui.tool = Tool::Brush;
        app.sync_views();
        let sink = sink(app.stylus.feed.clone());
        h.run_steps(4);
        h.state_mut().session.execute("tools.setBrush", json!({"brush": {"smoothing": {"amount": 0}}})).unwrap();
        {
            let view = &mut h.state_mut().ui.views[0];
            view.zoom = 1.0;
            view.center = [60.0, 40.0];
            view.clear_pending();
        }
        h.run_steps(2);
        let origin = h.state().last_canvas_rect.center() - egui::vec2(60.0, 40.0);
        let mut tool = WlTool::default();
        let mut last = None;
        let mut frame = |h: &mut Harness<'_, Box<PhotocraftApp>>, events: &[ToolEvent]| {
            for &event in events {
                // What `craft_tablet::egui::Tablet` adds to the frame's input at scale 1 (its mapping is tested there).
                for action in tool.handle(event) {
                    match action {
                        Action::Move { x, y, sample } => {
                            sink(Some(sample));
                            let pos = egui::pos2(x as f32, y as f32);
                            last = Some(pos);
                            h.event(egui::Event::PointerMoved(pos));
                        }
                        Action::Button { button: Button::Primary, pressed } => {
                            let pos = last.expect("a press after a move");
                            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE });
                        }
                        Action::Leave => {
                            sink(None);
                            last = None;
                            h.event(egui::Event::PointerGone);
                        }
                        _ => {}
                    }
                }
            }
            h.run_steps(1);
        };
        let at = |x: f32| (f64::from(origin.x + x), f64::from(origin.y + 20.0));
        let (x0, y0) = at(10.0);
        frame(&mut h, &[ToolEvent::HasPressure, ToolEvent::ProximityIn { on_window: true }, ToolEvent::Motion { x: x0, y: y0 }, ToolEvent::Frame]);
        frame(&mut h, &[ToolEvent::Down, ToolEvent::Pressure(16384), ToolEvent::Frame]);
        for (i, raw) in [32768, 49152, 65535].into_iter().enumerate() {
            let (x, y) = at(10.0 + 25.0 * (i as f32 + 1.0));
            frame(&mut h, &[ToolEvent::Motion { x, y }, ToolEvent::Pressure(raw), ToolEvent::Frame]);
        }
        frame(&mut h, &[ToolEvent::Up, ToolEvent::Pressure(0), ToolEvent::Frame]);
        frame(&mut h, &[ToolEvent::ProximityOut, ToolEvent::Frame]);
        h.run_steps(3);
        let app = h.state_mut();
        let (_, stroke) = app.session.journal.iter().rev().find(|(id, _)| id == "paint.stroke").expect("the pen painted a stroke");
        let pressures: Vec<f64> = stroke["points"].as_array().unwrap().iter().map(|p| p[2].as_f64().unwrap()).collect();
        assert!(pressures.len() >= 4, "{pressures:?}");
        assert!(pressures.iter().all(|&p| p > 0.2 && p <= 1.0), "pen pressure, not mouse pressure 1 throughout: {pressures:?}");
        assert!(pressures.first() < pressures.last(), "pressure rises along the stroke: {pressures:?}");
        assert_eq!(app.stylus.feed.get(), None, "the pen left");
    }

    #[test]
    fn use_tablet_pressure_off_paints_like_a_mouse() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.session.execute("prefs.set", json!({"path": "tools.useTabletPressure", "value": false})).unwrap();
        // The canvas copies the preference each frame; do what it does.
        app.stylus.use_pressure = app.session.prefs().tools.use_tablet_pressure;
        sink(app.stylus.feed.clone())(Some(degrees(0.2, 40.0, 0.0, 0.0, false)));
        assert_eq!(app.stylus.pressure(), 1.0);
        assert_eq!(app.stylus.sample(), None);
    }

    #[test]
    fn eraser_end_switches_to_the_eraser_and_back() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        let sink = sink(app.stylus.feed.clone());
        let mut st = appkit::State::default();
        let mut send = |e: appkit::RawEvent| {
            if let Update::Set(s) = st.handle(&e) {
                sink(s);
            }
        };
        let prox = |device, entering| {
            let mut e = appkit::RawEvent::default();
            e.kind = appkit::event_type::TABLET_PROXIMITY;
            e.device = device;
            e.entering = entering;
            e
        };
        app.ui.tool = Tool::Brush;
        send(prox(appkit::device::PEN, true));
        assert!(!photocraft_ui_egui::stylus::Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Brush, "the tip changes nothing");
        send(prox(appkit::device::PEN, false));
        send(prox(appkit::device::ERASER, true));
        assert!(photocraft_ui_egui::stylus::Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Eraser);
        // Mouse moves in between change nothing; the tip coming back restores the Brush.
        send({
            let mut e = appkit::RawEvent::default();
            e.kind = appkit::event_type::MOUSE_MOVED;
            e
        });
        assert!(!photocraft_ui_egui::stylus::Stylus::sync_eraser_tool(&mut app));
        send(prox(appkit::device::PEN, true));
        assert!(photocraft_ui_egui::stylus::Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Brush);
    }

    /// Windows: what the pointer hooks record reaches the Eraser switch through the service the
    /// app installs (#2285).
    #[cfg(target_os = "windows")]
    #[test]
    fn windows_eraser_end_switches_to_the_eraser_and_back() {
        use craft_tablet::windows_ink::{
            PEN_FLAG_ERASER, PEN_FLAG_INVERTED, WM_POINTERDOWN, WM_POINTERLEAVE, WM_POINTERUP, WM_POINTERUPDATE, handle_pointer_message,
        };
        use photocraft_ui_egui::stylus::Stylus;
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.services.pen_end = pen_end_service();
        app.ui.tool = Tool::Brush;
        let hover = |pen_flags: u32| handle_pointer_message(WM_POINTERUPDATE, 1, move |_| Some(pen_flags));
        hover(0);
        assert!(!Stylus::sync_eraser_tool(&mut app), "the tip changes nothing");
        hover(PEN_FLAG_ERASER);
        assert!(!Stylus::sync_eraser_tool(&mut app), "an eraser button on the barrel is not the eraser end");
        handle_pointer_message(WM_POINTERLEAVE, 1, |_| None);
        hover(PEN_FLAG_INVERTED);
        assert!(Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Eraser);
        handle_pointer_message(WM_POINTERLEAVE, 1, |_| None);
        assert!(!Stylus::sync_eraser_tool(&mut app), "out of range");
        hover(0);
        assert!(Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Brush, "the tip restores the Brush");
        // An eraser-end tap and the pen leaving, all before the next frame: the frame that
        // handles the queued click still selects the Eraser.
        handle_pointer_message(WM_POINTERDOWN, 1, |_| Some(PEN_FLAG_INVERTED | PEN_FLAG_ERASER));
        handle_pointer_message(WM_POINTERUP, 1, |_| None);
        handle_pointer_message(WM_POINTERLEAVE, 1, |_| None);
        assert!(Stylus::sync_eraser_tool(&mut app));
        assert_eq!(app.ui.tool, Tool::Eraser);
        assert!(!Stylus::sync_eraser_tool(&mut app), "out of range");
    }
}
