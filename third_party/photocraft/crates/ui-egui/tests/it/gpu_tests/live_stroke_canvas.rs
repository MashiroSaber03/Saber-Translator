//! #189: while a Brush stroke is drawn, the canvas must show the stroke as it will be committed.
//! v0.1 drew a stand-in while dragging, a foreground-coloured egui polyline as wide as the brush,
//! which egui tessellates into hard pie wedges fanning out from the start once the brush is much
//! wider than the pointer's steps (zoomed in). The real stroke only appeared on release.
//!
//! These drive the real app offscreen and compare the screen at the last pointer move with the
//! screen after release, on the GPU canvas and on the CPU canvas (flipped views draw through it),
//! at several zooms, with smoothing, pressure, and 8- and 16-bit documents. Skips when no GPU
//! adapter exists (like `color_managed_canvas.rs`).

use photocraft_ui_egui::PhotocraftApp;
use photocraft_ui_egui::control::{ControlRequest, handle};
use serde_json::{Value, json};

type Harness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;
type Pixels = Vec<[u8; 4]>;

#[test]
fn raw_pointer_brush_and_mixer_pixels_appear_in_the_input_frame() {
    use photocraft_ui_egui::state::Tool;
    let _gpu = photocraft_testkit::gpu_lock();
    // One harness for every case: each case closes what the last one left open and sets its own tool, view flip,
    // brush and colours, so a fresh harness per case only repeated the wgpu setup.
    let Some(mut h) = harness() else { return };
    for flip in [false, true] {
        for tool in [Tool::Brush, Tool::MixerBrush] {
            let app = h.state_mut();
            while app.session.active().is_some() {
                app.run("file.close", json!({"discard": true})).unwrap();
            }
            app.run("file.new", json!({"width":300,"height":200,"background":"white"})).unwrap();
            app.run("edit.fill", json!({"color":"#2040df"})).unwrap();
            app.run("tools.setColors", json!({"foreground":"#ef2000"})).unwrap();
            app.run("tools.setBrush", json!({"brush":{"size":24,"hardness":1.0,"pressureSize":false,"smoothing":{"amount":0.0}}})).unwrap();
            app.ui.tool = tool;
            app.ui.view.flip_horizontal = flip;
            app.sync_views();
            h.run_steps(4);
            let at = h.state().last_canvas_rect.center();
            let before = rendered(&mut h, Harness::render).get_pixel(at.x as u32, at.y as u32).0;
            h.input_mut().events.push(egui::Event::PointerMoved(at));
            h.input_mut().events.push(egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            });
            h.step();
            let image = rendered(&mut h, Harness::render);
            assert_ne!(image.get_pixel(at.x as u32, at.y as u32).0, before, "{tool:?} flip={flip}: press visible in its own frame");
            let next = at + egui::vec2(40.0, 0.0);
            h.input_mut().events.push(egui::Event::PointerMoved(next));
            h.step();
            let image = rendered(&mut h, Harness::render);
            assert_ne!(image.get_pixel(next.x as u32, next.y as u32).0, before, "{tool:?} flip={flip}: move visible in its own frame");
            if tool == Tool::MixerBrush
                && !flip
                && let Ok(path) = std::env::var("PHOTOCRAFT_TEST_SNAPSHOT")
            {
                image.save(path).unwrap();
            }
            h.input_mut().events.push(egui::Event::PointerButton {
                pos: next,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            });
            h.step();
            assert!(!h.state().ui.status_error, "{}", h.state().ui.status);
            assert_eq!(h.state().session.active().unwrap().history.undo_label(), Some(if tool == Tool::MixerBrush { "Mixer Brush" } else { "Brush Tool" }));
        }
    }
}

fn harness() -> Option<Harness> {
    let built = std::panic::catch_unwind(|| {
        egui_kittest::Harness::builder().with_size(egui::vec2(900.0, 640.0)).with_pixels_per_point(1.0).with_max_steps(64).wgpu().build_eframe(|cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            #[cfg(not(target_arch = "wasm32"))]
            photocraft_raster::spill::use_test_volume_space();
            let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
            if let Some(rs) = cc.wgpu_render_state.as_ref() {
                DEVICE.set(Some(rs.device.clone()));
                app.set_wgpu(rs.clone());
            }
            app
        })
    });
    match built {
        Ok(h) => Some(h),
        Err(_) => {
            eprintln!("skipping: no GPU adapter");
            None
        }
    }
}

thread_local! {
    /// The wgpu device of the harness this thread built last.
    static DEVICE: std::cell::RefCell<Option<eframe::wgpu::Device>> = const { std::cell::RefCell::new(None) };
}

/// Calls `render` (`Harness::render`) and returns its image. egui_kittest submits the frame and waits
/// 10 s for the GPU. Windows CI renders on WARP, a software rasterizer, where a frame can take longer
/// while other GPU tests run, and the submitted frame keeps running after the timeout. After a timeout
/// this waits up to 120 s for the device to finish all submitted work, then renders the frame once more
/// with nothing else queued. A render that times out again fails the test. Any other render error fails
/// the test at once, without a second render.
fn rendered<H, T>(h: &mut H, render: fn(&mut H) -> Result<T, String>) -> T {
    match render(h) {
        Ok(image) => image,
        Err(err) if is_gpu_wait_timeout(&err) => {
            DEVICE.with_borrow(|device| {
                if let Some(device) = device
                    && let Err(wait) = device.poll(eframe::wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(120)) })
                {
                    panic!("render: {err}; waiting for the device: {wait}");
                }
            });
            render(h).unwrap_or_else(|again| panic!("render: {err}; again with the device idle: {again}"))
        }
        Err(err) => panic!("render: {err}"),
    }
}

/// Whether `err` is the error egui_kittest's wgpu renderer returns when its GPU wait times out: it
/// formats the `wgpu::PollError` as `PollError: {err}`.
fn is_gpu_wait_timeout(err: &str) -> bool {
    err == format!("PollError: {}", eframe::wgpu::PollError::Timeout)
}

/// `rendered` renders again only after a GPU wait timeout. No GPU is needed: the render is a counter,
/// and with no harness built on this thread there is no device to wait for.
#[test]
fn rendered_retries_only_a_gpu_wait_timeout() {
    fn timeout_then_ok(calls: &mut u32) -> Result<u32, String> {
        *calls += 1;
        if *calls == 1 { Err(format!("PollError: {}", eframe::wgpu::PollError::Timeout)) } else { Ok(*calls) }
    }
    fn other_error_then_ok(calls: &mut u32) -> Result<u32, String> {
        *calls += 1;
        if *calls == 1 { Err(format!("PollError: {}", eframe::wgpu::PollError::WrongSubmissionIndex(2, 1))) } else { Ok(*calls) }
    }
    let mut calls = 0;
    assert_eq!(rendered(&mut calls, timeout_then_ok), 2, "a timeout renders once more");
    let mut calls = 0;
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rendered(&mut calls, other_error_then_ok)));
    assert!(failed.is_err(), "another render error fails the test");
    assert_eq!(calls, 1, "another render error is not rendered again");
    assert!(!is_gpu_wait_timeout("PollError: wgpu device lost"));
}

/// Runs a control call and the frame that shows it; returns that (call + frame) time in ms.
fn control(h: &mut Harness, method: &str, params: Value) -> f64 {
    let ctx = h.ctx.clone();
    let (req, _rx) = ControlRequest::new(method, params);
    let t0 = std::time::Instant::now();
    handle(h.state_mut(), &ctx, &req);
    h.step();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    h.run_steps(2);
    ms
}

#[derive(Clone, Copy, Debug)]
struct Case {
    zoom: f32,
    smoothing: f32,
    hardness: f32,
    depth: u8,
    pressure: bool,
    /// Flipped view: drawn through the CPU canvas texture instead of the GPU canvas.
    flip: bool,
}

/// A dark blue document with a white line, then a soft black stroke across it. Returns the
/// canvas pixels before the stroke, at its last pointer move, and after release, and whether
/// the GPU canvas drew them.
fn frames(h: &mut Harness, c: Case) -> (Pixels, Pixels, Pixels, bool) {
    let mut times = Vec::new();
    {
        let app = h.state_mut();
        // Close what an earlier case left open.
        while app.session.active().is_some() {
            app.run("file.close", json!({"discard": true})).expect("close");
        }
        app.run("file.new", json!({"width": 300, "height": 200, "depth": c.depth, "background": "white"})).expect("new");
        app.run("edit.fill", json!({"color": "#1a2550"})).expect("fill");
        app.run("paint.stroke", json!({"points": [[60, 60, 1], [240, 140, 1]], "size": 12, "hardness": 1.0, "color": "#ffffff"})).expect("line");
        app.run("tools.setColors", json!({"foreground": [0.0, 0.0, 0.0, 1.0]})).expect("colours");
        let brush = json!({"size": 30, "hardness": c.hardness, "pressureSize": c.pressure, "smoothing": {"amount": c.smoothing}});
        app.run("tools.setBrush", json!({ "brush": brush })).expect("brush");
        app.sync_views();
        app.ui.view.flip_horizontal = c.flip;
    }
    control(h, "ui.set", json!({"tool": "brush", "zoom": c.zoom, "center": [150, 100]}));
    // The smoothing tool option syncs on the first frame with the Brush: set it after.
    h.state_mut().session.tools.brush.smoothing.amount = c.smoothing;
    let canvas = |h: &mut Harness| {
        let r = h.state().last_canvas_rect.shrink(4.0);
        let img = rendered(h, Harness::render);
        let mut px = Vec::new();
        for y in r.top() as u32..(r.bottom() as u32).min(img.height()) {
            for x in r.left() as u32..(r.right() as u32).min(img.width()) {
                px.push(img.get_pixel(x, y).0);
            }
        }
        px
    };
    h.run_steps(3);
    let before = canvas(h);
    let pressure = |t: f64| if c.pressure { 0.3 + 0.7 * t } else { 1.0 };
    control(h, "ui.pointer", json!({"events": [{"kind": "down", "x": 100, "y": 100, "pressure": pressure(0.0)}]}));
    // Keep the whole curved path and both ends of the pressure ramp. The full
    // sweep also exercises the original denser sequence of pointer events.
    let n = if photocraft_testkit::full_sweep() { 14 } else { 8 };
    let mut last = (100.0, 100.0);
    for i in 1..=n {
        let t = f64::from(i) / f64::from(n);
        last = (100.0 + 100.0 * t, 100.0 + 40.0 * (t * 6.0).sin());
        times.push(control(h, "ui.pointer", json!({"events": [{"kind": "move", "x": last.0, "y": last.1, "pressure": pressure(t)}]})));
    }
    times.sort_by(f64::total_cmp);
    // Pointer move → stroke rendered → frame built (canvas refresh and upload included).
    eprintln!("{c:?}: move-to-frame median {:.2} ms, max {:.2} ms", times[times.len() / 2], times[times.len() - 1]);
    // The pointer stays held at its last point, as a mouse held still repeats its position.
    let held = |h: &mut Harness| {
        control(h, "ui.pointer", json!({"events": [{"kind": "move", "x": last.0, "y": last.1, "pressure": pressure(1.0)}]}));
        h.run_steps(3);
    };
    let drawing = settled(h, held, canvas);
    let gpu = h.state().perf.gpu && !c.flip;
    control(h, "ui.pointer", json!({"events": [{"kind": "up", "x": last.0, "y": last.1}]}));
    h.run_steps(3);
    let done = canvas(h);
    (before, drawing, done, gpu)
}

/// The canvas once the live stroke has stopped changing (#13477). The stroke paints on its own
/// thread and a frame waits only a few real ms for it, so on a slow machine its newest step
/// arrives late, and only a later pointer event shows it; release would then paint the rest.
/// Keep feeding the held pointer until the stroke is idle and three pictures in a row match.
/// A busy stroke can't be stable, so advance those frames without a GPU readback.
fn settled(h: &mut Harness, held: impl Fn(&mut Harness), picture: impl Fn(&mut Harness) -> Pixels) -> Pixels {
    const TRIES: usize = 80;
    let mut last = None;
    let mut unchanged = 0;
    for attempt in 0..=TRIES {
        if attempt != 0 {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        held(h);
        if h.state().live_stroke_busy() {
            last = None;
            unchanged = 0;
            continue;
        }
        let next = picture(h);
        unchanged = if last.as_ref() == Some(&next) { unchanged + 1 } else { 0 };
        if unchanged >= 2 {
            return next;
        }
        last = Some(next);
    }
    panic!("the live stroke did not settle before release");
}

fn max_diff(a: &[[u8; 4]], b: &[[u8; 4]]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(p, q)| (0..3).map(move |i| p[i].abs_diff(q[i]))).max().unwrap_or(0)
}

fn the_canvas_shows_the_committed_stroke_part(part: usize) {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    // Every zoom once, with every smoothing amount among them, rather than zoom x smoothing: the canvas branches on
    // the zoom (reduced, 1:1 and magnified pictures) and only on whether smoothing is on (a held pointer repeats its
    // point while smoothing catches up, `canvas/strokes.rs`); that the live stroke equals the commit at
    // every zoom and smoothing amount is the engine's `live_stroke_equals_the_commit_at_every_zoom_with_smoothing`
    // (`brush_cmds/tests.rs`). The zoom 4, smoothing 0.1 case is the base the cases after it change one thing of.
    let mut cases = Vec::new();
    for (zoom, smoothing) in [(0.5, 0.5), (1.0, 0.0), (4.0, 0.1), (12.0, 0.0)] {
        cases.push(Case { zoom, smoothing, hardness: 0.0, depth: 8, pressure: false, flip: false });
    }
    cases.push(Case { zoom: 4.0, smoothing: 0.1, hardness: 1.0, depth: 8, pressure: false, flip: false });
    cases.push(Case { zoom: 4.0, smoothing: 0.1, hardness: 0.0, depth: 16, pressure: false, flip: false });
    cases.push(Case { zoom: 4.0, smoothing: 0.1, hardness: 0.0, depth: 8, pressure: true, flip: false });
    cases.push(Case { zoom: 4.0, smoothing: 0.1, hardness: 0.0, depth: 8, pressure: false, flip: true });
    cases.push(Case { zoom: 12.0, smoothing: 0.5, hardness: 0.0, depth: 16, pressure: true, flip: true });
    let mut gpu_seen = false;
    // One step per `_part_N` test, so every case runs in exactly one of them.
    for c in cases.into_iter().skip(part).step_by(3) {
        let (before, drawing, done, gpu) = frames(&mut h, c);
        gpu_seen |= gpu;
        // The stroke is on screen while drawing (not a blank canvas compared with a blank one)…
        assert!(max_diff(&before, &drawing) > 100, "{c:?}: the stroke shows while drawing");
        // …and is exactly what release leaves there: nothing extra (no stand-in shape), nothing missing.
        let d = max_diff(&drawing, &done);
        assert!(d <= 1, "{c:?}: the canvas changed by {d}/255 on release");
    }
    if !gpu_seen {
        eprintln!("note: the GPU compositor fell back to the CPU for every case");
    }
}

#[test]
fn the_canvas_shows_the_committed_stroke_part_0() {
    the_canvas_shows_the_committed_stroke_part(0);
}

#[test]
fn the_canvas_shows_the_committed_stroke_part_1() {
    the_canvas_shows_the_committed_stroke_part(1);
}

#[test]
fn the_canvas_shows_the_committed_stroke_part_2() {
    the_canvas_shows_the_committed_stroke_part(2);
}

/// Deferred live-tool painting uses the camera changed by this frame's navigation input.
#[test]
fn live_tool_camera_navigation_is_visible_in_the_input_frame() {
    use photocraft_ui_egui::state::Tool;
    let _gpu = photocraft_testkit::gpu_lock();
    // Brush only: no stroke is drawn, and the canvas has no branch on the live tool before a press. Since the canvas
    // moved onto the framework it always runs the tools, then shows the picture with the camera of this pass
    // (`canvas/document_display.rs` `show`: "The tools run after the controls … and before the picture"); the Mixer
    // Brush's own paths (`canvas/paint_tool.rs`, `canvas/strokes.rs`) start at a press, which
    // `raw_pointer_brush_and_mixer_pixels_appear_in_the_input_frame` covers. The flip (CPU or GPU picture) and the
    // input (pinch zoom or wheel pan) do reach different code, so they stay, on one harness.
    let tool = Tool::Brush;
    let Some(mut h) = harness() else { return };
    for flip in [false, true] {
        for zoom in [false, true] {
            let app = h.state_mut();
            while app.session.active().is_some() {
                app.run("file.close", json!({"discard": true})).unwrap();
            }
            app.run("file.new", json!({"width":300,"height":200,"background":"white"})).unwrap();
            app.run("paint.stroke", json!({"points":[[40,40],[240,160]],"size":30,"hardness":1.0,"color":"#2050df"})).unwrap();
            app.run("prefs.set", json!({"values":{"tools.overscroll":true,"general.animatedZoom":false,"general.zoomWithScrollWheel":false}})).unwrap();
            app.ui.tool = tool;
            app.ui.view.flip_horizontal = flip;
            app.sync_views();
            h.run_steps(4);
            control(&mut h, "ui.set", json!({"zoom":1.0,"center":[150,100]}));
            let at = h.state().last_canvas_rect.center() + egui::vec2(30.0, 10.0);
            h.hover_at(at);
            h.run_steps(2);
            let before = h.state().ui.views[0].clone();
            h.input_mut().events.push(if zoom {
                egui::Event::Zoom(1.25)
            } else {
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(30.0, 20.0),
                    modifiers: egui::Modifiers::NONE,
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Unknown,
                }
            });
            h.step();
            let moved = h.state().ui.views[0].clone();
            assert!(if zoom { moved.zoom != before.zoom } else { moved.center != before.center }, "navigation was applied");
            let immediate = rendered(&mut h, Harness::render);
            let rect = h.state().last_canvas_rect.shrink(8.0);
            h.step();
            let settled = rendered(&mut h, Harness::render);
            if flip
                && zoom
                && let Ok(path) = std::env::var("PHOTOCRAFT_NAV_SNAPSHOT")
            {
                settled.save(path).unwrap();
            }
            assert_eq!(h.state().ui.views[0].zoom, moved.zoom);
            assert_eq!(h.state().ui.views[0].center, moved.center);
            let mut diff = 0;
            for y in rect.top() as u32..rect.bottom() as u32 {
                for x in rect.left() as u32..rect.right() as u32 {
                    for (a, b) in immediate.get_pixel(x, y).0.into_iter().zip(settled.get_pixel(x, y).0) {
                        diff = diff.max(a.abs_diff(b));
                    }
                }
            }
            assert!(diff <= 1, "{tool:?} flip={flip} zoom={zoom}: canvas changes {diff}/255 one frame after navigation");
        }
    }
}
