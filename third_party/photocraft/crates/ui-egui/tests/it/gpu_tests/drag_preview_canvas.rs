//! #253: the selection tools' drag preview must be on screen while the button is held, on any
//! pixels, at 1× and 2× (HiDPI).
//!
//! v0.2.0 drew the Rectangular and Elliptical Marquee previews as a plain 1 px white outline. On a
//! new document (white background by default) that is white on white, so nothing showed until
//! release turned it into a black-and-white marching-ants selection. #188 replaced it with
//! contrasting animated ants; these tests keep it that way.
//!
//! They drive the real app offscreen on wgpu with real egui pointer events (press, then a series
//! of moves past the click distance), render the frame mid-drag and look at the pixels along the
//! preview's edges on a mid-grey document, for both colours of the ants. They also check the preview follows every
//! move (each move's frame shows the new outline) and that the animated ants keep frames coming
//! while the pointer is held still. Skips when no GPU adapter exists (like `live_stroke_canvas.rs`).

use craft::behavior::CanvasView;
use craft::behavior::kurbo::Point;
use egui::{Modifiers, PointerButton, Pos2};
use photocraft_ui_egui::PhotocraftApp;
use photocraft_ui_egui::control::{ControlRequest, handle};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Harness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

/// A rendered frame: RGBA8, physical pixels.
struct Image {
    w: u32,
    h: u32,
    px: Vec<u8>,
}

impl Image {
    /// Luma of pixel `(x, y)`, or `None` off the frame.
    fn luma(&self, x: i64, y: i64) -> Option<u8> {
        if x < 0 || y < 0 || x >= i64::from(self.w) || y >= i64::from(self.h) {
            return None;
        }
        let i = (y as usize * self.w as usize + x as usize) * 4;
        let p = self.px.get(i..i + 3)?;
        Some(((u16::from(p[0]) * 3 + u16::from(p[1]) * 6 + u16::from(p[2])) / 10) as u8)
    }
}

fn harness(ppp: f32) -> Option<Harness> {
    let built = std::panic::catch_unwind(|| {
        egui_kittest::Harness::builder().with_size(egui::vec2(900.0, 640.0)).with_pixels_per_point(ppp).with_max_steps(64).wgpu().build_eframe(|cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
            if let Some(rs) = cc.wgpu_render_state.as_ref() {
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

fn control(h: &mut Harness, method: &str, params: Value) {
    let ctx = h.ctx.clone();
    let (req, _rx) = ControlRequest::new(method, params);
    handle(h.state_mut(), &ctx, &req);
    h.run_steps(3);
}

/// A fresh 400 × 300 document in `background` at 100 %, with `tool` active.
fn setup(h: &mut Harness, background: &str, tool: &str) {
    {
        let app = h.state_mut();
        while app.session.active().is_some() {
            app.run("file.close", json!({"discard": true})).expect("close");
        }
        app.run("file.new", json!({"width": 400, "height": 300, "background": background})).expect("new");
        app.sync_views();
        app.ui.extras.rulers = false;
    }
    control(h, "ui.set", json!({"tool": tool, "zoom": 1.0, "center": [200, 150]}));
    h.run_steps(3);
}

fn xf(h: &Harness) -> Option<CanvasView> {
    // The same mapping the canvas draws with, in the viewport's egui points.
    photocraft_ui_egui::canvas::active_view(h.state())
}

/// Screen point (egui points) of document point `(x, y)`.
fn screen(h: &Harness, x: f32, y: f32) -> Pos2 {
    xf(h).expect("an active document view").to_screen(Point::new(f64::from(x), f64::from(y)))
}

fn pointer_move(h: &mut Harness, x: f32, y: f32) {
    let p = screen(h, x, y);
    h.event(egui::Event::PointerMoved(p));
    h.step();
}

fn button(h: &mut Harness, x: f32, y: f32, pressed: bool) {
    let p = screen(h, x, y);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.step();
}

/// Press at `from` and move to `to` in a few real pointer moves, leaving the button held.
fn drag_to(h: &mut Harness, from: [f32; 2], to: [f32; 2]) {
    pointer_move(h, from[0], from[1]);
    button(h, from[0], from[1], true);
    for i in 1..=6 {
        let t = i as f32 / 6.0;
        pointer_move(h, from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t);
    }
}

fn render(h: &mut Harness) -> Image {
    let img = h.render().expect("render");
    Image { w: img.width(), h: img.height(), px: img.into_raw() }
}

/// Fraction of positions along the screen segment `a`–`b` (points) where a pixel within ±2
/// physical pixels across the line passes `test`.
fn coverage(img: &Image, ppp: f32, a: Pos2, b: Pos2, test: impl Fn(u8) -> bool) -> f32 {
    let (a, b) = (a * ppp, b * ppp);
    let len = a.distance(b).max(1.0);
    let dir = (b - a) / len;
    let normal = egui::vec2(-dir.y, dir.x);
    // Skip the ends (corners, where the other edges and the readout may be).
    let n = (len as usize).saturating_sub(16);
    let mut hits = 0;
    for i in 0..n {
        let p = a + dir * (8.0 + i as f32);
        let hit = (-2..=2).any(|o| {
            let q = p + normal * o as f32;
            img.luma(q.x.round() as i64, q.y.round() as i64).is_some_and(&test)
        });
        hits += usize::from(hit);
    }
    hits as f32 / n.max(1) as f32
}

/// Fraction of positions along the polyline `pts` (points) where a pixel within ±2
/// physical pixels across the local tangent passes `test`.
fn coverage_along(img: &Image, ppp: f32, pts: &[Pos2], test: impl Fn(u8) -> bool) -> f32 {
    let mut samples = 0;
    let mut hits = 0;
    for w in pts.windows(2) {
        let (a, b) = (w[0] * ppp, w[1] * ppp);
        let len = a.distance(b);
        if len < 1e-3 {
            continue;
        }
        let dir = (b - a) / len;
        let normal = egui::vec2(-dir.y, dir.x);
        let n = len.round().max(1.0) as usize;
        for i in 0..n {
            let p = a + dir * (i as f32 + 0.5);
            let hit = (-2..=2).any(|o| {
                let q = p + normal * o as f32;
                img.luma(q.x.round() as i64, q.y.round() as i64).is_some_and(&test)
            });
            samples += 1;
            hits += usize::from(hit);
        }
    }
    hits as f32 / samples.max(1) as f32
}

/// The document the marquee tests drag over: the grey halfway between the ants' two colours (luma 102 and 255 in the
/// default theme), so both contrast with it.
const GREY: &str = "#b3b3b3";

/// An ink's name and whether a luma shows it.
type Ink = (&'static str, fn(u8) -> bool);

/// The two inks of the ants over [`GREY`] (luma 179): darker and lighter. The 1 px ants are half antialiasing where
/// the curve crosses pixel columns (luma 140 and 217 there), so the thresholds sit just past the grey either way.
fn inks() -> [Ink; 2] {
    [("dark", |l| l < 150), ("light", |l| l > 208)]
}

/// The four edges of the document rectangle `[x0, y0]`–`[x1, y1]` on screen.
fn edges(h: &Harness, a: [f32; 2], b: [f32; 2]) -> [(Pos2, Pos2); 4] {
    let (tl, tr) = (screen(h, a[0], a[1]), screen(h, b[0], a[1]));
    let (bl, br) = (screen(h, a[0], b[1]), screen(h, b[0], b[1]));
    [(tl, tr), (tr, br), (bl, br), (tl, bl)]
}

#[test]
fn marquee_previews_show_while_dragging_on_white_and_black_at_1x_and_2x() {
    let _gpu = photocraft_testkit::gpu_lock();
    // One mid-grey document instead of a white and a black one: the ants are a band of the marquee colour with dashes
    // of the halo colour, fixed colours that never depend on the pixels under them (the framework's `marching_ants`,
    // which the marquee tool paints through `ToolContext::marching_ants`). White on white (#253) hid the light ants
    // and black would hide the dark ones; over grey the test sees both inks at once, so an outline missing either
    // colour fails here as it failed on one of the two documents. (The name is the one CI's slow-test order lists.)
    // Both shapes paint through the same scale-aware marching-ants painter.
    // Sample the rectangle at 1× and the curve at 2× by default; the full
    // sweep also covers each shape at the other scale.
    let full_sweep = photocraft_testkit::full_sweep();
    let Some(mut h) = harness(1.0) else { return };
    h.run_steps(4);
    for (ppp, primary) in [(1.0f32, "rectMarquee"), (2.0, "ellipseMarquee")] {
        if let Some(root) = h.input_mut().viewports.get_mut(&egui::ViewportId::ROOT) {
            root.native_pixels_per_point = Some(ppp);
        }
        h.run_steps(4);
        assert_eq!(h.ctx.pixels_per_point(), ppp, "the harness runs at {ppp}x");
        for tool in ["rectMarquee", "ellipseMarquee"] {
            if tool != primary && !full_sweep {
                continue;
            }
            setup(&mut h, GREY, tool);
            let (a, b) = ([100.0, 80.0], [300.0, 220.0]);
            let before = render(&mut h);
            drag_to(&mut h, a, b);
            let img = render(&mut h);
            for (ink, test) in inks() {
                if tool == "rectMarquee" {
                    for (i, (p, q)) in edges(&h, a, b).into_iter().enumerate() {
                        let was = coverage(&before, ppp, p, q, test);
                        let now = coverage(&img, ppp, p, q, test);
                        // Ants: half the dashes are each ink.
                        assert!(was < 0.05 && now > 0.3, "{tool} @{ppp}x, edge {i}: {was:.2} → {now:.2} {ink}");
                    }
                } else {
                    // The ellipse touches its box at the edge midpoints. Walk the curve around
                    // each midpoint over several dash periods, so the check sees the dashes
                    // wherever the animation phase put them; the ±2 physical px band hugs the
                    // curve, so the arc stays inside it where a straight chord would sag out.
                    let (cx, cy) = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0);
                    let (rx, ry) = ((b[0] - a[0]) / 2.0, (b[1] - a[1]) / 2.0);
                    for (mx, my, t0) in
                        [(cx, a[1], std::f64::consts::TAU * 0.75), (b[0], cy, 0.0), (cx, b[1], std::f64::consts::FRAC_PI_2), (a[0], cy, std::f64::consts::PI)]
                    {
                        let span = 0.3; // rad: ≈ ±21..30 px of arc, ≈ 5 dash periods
                        let pts: Vec<Pos2> = (0..=48)
                            .map(|i| {
                                let t = t0 - span + 2.0 * span * i as f64 / 48.0;
                                screen(&h, (cx as f64 + rx as f64 * t.cos()) as f32, (cy as f64 + ry as f64 * t.sin()) as f32)
                            })
                            .collect();
                        let was = coverage_along(&before, ppp, &pts, test);
                        let now = coverage_along(&img, ppp, &pts, test);
                        assert!(was < 0.05 && now > 0.3, "{tool} @{ppp}x at ({mx}, {my}): {was:.2} → {now:.2} {ink}");
                    }
                }
            }
            // Each move's frame shows the outline where the pointer is now (no stale frame).
            pointer_move(&mut h, 340.0, 250.0);
            if tool == "rectMarquee" {
                let img = render(&mut h);
                let [top, right, ..] = edges(&h, a, [340.0, 250.0]);
                for (ink, test) in inks() {
                    assert!(coverage(&img, ppp, top.0, top.1, test) > 0.3, "{tool} @{ppp}x: top edge follows the pointer ({ink})");
                    assert!(coverage(&img, ppp, right.0, right.1, test) > 0.3, "{tool} @{ppp}x: right edge follows the pointer ({ink})");
                }
            }
            button(&mut h, 340.0, 250.0, false);
            h.run_steps(2);
        }
    }
}

#[test]
fn a_held_marquee_drag_keeps_requesting_frames() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness(1.0) else { return };
    h.run_steps(4);
    setup(&mut h, "white", "rectMarquee");
    let shortest: Arc<Mutex<Option<Duration>>> = Arc::default();
    let s = shortest.clone();
    h.ctx.set_request_repaint_callback(move |info| {
        let mut s = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *s = Some(s.map_or(info.delay, |d| d.min(info.delay)));
    });
    let still_frame = |h: &mut Harness| {
        *shortest.lock().unwrap() = None;
        h.step();
        *shortest.lock().unwrap()
    };
    drag_to(&mut h, [100.0, 80.0], [300.0, 220.0]);
    // Pointer held still: the animated ants still ask for the next frame within 100 ms.
    let d = still_frame(&mut h);
    assert!(d.is_some_and(|d| d <= Duration::from_millis(100)), "mid-drag repaint request: {d:?}");
    button(&mut h, 300.0, 220.0, false);
}
