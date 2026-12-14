//! The transparency checker is made of 8 screen point cells (the Medium preference) at every zoom,
//! anchored to the document's top-left corner so the pattern moves with the image. The pixel grid shows above 500% zoom,
//! over pixels with content only, never over empty checker.
//!
//! These tests render the real app offscreen and read pixels back. They skip when no GPU adapter
//! is available. The CPU canvas (no wgpu handed to the app) has its own pixel grid tests at the end.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Document, Layer, LayerContent, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use photocraft_ui_egui::PhotocraftApp;
use photocraft_ui_egui::control::{ControlRequest, Reply, handle};
use serde_json::json;

type Harness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

const LIGHT: u8 = 255;
const DARK: u8 = 204;

fn harness() -> Option<Harness> {
    harness_with(true)
}

/// The app with the GPU canvas (`gpu`), or without it: the CPU fallback path.
fn harness_with(gpu: bool) -> Option<Harness> {
    harness_with_scale(gpu, 1.0)
}

fn harness_with_scale(gpu: bool, ppp: f32) -> Option<Harness> {
    // At 2× the same document pixels take half as many points. Keep the samples
    // inside the viewport without reading back a 2800 × 1600 frame.
    let size = if ppp > 1.0 {
        egui::vec2(820.0, 570.0)
    } else if photocraft_testkit::full_sweep() {
        // The full sweep also samples a 730 px wide document at 1×.
        egui::vec2(1400.0, 800.0)
    } else {
        egui::vec2(900.0, 640.0)
    };
    let built = std::panic::catch_unwind(|| {
        egui_kittest::Harness::builder().with_size(size).with_pixels_per_point(ppp).with_max_steps(64).wgpu().build_eframe(|cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
            if let Some(rs) = cc.wgpu_render_state.as_ref().filter(|_| gpu) {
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

fn set_view(h: &mut Harness, zoom: f32, center: [f32; 2]) {
    let ctx = h.ctx.clone();
    let (req, _rx) = ControlRequest::new("ui.set", json!({"zoom": zoom, "center": center}));
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &req) else { panic!("setting the view did not finish") };
    assert_eq!(reply["ok"], true, "{reply}");
    h.run_steps(4);
}

/// True for the neutral light greys the default checker (and its pixel-grid darkening) paints.
fn is_checker_grey(p: [u8; 4]) -> bool {
    p[0] == p[1] && p[1] == p[2] && p[0] >= 160
}

/// Longest run of `true` in `flags`, as `(start, len)`.
fn longest_run(flags: impl Iterator<Item = bool>) -> (usize, usize) {
    let (mut best, mut start, mut len) = ((0, 0), 0, 0);
    for (i, f) in flags.enumerate() {
        if f {
            if len == 0 {
                start = i;
            }
            len += 1;
            if len > best.1 {
                best = (start, len);
            }
        } else {
            len = 0;
        }
    }
    best
}

/// A rendered screen.
struct Shot {
    w: u32,
    px: Vec<u8>,
}

impl Shot {
    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.w + x) * 4) as usize;
        [self.px[i], self.px[i + 1], self.px[i + 2], self.px[i + 3]]
    }
}

fn open_document(h: &mut Harness, doc: u32, black: bool, grid: bool) {
    let app = h.state_mut();
    while app.session.active().is_some() {
        app.run("file.close", json!({"discard": true})).expect("close");
    }
    let background = if black { "white" } else { "transparent" };
    app.run("file.new", json!({"width": doc, "height": doc, "background": background})).expect("new");
    if black {
        app.run("edit.fill", json!({"color": "#000000"})).expect("fill");
    }
    app.sync_views();
    app.ui.view.show.pixel_grid = grid;
}

/// Zooms the current document and returns the screenshot and the document's physical-pixel bounds.
fn render_on(h: &mut Harness, gpu: bool, zoom: f32, doc: u32, black: bool) -> (Shot, u32, u32, u32) {
    set_view(h, zoom, [doc as f32 / 2.0; 2]);
    assert_eq!(h.state().perf.gpu, gpu, "zoom {zoom}: expected the {} canvas", if gpu { "GPU" } else { "CPU" });
    let rendered = h.render().expect("render");
    let (width, height) = (rendered.width(), rendered.height());
    let img = Shot { w: width, px: rendered.into_raw() };
    if black {
        // View geometry also works on scaled displays, independently of grid colour.
        let origin =
            photocraft_ui_egui::canvas::active_view(h.state()).expect("view").to_screen(craft::behavior::kurbo::Point::ZERO) * h.ctx.pixels_per_point();
        return (img, origin.x.round() as u32, origin.y.round() as u32, (doc as f32 * zoom).round() as u32);
    }
    let r = h.state().last_canvas_rect;
    let center = r.center() * h.ctx.pixels_per_point();
    let (cx, cy) = (center.x as u32, center.y as u32);
    let (x0, w) = longest_run((0..width).map(|x| is_checker_grey(img.at(x, cy))));
    let (y0, hgt) = longest_run((0..height).map(|y| is_checker_grey(img.at(cx, y))));
    let doc_px = (doc as f32 * zoom).round() as i64;
    assert!((w as i64 - doc_px).abs() <= 1 && (hgt as i64 - doc_px).abs() <= 1, "zoom {zoom}: found a {w}x{hgt} document, want {doc_px}");
    (img, x0 as u32, y0 as u32, w as u32)
}

#[test]
fn checker_cells_are_8_screen_pixels_at_every_zoom() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    // The checker draws in screen points, independent of the document zoom.
    // Sample reduced, 1:1, fractional and magnified views, including 2× displays.
    let zooms_1x: &[(f32, u32)] = if photocraft_testkit::full_sweep() {
        &[(0.5, 64), (1.0, 64), (1.1, 64), (2.0, 32), (3.3, 32), (5.5, 32), (8.0, 32), (13.0, 32), (32.0, 12)]
    } else {
        &[(0.5, 64), (1.0, 64), (1.1, 64)]
    };
    let zooms_2x = [(8.0, 32), (32.0, 12)];
    let cases = zooms_1x.iter().map(|&(zoom, doc)| (1.0, zoom, doc)).chain(zooms_2x.into_iter().map(|(zoom, doc)| (2.0, zoom, doc)));
    let mut current_size = 0;
    for (ppp, zoom, doc) in cases {
        if h.ctx.pixels_per_point() != ppp {
            h.input_mut().viewports.get_mut(&egui::ViewportId::ROOT).expect("root viewport").native_pixels_per_point = Some(ppp);
            h.run_steps(4);
        }
        assert_eq!(h.ctx.pixels_per_point(), ppp);
        if current_size != doc {
            open_document(&mut h, doc, false, false);
            current_size = doc;
        }
        let (img, x0, y0, _) = render_on(&mut h, true, zoom, doc, false);
        let cell = (8.0 * ppp) as u32;
        let n = (doc as f32 * zoom) as u32 / cell;
        assert!(n >= 2, "zoom {zoom}: test needs at least two cells");
        for row in 0..n.min(4) {
            for col in 0..n.min(6) {
                let (sx, sy) = (x0 + col * cell + cell / 2, y0 + row * cell + cell / 2);
                let got = img.at(sx, sy);
                let want = if (col + row) % 2 == 0 { LIGHT } else { DARK };
                assert!(
                    got[0] == want && got[1] == want && got[2] == want,
                    "zoom {zoom}, cell ({col}, {row}) centre ({sx}, {sy}): got {got:?}, want grey {want}"
                );
            }
        }
        // Crisp: every pixel of the row is exactly one of the two greys, no blended edges.
        let y = y0 + cell / 2;
        for x in x0..x0 + n.min(6) * cell {
            let v = img.at(x, y)[0];
            assert!(v == LIGHT || v == DARK, "zoom {zoom}: blended pixel {v} at ({x}, {y})");
        }
    }
}

/// Screen columns inside the document (from `x0`) whose pixel is lighter than the black fill.
fn lit_columns(img: &Shot, x0: u32, y: u32, len: u32) -> Vec<u32> {
    (0..len).filter(|i| img.at(x0 + i, y)[0] > 25).collect()
}

#[test]
fn pixel_grid_shows_above_500_percent_and_lightens_a_dark_pixel_by_about_a_quarter() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    open_document(&mut h, 24, true, true);
    let (flat, x0, y0, _) = render_on(&mut h, true, 5.0, 24, true);
    assert!(lit_columns(&flat, x0, y0 + 20, 100).is_empty(), "no grid at 500%");
    for zoom in [6.0f32, 8.0, 12.0] {
        let (img, x0, y0, _) = render_on(&mut h, true, zoom, 24, true);
        let lit = lit_columns(&img, x0, y0 + (zoom * 3.5) as u32, (zoom * 10.0) as u32);
        assert_eq!(lit.len(), 10, "zoom {zoom}: grid columns {lit:?}");
        assert!(lit.windows(2).all(|p| p[1] - p[0] == zoom as u32), "zoom {zoom}: spacing of {lit:?}");
        let v = img.at(x0 + lit[2], y0 + (zoom * 3.5) as u32)[0];
        assert!((60..=68).contains(&v), "zoom {zoom}: a grid line over black is {v}, want about 64 (a quarter of the way to white)");
    }
}

#[test]
fn pixel_grid_is_not_drawn_over_empty_checker() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    open_document(&mut h, 24, false, true);
    for zoom in [8.0f32, 16.0] {
        let (img, x0, y0, _) = render_on(&mut h, true, zoom, 24, false);
        for y in y0..y0 + 64 {
            for x in x0..x0 + 64 {
                let v = img.at(x, y)[0];
                assert!(v == LIGHT || v == DARK, "zoom {zoom}: grid or blend {v} over empty checker at ({x}, {y})");
            }
        }
    }
}

#[test]
fn cpu_pixel_grid_shows_above_500_percent_over_content() {
    let _gpu = photocraft_testkit::gpu_lock();
    for ppp in [1.0, 2.0] {
        let Some(mut h) = harness_with_scale(false, ppp) else { return };
        h.run_steps(4);
        open_document(&mut h, 24, true, true);
        let (flat, x0, y0, _) = render_on(&mut h, false, 5.0, 24, true);
        assert!(lit_columns(&flat, x0, y0 + 20, 100).is_empty(), "no grid at 500%");
        for zoom in [6.0f32, 8.0, 12.0] {
            let (img, x0, y0, _) = render_on(&mut h, false, zoom, 24, true);
            let y = y0 + (zoom * 3.5) as u32;
            let lit = lit_columns(&img, x0, y, (zoom * 10.0) as u32);
            assert_eq!(lit.len(), 10, "scale {ppp}, zoom {zoom}: one physical pixel per line, columns {lit:?}");
            assert!(lit.windows(2).all(|p| p[1] - p[0] == zoom as u32), "zoom {zoom}: spacing of {lit:?}");
            let v = img.at(x0 + lit[2], y)[0];
            assert!((60..=68).contains(&v), "zoom {zoom}: a grid line over black is {v}, want about 64");
        }
    }
}

#[test]
fn cpu_pixel_grid_is_not_drawn_over_empty_checker() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness_with(false) else { return };
    h.run_steps(4);
    // The CPU checker has soft cell edges of its own, so compare with and without the grid.
    open_document(&mut h, 24, false, false);
    for zoom in [8.0f32, 16.0] {
        h.state_mut().ui.view.show.pixel_grid = false;
        let (without, x0, y0, _) = render_on(&mut h, false, zoom, 24, false);
        h.state_mut().ui.view.show.pixel_grid = true;
        let (with, x1, y1, _) = render_on(&mut h, false, zoom, 24, false);
        assert_eq!((x0, y0), (x1, y1), "zoom {zoom}: the document moved");
        for y in y0..y0 + 64 {
            for x in x0..x0 + 64 {
                assert_eq!(with.at(x, y), without.at(x, y), "zoom {zoom}: the grid changed empty checker at ({x}, {y})");
            }
        }
    }
}

#[test]
fn pixel_grid_does_not_flip_colour_across_mid_tones() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut h) = harness() else { return };
    h.run_steps(4);
    // Put both sides of the old luma cutoff and the stronger dark/light lines in one frame.
    // Sample inside each swatch so an edge between swatches cannot pass as a grid line.
    let greys = [0x87u8, 0x90, 0x60, 0xd0, 0xff];
    let mut doc = Document::new("grid midtones", Size::new(40, 16), ColorMode::Rgb, SampleType::U8);
    let mut surface = Surface::new(doc.pixel_format());
    for (i, grey) in greys.into_iter().enumerate() {
        let x = i as i32 * 8;
        let v = f32::from(grey) / 255.0;
        surface.fill_rect(Rect::new(x, 0, x + 8, 16), &[v, v, v, 1.0]);
    }
    doc.layers.push(Layer::new("swatches", LayerContent::Raster(surface)));
    let app = h.state_mut();
    app.session.add_document(doc, None);
    app.sync_views();
    app.ui.view.show.pixel_grid = true;
    set_view(&mut h, 8.0, [20.0, 8.0]);
    assert!(h.state().perf.gpu);
    let img = h.render().expect("render swatches");
    let center = h.state().last_canvas_rect.center();
    let x0 = (center.x - 20.0 * 8.0).round() as u32;
    let y = (center.y + 3.5 * 8.0).round() as u32;
    for (i, grey) in greys.into_iter().enumerate() {
        let x = x0 + i as u32 * 64;
        let contrast = (2..6)
            .map(|col| {
                let edge = x + 8 * col;
                let inside = img.get_pixel(edge + 4, y)[0];
                assert!(inside.abs_diff(grey) <= 1, "wrong swatch at {edge}: {inside} vs {grey}");
                (edge - 1..=edge + 1).map(|sx| img.get_pixel(sx, y)[0].abs_diff(inside)).max().expect("grid line")
            })
            .max()
            .expect("swatch columns");
        if i < 2 {
            assert!(contrast <= 14, "grey {grey:#04x}: grid line differs from its pixel by {contrast} levels, want a faint line");
        } else {
            assert!(contrast >= 20, "grey {grey:#04x}: grid line differs from its pixel by only {contrast} levels");
        }
    }
}

/// The depths [`pixel_grid_is_solid_and_visible_at_scale`] runs at. Both canvases draw the grid with the same
/// `PixelGrid` over a CPU composite (`PhotoComposite`: compose's f32 render, `canvas/raster_source.rs` `read`; see
/// `grid_prep` and "The grid is drawn over the picture" in `canvas/document_display.rs`), and the fills 0 and 1 are
/// exact at every depth, so the grid reads the same pixels at 8, 16 and 32 bits. Depth reaches only the picture under
/// it, which the `inside` assertion reads: on the GPU canvas its texture (`Rgba8Unorm` for 8-bit, `Rgba16Float` for
/// 16/32-bit, see `canvas_16f.rs`). So every canvas and scale runs 8-bit, and the GPU canvas adds 16-bit at 1x and
/// 32-bit at 2x.
fn grid_depths(gpu: bool, ppp: f32) -> Vec<SampleType> {
    match (gpu, ppp > 1.0) {
        (true, false) => vec![SampleType::U8, SampleType::U16],
        (true, true) => vec![SampleType::U8, SampleType::F32],
        (false, _) => vec![SampleType::U8],
    }
}

fn pixel_grid_is_solid_and_visible_at_scale(gpu: bool, ppp: f32) {
    let _gpu = photocraft_testkit::gpu_lock();

    let Some(mut h) = harness_with_scale(gpu, ppp) else { return };
    for depth in grid_depths(gpu, ppp) {
        let mut doc = Document::new("grid contrast", Size::new(32, 16), ColorMode::Rgb, depth);
        let mut surface = Surface::new(PixelFormat::new(ColorMode::Rgb, depth, true));
        // Both neutral fills take the same grid draw path, with opposite line contrast.
        // Separate rows let them share one readback at each depth and zoom.
        surface.fill_rect(Rect::new(0, 0, 32, 8), &[0.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(Rect::new(0, 8, 32, 16), &[1.0; 4]);
        doc.layers.push(Layer::new("opaque", LayerContent::Raster(surface)));
        let app = h.state_mut();
        app.session.add_document(doc, None);
        app.sync_views();
        app.ui.view.show.pixel_grid = true;
        // Keep the 500% cutoff at each scale. Across the two scales, sample both
        // fractional and integer grid alignment, including the largest zoom.
        let visible_zooms: &[f32] = if photocraft_testkit::full_sweep() {
            &[7.119, 8.0, 22.825]
        } else if ppp == 1.0 {
            &[7.119]
        } else {
            &[8.0, 22.825]
        };
        for zoom in (depth == SampleType::U8).then_some(5.0).into_iter().chain(visible_zooms.iter().copied()) {
            set_view(&mut h, zoom, [16.0, 8.0]);
            assert_eq!(h.state().perf.gpu, gpu);
            assert_eq!(h.ctx.pixels_per_point(), ppp);
            let img = h.render().expect("render opaque grid");
            let center = h.state().last_canvas_rect.center() * ppp;
            let x0 = center.x - 16.0 * zoom;
            for (v, dy) in [(0, -2.75), (255, 3.25)] {
                let y = (center.y + dy * zoom).floor() as u32;
                for x in 2..30 {
                    let edge = (x0 + x as f32 * zoom).floor() as u32;
                    for sy in y..y + 3 {
                        let inside = img.get_pixel((x0 + (x as f32 + 0.5) * zoom).floor() as u32, sy)[0];
                        assert_eq!(inside, v);
                        let contrast = (edge - 1..=edge + 1).map(|sx| img.get_pixel(sx, sy)[0].abs_diff(inside)).max().expect("line");
                        if zoom == 5.0 {
                            assert_eq!(contrast, 0, "grid visible at 500%, {gpu:?}/{depth:?}, scale {ppp}, fill {v}");
                        } else {
                            assert!(contrast >= 28, "{gpu:?}/{depth:?}, scale {ppp}, zoom {zoom}, fill {v}, ({x}, {sy}): invisible grid ({contrast})");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn pixel_grid_is_solid_and_visible_gpu_1x() {
    pixel_grid_is_solid_and_visible_at_scale(true, 1.0);
}

#[test]
fn pixel_grid_is_solid_and_visible_gpu_2x() {
    pixel_grid_is_solid_and_visible_at_scale(true, 2.0);
}

#[test]
fn pixel_grid_is_solid_and_visible_cpu_1x() {
    pixel_grid_is_solid_and_visible_at_scale(false, 1.0);
}

#[test]
fn pixel_grid_is_solid_and_visible_cpu_2x() {
    pixel_grid_is_solid_and_visible_at_scale(false, 2.0);
}
