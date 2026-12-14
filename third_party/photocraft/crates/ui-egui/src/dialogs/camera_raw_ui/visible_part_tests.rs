//! Zoomed in, RAW Develop develops only the part on screen, and a pan or a zoom develops nothing it
//! has already (#21753).

use craft::host::queue::Cancel;
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::ui::canvas::PixelRect as RasterRect;
use egui::{Color32, ColorImage};
use photocraft_geom::Rect;
use serde_json::json;

use super::convert::open_pixels;
use super::open::Coverage;
use super::*;
use crate::PhotocraftApp;

/// A 2400 × 1200 layer with fine detail (a one-pixel grid), so the proxy is a reduction, and the dialog open on it.
fn large_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 2400, "height": 1200})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#6080a0"})).unwrap();
    for x in (0..2400).step_by(7) {
        app.run("select.rect", json!({"x": x, "y": 0, "width": 1, "height": 1200})).unwrap();
        app.run("edit.fill", json!({"color": "#202020"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    let st = app.session.active().unwrap();
    let layer = st.active_layer.unwrap();
    let surface = st.doc.layer(layer).unwrap().surface().unwrap().clone();
    open_pixels(&mut app, &ctx, layer, surface, CameraRaw::default(), Coverage::None, Target::NewFilter).unwrap();
    app
}

fn source(app: &PhotocraftApp) -> Arc<PcRawSource> {
    app.raw.as_ref().expect("RAW Develop is open").source.clone()
}

fn request(order: u64, settings: &CameraRaw, visible: RasterRect, zoom: f64) -> RawPreviewRequest {
    RawPreviewRequest::new(order, settings.clone(), None, visible, zoom)
}

/// Runs the refinement until the part on screen is refined.
fn wait_refined(app: &PhotocraftApp) {
    let source = source(app);
    for _ in 0..6000 {
        let mut detail = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        detail.refresh();
        if detail.ready {
            return;
        }
        assert!(detail.error.is_none(), "{:?}", detail.error);
        drop(detail);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the part on screen was never refined");
}

fn settings(f: impl FnOnce(&mut CameraRaw)) -> CameraRaw {
    let mut s = CameraRaw::default();
    f(&mut s);
    s
}

/// Two requests with the same settings and different parts on screen (a pan) start one proxy develop; new settings
/// start the next.
#[test]
fn a_pan_with_the_same_settings_starts_no_proxy_develop() {
    let app = large_app();
    let source = source(&app);
    let warm = settings(|s| s.exposure = 0.4);
    let before = source.proxy_develops.load(Ordering::Relaxed);
    // Below the proxy's scale, so only the proxy is developed.
    let first = source.preview(&request(1, &warm, RasterRect::new(0, 0, 2400, 1200), 0.2));
    let panned = source.preview(&request(1, &warm, RasterRect::new(300, 100, 2400, 1200), 0.2));
    first(&Cancel::new()).unwrap();
    panned(&Cancel::new()).unwrap();
    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), before + 1, "the pan reused the frame of the same settings");
    let shown = source.developed().unwrap();
    assert_eq!(shown.settings, warm);
    let cooler = settings(|s| s.exposure = -0.4);
    source.preview(&request(1, &cooler, RasterRect::new(300, 100, 2400, 1200), 0.2))(&Cancel::new()).unwrap();
    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), before + 2, "new settings are developed");
    assert!(source.developed().unwrap().revision > shown.revision);
}

/// A pan that cancels the running develop of the same settings still shows its frame: the settings did not change.
#[test]
fn a_develop_cancelled_by_a_pan_still_lands() {
    let app = large_app();
    let source = source(&app);
    let warm = settings(|s| s.saturation = 30.0);
    let job = source.preview(&request(1, &warm, RasterRect::new(0, 0, 2400, 1200), 0.2));
    let pan = source.preview(&request(1, &warm, RasterRect::new(50, 0, 2400, 1200), 0.2));
    let cancel = Cancel::new();
    cancel.cancel();
    job(&cancel).unwrap();
    assert_eq!(source.developed().map(|d| d.settings.clone()), Some(warm.clone()), "the cancelled develop of the same settings landed");
    let develops = source.proxy_develops.load(Ordering::Relaxed);
    pan(&Cancel::new()).unwrap();
    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), develops);
    // A develop cancelled because the settings moved on does not land.
    let old = source.preview(&request(1, &settings(|s| s.saturation = -30.0), RasterRect::new(0, 0, 2400, 1200), 0.2));
    drop(source.preview(&request(1, &settings(|s| s.saturation = 60.0), RasterRect::new(0, 0, 2400, 1200), 0.2)));
    assert!(old(&cancel).is_err());
    assert_eq!(source.developed().map(|d| d.settings.saturation), Some(30.0));
}

/// At 100 % a settings change refines the part on screen and a margin, not the whole area; a pan refines only what came
/// into view, and a part refined for the same settings is reused.
#[test]
fn zoomed_in_only_the_part_on_screen_is_refined() {
    let app = large_app();
    let source = source(&app);
    let warm = settings(|s| s.exposure = 0.5);
    let visible = RasterRect::new(400, 300, 900, 700);
    drop(source.preview(&request(1, &warm, visible, 1.0)));
    let (developing, area) = {
        let detail = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (detail.developing().expect("a refinement started"), detail.area())
    };
    let on_screen = Rect::new(400, 300, 900, 700);
    assert!(developing.contains_rect(&on_screen), "the refinement covers the part on screen: {developing:?}");
    assert!(
        u64::from(developing.width()) * u64::from(developing.height()) * 4 < u64::from(area.width()) * u64::from(area.height()),
        "and not the whole area: {developing:?} of {area:?}"
    );
    wait_refined(&app);
    // Panned right by 200 pixels: only the strip that came into view is developed.
    drop(source.preview(&request(1, &warm, RasterRect::new(600, 300, 1100, 700), 1.0)));
    let strip = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner).developing().expect("the new strip is refined");
    assert!(strip.contains_rect(&Rect::new(964, 300, 1100, 700)), "{strip:?}");
    assert!(!strip.contains_rect(&on_screen), "what was refined is not developed again: {strip:?}");
    wait_refined(&app);
    // Back to the first part: everything there is refined, nothing starts.
    drop(source.preview(&request(1, &warm, visible, 1.0)));
    let detail = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(detail.ready && detail.developing().is_none(), "the refined part is reused after the pan");
    assert!(detail.refined().len() >= 2);
}

/// A stage that reads the whole frame (here the vignette, centred on the frame, and Dehaze, measured over it) refines
/// only the part on screen too (#21857).
#[test]
fn a_stage_that_reads_the_whole_frame_refines_only_the_part_on_screen() {
    let app = large_app();
    let source = source(&app);
    drop(source.preview(&request(1, &settings(|s| (s.vignette_amount, s.dehaze) = (-40.0, 30.0)), RasterRect::new(400, 300, 900, 700), 1.0)));
    let detail = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let developing = detail.developing().expect("a refinement started");
    assert!(developing.contains_rect(&Rect::new(400, 300, 900, 700)) && developing != detail.area(), "{developing:?}");
}

/// What the canvas shows of a part refined on its own equals the whole develop there, with Detail's filters at their
/// widest (they reach past the part's edge).
#[test]
fn a_refined_part_shows_what_the_whole_develop_shows() {
    let app = large_app();
    let source = source(&app);
    let strong = settings(|s| {
        (s.exposure, s.saturation, s.sharpen_amount, s.sharpen_radius, s.sharpen_masking) = (0.3, 20.0, 150.0, 3.0, 40.0);
        (s.noise_luminance, s.noise_color, s.noise_color_detail) = (100.0, 100.0, 50.0);
    });
    drop(source.preview(&request(1, &strong, RasterRect::new(1000, 400, 1300, 700), 1.0)));
    wait_refined(&app);
    let read = |rect: RasterRect| {
        let mut out = ColorImage::filled([rect.width() as usize, rect.height() as usize], Color32::TRANSPARENT);
        source.after().read(rect, 1, &mut out);
        out.pixels
    };
    // The refined part's own edges, where a filter that stopped at the edge of what was developed would differ.
    let part = source.detail.lock().unwrap_or_else(std::sync::PoisonError::into_inner).refined()[0];
    assert!(part.contains_rect(&Rect::new(1000, 400, 1300, 700)), "{part:?}");
    let (left, top) = (RasterRect::new(part.x0, part.y0, part.x0 + 10, part.y1), RasterRect::new(part.x0, part.y0, part.x1, part.y0 + 4));
    let (shown_left, shown_top) = (read(left), read(top));
    // The whole develop, read the same way.
    let st = app.session.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().clone();
    let area = Rect::new(0, 0, 2400, 1200);
    let inputs = DevelopInputs { pixel_scale: 1.0, ..source.inputs };
    let whole = photocraft_engine::lens_cmds::camera_raw_surface(&surface, area, &strong, &inputs);
    let display = &source.after.display;
    for (rect, shown) in [(left, shown_left), (top, shown_top)] {
        let expected =
            crate::dialogs::camera_raw_detail_ui::display_image(Rect::new(rect.x0, rect.y0, rect.x1, rect.y1), display, |r, out| whole.read_rgba_into(r, out));
        for (a, b) in shown.iter().zip(&expected.pixels) {
            let off = a.to_array().iter().zip(b.to_array()).map(|(x, y)| x.abs_diff(y)).max().unwrap_or(0);
            assert!(off <= 1, "the refined part differs from the whole develop: {a:?} vs {b:?} in {rect:?}");
        }
    }
}

/// A job whose settings were replaced before it ran develops nothing and does not take the claim from the newer job.
#[test]
fn a_job_for_replaced_settings_develops_nothing() {
    let app = large_app();
    let source = source(&app);
    let whole = RasterRect::new(0, 0, 2400, 1200);
    let stale = source.preview(&request(1, &settings(|s| s.exposure = 0.3), whole, 0.2));
    let newer = source.preview(&request(1, &settings(|s| s.exposure = -0.3), whole, 0.2));
    let before = source.proxy_develops.load(Ordering::Relaxed);
    assert!(stale(&Cancel::new()).is_err(), "the replaced settings are not developed");
    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), before);
    assert!(source.developed().is_none() || source.developed().is_some_and(|d| d.settings.exposure != 0.3), "nothing of the old settings is shown");
    newer(&Cancel::new()).unwrap();
    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), before + 1);
    assert_eq!(source.developed().map(|d| d.settings.exposure), Some(-0.3));
}
