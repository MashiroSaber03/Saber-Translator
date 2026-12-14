//! While a RAW Develop slider moves, one preview develop runs at a time, a waiting develop gives way to newer settings,
//! and a develop whose settings moved on stops at its next stage and publishes nothing (#21754).

use craft::host::queue::Cancel;
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::ui::canvas::PixelRect as RasterRect;
use photocraft_geom::Rect;
use serde_json::json;

use super::convert::open_pixels;
use super::open::Coverage;
use super::*;
use crate::PhotocraftApp;
use crate::dialogs::camera_raw_detail_ui::{Coverage as DetailCoverage, DetailPreview};

/// A 600 × 400 layer with some structure, and the dialog open on it.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 600, "height": 400})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#6080a0"})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 50, "width": 200, "height": 150})).unwrap();
    app.run("edit.fill", json!({"color": "#202020"})).unwrap();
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

/// Settings that run several stages of the develop.
fn step(exposure: f32) -> CameraRaw {
    let mut s = CameraRaw::default();
    (s.exposure, s.shadows, s.clarity, s.vignette_amount) = (exposure, 40.0, 30.0, -20.0);
    s
}

/// A request below the proxy's scale, so only the proxy is developed.
fn request(settings: &CameraRaw) -> RawPreviewRequest {
    RawPreviewRequest::new(1, settings.clone(), None, RasterRect::new(0, 0, 600, 400), 0.1)
}

/// Steps that arrive while a develop runs: the ones replaced before it ends give way without developing, and the
/// newest settings are developed once it ends and are what the preview shows.
#[test]
fn slider_steps_leave_one_develop_waiting_with_the_newest_settings() {
    let app = app();
    let source = source(&app);
    let before = source.proxy_develops.load(Ordering::Relaxed);
    // The develop of the drag's first step runs.
    let first = source.preview(&request(&step(0.1)));
    *source.developing.lock().unwrap() = InFlight { frame: Some(source.generation.load(Ordering::Relaxed)), develop: true };
    // Three more steps arrive meanwhile; none is cancelled by the workspace, but only the newest is still wanted.
    let replaced: Vec<_> = [0.2, 0.3].into_iter().map(|e| source.preview(&request(&step(e)))).collect();
    let newest = source.preview(&request(&step(0.4)));
    for job in replaced {
        assert!(job(&Cancel::new()).is_err(), "a waiting develop whose settings were replaced gives way");
    }
    let waiting = std::thread::spawn(move || newest(&Cancel::new()));
    // The first develop ends: the newest settings develop next.
    drop(first);
    *source.developing.lock().unwrap() = InFlight::default();
    assert!(waiting.join().expect("the newest develop ran").is_ok(), "the newest settings land");

    assert_eq!(source.proxy_develops.load(Ordering::Relaxed), before + 1, "only the newest of the waiting steps was developed");
    assert_eq!(source.developed().map(|d| d.settings.clone()), Some(step(0.4)), "the preview shows the newest settings");
}

/// A develop cancelled once newer settings are asked for stops at its next stage and publishes nothing; the shown
/// frame stays until the newest settings land.
#[test]
fn a_develop_whose_settings_moved_on_stops_and_publishes_nothing() {
    let app = app();
    let source = source(&app);
    source.preview(&request(&step(0.1)))(&Cancel::new()).unwrap();
    let shown = source.developed().expect("a frame is shown");

    let stale = source.preview(&request(&step(0.2)));
    let newest = source.preview(&request(&step(0.3)));
    let cancel = Cancel::new();
    cancel.cancel();
    assert!(stale(&cancel).is_err(), "the cancelled develop of replaced settings reports no frame");
    assert_eq!(source.developed().map(|d| d.revision), Some(shown.revision), "and publishes nothing");
    newest(&Cancel::new()).unwrap();
    assert_eq!(source.developed().map(|d| d.settings.clone()), Some(step(0.3)), "the newest settings are shown");

    // The proxy's develop asks between its stages and stops at the first that finds it stale.
    let asks = std::sync::atomic::AtomicUsize::new(0);
    let stopped = source.proxy_job(&step(0.5)).run_until(&|| {
        asks.fetch_add(1, Ordering::Relaxed);
        true
    });
    assert!(stopped.is_none(), "a stopped develop makes no frame");
    assert_eq!(asks.load(Ordering::Relaxed), 1, "it stopped at the first stage it asked at");
}

/// Newer settings asked for while a cancelled job converts its frame keep that frame from being published.
#[test]
fn a_job_cancelled_while_its_frame_is_converted_publishes_nothing() {
    let app = app();
    let source = source(&app);
    source.preview(&request(&step(0.1)))(&Cancel::new()).unwrap();
    let shown = source.developed().expect("a frame is shown").revision;

    let cancel = Cancel::new();
    // At the publication point the workspace drops the job and newer settings are asked for.
    let (dropped, generations) = (cancel.clone(), source.generation.clone());
    *source.before_preview_publish.lock().unwrap() = Some(Arc::new(move |_, _| {
        dropped.cancel();
        generations.fetch_add(1000, Ordering::Relaxed);
    }));
    let job = source.preview(&request(&step(0.2)));
    assert!(job(&cancel).is_err(), "the job reports no frame");
    assert_eq!(source.developed().map(|d| d.revision), Some(shown), "and the frame of the replaced settings is not published");
}

/// New settings stop the refinement of the old ones at once: the refinement of the new settings starts without
/// waiting for the old one to finish, and it is the one that lands.
#[test]
fn new_settings_replace_the_running_refinement_at_once() {
    let area = Rect::new(0, 0, 600, 400);
    let surface = photocraft_raster::Surface::with_default(photocraft_color::PixelFormat::RGBA8, &[0.3, 0.4, 0.5, 1.0]);
    let mut preview = DetailPreview::new(surface, area, DetailCoverage::None);
    let ctx = egui::Context::default();
    let inputs = photocraft_algo::camera_raw::DevelopInputs::default();
    preview.want(&ctx, 1, &step(0.1), &inputs, area);
    assert_eq!(preview.developing_order(), Some(1), "the first settings' refinement runs");
    preview.want(&ctx, 2, &step(0.2), &inputs, area);
    assert_eq!(preview.developing_order(), Some(2), "new settings start their refinement without waiting for the old one");
    for _ in 0..6000 {
        preview.refresh();
        if preview.ready {
            break;
        }
        assert!(preview.error.is_none(), "{:?}", preview.error);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(preview.shown().map(|(order, _)| order), Some(2), "the new settings' refinement is shown");
}
