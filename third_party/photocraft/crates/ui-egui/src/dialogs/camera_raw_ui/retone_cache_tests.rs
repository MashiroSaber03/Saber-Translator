//! The open-time dialog keeps its re-toned proxy per raw-stage setting, and the scope's counts are made only for a
//! frame that is shown while a scope asks for them (#21756).

use std::sync::{Arc, Mutex};

use craft::host::queue::Cancel;
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::ui::canvas::PixelRect as RasterRect;
use photocraft_algo::camera_raw::DevelopInputs;
use photocraft_algo::histogram::RgbHistogram;

use super::open::raw_stage;
use super::proxy::{ProxyBase, ProxyJob};
use super::*;

/// A 96 × 64 proxy with tonal variation and an open-time dialog's camera tone curve.
fn base(retoned: Arc<Mutex<Option<proxy::Retoned>>>) -> ProxyBase {
    let (w, h) = (96, 64);
    let proxy: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
            [0.05 + 0.8 * x, 0.1 + 0.6 * y, 0.3 + 0.4 * x * y, 1.0]
        })
        .collect();
    ProxyBase {
        proxy: Arc::new(proxy),
        selection: None,
        raw_curve: Some(Arc::new(vec![[0.01, 0.01], [0.05, 0.12], [0.3, 0.6], [1.0, 1.0]])),
        float: false,
        size: (w, h),
        full_w: w,
        gpu: None,
        source_key: crate::camera_raw_gpu::source_key(),
        inputs: DevelopInputs::default(),
        retoned,
    }
}

fn settings(f: impl FnOnce(&mut CameraRaw)) -> CameraRaw {
    let mut s = CameraRaw::default();
    f(&mut s);
    s
}

/// The develop as every job made it before the re-tone was kept: a fresh copy of the proxy re-toned, then the rest.
fn reference(base: &ProxyBase, p: &CameraRaw) -> Vec<[f32; 4]> {
    let (w, h) = base.size;
    let mut px = base.proxy.to_vec();
    photocraft_io::raw::retone(&mut px, w, h, base.raw_curve.as_ref().unwrap(), raw_stage(p));
    let mut rest = p.clone();
    (rest.shadows, rest.highlights, rest.clarity, rest.texture, rest.dehaze) = (0.0, 0.0, 0.0, 0.0, 0.0);
    photocraft_algo::camera_raw::develop(&mut px, w, h, &rest, &base.inputs, false);
    px
}

/// A change of a setting outside the raw stage reuses the re-toned proxy and its upload key; a raw-stage change makes a
/// new one; the frames are those of a develop that re-tones every time.
#[test]
fn the_retoned_proxy_is_kept_while_the_raw_stage_stays() {
    let kept = Arc::new(Mutex::new(None));
    let base = base(kept.clone());
    let lifted = |exposure: f32| settings(|s| (s.shadows, s.exposure) = (60.0, exposure));
    let (first, key) = base.retoned(raw_stage(&lifted(0.2)));
    let (again, same_key) = base.retoned(raw_stage(&lifted(0.7)));
    assert!(Arc::ptr_eq(&first, &again) && key == same_key, "another exposure keeps the re-tone and its upload");
    let (other, other_key) = base.retoned(raw_stage(&settings(|s| s.shadows = 20.0)));
    assert!(!Arc::ptr_eq(&first, &other) && other_key != key, "a raw-stage change re-tones again");
    let (neutral, neutral_key) = base.retoned(raw_stage(&settings(|s| s.exposure = 0.5)));
    assert!(Arc::ptr_eq(&neutral, &base.proxy) && neutral_key == base.source_key, "neutral raw-stage sliders use the proxy itself");
    for p in [lifted(0.2), lifted(0.7), settings(|s| (s.highlights, s.saturation) = (-40.0, 25.0))] {
        let frame = ProxyJob { base: base.clone(), params: p.clone() }.run();
        let expected = reference(&base, &p);
        assert_eq!(frame.px, expected, "the kept re-tone develops the same pixels");
        assert_eq!(RgbHistogram::from_rgba(&frame.px).channels, RgbHistogram::from_rgba(&expected).channels);
    }
}

/// The scope's counts are not made for a frame no scope asked for; once the workspace asks, the next develop counts
/// them in its job, and the counts made on the ask match the job's.
#[test]
fn scope_counts_are_made_only_when_a_scope_asks() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#406080"})).unwrap();
    let st = app.session.active().unwrap();
    let layer = st.active_layer.unwrap();
    let surface = st.doc.layer(layer).unwrap().surface().unwrap().clone();
    super::convert::open_pixels(&mut app, &ctx, layer, surface, CameraRaw::default(), super::open::Coverage::None, Target::NewFilter).unwrap();
    let source = app.raw.as_ref().unwrap().source.clone();
    let visible = RasterRect::new(0, 0, 64, 48);
    let warm = settings(|s| s.exposure = 0.5);
    source.preview(&RawPreviewRequest::new(1, warm.clone(), None, visible, 1.0))(&Cancel::new()).unwrap();
    assert!(source.developed().unwrap().scope.get().is_none(), "no scope asked: nothing counted");
    // The workspace shows a scope: the counts are made on the ask.
    let mut shown = false;
    source.scope(false, false, None, &mut |frame| shown = frame.is_some());
    assert!(shown);
    let lazy = source.developed().unwrap();
    assert!(lazy.scope.get().is_some());
    // The next develop counts them in its job.
    let cooler = settings(|s| s.exposure = -0.5);
    source.preview(&RawPreviewRequest::new(1, cooler.clone(), None, visible, 1.0))(&Cancel::new()).unwrap();
    assert!(source.developed().unwrap().scope.get().is_some(), "the job counted the scope it was asked for");
    // Both ways count the same.
    source.scope(false, false, None, &mut |_| {});
    source.preview(&RawPreviewRequest::new(1, warm.clone(), None, visible, 1.0))(&Cancel::new()).unwrap();
    let eager = source.developed().unwrap();
    assert_eq!(eager.settings, warm);
    assert!(eager.scope.get().is_some());
    assert_eq!(scope_ui::vectorscope_reply(source.scope_data(&eager), false, false), scope_ui::vectorscope_reply(source.scope_data(&lazy), false, false));
    assert_eq!(source.scope_data(&eager).clipping().0.shadows, source.scope_data(&lazy).clipping().0.shadows);
}
