#[test]
fn ico_export_is_available_and_rejects_oversize_output() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    let mut f = Map::new();
    f.insert("format".into(), json!("ico"));
    f.insert("scale".into(), json!(100));
    assert!(FORMATS.iter().any(|(ext, _)| *ext == "ico"));
    assert!(default_export_document(&app.session.active().unwrap().doc, &f, None).err().is_some_and(|e| e.contains("256")));
    f.insert("scale".into(), json!(50));
    let resized = default_export_document(&app.session.active().unwrap().doc, &f, None).unwrap();
    assert_eq!((resized.size.width, resized.size.height), (150, 100));
}

use super::*;
use photocraft_engine::color_cmds::ColorExt;

use craft::ui::runtime::memory::set_saved_value;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

/// An app with a `width` × `height` document whose exporter and writer accept everything.
fn export_app(width: u32, height: u32) -> Box<PhotocraftApp> {
    export_app_over(width, height, None)
}

/// [`export_app`] over the file service `files` (the framework takes it when the app is built).
fn export_app_over(width: u32, height: u32, files: Option<std::sync::Arc<dyn craft::host::Files>>) -> Box<PhotocraftApp> {
    let services =
        crate::Services { files, export: Some(Box::new(|_, _, _| Ok((Vec::new(), Vec::new())))), write: Some(Box::new(|_, _| Ok(()))), ..Default::default() };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), services);
    app.run("file.new", json!({"width": width, "height": height})).unwrap();
    app
}

/// The dialog host and its answers, as a frame runs them, on the app's own context.
fn harness(app: Box<PhotocraftApp>) -> AppHarness {
    let mut h = Harness::builder()
        .with_size(egui::vec2(900.0, 700.0))
        .with_step_dt(1.0 / 60.0)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    h.run_steps(2);
    h
}

/// The settings the open Export As dialog shows.
fn dialog_options(h: &AppHarness) -> ExportOptions {
    h.state().framework.dialogs.get::<HostedExportAs>().expect("Export As is open").options().clone()
}

/// Closes the open Export As dialog, if any, runs `open`, and returns the settings it opens with
/// after its first frames fitted them.
fn reopen(h: &mut AppHarness, open: impl FnOnce(&mut PhotocraftApp) -> Result<DialogId, String>) -> ExportOptions {
    let ctx = h.ctx.clone();
    if let Some(id) = h.state().export_open.as_ref().map(|o| o.dialog) {
        h.state_mut().framework.dialogs.cancel_by_id(&ctx, id);
        h.run_steps(2);
    }
    open(h.state_mut()).unwrap();
    h.run_steps(3);
    dialog_options(h)
}

/// Stores `options` as the settings Export As was last used with.
fn remember_options(h: &AppHarness, change: impl FnOnce(&mut ExportOptions)) {
    let mut options = ExportOptions::default();
    change(&mut options);
    set_saved_value(&h.ctx, &REMEMBER, Some(options));
}

/// Sets the dialog's fields to `options` and a path, then presses OK through the host.
fn export_with(h: &mut AppHarness, id: DialogId, options: &ExportOptions) {
    let ctx = h.ctx.clone();
    let Value::Object(fields) = serde_json::to_value(options).unwrap() else { panic!("options are an object") };
    for (field, value) in fields {
        h.state_mut().framework.dialogs.set_json_field(&ctx, id, &field, value).unwrap();
    }
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "path", json!("/out/x")).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).expect("OK is enabled");
    h.run_steps(3);
}

/// Runs frames until the dialog's preview work is fully answered.
fn settle_preview(h: &mut AppHarness) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        h.run_steps(1);
        if h.state().export_open.as_ref().is_none_or(|open| open.work.is_none()) {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "the preview did not settle");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

fn default_export_document(doc: &Document, f: &Map<String, Value>, max_side: Option<u32>) -> Result<Document, String> {
    super::export_document(doc, f, max_side, &photocraft_engine::color_cmds::document_profile(doc))
}

fn default_preview_proxy(doc: &Document, f: &Map<String, Value>) -> Result<Document, String> {
    super::preview_proxy(doc, f, &photocraft_engine::color_cmds::document_profile(doc))
}

#[cfg(not(target_arch = "wasm32"))]
fn default_exact_estimate(doc: &Document, f: &Map<String, Value>) -> Option<u64> {
    super::exact_estimate(doc, f, &photocraft_engine::color_cmds::document_profile(doc))
}

#[cfg(not(target_arch = "wasm32"))]
fn default_poll_or_start_preview(
    ui: &mut egui::Ui,
    key: egui::Id,
    signature: &str,
    doc: Arc<Document>,
    fields: &Map<String, Value>,
) -> Option<Result<PreviewPixels, String>> {
    let profile = photocraft_engine::color_cmds::document_profile(&doc);
    super::poll_or_start_preview(ui.ctx(), key, signature, doc, fields, profile)
}

/// Export As reopens with the settings it was used with last: OK once, then the next dialog holds
/// them.
#[test]
fn export_as_opens_with_the_settings_used_last() {
    let mut h = harness(export_app(20, 10));
    let id = open(h.state_mut()).unwrap();
    h.run_steps(2);
    let mut chosen = dialog_options(&h);
    chosen.format = "jpg".into();
    chosen.quality = 88;
    chosen.size = DialogSize::Scale(37.0);
    chosen.transparency = false;
    chosen.metadata = ExportMetadata::All;
    chosen.bits = 24;
    export_with(&mut h, id, &chosen);
    assert!(!h.state().ui.status_error, "{}", h.state().ui.status);

    let again = reopen(&mut h, open);
    assert_eq!(again.format, "jpg");
    assert_eq!(again.quality, 88);
    assert_eq!(again.size, DialogSize::Scale(37.0));
    assert!(!again.transparency);
    assert_eq!(again.metadata, ExportMetadata::All);
    assert_eq!(again.bits, 24);
}

/// A recorded Export As step replays only with a destination and a format Export As writes
/// (#7207); anything else is an error, not a guess.
#[test]
fn a_replayed_export_needs_a_path_and_a_known_format() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    assert!(replay(&mut app, &json!({"path": "/x.png"})).unwrap_err().contains("document"));
    app.run("file.new", json!({"width": 4, "height": 4})).unwrap();
    for bad in [json!({}), json!({"path": ""}), json!("nope"), json!({"path": 3})] {
        assert!(replay(&mut app, &bad).unwrap_err().contains("path"), "{bad}");
    }
    for format in [json!("bmp"), json!(7)] {
        assert!(replay(&mut app, &json!({"path": "/x.bmp", "format": format})).unwrap_err().contains("format"), "{format}");
    }
    // A setting of the wrong type or out of the dialog's range is an error, not its default.
    for (key, v) in [
        ("scale", json!("50")),
        ("scale", json!(5000)),
        ("quality", json!(0)),
        ("transparency", json!("yes")),
        ("metadata", json!("some")),
        ("width", json!(-3)),
    ] {
        let mut step = json!({"path": "/x.png", "format": "png"});
        step[key] = v.clone();
        assert!(replay(&mut app, &step).unwrap_err().contains(key), "{key}: {v}");
    }
}

/// The output size the dialog's settings give for the source it was opened for.
fn output_of(h: &AppHarness, options: &ExportOptions) -> (Option<f64>, Option<f64>) {
    let f = settings_from(options, h.state().export_open.as_ref().expect("Export As is open").source);
    (f["width"].as_f64(), f["height"].as_f64())
}

/// Layer › Export As opens with the layer's trimmed size, not the document's. A remembered percent
/// scales the layer; remembered exact pixels stay the size the user asked for, in the layer's
/// proportions when they are linked.
#[test]
fn layer_export_as_opens_with_the_layer_size() {
    let mut app = export_app(40, 30);
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 2, "width": 10, "height": 6})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap();
    let mut h = harness(app);
    let options = reopen(&mut h, |app| open_layer(app, layer));
    assert_eq!(h.state().export_open.as_ref().unwrap().source, PixelSize::new(10, 6));
    assert_eq!(output_of(&h, &options), (Some(10.0), Some(6.0)));

    remember_options(&h, |o| o.size = DialogSize::Scale(50.0));
    let options = reopen(&mut h, |app| open_layer(app, layer));
    assert_eq!(output_of(&h, &options), (Some(5.0), Some(3.0)));

    remember_options(&h, |o| {
        o.size = DialogSize::pixels(120, 80);
        o.lock_aspect = false;
    });
    let options = reopen(&mut h, |app| open_layer(app, layer));
    assert_eq!(output_of(&h, &options), (Some(120.0), Some(80.0)));

    // With Constrain proportions the remembered width stays and the height follows the layer.
    remember_options(&h, |o| o.size = DialogSize::pixels(50, 80));
    let options = reopen(&mut h, |app| open_layer(app, layer));
    assert_eq!(options.size, DialogSize::pixels(50, 30));
}

/// #8738: a pixel size remembered from a landscape export, with Constrain proportions on,
/// keeps its width and takes the height from the portrait image being exported, as ticking
/// the checkbox does; unlinked, both sides are the exact size asked for. A recorded action
/// step is not the remembered size: it replays with exactly the pixels it was recorded with.
#[test]
fn a_remembered_pixel_size_keeps_this_images_proportions() {
    let sizes = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let log = sizes.clone();
    let services = crate::Services {
        export: Some(Box::new(move |doc, _, _| {
            log.borrow_mut().push((doc.size.width, doc.size.height));
            Ok((Vec::new(), Vec::new()))
        })),
        write: Some(Box::new(|_, _| Ok(()))),
        ..Default::default()
    };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), services);
    app.run("file.new", json!({"width": 30, "height": 40})).unwrap();
    let landscape = json!({"sizing": "pixels", "width": 20, "height": 15, "scale": 50, "lockAspect": true});
    let mut h = harness(app);
    remember_options(&h, |o| {
        o.size = DialogSize::pixels(20, 15);
        o.lock_aspect = true;
    });
    let options = reopen(&mut h, open);
    assert_eq!(options.size, DialogSize::pixels(20, 27));

    remember_options(&h, |o| {
        o.size = DialogSize::pixels(20, 15);
        o.lock_aspect = false;
    });
    let options = reopen(&mut h, open);
    assert_eq!(options.size, DialogSize::pixels(20, 15));

    let mut step = landscape;
    step["path"] = json!("/x.png");
    step["format"] = json!("png");
    // The open dialog encoded the image for its size estimate; the replay's export is the one under test.
    sizes.borrow_mut().clear();
    replay(h.state_mut(), &step).unwrap();
    assert_eq!(*sizes.borrow(), [(20, 15)]);
}

/// A remembered linked width this image can't take within the Scale field's 1..=1000 %
/// (2000 px on a 100 px image) opens at 100 %.
// PLAN: production fell back to the remembered percent; `ExportOptions::fitted` falls back to 100 % (phase 6 compares).
#[test]
fn a_remembered_pixel_size_out_of_scale_falls_back_to_the_percent() {
    let mut h = harness(export_app(100, 100));
    remember_options(&h, |o| {
        o.size = DialogSize::pixels(2000, 1500);
        o.lock_aspect = true;
    });
    let options = reopen(&mut h, open);
    assert_eq!(options.size, DialogSize::Scale(100.0));
}

/// A remembered linked width whose height rounds below one pixel keeps its width: the height
/// is one pixel, as the Scale field gives at the same 10 %.
#[test]
fn a_remembered_pixel_width_keeps_a_one_pixel_height() {
    let mut h = harness(export_app(1000, 1));
    remember_options(&h, |o| {
        o.size = DialogSize::pixels(100, 75);
        o.lock_aspect = true;
    });
    let options = reopen(&mut h, open);
    assert_eq!(options.size, DialogSize::pixels(100, 1));
}

/// Layer › Export As fits the remembered size to the layer, not to the document: a remembered
/// linked width the tall document can't take (800 px wide is 320 000 px high) still fits the
/// 100 × 10 layer at 800 × 80.
#[test]
fn a_layer_export_fits_the_remembered_size_to_the_layer() {
    let mut app = export_app(100, 40000);
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 10})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap();
    let mut h = harness(app);
    remember_options(&h, |o| {
        o.size = DialogSize::pixels(800, 600);
        o.lock_aspect = true;
    });
    let options = reopen(&mut h, |app| open_layer(app, layer));
    assert_eq!(options.size, DialogSize::pixels(800, 80));
}

/// The settings map holds exactly the dialog's own settings (the recorded step's and the saved
/// preset's form): not the destination, the document size or the layer; and it reads back to the
/// options it came from.
#[test]
fn remembering_keeps_only_the_dialog_settings() {
    let source = PixelSize::new(1200, 800);
    let mut options = ExportOptions::default();
    options.format = "jpg".into();
    options.quality = 40;
    options.size = DialogSize::pixels(600, 400);
    options.lock_aspect = false;
    options.metadata = ExportMetadata::Exif;
    options.profile = ExportProfile::Srgb;
    options.embed_profile = false;
    options.bits = 32;
    options.resample = Resample::NearestNeighbor;
    for options in [ExportOptions::default(), options] {
        let f = settings_from(&options, source);
        let mut keys: Vec<&str> = f.keys().map(String::as_str).collect();
        keys.sort_unstable();
        let mut want = SETTINGS.to_vec();
        want.sort_unstable();
        assert_eq!(keys, want);
        assert_eq!(options_of(&f), options);
    }
}

/// A red/blue checkerboard at `depth`, one pixel per square.
fn checker_doc(depth: photocraft_doc::SampleType) -> Document {
    use photocraft_doc::{Color, ColorMode, Size};
    let mut doc = Document::with_background("checker", Size::new(5, 3), ColorMode::Rgb, depth, Color::WHITE);
    let b = doc.bounds();
    let surf = doc.layers[0].surface_mut().unwrap();
    let fmt = surf.format();
    let mut data = Vec::new();
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            data.extend(photocraft_raster::from_rgba(&fmt, checker(x, y)));
        }
    }
    surf.write_region(b, &data);
    doc
}

fn checker(x: i32, y: i32) -> [f32; 4] {
    if (x + y) % 2 == 0 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] }
}

/// Export As › Resample › Nearest Neighbor at 200 %: every source pixel becomes an exact
/// 2 × 2 block, at 8 and 16 bits, and the document keeps its pixels. Bicubic Automatic (the
/// default) blends the squares instead.
#[test]
fn nearest_neighbor_doubles_each_pixel_into_an_exact_block() {
    use photocraft_doc::SampleType;
    for depth in [SampleType::U8, SampleType::U16] {
        let doc = checker_doc(depth);
        let before = doc.clone();
        let mut f = Map::new();
        f.insert("format".into(), json!("png"));
        f.insert("scale".into(), json!(200));
        f.insert("resample".into(), json!("nearest"));
        let out = default_export_document(&doc, &f, None).unwrap();
        assert_eq!((out.size.width, out.size.height), (10, 6));
        assert_eq!(out.depth, depth);
        let surf = out.layers[0].surface().unwrap();
        for y in 0..6 {
            for x in 0..10 {
                assert_eq!(surf.rgba(x, y), checker(x / 2, y / 2), "{depth:?} pixel {x},{y}");
            }
        }
        assert_eq!(doc, before, "{depth:?}: export leaves the source document unchanged");

        // The preview proxy keeps Nearest Neighbor's hard edges too.
        let proxy = default_export_document(&doc, &f, Some(512)).unwrap();
        assert_eq!(proxy.layers[0].surface().unwrap().rgba(1, 1), checker(0, 0), "{depth:?}: preview proxy is nearest as well");
        assert!(nearest(&f));

        f.insert("resample".into(), json!(DEFAULT_RESAMPLE));
        let smooth = default_export_document(&doc, &f, None).unwrap();
        let blended = (0..6).flat_map(|y| (0..10).map(move |x| (x, y))).any(|(x, y)| {
            let p = smooth.layers[0].surface().unwrap().rgba(x, y);
            p[0] > 0.01 && p[2] > 0.01
        });
        assert!(blended, "{depth:?}: Bicubic Automatic blends neighbouring squares");
        assert!(!nearest(&f));
    }
}

/// Resample is remembered with the other settings: OK with Nearest Neighbor, and the next dialog
/// opens with it. A stored value no control accepts keeps its default.
#[test]
fn resample_is_remembered_and_a_bad_saved_value_falls_back() {
    let mut h = harness(export_app(20, 10));
    let id = open(h.state_mut()).unwrap();
    h.run_steps(2);
    let mut chosen = dialog_options(&h);
    assert_eq!(chosen.resample, Resample::Automatic, "Photoshop's default");
    chosen.resample = Resample::NearestNeighbor;
    export_with(&mut h, id, &chosen);
    assert_eq!(reopen(&mut h, open).resample, Resample::NearestNeighbor);

    let damaged = json!({"format": "nope", "scale": 0, "metadata": "sometimes", "resample": "lanczos"});
    assert_eq!(options_of(damaged.as_object().unwrap()), ExportOptions::default());
}

#[test]
fn export_document_scales_height_when_rounded_width_is_unchanged() {
    use photocraft_doc::{Color, ColorMode, SampleType, Size};

    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        for (width, height, scale, expected) in [
            (1, 100, 50, (1, 50)),
            (1, 200, 50, (1, 100)),
            (10, 100, 99, (10, 99)),
            (10, 100, 101, (10, 101)),
            (400, 300, 50, (200, 150)),
            (400, 300, 100, (400, 300)),
        ] {
            let doc = Document::with_background("x", Size::new(width, height), ColorMode::Rgb, depth, Color::WHITE);
            let before = doc.clone();
            let mut f = Map::new();
            f.insert("format".into(), json!("png"));
            f.insert("scale".into(), json!(scale));
            let out = default_export_document(&doc, &f, None).unwrap();
            assert_eq!((out.size.width, out.size.height), expected, "{width} × {height} at {scale}%, {depth:?}");
            assert_eq!(out.depth, depth, "export preserves the document's depth");
            assert_eq!(doc, before, "export leaves the source document unchanged");
        }
    }
}

#[test]
fn export_document_proxy_limits_both_dimensions_before_rounding() {
    use photocraft_doc::{Color, ColorMode, SampleType, Size};

    for (width, height, scale, max_side, expected) in
        [(1, 1000, 100, 360, (1, 360)), (1, 1000, 50, 360, (1, 360)), (1, 1000, 25, 360, (1, 250)), (13, 20, 50, 8, (5, 8)), (20, 13, 50, 8, (8, 5))]
    {
        let doc = Document::with_background("x", Size::new(width, height), ColorMode::Rgb, SampleType::U8, Color::WHITE);
        let before = doc.clone();
        let mut f = Map::new();
        f.insert("format".into(), json!("png"));
        f.insert("scale".into(), json!(scale));
        let out = default_export_document(&doc, &f, Some(max_side)).unwrap();
        assert_eq!((out.size.width, out.size.height), expected, "{width} × {height} at {scale}%, proxy limit {max_side}");
        assert!(out.size.width.max(out.size.height) <= max_side, "proxy respects its longest-side limit");
        assert_eq!(doc, before, "preview leaves the source document unchanged");
    }
}

/// #6595: Export As shows the size the file will have, as Photoshop does. The proxy estimate
/// read 36–81 % of it for a detailed image; up to `EXACT_ESTIMATE_PX` the full export is
/// encoded off the UI thread instead.
#[test]
fn the_estimate_is_the_exported_files_size() {
    let mut doc = Document::with_background(
        "x",
        photocraft_doc::Size::new(900, 300),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::WHITE,
    );
    let id = doc.layers[0].id;
    let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
    let mut seed = 12345u32;
    for y in (0..300).step_by(2) {
        for x in (0..900).step_by(2) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (seed >> 24) as f32 / 255.0;
            surf.fill_rect(photocraft_geom::Rect::new(x, y, x + 2, y + 2), &[v, x as f32 / 900.0, y as f32 / 300.0, 1.0]);
        }
    }
    let doc = Arc::new(doc);
    // Without the embedded profile, whose fixed size the proxy would scale with the pixels
    // (the untagged document is tagged sRGB on export, #9325).
    let f =
        Map::from_iter([("format".into(), json!("jpg")), ("scale".into(), json!(100)), ("quality".into(), json!(32)), ("embedProfile".into(), json!(false))]);
    let actual = photocraft_io::export(&default_export_document(&doc, &f, None).unwrap(), "x.jpg", &settings(&f).io_options()).unwrap().bytes.len() as u64;
    let proxy = default_preview_proxy(&doc, &f).unwrap();
    let old = estimate_native(&doc, &proxy, &f).unwrap();
    assert!((old as f64 / actual as f64 - 1.0).abs() > 0.1, "the proxy estimate was off: {old} vs {actual}");

    let ctx = egui::Context::default();
    let key = egui::Id::unique("exact-estimate-test");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let size = loop {
        let mut size = None;
        let mut output = ctx.run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                size = poll_or_start_exact_estimate(ui.ctx(), key, "jpg32", doc.clone(), &f, photocraft_engine::color_cmds::document_profile(&doc))
            });
        });
        output.textures_delta.clear();
        if let Some(size) = size {
            break size;
        }
        assert!(std::time::Instant::now() < deadline, "the exact estimate did not arrive");
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert_eq!(size, Some(actual));
    // Over the limit there is no exact size; the proxy estimate stays.
    let huge = Map::from_iter([
        ("format".into(), json!("jpg")),
        ("sizing".into(), json!("pixels")),
        ("width".into(), json!(10_000)),
        ("height".into(), json!(10_000)),
    ]);
    assert_eq!(default_exact_estimate(&doc, &huge), None);
    // In scale mode the size comes from the scale, as the export's does, not from stale pixels.
    let big = Arc::new(Document::with_background(
        "big",
        photocraft_doc::Size::new(1000, 1000),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::WHITE,
    ));
    let stale = Map::from_iter([
        ("format".into(), json!("png")),
        ("sizing".into(), json!("scale")),
        ("scale".into(), json!(1000)),
        ("width".into(), json!(100)),
        ("height".into(), json!(100)),
    ]);
    assert_eq!(default_exact_estimate(&big, &stale), None, "10000 × 10000 at 1000 %, over the limit");
    let small = Map::from_iter([
        ("format".into(), json!("png")),
        ("sizing".into(), json!("scale")),
        ("scale".into(), json!(10)),
        ("width".into(), json!(9000)),
        ("height".into(), json!(9000)),
    ]);
    let at_10 =
        photocraft_io::export(&default_export_document(&big, &small, None).unwrap(), "x.png", &settings(&small).io_options()).unwrap().bytes.len() as u64;
    assert_eq!(default_exact_estimate(&big, &small), Some(at_10), "100 × 100 at 10 %, within it");
}

/// #8341: Export As and its reduced preview carry the stroke width with the path.
#[test]
fn export_as_downscales_stroke_only_shapes_and_preview() {
    for depth in [8, 16, 32] {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({"width": 1024, "height": 1024, "depth": depth, "background": "transparent"})).unwrap();
        let id =
            session.execute("shape.create", json!({"rect": [256, 256, 512, 512], "fill": null, "stroke": {"width": 32}})).unwrap()["layer"].as_u64().unwrap();
        let doc = session.active().unwrap().doc.clone();
        let fields = Map::from_iter([("format".into(), json!("png")), ("scale".into(), json!(25))]);
        for limit in [None, Some(128)] {
            let out = default_export_document(&doc, &fields, limit).unwrap();
            let side = if limit.is_some() { 128 } else { 256 };
            assert_eq!((out.size.width, out.size.height), (side, side));
            let shape = out.layer(photocraft_doc::LayerId(id)).unwrap();
            let photocraft_doc::LayerContent::Shape(shape) = &shape.content else {
                panic!("shape lost");
            };
            assert_eq!(shape.stroke.as_ref().unwrap().width, side as f32 / 32.0);
            let pixels = photocraft_compose::flatten(&out);
            let row = (side / 2 * side) as usize;
            assert!(pixels.px[row + (side / 4) as usize][3] > 0.99);
            assert!(pixels.px[row + (side / 4 - side / 32) as usize][3] < 0.01);
            assert!(pixels.px[row + (side / 2) as usize][3] < 0.01);
        }
        assert_eq!(session.active().unwrap().doc, doc, "export leaves the source unchanged");
    }
}

#[test]
fn export_document_scales_and_flattens() {
    let doc = Document::with_background(
        "x",
        photocraft_doc::Size::new(200, 100),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::WHITE,
    );
    let mut f = Map::new();
    f.insert("format".into(), json!("jpg"));
    f.insert("scale".into(), json!(50));
    let out = default_export_document(&doc, &f, None).unwrap();
    assert_eq!((out.size.width, out.size.height), (100, 50));
    assert_eq!(out.layers.len(), 1);
    let proxy = default_export_document(&doc, &f, Some(40)).unwrap();
    assert_eq!(proxy.size.width, 40);
    assert_eq!(settings(&f).jpeg_quality, Some(85));
}

/// Read the main JPEG frame, skipping complete segments rather than searching marker bytes:
/// APP metadata can contain a thumbnail JPEG with its own frame and different sampling.
fn jpeg_sampling_factors(bytes: &[u8]) -> [(u8, u8); 3] {
    assert_eq!(bytes.get(..2), Some([0xff, 0xd8].as_slice()), "JPEG SOI");
    let mut offset = 2;
    loop {
        assert_eq!(bytes.get(offset), Some(&0xff), "JPEG marker prefix");
        while bytes.get(offset) == Some(&0xff) {
            offset += 1;
        }
        let marker = *bytes.get(offset).expect("JPEG marker");
        offset += 1;
        match marker {
            0x01 | 0xd0..=0xd8 => continue, // Standalone markers have no length.
            0x00 | 0xd9 | 0xda => panic!("JPEG has no frame before scan/end"),
            _ => {}
        }
        let length_bytes = bytes.get(offset..offset + 2).expect("JPEG segment length");
        let length = usize::from(u16::from_be_bytes([length_bytes[0], length_bytes[1]]));
        assert!(length >= 2, "JPEG segment length includes its two length bytes");
        let end = offset.checked_add(length).expect("JPEG segment end");
        let segment = bytes.get(offset + 2..end).expect("complete JPEG segment");
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            assert_eq!(segment.get(5), Some(&3), "JPEG frame must have three components");
            assert_eq!(segment.len(), 6 + 3 * 3, "JPEG frame component descriptors");
            return std::array::from_fn(|i| {
                let sampling = segment[6 + 3 * i + 1];
                (sampling >> 4, sampling & 0x0f)
            });
        }
        offset = end;
    }
}

#[test]
fn jpeg_export_sampling_skips_embedded_thumbnail() {
    // An APP segment contains an entire 4:2:0 thumbnail; the main frame is 4:4:4.
    let frame_420 = [0xff, 0xc0, 0, 17, 8, 0, 1, 0, 1, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];
    let mut thumbnail = vec![0xff, 0xd8];
    thumbnail.extend_from_slice(&frame_420);
    thumbnail.extend_from_slice(&[0xff, 0xd9]);
    assert_eq!(jpeg_sampling_factors(&thumbnail), [(2, 2), (1, 1), (1, 1)]);
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
    jpeg.extend_from_slice(&u16::try_from(thumbnail.len() + 2).unwrap().to_be_bytes());
    jpeg.extend_from_slice(&thumbnail);
    jpeg.push(0xff); // Marker fill byte before the main frame.
    let mut frame_444 = frame_420;
    frame_444[11] = 0x11;
    jpeg.extend_from_slice(&frame_444);
    assert_eq!(jpeg_sampling_factors(&jpeg), [(1, 1); 3]);
}

/// High-quality JPEG must keep the colour detail of a transparent graphic over its background;
/// lower qualities use chroma subsampling, including at the quality-50 boundary.
#[test]
fn jpeg_export_preserves_fine_colour_edges() {
    use photocraft_doc::{Color, ColorMode, Layer, SampleType, Size};
    use photocraft_geom::Rect;

    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        let mut doc = Document::with_background("colour detail", Size::new(32, 16), ColorMode::Rgb, depth, Color::WHITE);
        let mut graphic = Layer::raster("transparent graphic", doc.pixel_format());
        for x in (0..32).step_by(2) {
            graphic.surface_mut().unwrap().fill_rect(Rect::from_xywh(x, 0, 1, 16), &[1.0, 0.0, 0.0, 1.0]);
        }
        doc.layers.push(graphic);
        let before = doc.clone();
        for quality in [1, 50, 51, 85, 100] {
            let fields = json!({"format": "jpg", "quality": quality, "scale": 100}).as_object().unwrap().clone();
            let out = default_export_document(&doc, &fields, None).unwrap();
            let encoded = photocraft_io::export(&out, "detail.jpg", &settings(&fields).io_options()).unwrap();
            let expected_sampling = if quality <= 50 { [(2, 2), (1, 1), (1, 1)] } else { [(1, 1); 3] };
            assert_eq!(jpeg_sampling_factors(&encoded.bytes), expected_sampling, "{depth:?}, quality {quality}: JPEG sampling");
            let decoded = photocraft_codecs::decode(&encoded.bytes).unwrap().convert(photocraft_codecs::ChannelLayout::Rgb, photocraft_codecs::SampleType::U8);
            assert_eq!(decoded.dimensions(), (32, 16), "{depth:?}, quality {quality}");
            // Lower qualities also lose detail to quantization, independently of chroma sampling.
            if quality == 100 {
                let mut max_error = 0;
                for (i, pixel) in decoded.data().as_chunks::<3>().0.iter().enumerate() {
                    let expected: [u8; 3] = if i % 32 % 2 == 0 { [255, 0, 0] } else { [255, 255, 255] };
                    for (actual, expected) in pixel.iter().zip(expected) {
                        max_error = max_error.max(actual.abs_diff(expected));
                    }
                }
                assert!(max_error <= 8, "{depth:?}: JPEG at quality 100 loses colour detail by {max_error} levels");
            }
            assert_eq!(doc, before, "{depth:?}, quality {quality}: export leaves the layered source unchanged");
        }
    }
}

#[test]
fn jpeg_export_settings_follow_quality_sampling_cutoff() {
    for quality in 1..=100 {
        let fields = json!({"format": "jpg", "quality": quality}).as_object().unwrap().clone();
        let options = settings(&fields).io_options();
        assert_eq!(options.encode.jpeg_quality, quality);
        assert_eq!(options.encode.jpeg_chroma_subsampling, quality <= 50, "quality {quality}");
    }
    // Save As retains the codec's existing sampling default.
    assert!(ExportSettings::default().io_options().encode.jpeg_chroma_subsampling);
}

/// #1353: a scale that changes only the height (the width rounds back to the original)
/// used to be skipped, so the exported file kept the original size while the dialog
/// labelled it as scaled.
#[test]
fn export_document_scales_when_only_the_height_changes() {
    let mut f = Map::new();
    f.insert("format".into(), json!("png"));
    f.insert("scale".into(), json!(50));
    for (src_h, want_h) in [(100u32, 50u32), (200, 100)] {
        let doc = Document::with_background(
            "x",
            photocraft_doc::Size::new(1, src_h),
            photocraft_doc::ColorMode::Rgb,
            photocraft_doc::SampleType::U8,
            photocraft_doc::Color::WHITE,
        );
        let out = default_export_document(&doc, &f, None).unwrap();
        assert_eq!((out.size.width, out.size.height), (1, want_h), "1 × {src_h} at 50%");
        // The preview proxy takes the same path.
        let proxy = default_export_document(&doc, &f, Some(40)).unwrap();
        assert_eq!((proxy.size.width, proxy.size.height), (1, 40), "proxy of 1 × {src_h}");
    }
    // The label and the export agree, and neither side drops below 1 px.
    assert_eq!(scaled_size(1.0, 100.0, 0.5), (1.0, 50.0));
    assert_eq!(scaled_size(10.0, 300.0, 0.01), (1.0, 3.0));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn layered_preview_runs_outside_the_ui_frame() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 16})).unwrap();
    for _ in 0..33 {
        app.run("layer.new.layer", json!({})).unwrap();
    }
    let doc = app.session.active().unwrap().doc.clone();
    assert!(background_preview_needed(&doc));
    let fields = Map::from_iter([("format".into(), json!("png")), ("scale".into(), json!(100))]);
    let ctx = app.ctx().clone();
    let key = egui::Id::unique("layered-preview-test");
    let mut result = None;
    let mut output = ctx.run_ui(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            result = default_poll_or_start_preview(ui, key, "png100", doc.clone(), &fields);
        });
    });
    output.textures_delta.clear();
    assert!(result.is_none(), "the first UI frame must only start the worker");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let mut output = ctx.run_ui(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                result = default_poll_or_start_preview(ui, key, "png100", doc.clone(), &fields);
            });
        });
        output.textures_delta.clear();
        if let Some(preview) = result {
            let preview = preview.unwrap();
            assert_eq!((preview.width, preview.height), (32, 16));
            assert_eq!(preview.rgba.len(), 32 * 16 * 4);
            assert!(preview.estimate.is_some_and(|bytes| bytes > 0));
            break;
        }
        assert!(std::time::Instant::now() < deadline, "background preview did not complete");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let tiff_fields = Map::from_iter([("format".into(), json!("tif")), ("scale".into(), json!(100))]);
    let proxy = default_preview_proxy(&doc, &tiff_fields).unwrap();
    let options = photocraft_io::ExportOptions { tiff_layers: true, xmp: photocraft_io::XmpEmbed::None, ..Default::default() };
    let actual_bytes = photocraft_io::export(&proxy, "estimate.tif", &options).unwrap().bytes.len();
    assert_eq!(estimate_native(&doc, &proxy, &tiff_fields), Some(scaled_estimate(actual_bytes, &doc, &proxy, &tiff_fields)));
}

/// Picking a format in the dialog's list gives it the quality its Export preference holds, JPEG
/// and WebP each their own.
#[test]
fn switching_export_formats_uses_independent_quality_preferences() {
    let mut app = export_app(20, 10);
    app.session.prefs.edit(|p| {
        p.export.jpeg_quality = 43;
        p.export.webp_quality = 72;
        p.export.webp_lossless = false;
    });
    let mut h = harness(app);
    open(h.state_mut()).unwrap();
    h.run_steps(3);
    let size = PixelSize::new(20, 10);
    for (label, jpeg, webp) in [("WebP", None, Some(72)), ("JPG", Some(43), None)] {
        h.get_by_role_and_label(egui::accesskit::Role::ComboBox, "Format").click();
        h.run_steps(3);
        h.get_by_label(label).click();
        h.run_steps(3);
        let s = settings(&settings_from(&dialog_options(&h), size));
        assert_eq!((s.jpeg_quality, s.webp_quality), (jpeg, webp), "{label}");
        assert!(!s.webp_lossless || label == "JPG", "WebP opens lossy when the preference says so");
    }
}

#[test]
fn webp_settings_follow_the_lossless_switch() {
    let mut f = Map::new();
    f.insert("format".into(), json!("webp"));
    f.insert("quality".into(), json!(70));
    let s = settings(&f);
    assert!(!s.webp_lossless, "Export As writes lossy WebP unless asked");
    assert_eq!(s.webp_quality, Some(70));
    assert_eq!(s.jpeg_quality, None);
    f.insert("lossless".into(), json!(true));
    let s = settings(&f);
    assert!(s.webp_lossless);
    assert_eq!(s.webp_quality, None);
    f.insert("format".into(), json!("png"));
    assert!(settings(&f).webp_lossless, "other formats leave the WebP default alone");
}

/// TGA's Resolution (bits per pixel): Auto leaves the choice to the export; 24 and 32 force it, and only
/// for TGA.
#[test]
fn tga_settings_follow_the_bits_per_pixel() {
    use photocraft_io::TgaBits;
    let mut f = Map::new();
    f.insert("format".into(), json!("tga"));
    assert_eq!(settings(&f).tga_bits, None, "no choice made");
    for (v, want) in [("auto", None), ("24", Some(TgaBits::Bits24)), ("32", Some(TgaBits::Bits32)), ("16", None)] {
        f.insert("tgaBits".into(), json!(v));
        assert_eq!(settings(&f).tga_bits, want, "{v}");
    }
    f.insert("format".into(), json!("png"));
    assert_eq!(settings(&f).tga_bits, None, "only TGA has bits per pixel");
}

fn check_profile_only_export(width: u32, height: u32) -> std::time::Duration {
    use photocraft_doc::{Color, ColorMode, SampleType, Size};
    let mut doc = Document::with_background("untagged", Size::new(width, height), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    let mut pixels = vec![0u8; width as usize * height as usize * 4];
    for (i, p) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        p.copy_from_slice(&[(i % 251) as u8, ((i / 251) % 251) as u8, ((i / 63001) % 251) as u8, 255]);
    }
    doc.layers[0].surface_mut().unwrap().write_interleaved(photocraft_geom::Rect::from_xywh(0, 0, width, height), &pixels);
    let before = doc.clone();
    let fields = json!({"format": "png", "profile": "srgb", "transparency": true, "width": width, "height": height}).as_object().unwrap().clone();
    let start = std::time::Instant::now();
    let converted = default_export_document(&doc, &fields, None).unwrap();
    let elapsed = start.elapsed();
    let profile = craft::cms::Profile::parse(converted.icc_profile.as_deref().unwrap()).unwrap();
    assert!(profile.same_bytes(craft::cms::Builtin::Srgb.profile()));
    let source = doc.layers[0].surface().unwrap();
    let output = converted.layers[0].surface().unwrap();
    assert!(source.tile_count() > 0);
    assert_eq!(source.tile_count(), output.tile_count());
    assert_eq!(source.default_pixel(), output.default_pixel());
    for (coord, tile) in source.tiles() {
        assert!(Arc::ptr_eq(tile, output.tile(*coord).unwrap()), "tagging must reuse pixel tiles");
    }
    assert_eq!(doc, before);
    elapsed
}

#[test]
fn untagged_srgb_export_tags_without_rewriting_pixels() {
    check_profile_only_export(8, 8);
}

#[test]
#[ignore = "24 MP profile-preparation measurement"]
fn untagged_srgb_export_24mp_keeps_pixel_tiles() {
    let elapsed = check_profile_only_export(6000, 4000);
    println!("24 MP sRGB profile preparation (optimized test build): {elapsed:?}; all pixel tiles shared");
}

#[test]
fn untagged_jpeg_export_embeds_the_requested_srgb_profile() {
    use photocraft_doc::{Color, ColorMode, SampleType, Size};
    for (mode, depth) in [
        (ColorMode::Rgb, SampleType::U8),
        (ColorMode::Rgb, SampleType::U16),
        (ColorMode::Rgb, SampleType::F32),
        (ColorMode::Grayscale, SampleType::U8),
        (ColorMode::Cmyk, SampleType::U8),
    ] {
        let doc = Document::with_background("untagged", Size::new(8, 8), mode, depth, Color::WHITE);
        assert!(doc.icc_profile.is_none());
        let before = doc.clone();
        let mut fields =
            json!({"format": "jpg", "profile": "srgb", "embedProfile": true, "metadata": "none", "width": 8, "height": 8}).as_object().unwrap().clone();
        let converted = default_export_document(&doc, &fields, None).unwrap();
        let bytes = photocraft_io::export(&converted, "out.jpg", &settings(&fields).io_options()).unwrap().bytes;
        let reloaded = photocraft_io::import("out.jpg", &bytes).unwrap().document;
        let profile = craft::cms::Profile::parse(reloaded.icc_profile.as_deref().expect("explicit sRGB export must embed its profile")).unwrap();
        assert!(profile.same_colors(craft::cms::Builtin::Srgb.profile()), "{depth:?}");
        fields.insert("embedProfile".into(), json!(false));
        let bytes = photocraft_io::export(&converted, "out.jpg", &settings(&fields).io_options()).unwrap().bytes;
        assert!(photocraft_io::import("out.jpg", &bytes).unwrap().document.icc_profile.is_none(), "embedding remains optional");
        fields.insert("profile".into(), json!("document"));
        fields.insert("embedProfile".into(), json!(true));
        let unchanged = default_export_document(&doc, &fields, None).unwrap();
        assert!(unchanged.icc_profile.is_none(), "Document Profile preserves an untagged source");
        assert_eq!(doc, before, "export must not tag or convert the source document");
    }
}

#[test]
fn preview_cache_tracks_working_profiles_but_prefers_embedded_profiles() {
    use craft::cms::Builtin;
    use photocraft_doc::{Color, SampleType, Size};
    for embedded in [false, true] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.services.export = Some(Box::new(|_, _, _| Ok((Vec::new(), Vec::new()))));
        app.session.execute("edit.colorSettings", json!({"workingRgb": "display-p3", "policyRgb": "off"})).unwrap();
        let mut doc = Document::with_background("colour", Size::new(8, 8), ColorMode::Rgb, SampleType::U8, Color::rgba(0.35, 0.65, 0.45, 1.0));
        if embedded {
            doc.icc_profile = Some(Builtin::DisplayP3.profile().to_bytes());
        }
        app.session.open_document(doc, None);
        let revision = app.session.active().unwrap().revision;
        let mut h = harness(app);
        let id = open(h.state_mut()).unwrap();
        h.run_steps(2);
        let ctx = h.ctx.clone();
        h.state_mut().framework.dialogs.set_json_field(&ctx, id, "profile", serde_json::to_value(ExportProfile::Srgb).unwrap()).unwrap();
        settle_preview(&mut h);
        let texture =
            |h: &AppHarness| h.state().export_open.as_ref().and_then(|open| open.texture.as_ref().map(egui::TextureHandle::id)).expect("a preview was made");
        let before = texture(&h);
        let options = dialog_options(&h);
        h.state_mut().session.execute("edit.colorSettings", json!({"workingRgb": "adobe-rgb-compat"})).unwrap();
        assert_eq!(h.state().session.active().unwrap().revision, revision);
        settle_preview(&mut h);
        assert_eq!(dialog_options(&h), options, "the settings did not change");
        assert_eq!(before != texture(&h), !embedded, "embedded: {embedded}");
    }
}

/// A tile that fails to read and recovers alters the pixels without a new revision or other settings: the preview
/// is made again, so it does not keep the zeros it read during the error (`crate::scratch_reads`).
#[test]
fn the_preview_is_made_again_after_a_scratch_read_error_transition() {
    let app = export_app(20, 10);
    let revision = app.session.active().unwrap().revision;
    let mut h = harness(app);
    open(h.state_mut()).unwrap();
    settle_preview(&mut h);
    let texture =
        |h: &AppHarness| h.state().export_open.as_ref().and_then(|open| open.texture.as_ref().map(egui::TextureHandle::id)).expect("a preview was made");
    let before = texture(&h);
    let options = dialog_options(&h);
    h.run_steps(3);
    settle_preview(&mut h);
    assert_eq!(texture(&h), before, "nothing changed: the same preview");
    crate::scratch_reads::tests::simulate_read_error_transition();
    settle_preview(&mut h);
    assert_eq!(h.state().session.active().unwrap().revision, revision);
    assert_eq!(dialog_options(&h), options, "the settings did not change");
    assert_ne!(texture(&h), before, "the preview is made again");
}

/// The dialog's requests are taken once: a second take in the same frame (a frame can run two
/// passes) starts no second preview and files no second save request.
#[test]
fn a_second_take_in_a_frame_answers_nothing_twice() {
    use craft::host::ScriptedFiles;
    let files = std::sync::Arc::new(ScriptedFiles::held());
    let app = export_app_over(20, 10, Some(files.clone()));
    let mut h = harness(app);
    open(h.state_mut()).unwrap();
    settle_preview(&mut h);
    let ctx = h.ctx.clone();
    let texture = h.state().export_open.as_ref().and_then(|open| open.texture.as_ref().map(egui::TextureHandle::id));
    h.get_by_label("Export…").click();
    h.run_steps(2);
    assert_eq!(files.requests().len(), 1, "Export files one save request");
    take(h.state_mut(), &ctx);
    take(h.state_mut(), &ctx);
    assert_eq!(files.requests().len(), 1, "a second take in the frame asks for nothing more");
    let open = h.state().export_open.as_ref().expect("the dialog is still open");
    assert!(open.work.is_none(), "no preview is started again");
    assert_eq!(open.texture.as_ref().map(egui::TextureHandle::id), texture);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn preview_workers_keep_the_captured_source_profile() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("edit.colorSettings", json!({"workingRgb": "display-p3", "policyRgb": "off"})).unwrap();
    let doc = Document::with_background(
        "colour",
        photocraft_doc::Size::new(8, 8),
        ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::rgba(0.35, 0.65, 0.45, 1.0),
    );
    app.session.open_document(doc, None);
    let doc = app.session.active().unwrap().doc.clone();
    let profile = effective_source_profile(&app, &doc);
    let fields = json!({"format": "png", "profile": "srgb", "transparency": true}).as_object().unwrap().clone();
    let expected = preview_sync(&app, &doc, &fields, &profile).unwrap();
    let expected_size = super::exact_estimate(&doc, &fields, &profile).unwrap();
    let ctx = app.ctx().clone();
    let key = egui::Id::unique("captured-profile-worker");
    let mut preview = None;
    let mut size = None;
    let mut poll = || {
        let mut output = ctx.run_ui(Default::default(), |ui| {
            if preview.is_none() {
                preview = super::poll_or_start_preview(ui.ctx(), key, "p3", doc.clone(), &fields, profile.clone());
            }
            if size.is_none() {
                size = poll_or_start_exact_estimate(ui.ctx(), key, "p3", doc.clone(), &fields, profile.clone());
            }
        });
        output.textures_delta.clear();
        preview.is_some() && size.is_some()
    };
    poll();
    app.session.execute("edit.colorSettings", json!({"workingRgb": "srgb"})).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !poll() {
        assert!(std::time::Instant::now() < deadline, "profile-aware preview workers must finish");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(preview.unwrap().unwrap().rgba, expected.rgba);
    assert_eq!(size.unwrap(), Some(expected_size));
}

#[test]
fn replay_converts_untagged_pixels_from_the_original_working_profile() {
    use craft::cms::{Builtin, Intent};
    use photocraft_doc::{Color, ColorMode, SampleType, Size};
    for working in [Builtin::DisplayP3, Builtin::AdobeRgbCompat] {
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.session.execute("edit.colorSettings", json!({"workingRgb": working.id(), "policyRgb": "off"})).unwrap();
            let doc = Document::with_background("untagged", Size::new(8, 8), ColorMode::Rgb, depth, Color::rgba(0.35, 0.65, 0.45, 1.0));
            app.session.open_document(doc, None);
            let source = app.session.active().unwrap().doc.clone();
            assert!(source.icc_profile.is_none());
            let mut expected = (*source).clone();
            expected.icc_profile = Some(working.profile().to_bytes());
            photocraft_engine::color_cmds::convert_document(&mut expected, Builtin::Srgb.profile(), Intent::Perceptual, true).unwrap();
            let original_pixel = source.layers[0].surface().unwrap().pixel(0, 0);
            let expected_pixel = expected.layers[0].surface().unwrap().pixel(0, 0);
            assert_ne!(original_pixel, expected_pixel, "the control must require a pixel conversion");
            let captured = Arc::new(std::sync::Mutex::new(None));
            let output = captured.clone();
            app.services.export = Some(Box::new(move |doc, _, _| {
                *output.lock().unwrap() = Some(doc.clone());
                Ok((Vec::new(), Vec::new()))
            }));
            app.services.write = Some(Box::new(|_, _| Ok(())));
            replay(&mut app, &json!({"path": "out.png", "format": "png", "profile": "srgb", "transparency": true})).unwrap();
            let actual = captured.lock().unwrap().take().unwrap();
            assert_eq!(actual.layers[0].surface().unwrap().pixel(0, 0), expected_pixel, "{working:?} {depth:?}");
            let profile = craft::cms::Profile::parse(actual.icc_profile.as_deref().unwrap()).unwrap();
            assert!(profile.same_bytes(Builtin::Srgb.profile()));
            assert_eq!(app.session.active().unwrap().doc, source);
        }
    }
}

#[test]
fn profile_and_metadata_follow_the_existing_exporter() {
    use craft::cms::Builtin;

    let mut f = Map::new();
    f.insert("format".into(), json!("jpg"));
    assert!(settings(&f).embed_metadata, "a missing metadata choice keeps EXIF and resolution");
    assert!(settings(&f).embed_icc);
    f.insert("metadata".into(), json!("none"));
    f.insert("embedProfile".into(), json!(false));
    let none = settings(&f);
    assert!(!none.xmp_all && !none.embed_metadata && !none.embed_icc);
    f.insert("metadata".into(), json!("exif"));
    let exif = settings(&f);
    assert!(!exif.xmp_all && exif.embed_metadata);
    f.insert("metadata".into(), json!("all"));
    f.insert("embedProfile".into(), json!(true));
    let all = settings(&f);
    assert!(all.xmp_all && all.embed_metadata && all.embed_icc);

    let mut doc = Document::with_background(
        "x",
        photocraft_doc::Size::new(8, 8),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::WHITE,
    );
    doc.icc_profile = Some(Builtin::DisplayP3.profile().to_bytes());
    doc.metadata.xmp = Some("<x:xmpmeta>secret</x:xmpmeta>".into());
    let before = doc.clone();
    f.insert("profile".into(), json!("srgb"));
    f.insert("width".into(), json!(8));
    f.insert("height".into(), json!(8));
    f.insert("metadata".into(), json!("none"));
    f.insert("embedProfile".into(), json!(false));
    let converted = default_export_document(&doc, &f, None).unwrap();
    let parsed = craft::cms::Profile::parse(converted.icc_profile.as_deref().unwrap()).unwrap();
    assert!(parsed.same_colors(Builtin::Srgb.profile()), "Convert to sRGB replaces the document profile");
    let stripped = photocraft_io::export(&converted, "out.jpg", &settings(&f).io_options()).unwrap().bytes;
    assert!(!stripped.windows(b"ICC_PROFILE".len()).any(|w| w == b"ICC_PROFILE"));
    assert!(!stripped.windows(b"secret".len()).any(|w| w == b"secret"));
    f.insert("metadata".into(), json!("all"));
    f.insert("embedProfile".into(), json!(true));
    let kept = photocraft_io::export(&converted, "out.jpg", &settings(&f).io_options()).unwrap().bytes;
    assert!(kept.windows(b"ICC_PROFILE".len()).any(|w| w == b"ICC_PROFILE"));
    assert!(kept.windows(b"secret".len()).any(|w| w == b"secret"));
    assert_eq!(doc, before);
}

/// A panorama's preview is the exported picture alone: the texture Export As shows has the export's
/// proportions, and an opaque image previews opaque. A preview padded to a square would read as
/// transparent bands above and below a wide image, as if the exported file had them.
#[test]
fn a_panorama_previews_at_its_own_proportions_with_no_transparent_bands() {
    let mut h = harness(export_app(2172, 724));
    super::open(h.state_mut()).unwrap();
    settle_preview(&mut h);
    let [w, h_px] = h.state().export_open.as_ref().expect("Export As is open").texture.as_ref().expect("the preview is shown").size();
    assert!(w > h_px, "the preview is wider than tall: {w} × {h_px}");
    let ratio = w as f64 / h_px as f64;
    assert!((ratio - 3.0).abs() < 0.02, "the preview keeps 2172 × 724's proportions: {w} × {h_px}");

    let doc = Document::with_background(
        "panorama",
        photocraft_doc::Size::new(2172, 724),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_doc::Color::WHITE,
    );
    let f = Map::from_iter([("format".into(), json!("jpg")), ("scale".into(), json!(100))]);
    let pixels = super::preview_pixels(&default_preview_proxy(&doc, &f).unwrap(), None);
    assert_eq!(pixels.rgba.len(), pixels.width * pixels.height * 4);
    assert!(pixels.rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255), "every preview pixel of an opaque image is opaque");
}

#[test]
fn psd_export_keeps_editable_layers_despite_flat_image_settings() {
    use photocraft_doc::text::{CharStyle, TextRun};
    use photocraft_doc::{Color, ColorMode, Layer, LayerContent, SampleType, Size, TextLayer};

    let mut doc = Document::with_background("page", Size::new(160, 120), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    let mut text = TextLayer {
        text: "AB".into(),
        runs: vec![
            TextRun { len: 1, style: CharStyle { size_pt: 24.0, ..Default::default() } },
            TextRun { len: 1, style: CharStyle { size_pt: 18.0, ..Default::default() } },
        ],
        ..Default::default()
    };
    text.sync_summary();
    photocraft_text::TextEngine::new().render_layer(&mut text, doc.resolution_dpi, doc.pixel_format());
    doc.layers.push(Layer::new("translation", LayerContent::Text(text)));
    doc.metadata.text.push(("application-data".into(), "private page data".into()));
    let before = doc.clone();
    let mut options = ExportOptions::default();
    options.format = "psd".into();
    let mut fields = settings_from(&options, PixelSize::new(160, 120));
    fields.insert("transparency".into(), json!(false));
    fields.insert("metadata".into(), json!("none"));
    assert!(dialog_formats().iter().any(|format| format.id == "psd"));
    assert!(FORMATS.iter().any(|(ext, _)| *ext == "psd"));
    assert_eq!(fields["scale"].as_f64(), Some(100.0), "PSD starts at the original page size");
    let output = default_export_document(&doc, &fields, None).unwrap();
    assert_eq!(output.layers, doc.layers, "PSD must not flatten hidden or editable layers");
    assert!(output.metadata.text.is_empty(), "Metadata: None excludes internal page data");
    let exported = photocraft_io::export(&output, "page.psd", &Default::default()).unwrap();
    assert!(exported.warnings.is_empty(), "{:?}", exported.warnings);
    let back = photocraft_io::import("page.psd", &exported.bytes).unwrap().document;
    assert_eq!(back.layers.len(), doc.layers.len());
    let LayerContent::Text(text) = &back.layers[1].content else { panic!("editable type layer") };
    assert_eq!(text.text, "AB");
    assert_eq!(text.char_runs().iter().map(|run| run.style.size_pt).collect::<Vec<_>>(), vec![24.0, 18.0]);
    assert_eq!(doc, before, "export must not mutate the current page or its metadata");
    fields.insert("metadata".into(), json!("all"));
    assert_eq!(default_export_document(&doc, &fields, None).unwrap().metadata.text, doc.metadata.text);
}
