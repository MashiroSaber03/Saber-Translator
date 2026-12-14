//! Scorecard performance scenarios (#221): the measurable rows of the targets in #209, #210 and
//! #211, each timed through the command path the UI, CLI and MCP share (`Session::execute`) plus
//! the canvas refresh the app does after it (the app's own `GpuCanvas`, on a device created the
//! way the app creates it; the CPU compositor without an adapter).
//!
//! ```sh
//! cargo run --release -p photocraft-ui-egui --example perf_scenarios -- [--quick] [--json out.json] [--only text] [--group layered] [--reps N] [--cpu] [--no-composite-reuse]
//! ```
//!
//! `cargo xtask perf` runs this and maps the rows to scenario ids in `perf/budgets.toml`, so
//! keep row names stable. `--quick` uses small synthetic documents (seconds, for smoke runs);
//! its numbers are only comparable with other `--quick` runs. Every row records p50 / p95 / max
//! over its samples, the peak resident memory measured in-process while it ran, and the GPU
//! bytes the canvas holds for the document (texture + compositor) when there is a GPU.
//!
//! A row whose samples time a command and then the canvas refresh after it also records each
//! part on its own (`cmd_samples_ms`, `refresh_samples_ms`; `samples_ms` stays their sum) and
//! what the refreshes did (`refresh_kinds`: `Refresh::kind` counts, also "rect" / "full" without
//! an adapter; `fallbacks`: `CpuReason::kind` of any refresh the wgpu compositor didn't draw).

use photocraft_engine::brush_cmds::LiveStrokeExt;
use photocraft_engine::color_cmds::ColorExt;
use std::time::Instant;

use eframe::egui_wgpu::RenderState;
use photocraft_algo::liquify::{LiquifyField, LiquifyStroke, LiquifyTool, ProxyImage, auto_cell};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_engine::Session;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use photocraft_testkit::perf::{RssSampler, Summary, report, row, write_report};
use photocraft_ui_egui::gpu_canvas::GpuCanvas;
use serde_json::{Value, json};

type Res<T> = Result<T, String>;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn exec(s: &mut Session, id: &str, p: Value) -> Res<Value> {
    s.execute(id, p).map_err(|e| format!("{id}: {e}"))
}

fn active_layer(s: &Session) -> Res<u64> {
    s.active().and_then(|d| d.active_layer).map(|l| l.0).ok_or_else(|| "no active layer".to_string())
}

/// A photo-like RGB image (gradients, soft blobs, fine noise) with a high-contrast disc as the
/// subject, encoded as JPEG so it opens like a real photo.
fn photo_jpeg(w: u32, h: u32) -> Res<Vec<u8>> {
    use rayon::prelude::*;
    let mut px = vec![0u8; w as usize * h as usize * 3];
    let (cx, cy, r) = (w as f32 * 0.55, h as f32 * 0.5, w.min(h) as f32 / 3.0);
    px.par_chunks_mut(w as usize * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w as usize {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let n = ((x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663)) % 997) as f32 / 997.0 - 0.5;
            let blob = (-(((fx - 0.4) * 3.0).powi(2) + ((fy - 0.55) * 4.0).powi(2))).exp();
            let inside = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() < r;
            let (r0, g0, b0) = if inside { (0.85, 0.3 + 0.2 * (fx * 40.0).sin(), 0.15) } else { (0.35, 0.45, 0.55) };
            let rgb = [r0 + 0.1 * blob + n * 0.08, g0 + 0.1 * blob + n * 0.08, b0 + 0.2 * fy + n * 0.08];
            for (c, v) in rgb.into_iter().enumerate() {
                row[x * 3 + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    });
    let img =
        photocraft_codecs::Image::from_raw(w, h, photocraft_codecs::ChannelLayout::Rgb, photocraft_codecs::SampleType::U8, px).map_err(|e| e.to_string())?;
    photocraft_codecs::encode(&img, photocraft_codecs::Format::Jpeg, &Default::default()).map_err(|e| e.to_string())
}

fn open_photo(w: u32, h: u32) -> Res<Session> {
    let jpeg = photo_jpeg(w, h)?;
    let doc = photocraft_io::import("photo.jpg", &jpeg).map_err(|e| e.to_string())?.document;
    let mut s = Session::new();
    s.open_document(doc, Some("photo.jpg".into()));
    Ok(s)
}

/// How far an edit's composite change reaches beyond its damage (layer effects); mirrors
/// `canvas::effect_reach`.
fn reach(layers: &[photocraft_doc::Layer]) -> i32 {
    layers
        .iter()
        .map(|l| {
            let own = if photocraft_compose::effects::has_effects(l) { photocraft_compose::effects::margin(l) } else { 0 };
            let kids = match &l.content {
                photocraft_doc::LayerContent::Group(g) => reach(&g.children),
                _ => 0,
            };
            own + kids
        })
        .max()
        .unwrap_or(0)
}

struct Bench {
    gpu: Option<(GpuCanvas, RenderState)>,
    sampler: RssSampler,
    reps: usize,
    only: Option<String>,
    rows: Vec<Value>,
    /// Rows that couldn't run: (name, error).
    errors: Vec<(String, String)>,
    /// The row being timed, so a panic inside it is reported against that row.
    current: Option<String>,
    /// Pixels the last `refresh` redrew (`Refresh.px`; the rect's area on the CPU).
    last_px: std::cell::Cell<u64>,
    /// Refreshed pixels per sample, for rows that report them (#9329); `record` prints the p50.
    px: std::cell::RefCell<Vec<u64>>,
    /// What the last `refresh` did: `Refresh::kind` and the `CpuReason::kind` of its fallback.
    last_kind: std::cell::Cell<(&'static str, Option<&'static str>)>,
    /// The current sample's command / refresh split, set by `after_cmd` or `drag_frame`.
    split: std::cell::Cell<Option<Split>>,
    /// The (document id, revision) the canvas shows, as the app's canvas cache keeps it; `None`
    /// when unknown (nothing refreshed yet, or a drag frame showed a document not in the session).
    shown: std::cell::Cell<Option<(u64, u64)>>,
    /// Revisions before the last edit that the last `refresh` also had to show (0 in the app's
    /// one-edit-per-frame case; 1 when the canvas didn't show this document at all): setup work
    /// that no untimed refresh caught up on.
    last_missed: std::cell::Cell<u64>,
}

/// One sample's command time and the canvas refresh after it.
#[derive(Clone, Copy, Debug)]
struct Split {
    cmd_ms: f64,
    refresh_ms: f64,
    kind: &'static str,
    fallback: Option<&'static str>,
    /// See `Bench::last_missed`.
    missed: u64,
}

/// The p50 of `v` as the row's `p50_ms` takes it.
fn median(v: &[f64]) -> f64 {
    Summary::of(v).map_or(f64::NAN, |s| s.p50)
}

/// A GPU refresh's kind and fallback; `refresh_with` reports nothing to draw as `"rect"` (like
/// the CPU-compositor rect upload), which the bench calls `"none"` as its CPU path does.
fn gpu_kind(r: &photocraft_ui_egui::gpu_canvas::Refresh) -> (&'static str, Option<&'static str>) {
    let fallback = r.fallback.as_ref().map(|f| f.kind());
    (if r.kind == "rect" && r.px == 0 && fallback.is_none() { "none" } else { r.kind }, fallback)
}

/// The layer a command's result names (`{"layer": id}`), else the active layer it left.
fn added(s: &Session, result: &Value) -> Res<u64> {
    result.get("layer").and_then(Value::as_u64).map_or_else(|| active_layer(s), Ok)
}

impl Bench {
    fn wanted(&self, name: &str) -> bool {
        self.only.as_ref().is_none_or(|o| name.contains(o.as_str()))
    }

    /// Re-composite only `r` of the active document: the caller knows the canvas already shows
    /// the rest of the current revision (a stroke's live preview, say).
    fn refresh_rect(&self, s: &Session, r: photocraft_geom::Rect) -> Res<f64> {
        let st = s.active().ok_or("no document")?;
        let doc = &st.doc;
        let r = r.intersect(&doc.bounds());
        let t = Instant::now();
        if !r.is_empty() {
            match &self.gpu {
                Some((g, rs)) => {
                    g.refresh(doc.id.0, doc, Some(r), None);
                    let _ = rs.device.poll(eframe::wgpu::PollType::Wait { submission_index: None, timeout: None });
                }
                None => {
                    std::hint::black_box(photocraft_compose::render(doc, r));
                }
            }
        }
        self.shown.set(Some((doc.id.0, st.revision)));
        Ok(ms(t))
    }

    /// The canvas refresh after an edit (`canvas::ensure_gpu`), with the damage the app's
    /// `damage_since` gives it: nothing when the canvas shows this revision, the last edit's rect
    /// grown by the effect reach when it showed the one before (and the session reports a rect),
    /// else everything (`full`, or several edits since the last refresh); waits for the GPU.
    fn refresh(&self, s: &Session, full: bool) -> Res<f64> {
        let st = s.active().ok_or("no document")?;
        let doc = &st.doc;
        // The revision of this document the canvas showed; `None` when it showed nothing or
        // another document (a new one, a drag frame's, the previous group's).
        let showed = self.shown.replace(Some((doc.id.0, st.revision))).filter(|&(id, _)| id == doc.id.0).map(|(_, rev)| rev);
        let seen = showed.filter(|_| !full);
        // Redrawing everything only because the canvas didn't show this document also draws
        // its setup: count that as missed unless the row asked for a full refresh.
        self.last_missed.set(match showed {
            _ if full => 0,
            Some(rev) => st.revision.saturating_sub(rev).saturating_sub(1),
            None => 1,
        });
        let damage = match seen {
            Some(rev) if rev == st.revision => Some(Rect::EMPTY),
            Some(rev) if rev.checked_add(1) == Some(st.revision) => st.last_damage.map(|r| r.inflate(reach(&doc.layers)).intersect(&doc.bounds())),
            _ => None,
        };
        let t = Instant::now();
        match &self.gpu {
            Some((g, rs)) => {
                let r = g.refresh(doc.id.0, doc, damage, None);
                self.last_px.set(r.px);
                self.last_kind.set(gpu_kind(&r));
                let _ = rs.device.poll(eframe::wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
            None => {
                let r = damage.unwrap_or(doc.bounds()).intersect(&doc.bounds());
                self.last_px.set(if r.is_empty() { 0 } else { r.size().area() });
                // The kinds `GpuCanvas::refresh` gives the CPU compositor's rect and full draws.
                let kind = if r.is_empty() {
                    "none"
                } else if damage.is_some() {
                    "rect"
                } else {
                    "full"
                };
                self.last_kind.set((kind, None));
                if !r.is_empty() {
                    std::hint::black_box(photocraft_compose::render(doc, r));
                }
            }
        }
        Ok(ms(t))
    }

    /// The time of a command `t` started timing plus the canvas refresh after it (`full`: the
    /// whole document), with the split kept for this sample's `cmd_samples_ms` /
    /// `refresh_samples_ms`.
    fn after_cmd(&self, s: &Session, t: Instant, full: bool) -> Res<f64> {
        let cmd_ms = ms(t);
        let refresh_ms = self.refresh(s, full)?;
        let (kind, fallback) = self.last_kind.get();
        self.split.set(Some(Split { cmd_ms, refresh_ms, kind, fallback, missed: self.last_missed.get() }));
        Ok(cmd_ms + refresh_ms)
    }

    /// Frame `i` of a Move tool drag of `layer` (#128): the canvas shows the document with the
    /// layer at the pointer (`layer_multi_cmds::moved`) and recomposites where it was in the
    /// previous frame and where it is now (`move_ui::damage`).
    fn drag_frame(&self, s: &Session, layer: u64, i: usize) -> Res<f64> {
        let doc = s.active().ok_or("no document")?.doc.clone();
        let id = photocraft_doc::LayerId(layer);
        let all = photocraft_geom::Rect::new(i32::MIN / 2, i32::MIN / 2, i32::MAX / 2, i32::MAX / 2);
        let was = doc.layer(id).and_then(|l| photocraft_compose::change_bounds(l, all)).ok_or("no bounds")?;
        // Frame i shows offset (d, d / 2); the canvas showed the previous frame's.
        let (d, prev) = (3 * i as i32 + 1, if i == 0 { 0 } else { 3 * i as i32 - 2 });
        let t = Instant::now();
        let shown = photocraft_engine::layer_multi_cmds::moved(&doc, &[id], d, d / 2).map_err(|e| e.to_string())?;
        let damage = was.translate(prev, prev / 2).union(&was.translate(d, d / 2)).inflate(1).intersect(&doc.bounds());
        let cmd_ms = ms(t);
        let t = Instant::now();
        // The canvas now shows a document the session doesn't hold: the next refresh redraws all.
        self.shown.set(None);
        let kind = match &self.gpu {
            Some((g, rs)) => {
                let r = g.refresh(doc.id.0, &shown, Some(damage), None);
                let _ = rs.device.poll(eframe::wgpu::PollType::Wait { submission_index: None, timeout: None });
                gpu_kind(&r)
            }
            None => {
                std::hint::black_box(photocraft_compose::render(&shown, damage));
                (if damage.is_empty() { "none" } else { "rect" }, None)
            }
        };
        let refresh_ms = ms(t);
        self.split.set(Some(Split { cmd_ms, refresh_ms, kind: kind.0, fallback: kind.1, missed: 0 }));
        Ok(cmd_ms + refresh_ms)
    }

    /// Frees the canvas's textures and compositor pages of documents not in `live`, as the app
    /// does when a document closes (`GpuCanvas::retain`).
    fn retain(&self, live: &[u64]) {
        if let Some((g, _)) = &self.gpu {
            g.retain(live);
        }
        if self.shown.get().is_some_and(|(id, _)| !live.contains(&id)) {
            self.shown.set(None);
        }
    }

    fn gpu_bytes(&self, s: &Session) -> Option<u64> {
        let (g, _) = self.gpu.as_ref()?;
        let tex = s.active().and_then(|d| g.texture_info(d.doc.id.0)).map_or(0, |(_, b)| b);
        let (resident, fx) = g.compositor_bytes().unwrap_or((0, 0));
        Some(tex + resident + fx as u64)
    }

    /// Times `f` `reps` times after one untimed warm-up run; `f` returns its own time in ms.
    fn time(&mut self, name: &str, s: &mut Session, reps: usize, warm: bool, mut f: impl FnMut(&Self, &mut Session, usize) -> Res<f64>) {
        if !self.wanted(name) {
            return;
        }
        self.current = Some(name.to_string());
        self.sampler.reset();
        self.px.borrow_mut().clear();
        let mut samples = Vec::new();
        let mut splits = Vec::new();
        let mut run = || -> Res<()> {
            if warm {
                f(self, s, 0)?;
                // `refresh px` describes only the timed runs.
                self.px.borrow_mut().clear();
            }
            for i in 0..reps.max(1) {
                self.split.set(None);
                samples.push(f(self, s, i + 1)?);
                splits.push(self.split.take());
            }
            Ok(())
        };
        let result = run();
        let splits: Option<Vec<Split>> = splits.into_iter().collect();
        self.record(name, s, &samples, splits.as_deref().unwrap_or_default(), result);
    }

    /// Reports a row. `splits` (one per sample, or none) adds the command / refresh split.
    fn record(&mut self, name: &str, s: &Session, samples: &[f64], splits: &[Split], result: Res<()>) {
        self.record_with_gpu_bytes(name, samples, splits, result, self.gpu_bytes(s));
    }

    fn record_with_gpu_bytes(&mut self, name: &str, samples: &[f64], splits: &[Split], result: Res<()>, gpu_bytes: Option<u64>) {
        match result {
            Ok(()) => {
                let mut r = row(name, samples, self.sampler.peak(), gpu_bytes);
                let mut split = String::new();
                if !splits.is_empty() && splits.len() == samples.len() {
                    let cmd: Vec<f64> = splits.iter().map(|x| x.cmd_ms).collect();
                    let refresh: Vec<f64> = splits.iter().map(|x| x.refresh_ms).collect();
                    let mut kinds = std::collections::BTreeMap::<&str, usize>::new();
                    let mut fallbacks = std::collections::BTreeSet::<&str>::new();
                    for x in splits {
                        *kinds.entry(x.kind).or_default() += 1;
                        fallbacks.extend(x.fallback);
                    }
                    split = format!("  cmd {:.2} + refresh {:.2} ms {kinds:?}", median(&cmd), median(&refresh));
                    // A timed refresh that also drew earlier, untimed edits overstates this row.
                    let missed = splits.iter().filter(|x| x.missed > 0).count();
                    if missed > 0 {
                        eprintln!("{name}: {missed} of {} timed refreshes also redrew setup edits no untimed refresh showed", splits.len());
                    }
                    if let Some(o) = r.as_object_mut() {
                        o.insert("cmd_samples_ms".into(), json!(cmd));
                        o.insert("refresh_samples_ms".into(), json!(refresh));
                        o.insert("refresh_kinds".into(), json!(kinds));
                        o.insert("fallbacks".into(), json!(fallbacks));
                    }
                }
                println!(
                    "{name:<52} p50 {:>9.2} ms  p95 {:>9.2} ms  max {:>9.2} ms  (n {}, peak RSS {} MB){split}",
                    r["p50_ms"].as_f64().unwrap_or(f64::NAN),
                    r["p95_ms"].as_f64().unwrap_or(f64::NAN),
                    r["max_ms"].as_f64().unwrap_or(f64::NAN),
                    samples.len(),
                    r["peak_rss_bytes"].as_u64().unwrap_or(0) >> 20,
                );
                let mut px = std::mem::take(&mut *self.px.borrow_mut());
                if !px.is_empty() {
                    px.sort_unstable();
                    println!("{name:<52} refresh px {}", px[px.len() / 2]);
                }
                self.rows.push(r);
            }
            Err(e) => {
                println!("{name:<52} ERROR {e}");
                self.errors.push((name.to_string(), e));
            }
        }
    }
}

/// A headless GPU canvas on a device created like the app's.
fn canvas() -> Option<(GpuCanvas, RenderState)> {
    let setup = photocraft_ui_egui::gpu_canvas::wgpu_setup();
    let rs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| egui_kittest::wgpu::create_render_state(setup, Default::default()))).ok()?;
    eprintln!("adapter: {}", rs.adapter.get_info().name);
    Some((GpuCanvas::new(&rs), rs))
}

/// Sizes per mode.
struct Sizes {
    /// The layered document of #209 (20 MP).
    layered: (u32, u32),
    /// A layer of 12 MP to duplicate and paste.
    big_layer: (u32, u32),
    /// Layers in the "150-layer document".
    many_layers: usize,
    /// The full-canvas layers document (L3): size and layer count.
    full_layers: (u32, u32, usize),
    /// The 16-bit document (15000 × 10000).
    huge16: (u32, u32),
    /// The 32-bit document with 20 layers.
    float32: (u32, u32),
    /// 10 MP for Content-Aware Fill and Spot Healing.
    ten_mp: (u32, u32),
    /// 24 MP for the selection algorithms and Content-Aware Scale.
    big_photo: (u32, u32),
    /// A4 at 300 ppi.
    a4: (u32, u32),
    /// A new 10 × 5 m document at 200 ppi (3.1 GP, #4017).
    huge_new: (u32, u32),
    /// A huge document with one painted layer, refreshed zoomed out (#1015, #9330). The row name
    /// leaves out the size because `--quick` uses a smaller one.
    huge_doc: (u32, u32),
    /// The new document whose compositor builds in the background.
    first_document: (u32, u32),
    /// The 36 MP photo whose layer the #9332 rows move and paste.
    photo_36mp: (u32, u32),
}

/// The most `--reps` a run takes: each sample is kept, and a mistyped count must not allocate for them all.
const MAX_REPS: usize = 10_000;

const FULL: Sizes = Sizes {
    layered: (5472, 3648),
    big_layer: (4243, 2828),
    many_layers: 150,
    full_layers: (3000, 2000, 150),
    huge16: (15000, 10000),
    float32: (4000, 3000),
    ten_mp: (3872, 2592),
    big_photo: (6000, 4000),
    a4: (2480, 3508),
    huge_new: (78_740, 39_370),
    huge_doc: (30_000, 30_000),
    first_document: (1920, 1080),
    photo_36mp: (7360, 4912),
};

const QUICK: Sizes = Sizes {
    layered: (1600, 1066),
    big_layer: (1200, 800),
    many_layers: 40,
    full_layers: (800, 600, 20),
    huge16: (2400, 1600),
    float32: (1200, 900),
    ten_mp: (1200, 800),
    big_photo: (1600, 1066),
    a4: (1240, 1754),
    huge_new: (20_000, 10_000),
    huge_doc: (8_000, 8_000),
    first_document: (640, 480),
    photo_36mp: (1600, 1068),
};

/// The layered document of #209: a background, six pixel layers with a drop shadow and a stroke,
/// four type layers with a drop shadow, and a Levels adjustment on top. Returns the session and
/// the id of the styled layer the edits target.
fn layered_doc(w: u32, h: u32) -> Res<(Session, u64)> {
    let mut s = Session::new();
    exec(&mut s, "file.new", json!({"width": w, "height": h, "background": "white"}))?;
    let mut target = 0;
    for i in 0..6u32 {
        exec(&mut s, "layer.new.layer", json!({"name": format!("panel {i}")}))?;
        let (x, y) = ((i % 3) * w / 3 + w / 24, (i / 3) * h / 2 + h / 16);
        exec(&mut s, "select.rect", json!({"x": x, "y": y, "width": w / 4, "height": h / 3, "ellipse": i % 2 == 1}))?;
        exec(&mut s, "edit.fill", json!({"color": format!("#{:02x}6040", 40 + i * 30)}))?;
        exec(&mut s, "select.deselect", json!({}))?;
        exec(&mut s, "layer.layerStyle.dropShadow", json!({"distance": 12, "size": 16}))?;
        exec(&mut s, "layer.layerStyle.stroke", json!({"size": 3, "color": "#202020", "add": true}))?;
        if i == 1 {
            target = active_layer(&s)?;
        }
    }
    for i in 0..4u32 {
        exec(&mut s, "type.create", json!({"x": w / 10 + i * w / 5, "y": h * 9 / 10, "text": format!("Headline {i}"), "size": (h / 30).max(12)}))?;
        exec(&mut s, "layer.layerStyle.dropShadow", json!({"distance": 6, "size": 8}))?;
    }
    exec(&mut s, "layer.newAdjustmentLayer.levels", json!({"inBlack": 8, "inWhite": 245, "gamma": 1.05}))?;
    exec(&mut s, "layer.select", json!({"layer": target}))?;
    Ok((s, target))
}

/// A document with `n` layers: small painted rects, every fifth a type layer, every seventh
/// styled.
fn many_layers_doc(w: u32, h: u32, n: usize) -> Res<(Session, u64)> {
    let mut s = Session::new();
    exec(&mut s, "file.new", json!({"width": w, "height": h, "background": "white"}))?;
    let mut mid = 0;
    for i in 0..n as u32 {
        let (x, y) = ((i * 397) % (w - w / 8), (i * 211) % (h - h / 8));
        if i % 5 == 4 {
            exec(&mut s, "type.create", json!({"x": x, "y": y + 40, "text": format!("Label {i}"), "size": 28}))?;
        } else {
            exec(&mut s, "layer.new.layer", json!({"name": format!("item {i}")}))?;
            exec(&mut s, "select.rect", json!({"x": x, "y": y, "width": w / 10, "height": h / 10}))?;
            exec(&mut s, "edit.fill", json!({"color": format!("#{:02x}{:02x}80", (i * 37) % 256, (i * 91) % 256)}))?;
            exec(&mut s, "select.deselect", json!({}))?;
        }
        if i % 7 == 3 {
            exec(&mut s, "layer.layerStyle.dropShadow", json!({"distance": 6, "size": 8}))?;
        }
        if i as usize == n / 2 {
            mid = active_layer(&s)?;
        }
    }
    exec(&mut s, "layer.select", json!({"layer": mid}))?;
    Ok((s, mid))
}

/// The first top-level layer of the active document, other than `except`, that `want` accepts.
fn find_layer(s: &Session, except: u64, want: impl Fn(&photocraft_doc::Layer) -> bool) -> Option<u64> {
    s.active()?.doc.layers.iter().find(|l| l.id.0 != except && want(l)).map(|l| l.id.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let sz = if quick { &QUICK } else { &FULL };
    let reps: usize = arg(&args, "--reps").and_then(|v| v.parse().ok()).unwrap_or(if quick { 7 } else { 15 }).clamp(1, MAX_REPS);
    let gpu = if args.iter().any(|a| a == "--cpu") { None } else { canvas() };
    let no_reuse = args.iter().any(|a| a == "--no-composite-reuse");
    if no_reuse && let Some((canvas, _)) = &gpu {
        canvas.set_composite_cache_budget(0);
    }
    let adapter = gpu.as_ref().map(|(_, rs)| rs.adapter.get_info().name);
    let mut b = Bench {
        gpu,
        sampler: RssSampler::start(std::time::Duration::from_millis(2)),
        reps,
        only: arg(&args, "--only"),
        rows: Vec::new(),
        errors: Vec::new(),
        current: None,
        last_px: std::cell::Cell::new(0),
        px: std::cell::RefCell::new(Vec::new()),
        last_kind: std::cell::Cell::new(("none", None)),
        split: std::cell::Cell::new(None),
        shown: std::cell::Cell::new(None),
        last_missed: std::cell::Cell::new(0),
    };
    println!("perf_scenarios: {} mode, {} reps, {}", if quick { "quick" } else { "full" }, reps, adapter.as_deref().unwrap_or("CPU canvas"));
    let t_all = Instant::now();

    // A panic in one group (a crash the scenario found) is reported against the row that was
    // running, and the other groups still run.
    type Group = fn(&mut Bench, &Sizes);
    let groups: [(&str, Group); 10] = [
        ("layered", layered_scenarios),
        ("many layers", many_layer_scenarios),
        ("full-canvas layers", full_canvas_layer_scenarios),
        ("bit depths", depth_scenarios),
        ("long operations", job_scenarios),
        ("algorithms", algorithm_scenarios),
        ("huge document", huge_document_scenarios),
        ("first document", first_document_scenarios),
        ("redraw area", redraw_area_scenarios),
        ("photo layer", photo_layer_scenarios),
    ];
    let use_gpu = b.gpu.is_some();
    if let Some(wanted) = arg(&args, "--group")
        && !groups.iter().any(|(group, _)| *group == wanted)
    {
        eprintln!("unknown scenario group: {wanted}");
        std::process::exit(2);
    }
    for (i, (group, run)) in groups.into_iter().enumerate() {
        if arg(&args, "--group").is_some_and(|wanted| wanted != group) {
            continue;
        }
        b.current = None;
        // Each group starts on a fresh canvas device (one document open, as in the app), so
        // GPU memory or an error left by one group never carries into the next.
        if use_gpu && i > 0 {
            b.gpu = None;
            b.gpu = canvas();
            if no_reuse && let Some((canvas, _)) = &b.gpu {
                canvas.set_composite_cache_budget(0);
            }
        }
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut b, sz))) {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into());
            let msg = format!("panicked: {}", msg.lines().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join(" / "));
            let row = b.current.take().unwrap_or_else(|| group.to_string());
            println!("{row:<52} ERROR {msg}");
            b.errors.push((row, msg));
        }
    }

    println!("total {:.1} s", t_all.elapsed().as_secs_f64());
    if let Some(out) = arg(&args, "--json") {
        let context = json!({
            "mode": if quick { "quick" } else { "full" },
            "reps": reps,
            "gpu_adapter": adapter,
            "composite_reuse": !no_reuse,
            "group": arg(&args, "--group"),
            "errors": b.errors.iter().map(|(n, e)| json!({"name": n, "error": e})).collect::<Vec<_>>(),
        });
        let rep = report("perf_scenarios", context, std::mem::take(&mut b.rows), Some(&b.sampler));
        if let Err(e) = write_report(&out, &rep) {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

/// Startup costs when a new canvas builds its compositor in the background, as the app does.
fn first_document_scenarios(b: &mut Bench, sz: &Sizes) {
    let (w, h) = sz.first_document;
    const FIRST: &str = "first document: UI-thread time to first pixels";
    const READY: &str = "first document: GPU compositor ready";
    let Some((_, rs)) = b.gpu.as_ref() else {
        println!("GPU compositor startup scenarios skipped: no GPU canvas");
        return;
    };
    let rs = rs.clone();
    if rs.adapter.get_info().device_type == eframe::wgpu::DeviceType::Cpu {
        println!("GPU compositor startup scenarios skipped: software adapter");
        return;
    }
    for name in [FIRST, READY] {
        if !b.wanted(name) {
            continue;
        }
        b.current = Some(name.into());
        b.sampler.reset();
        let mut samples = Vec::with_capacity(b.reps);
        let mut failure = None;
        for _ in 0..b.reps {
            let canvas = GpuCanvas::new(&rs);
            let ctx = egui::Context::default();
            let started = Instant::now();
            canvas.start_compositor(&ctx);
            let mut session = Session::new();
            if let Err(e) = exec(&mut session, "file.new", json!({"width": w, "height": h, "background": "white"})) {
                failure = Some(e);
                break;
            }
            let first_ms = if name == FIRST {
                let Some(doc) = session.active().map(|d| &d.doc) else {
                    failure = Some("file.new did not create a document".into());
                    break;
                };
                canvas.refresh(doc.id.0, doc, None, None);
                Some(started.elapsed().as_secs_f64() * 1000.0)
            } else {
                None
            };
            // Wait before starting the next sample so builds cannot overlap or replace resources.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            loop {
                if let Some(result) = canvas.take_compositor_completion() {
                    if let Err((message, _)) = result {
                        failure = Some(format!("GPU compositor build failed: {message}"));
                    }
                    break;
                }
                if std::time::Instant::now() >= deadline {
                    failure = Some("timed out waiting for GPU compositor build".into());
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if failure.is_some() {
                break;
            }
            samples.push(first_ms.unwrap_or_else(|| started.elapsed().as_secs_f64() * 1000.0));
        }
        if let Some(error) = failure {
            println!("{name:<52} ERROR {error}");
            b.errors.push((name.into(), error));
            break;
        } else {
            // Each sample owns a separate canvas that has already been dropped.
            b.record_with_gpu_bytes(name, &samples, &[], Ok(()), None);
        }
    }
}

/// #209 rows on the layered 20 MP document.
fn layered_scenarios(b: &mut Bench, sz: &Sizes) {
    let (w, h) = sz.layered;
    let (mut s, target) = match layered_doc(w, h) {
        Ok(v) => v,
        Err(e) => {
            b.errors.push(("layered document".into(), e));
            return;
        }
    };
    let _ = b.refresh(&s, true);
    let reps = b.reps;
    b.time("move styled layer 10 px + refresh", &mut s, reps, true, |b, s, i| {
        let d = if i % 2 == 0 { 10 } else { -10 };
        let t = Instant::now();
        exec(s, "layer.translate", json!({"layer": target, "dx": d, "dy": d / 2}))?;
        b.after_cmd(s, t, false)
    });
    b.time("move tool drag frame, styled layer", &mut s, reps, true, |b, s, i| b.drag_frame(s, target, i));
    b.time("set layer opacity + refresh", &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": target, "opacity": if i % 2 == 0 { 0.6 } else { 0.9 }}))?;
        b.after_cmd(s, t, false)
    });
    b.time("set layer fill + refresh", &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": target, "fill": if i % 2 == 0 { 0.5 } else { 1.0 }}))?;
        b.after_cmd(s, t, false)
    });
    b.time("set blend mode + refresh", &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": target, "blend": if i % 2 == 0 { "Multiply" } else { "Normal" }}))?;
        b.after_cmd(s, t, false)
    });
    b.time("toggle visibility + refresh", &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": target, "visible": i % 2 == 0}))?;
        b.after_cmd(s, t, false)
    });
    let _ = exec(&mut s, "layer.setProps", json!({"layer": target, "visible": true}));
    b.time("undo move + refresh", &mut s, reps, true, |b, s, _| {
        exec(s, "layer.translate", json!({"layer": target, "dx": 7, "dy": 3}))?;
        b.refresh(s, false)?;
        let t = Instant::now();
        exec(s, "edit.undo", json!({}))?;
        b.after_cmd(s, t, false)
    });
    b.time("redo opacity change + refresh", &mut s, reps, true, |b, s, i| {
        exec(s, "layer.setProps", json!({"layer": target, "opacity": 0.5 + 0.02 * i as f64}))?;
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        let t = Instant::now();
        exec(s, "edit.redo", json!({}))?;
        b.after_cmd(s, t, false)
    });

    // Advanced Blending on one layer sends the whole document to the CPU compositor (#6689):
    // opacity edits on another layer, then the knockout is cleared again.
    let other = find_layer(&s, target, |l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)) && photocraft_compose::effects::has_effects(l));
    let adjustment = find_layer(&s, target, |l| matches!(l.content, photocraft_doc::LayerContent::Adjustment(_)));
    match other {
        Some(other) if exec(&mut s, "layer.layerStyle.blendingOptions", json!({"layer": other, "knockout": "shallow"})).is_ok() => {
            let _ = b.refresh(&s, true);
            b.time("set opacity on a layer with Advanced Blending + refresh", &mut s, reps, true, |b, s, i| {
                let t = Instant::now();
                exec(s, "layer.setProps", json!({"layer": target, "opacity": if i % 2 == 0 { 0.6 } else { 0.9 }}))?;
                b.after_cmd(s, t, false)
            });
            let _ = exec(&mut s, "layer.layerStyle.blendingOptions", json!({"layer": other, "knockout": "none"}));
            let _ = b.refresh(&s, true);
        }
        _ => b.errors.push(("set opacity on a layer with Advanced Blending + refresh".into(), "no second styled layer to knock out".into())),
    }
    // Hiding the Levels adjustment changes every pixel below it (#6535).
    match adjustment {
        Some(adj) => {
            b.time("toggle adjustment layer visibility + refresh", &mut s, reps, true, |b, s, i| {
                let t = Instant::now();
                exec(s, "layer.setProps", json!({"layer": adj, "visible": i % 2 == 1}))?;
                b.after_cmd(s, t, false)
            });
            let _ = exec(&mut s, "layer.setProps", json!({"layer": adj, "visible": true}));
            let _ = exec(&mut s, "layer.select", json!({"layer": target}));
        }
        None => b.errors.push(("toggle adjustment layer visibility + refresh".into(), "no adjustment layer".into())),
    }

    // A brush dab on a layer with layer styles (#9330): small damage, but the layer's effect maps
    // depend on its pixels. Each dab is undone untimed, so every rep paints the same tiles.
    let _ = exec(&mut s, "layer.select", json!({"layer": target}));
    // The canvas shows the setup, so the warm-up dab's refresh is its own damage, not a full one.
    let _ = b.refresh(&s, true);
    let canvas = u64::from(w) * u64::from(h);
    b.time("brush dab 60 px on a styled layer + refresh", &mut s, reps, true, |b, s, i| {
        let styled = s.active().and_then(|st| st.doc.layer(photocraft_doc::LayerId(target))).is_some_and(photocraft_compose::effects::has_effects);
        if !styled {
            return Err("the target has no effects".into());
        }
        // Inside panel 1 (the target), around its centre (`layered_doc`).
        let (cx, cy) = ((w / 3 + w / 24 + w / 8) as i64, (h / 16 + h / 6) as i64);
        let (x, y) = (cx + (i as i64 * 13) % 80 - 40, cy + (i as i64 * 29) % 80 - 40);
        let t = Instant::now();
        exec(s, "paint.stroke", json!({"points": [[x, y]], "size": 60, "hardness": 0.8, "color": "#c03020"}))?;
        let v = b.after_cmd(s, t, false)?;
        let px = b.last_px.get();
        if px == 0 || px.saturating_mul(100) >= canvas.saturating_mul(5) {
            return Err(format!("refreshed {px} px, not a small part of the canvas ({canvas} px)"));
        }
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(v)
    });

    // A layer filling the canvas, with a drop shadow (#761) and without (#128): dragged, it
    // overhangs the canvas edge.
    let full = (|| -> Res<u64> {
        exec(&mut s, "layer.new.layer", json!({"name": "full"}))?;
        exec(&mut s, "select.all", json!({}))?;
        exec(&mut s, "edit.fill", json!({"color": "#4080c0"}))?;
        exec(&mut s, "select.deselect", json!({}))?;
        exec(&mut s, "layer.layerStyle.dropShadow", json!({"distance": 12, "size": 16}))?;
        active_layer(&s)
    })();
    match full {
        Ok(full) => {
            let _ = b.refresh(&s, true);
            b.time("move tool drag frame, full-canvas layer with drop shadow", &mut s, reps, true, |b, s, i| b.drag_frame(s, full, i));
            let _ = exec(&mut s, "layer.layerStyle.clear", json!({"layer": full}));
            let _ = b.refresh(&s, true);
            b.time("move tool drag frame, full-canvas layer", &mut s, reps, true, |b, s, i| b.drag_frame(s, full, i));
            let _ = exec(&mut s, "layer.delete", json!({"layer": full}));
        }
        Err(e) => b.errors.push(("full-canvas styled layer".into(), e)),
    }

    // A 12 MP layer, duplicated and pasted: the first time (a fresh layer, so the copy's caches
    // are cold) and again (the same source). The fresh layer is on screen before the timer
    // starts, as in the app (its setup is several edits, so that untimed refresh redraws
    // everything).
    // Each "first" sample deletes the layers it added (untimed), so every sample lands on the
    // same stack instead of one two 12 MP layers taller each time.
    let (lw, lh) = sz.big_layer;
    let (lx, ly) = ((w - lw) / 2, (h - lh) / 2);
    let fresh_layer = |b: &Bench, s: &mut Session| -> Res<u64> {
        exec(s, "layer.new.layer", json!({"name": "12 MP"}))?;
        exec(s, "select.rect", json!({"x": lx, "y": ly, "width": lw, "height": lh}))?;
        exec(s, "edit.fill", json!({"color": "#3070a0"}))?;
        exec(s, "select.deselect", json!({}))?;
        b.refresh(s, false)?;
        active_layer(s)
    };
    let delete_layers = |b: &Bench, s: &mut Session, ids: &[u64]| -> Res<()> {
        for &id in ids {
            exec(s, "layer.delete", json!({"layer": id}))?;
        }
        b.refresh(s, false).map(|_| ())
    };
    let copy_layer = |b: &Bench, s: &mut Session, id: u64| -> Res<()> {
        exec(s, "layer.select", json!({"layer": id}))?;
        exec(s, "select.all", json!({}))?;
        exec(s, "edit.copy", json!({}))?;
        exec(s, "select.deselect", json!({}))?;
        b.refresh(s, false).map(|_| ())
    };
    let reps_big = reps.min(5);
    b.time("duplicate 12 MP layer (first) + refresh", &mut s, reps_big, false, |b, s, _| {
        let src = fresh_layer(b, s)?;
        let t = Instant::now();
        let copy = exec(s, "layer.duplicate", json!({"layer": src}))?;
        let v = b.after_cmd(s, t, false)?;
        delete_layers(b, s, &[added(s, &copy)?, src])?;
        Ok(v)
    });
    b.time("paste 12 MP layer (first) + refresh", &mut s, reps_big, false, |b, s, _| {
        let src = fresh_layer(b, s)?;
        copy_layer(b, s, src)?;
        let t = Instant::now();
        let pasted = exec(s, "edit.paste", json!({}))?;
        let v = b.after_cmd(s, t, false)?;
        delete_layers(b, s, &[added(s, &pasted)?, src])?;
        Ok(v)
    });

    // The source the repeat rows duplicate and paste (copied once), only when they run.
    let repeat_rows = ["duplicate 12 MP layer (repeat) + refresh", "paste 12 MP layer (repeat) + refresh"];
    if !repeat_rows.iter().any(|r| b.wanted(r)) {
        return;
    }
    let src = match fresh_layer(b, &mut s).and_then(|id| copy_layer(b, &mut s, id).map(|()| id)) {
        Ok(id) => id,
        Err(e) => return b.errors.push(("12 MP source layer".into(), e)),
    };
    b.time("duplicate 12 MP layer (repeat) + refresh", &mut s, reps_big, true, |b, s, _| {
        let t = Instant::now();
        exec(s, "layer.duplicate", json!({"layer": src}))?;
        let v = b.after_cmd(s, t, false)?;
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(v)
    });
    b.time("paste 12 MP layer (repeat) + refresh", &mut s, reps_big, true, |b, s, _| {
        let t = Instant::now();
        exec(s, "edit.paste", json!({}))?;
        let v = b.after_cmd(s, t, false)?;
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(v)
    });
}

/// Layers overhaul L3: edits that redraw the whole document (a layer's opacity, hiding it) with
/// many full-canvas layers, under the app's own GPU memory budget (Memory Usage at its default,
/// the adapter's kind; `gpu_canvas::memory_budget`). Past what the budget holds, each one went to
/// the CPU compositor (2.6 s at 150 layers of 6 MP on a discrete card).
fn full_canvas_layer_scenarios(b: &mut Bench, sz: &Sizes) {
    let opacity = "opacity of a layer among many full-canvas layers + refresh";
    let hide = "hide a layer among many full-canvas layers + refresh";
    let adjust = "hide the top adjustment layer among many full-canvas layers, over the GPU budget + refresh";
    let settings = "change the top adjustment layer's settings among many full-canvas layers, over the GPU budget + refresh";
    if !b.wanted(opacity) && !b.wanted(hide) && !b.wanted(adjust) && !b.wanted(settings) {
        return;
    }
    b.current = Some(opacity.to_string());
    let (w, h, n) = sz.full_layers;
    let mut s = Session::new();
    let built = (|| -> Res<u64> {
        exec(&mut s, "file.new", json!({"width": w, "height": h, "background": "white"}))?;
        let mut mid = 0;
        for i in 0..n as u32 {
            exec(&mut s, "layer.new.layer", json!({"name": format!("full {i}")}))?;
            exec(&mut s, "edit.fill", json!({"color": format!("#{:02x}{:02x}80", (i * 37) % 256, (i * 91) % 256), "opacity": 3}))?;
            if i % 7 == 3 {
                exec(&mut s, "layer.layerStyle.dropShadow", json!({"distance": 6, "size": 8}))?;
            }
            if i as usize == n / 2 {
                mid = active_layer(&s)?;
            }
        }
        Ok(mid)
    })();
    let mid = match built {
        Ok(v) => v,
        Err(e) => {
            b.errors.push((opacity.to_string(), e));
            return;
        }
    };
    let mut app_budget = None;
    if let (Some((g, _)), Some(st)) = (&b.gpu, s.active()) {
        // As the app counts it (`canvas::gpu_budget`).
        let pixels = st.memory_bytes() as u64;
        let allowance = u64::from(photocraft_engine::prefs::Performance::default().memory_usage_mb) << 20;
        let budget = photocraft_ui_egui::gpu_canvas::memory_budget(allowance, pixels, photocraft_ui_egui::gpu_canvas::physical_memory(), g.video_memory(), 0);
        g.set_memory_budget(budget);
        app_budget = Some(budget);
    }
    let _ = b.refresh(&s, true);
    let reps = b.reps;
    b.time(opacity, &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": mid, "opacity": if i % 2 == 0 { 0.5 } else { 1.0 }}))?;
        b.after_cmd(s, t, false)
    });
    b.time(hide, &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.setProps", json!({"layer": mid, "visible": i % 2 == 1}))?;
        b.after_cmd(s, t, false)
    });
    // #6533: an adjustment among them, added after the rows above so their document is unchanged.
    // It lands on top (above the active `full n-1`), #6533's "hide the top adjustment layer" case.
    let _ = exec(&mut s, "layer.setProps", json!({"layer": mid, "visible": true}));
    b.current = Some(adjust.to_string());
    let adj = exec(&mut s, "layer.newAdjustmentLayer.levels", json!({"inBlack": 8, "inWhite": 245, "gamma": 1.05})).and_then(|_| active_layer(&s));
    match adj {
        Ok(adj) => {
            // As #6533's repro (`performance.gpuMemoryMb = 512`): the ~3.6 GB working set no longer
            // fits, so a full refresh takes the from-scratch CPU path on every machine.
            if let Some((g, _)) = &b.gpu {
                g.set_memory_budget(photocraft_ui_egui::gpu_canvas::MIN_GPU_BUDGET);
            }
            let _ = b.refresh(&s, true);
            // Each run is a from-scratch CPU composite of 150 full-canvas layers. Every timed run
            // is a hide: the layer is shown again, untimed, before each one.
            b.time(adjust, &mut s, reps.min(5), true, |b, s, _| {
                exec(s, "layer.setProps", json!({"layer": adj, "visible": true}))?;
                b.refresh(s, false)?;
                let t = Instant::now();
                exec(s, "layer.setProps", json!({"layer": adj, "visible": false}))?;
                b.after_cmd(s, t, false)
            });
            // #6533: dragging the adjustment's own setting (its Properties slider), each update
            // a full redraw on the CPU.
            if b.wanted(settings) {
                let _ = exec(&mut s, "layer.setProps", json!({"layer": adj, "visible": true}));
                let _ = b.refresh(&s, false);
            }
            b.time(settings, &mut s, reps.min(5), true, |b, s, i| {
                let t = Instant::now();
                exec(s, "layer.setAdjustment", json!({"layer": adj, "gamma": if i % 2 == 0 { 1.2 } else { 0.9 }}))?;
                b.after_cmd(s, t, false)
            });
        }
        Err(e) => b.errors.push((adjust.to_string(), e)),
    }
    // `b.gpu` is shared with the later groups: give them back the budget they see on main.
    if let (Some((g, _)), Some(budget)) = (&b.gpu, app_budget) {
        g.set_memory_budget(budget);
    }
}

/// #1015, #9330: a huge document with one painted layer, zoomed out: times only the reduced CPU
/// composite the canvas draws when the document is too large for GPU textures.
fn huge_document_scenarios(b: &mut Bench, sz: &Sizes) {
    let name = "zoomed-out reduced composite of the huge document with one painted layer";
    if !b.wanted(name) {
        return;
    }
    b.current = Some(name.to_string());
    let (w, h) = sz.huge_doc;
    let mut s = Session::new();
    let built = (|| -> Res<()> {
        exec(&mut s, "file.new", json!({"width": w, "height": h, "background": "white"}))?;
        exec(&mut s, "layer.new.layer", json!({"name": "paint"}))?;
        exec(&mut s, "select.rect", json!({"x": w / 4, "y": h / 4, "width": w / 2, "height": h / 2}))?;
        exec(&mut s, "edit.fill", json!({"color": "#c03020"}))?;
        exec(&mut s, "select.deselect", json!({}))?;
        Ok(())
    })();
    if let Err(e) = built {
        b.errors.push((name.into(), e));
        return;
    }
    // One run: each is a from-scratch reduced composite of the whole document.
    b.time(name, &mut s, 1, false, |_, s, _| {
        let doc = &s.active().ok_or("no document")?.doc;
        let factor = w.max(h).div_ceil(photocraft_ui_egui::canvas::MAX_TEXTURE).max(1);
        let t = Instant::now();
        let reduced = photocraft_compose::render_reduced(doc, w / factor, h / factor);
        let v = ms(t);
        if reduced.px.is_empty() {
            return Err("the reduced canvas is empty".into());
        }
        Ok(v)
    });
}

/// #209: arrow-key nudge in the 150-layer document; #1771: a new layer there.
fn many_layer_scenarios(b: &mut Bench, sz: &Sizes) {
    // Row names stay stable across modes: the layer count is in the mode, not the key.
    let name = "nudge 1 px in the many-layer document + refresh".to_string();
    let new_layer = "new layer in the many-layer document + refresh";
    if !b.wanted(&name) && !b.wanted(new_layer) {
        return;
    }
    // The document's first refresh is part of this row (a crash there is reported against it).
    b.current = Some(name.clone());
    let (w, h) = sz.layered;
    let (mut s, mid) = match many_layers_doc(w, h, sz.many_layers) {
        Ok(v) => v,
        Err(e) => {
            b.errors.push((name, e));
            return;
        }
    };
    let _ = b.refresh(&s, true);
    let reps = b.reps;
    b.time(&name, &mut s, reps, true, |b, s, i| {
        let t = Instant::now();
        exec(s, "layer.translate", json!({"layer": mid, "dx": if i % 2 == 0 { 1 } else { -1 }, "dy": 0}))?;
        b.after_cmd(s, t, false)
    });
    // Layer › New › Layer: as fast at any layer count. Undone (untimed) so the count stays put.
    b.time(new_layer, &mut s, reps, true, |b, s, _| {
        let t = Instant::now();
        exec(s, "layer.new.layer", json!({}))?;
        let took = b.after_cmd(s, t, false)?;
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(took)
    });
}

/// #209: edits on the 15000 × 10000 16-bit document and the 32-bit document with 20 layers.
fn depth_scenarios(b: &mut Bench, sz: &Sizes) {
    let reps = b.reps;
    for (label, (w, h), depth, layers) in [("16-bit 15000x10000", sz.huge16, 16, 1u32), ("32-bit 20 layers", sz.float32, 32, 20)] {
        let dab = format!("brush dab 60 px on {label} + refresh");
        let mv = format!("move layer on {label} + refresh");
        if !b.wanted(&dab) && !b.wanted(&mv) {
            continue;
        }
        let built = (|| -> Res<(Session, u64)> {
            let mut s = Session::new();
            exec(&mut s, "file.new", json!({"width": w, "height": h, "depth": depth, "background": "white"}))?;
            let mut first = 0;
            for i in 0..layers {
                exec(&mut s, "layer.new.layer", json!({"name": format!("layer {i}")}))?;
                let (x, y) = ((i * 173) % (w * 3 / 4), (i * 97) % (h * 3 / 4));
                exec(&mut s, "select.rect", json!({"x": x, "y": y, "width": w / 4, "height": h / 4}))?;
                exec(&mut s, "edit.fill", json!({"color": format!("#{:02x}8060", (i * 41) % 256)}))?;
                exec(&mut s, "select.deselect", json!({}))?;
                if i == 0 {
                    first = active_layer(&s)?;
                }
            }
            Ok((s, first))
        })();
        let (mut s, layer) = match built {
            Ok(v) => v,
            Err(e) => {
                b.errors.push((dab, e));
                continue;
            }
        };
        let _ = b.refresh(&s, true);
        let _ = exec(&mut s, "layer.select", json!({"layer": layer}));
        b.time(&dab, &mut s, reps, true, |b, s, i| {
            let (x, y) = (200 + (i as u32 * 97) % (w - 400), 200 + (i as u32 * 61) % (h - 400));
            let t = Instant::now();
            exec(s, "paint.stroke", json!({"points": [[x, y]], "size": 60, "hardness": 0.8, "color": "#c03020"}))?;
            b.after_cmd(s, t, false)
        });
        b.time(&mv, &mut s, reps, true, |b, s, i| {
            let t = Instant::now();
            exec(s, "layer.translate", json!({"layer": layer, "dx": if i % 2 == 0 { 10 } else { -10 }, "dy": 0}))?;
            b.after_cmd(s, t, false)
        });
    }
}

/// #210 rows that are measurable before the job system exists.
fn job_scenarios(b: &mut Bench, sz: &Sizes) {
    let reps = b.reps.min(5);
    let open = "open 20 MP layered PSD (decode + first composite)";
    if b.wanted(open) {
        let (w, h) = sz.layered;
        match layered_doc(w, h).and_then(|(s, _)| {
            let d = s.active().ok_or("no document")?.doc.clone();
            photocraft_io::export(&d, "layered.psd", &Default::default()).map(|o| o.bytes).map_err(|e| e.to_string())
        }) {
            Ok(psd) => {
                let mut holder = Session::new();
                b.time(open, &mut holder, reps, true, |b, s, _| {
                    // Close the previous sample's document before the timer, on the GPU too (each
                    // import has a new id, so its pages would otherwise stay resident): its
                    // teardown isn't decode.
                    drop(std::mem::replace(s, Session::new()));
                    b.retain(&[]);
                    let t = Instant::now();
                    let d = photocraft_io::import("layered.psd", &psd).map_err(|e| e.to_string())?.document;
                    s.open_document(d, Some("layered.psd".into()));
                    b.after_cmd(s, t, true)
                });
                drop(holder);
                b.retain(&[]);
            }
            Err(e) => b.errors.push((open.into(), e)),
        }
    }
    let caf = "Content-Aware Fill 10 MP (200 px hole)";
    let heal = "Spot Healing stroke 10 MP";
    if b.wanted(caf) || b.wanted(heal) {
        let (w, h) = sz.ten_mp;
        match open_photo(w, h) {
            Ok(mut s) => {
                b.time(caf, &mut s, reps, false, |_, s, i| {
                    exec(s, "select.rect", json!({"x": w / 3 + i as u32 * 40, "y": h / 3, "width": 200, "height": 200, "ellipse": true}))?;
                    let t = Instant::now();
                    exec(s, "edit.contentAwareFill", json!({"seed": i}))?;
                    let v = ms(t);
                    exec(s, "edit.undo", json!({}))?;
                    exec(s, "select.deselect", json!({}))?;
                    Ok(v)
                });
                // The canvas shows this document (and the fill's undone edits) before the timer.
                let _ = b.refresh(&s, true);
                b.time(heal, &mut s, reps, false, |b, s, i| {
                    let (x, y) = (w / 4 + i as u32 * 60, h / 4);
                    let pts: Vec<Value> = (0..10).map(|k| json!([x + k * 12, y + k * 4])).collect();
                    let t = Instant::now();
                    exec(s, "paint.spotHealing", json!({"points": pts, "size": 60}))?;
                    b.after_cmd(s, t, false)
                });
            }
            Err(e) => b.errors.push((caf.into(), e)),
        }
    }
    background_job_scenarios(b, sz);
}

/// Wait (polling like the UI's frame loop) until job `id` has ended.
fn wait_job(s: &mut Session, id: photocraft_engine::jobs::JobId) -> Res<()> {
    let t = Instant::now();
    loop {
        if s.poll_jobs().iter().any(|e| e.id == id) {
            return Ok(());
        }
        if t.elapsed().as_secs() > 120 {
            return Err("job did not finish in 120 s".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn start_job(s: &mut Session, id: &str, p: Value) -> Res<photocraft_engine::jobs::JobId> {
    match s.start(id, p).map_err(|e| format!("{id}: {e}"))? {
        photocraft_engine::jobs::Started::Job(j) => Ok(j),
        photocraft_engine::jobs::Started::Done(_) => Err(format!("{id} did not run as a background job")),
    }
}

/// #210 background jobs: cancel latency (from `cancel_job` until the worker has exited) at
/// several points of a 24 MP Gaussian Blur and Content-Aware Fill; the UI thread's longest step
/// while 500 brushes import; the app's frame time while a 24 MP Gaussian Blur runs.
fn background_job_scenarios(b: &mut Bench, sz: &Sizes) {
    let reps = b.reps.min(8);
    let (w, h) = sz.big_photo;
    let blur = "cancel Gaussian Blur r 50 job on 24 MP";
    let caf = "cancel Content-Aware Fill job on 24 MP";
    if b.wanted(blur) || b.wanted(caf) {
        match open_photo(w, h) {
            Ok(mut s) => {
                for (name, cmd, params, select) in
                    [(blur, "filter.blur.gaussianBlur", json!({"radius": 50}), false), (caf, "edit.contentAwareFill", json!({}), true)]
                {
                    if select && let Err(e) = exec(&mut s, "select.rect", json!({"x": w / 3, "y": h / 3, "width": w / 5, "height": h / 4})) {
                        b.errors.push((name.into(), e));
                        continue;
                    }
                    b.time(name, &mut s, reps, false, |_, s, i| {
                        let job = start_job(s, cmd, params.clone())?;
                        // Cancel early, midway and late in the run.
                        std::thread::sleep(std::time::Duration::from_millis(20 + (i as u64 * 97) % 700));
                        let t = Instant::now();
                        s.cancel_job(job);
                        s.join_cancelled_jobs();
                        let v = ms(t);
                        wait_job(s, job)?;
                        Ok(v)
                    });
                }
            }
            Err(e) => b.errors.push((blur.into(), e)),
        }
    }
    let brushes = "import 500 brushes: longest UI-thread step";
    if b.wanted(brushes) {
        use craft_psd::abr::{AbrSample, LegacyBrush, LegacyTip, write_v12};
        let list: Vec<LegacyBrush> = (0..500)
            .map(|i| {
                let side = 40 + (i % 60) as u32;
                let data = (0..side * side).map(|k| ((k * 7 + i as u32) % 255) as u8).collect();
                LegacyBrush {
                    name: format!("Brush {i}"),
                    spacing: 25,
                    anti_alias: true,
                    tip: LegacyTip::Sampled(AbrSample { id: String::new(), width: side, height: side, depth: 8, data }),
                }
            })
            .collect();
        match write_v12(2, &list, true) {
            Ok(abr) => {
                let data = photocraft_engine::paint::tile::b64_encode(&abr);
                let mut s = Session::new();
                b.time(brushes, &mut s, reps.min(5), true, |_, s, _| {
                    // The UI thread's work: starting the job, then each frame's poll (the last one
                    // applies the 500 presets).
                    let t = Instant::now();
                    let job = start_job(s, "brush.presets.importAbr", json!({"data": data, "group": "Bench", "replace": true}))?;
                    let mut worst = ms(t);
                    let t0 = Instant::now();
                    loop {
                        let t = Instant::now();
                        let done = s.poll_jobs().iter().any(|e| e.id == job);
                        worst = worst.max(ms(t));
                        if done {
                            break;
                        }
                        if t0.elapsed().as_secs() > 120 {
                            return Err("import did not finish".into());
                        }
                        std::thread::sleep(std::time::Duration::from_millis(4));
                    }
                    Ok(worst)
                });
            }
            Err(e) => b.errors.push((brushes.into(), e.to_string())),
        }
    }
    let frame = "app frame during 24 MP Gaussian Blur r 50 job";
    if b.wanted(frame) {
        frame_scenario(b, frame, w, h);
    }
    let full = "app frame: full CPU refresh of a 24 MP document";
    if b.wanted(full) {
        full_refresh_frame_scenario(b, full, w, h);
    }
    distort_commit_scenarios(b, sz);
    let styled = "app frame after moving a styled layer (CPU canvas)";
    if b.wanted(styled) {
        styled_move_frame_scenario(b, styled, sz.layered);
    }
}

/// The UI thread's part of running `id` as the app does (`Session::start`): the start itself
/// and, when it became a background job, each frame's `poll_jobs` until the job ends (the last
/// one applies the result), polled every 4 ms as the brush import row does. Returns the longest
/// of those steps, the time until the result was applied, and whether it ran as a job. Inline,
/// the start is the whole command, so both times are its time. The command must change the
/// document as one undo step, which is undone afterwards.
fn ui_thread_step(s: &mut Session, id: &str, p: Value) -> Res<(f64, f64, bool)> {
    use photocraft_engine::jobs::{JobOutcome, Started};
    let steps = s.active().map(|d| d.history.past_len()).ok_or("no document")?;
    let t0 = Instant::now();
    let started = s.start(id, p).map_err(|e| format!("{id}: {e}"))?;
    let mut worst = ms(t0);
    let (result, job) = match started {
        Started::Done(v) => (v, false),
        Started::Job(job) => loop {
            std::thread::sleep(std::time::Duration::from_millis(4));
            let t = Instant::now();
            let ended = s.poll_jobs().into_iter().find(|e| e.id == job);
            worst = worst.max(ms(t));
            match ended.map(|e| e.outcome) {
                Some(JobOutcome::Done(v)) => break (v, true),
                Some(other) => return Err(format!("{id}: the job ended with {other:?}")),
                None if t0.elapsed().as_secs() > 120 => return Err(format!("{id}: the job did not finish in 120 s")),
                None => {}
            }
        },
    };
    let total = ms(t0);
    if result.get("changed").and_then(Value::as_bool) != Some(true) {
        return Err(format!("{id} did not change the layer: {result}"));
    }
    if s.active().map(|d| d.history.past_len()) != Some(steps + 1) {
        return Err(format!("{id} did not add one undo step"));
    }
    exec(s, "edit.undo", json!({}))?;
    Ok((worst, total, job))
}

/// #210: committing Liquify, Puppet Warp and Perspective Warp on 24 MP, as the UI does (through
/// `Session::start`): the UI thread's longest step, with the time until the result was applied
/// (`total_samples_ms`) and whether the command ran as a background job (`ran_as_job`).
fn distort_commit_scenarios(b: &mut Bench, sz: &Sizes) {
    let (w, h) = sz.big_photo;
    let (fw, fh) = (f64::from(w), f64::from(h));
    let plane = json!([{
        "src": [[fw * 0.1, fh * 0.1], [fw * 0.9, fh * 0.1], [fw * 0.9, fh * 0.9], [fw * 0.1, fh * 0.9]],
        "dst": [[fw * 0.15, fh * 0.1], [fw * 0.85, fh * 0.1], [fw * 0.9, fh * 0.9], [fw * 0.1, fh * 0.9]],
    }]);
    // Each row's name, command and params for sample `i`.
    type Commit = (&'static str, &'static str, Box<dyn Fn(usize) -> Value>);
    let commits: [Commit; 3] = [
        (
            "Liquify commit 24 MP: longest UI-thread step",
            "filter.liquify",
            // One Forward Warp stroke with an 800 px brush, as the Liquify preview row draws.
            Box::new(move |i| {
                let x = fw * 0.45 + (i % 4) as f64 * 10.0;
                json!({"strokes": [{"tool": "forwardWarp", "size": 800, "density": 100, "points": [[x, fh / 2.0], [x + 60.0, fh / 2.0]]}]})
            }),
        ),
        (
            "Puppet Warp commit 24 MP: longest UI-thread step",
            "edit.puppetWarp",
            // Hold the left of the picture and lift the right: two pins.
            Box::new(move |i| {
                let lift = fh * 0.1 + (i % 4) as f64 * 5.0;
                json!({"pins": [{"src": [fw * 0.2, fh / 2.0], "dst": [fw * 0.2, fh / 2.0]}, {"src": [fw * 0.8, fh / 2.0], "dst": [fw * 0.8, fh / 2.0 - lift]}]})
            }),
        ),
        ("Perspective Warp commit 24 MP: longest UI-thread step", "edit.perspectiveWarp", Box::new(move |_| json!({"planes": plane}))),
    ];
    if !commits.iter().any(|(name, ..)| b.wanted(name)) {
        return;
    }
    let mut s = match open_photo(w, h) {
        Ok(s) => s,
        Err(e) => return b.errors.push((commits[0].0.into(), e)),
    };
    let reps = b.reps.min(8);
    for (name, cmd, params) in &commits {
        let mut totals = Vec::new();
        let mut as_job = Vec::new();
        b.time(name, &mut s, reps, true, |_, s, i| {
            let (worst, total, job) = ui_thread_step(s, cmd, params(i))?;
            if i > 0 {
                totals.push(total);
                as_job.push(job);
            }
            Ok(worst)
        });
        if let Some(r) = b.rows.iter_mut().rev().find(|r| r["name"] == *name)
            && let Some(o) = r.as_object_mut()
        {
            println!("{name:<52} until applied p50 {:.2} ms, ran as a job: {}", median(&totals), as_job.iter().all(|j| *j));
            o.insert("total_samples_ms".into(), json!(totals));
            o.insert("ran_as_job".into(), json!(as_job.iter().all(|j| *j)));
        }
    }
}

/// #9330: the whole app (kittest harness, CPU canvas) with the layered 20 MP document; each sample
/// moves the styled layer 10 px and back and steps one frame. The GPU-less CPU canvas redraws only
/// the move's damage (`render_reduced_damage`), the app's path after a lost device (#6564). Each
/// frame checks that it was a CPU damage refresh covering a part of the canvas. Always 10 samples.
fn styled_move_frame_scenario(b: &mut Bench, name: &str, (w, h): (u32, u32)) {
    let (s, target) = match layered_doc(w, h) {
        Ok(v) => v,
        Err(e) => return b.errors.push((name.into(), e)),
    };
    let mut harness = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(4).build_eframe(move |cc| {
        photocraft_ui_egui::PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        photocraft_ui_egui::PhotocraftApp::new(s, photocraft_ui_egui::Services::default())
    });
    harness.run_steps(6);
    b.current = Some(name.to_string());
    b.sampler.reset();
    let mut samples = Vec::new();
    let pixels = u64::from(w) * u64::from(h);
    let run = (|| -> Res<()> {
        // Each frame moves on to a new place, as a drag does: none is a position cached before.
        for i in 0..10 {
            harness.state_mut().run("layer.translate", json!({"layer": target, "dx": 6, "dy": 3}))?;
            harness.state_mut().perf.last_refresh_px = 0;
            let t = Instant::now();
            harness.step();
            samples.push(ms(t));
            let perf = &harness.state().perf;
            if perf.last_refresh != "rect" || perf.last_refresh_px == 0 || perf.last_refresh_px >= pixels / 4 {
                return Err(format!("frame {i} refreshed {} px ({}), not a damage refresh < 1/4 of {pixels}", perf.last_refresh_px, perf.last_refresh));
            }
        }
        Ok(())
    })();
    let st = std::mem::take(&mut harness.state_mut().session);
    b.record(name, &st, &samples, &[], run);
}

/// #9328: the whole app (kittest harness, CPU canvas) with a 24 MP document; each sample toggles
/// a layer's visibility and steps one frame, and every frame recomposites all 24 MP on the CPU.
/// Always 10 samples, whatever `--reps` says.
///
/// The stack is the photo plus three full-canvas copies in blend modes, and the top copy toggles.
/// Toggling the photo's only layer (the first version) measured 3.4 ms: with it hidden no layer
/// is visible, so the reduced composite's one-colour shortcut (`compose::uniform`) draws the whole
/// canvas as one pixel. Here the photo stays visible in every frame, its noisy tiles are never one
/// colour, and the toggled layer's damage is the whole canvas. Each frame checks that the canvas
/// refresh it recorded was a CPU one covering the whole document (within the reduction's rounding).
fn full_refresh_frame_scenario(b: &mut Bench, name: &str, w: u32, h: u32) {
    let mut s = match open_photo(w, h) {
        Ok(s) => s,
        Err(e) => return b.errors.push((name.into(), e)),
    };
    let built = (|| -> Res<u64> {
        let photo = active_layer(&s)?;
        for (blend, opacity) in [("Multiply", 0.7), ("Screen", 0.5), ("Overlay", 0.6)] {
            exec(&mut s, "layer.duplicate", json!({"layer": photo}))?;
            let copy = active_layer(&s)?;
            if copy == photo {
                return Err("layer.duplicate did not select the copy".into());
            }
            exec(&mut s, "layer.setProps", json!({"layer": copy, "blend": blend, "opacity": opacity}))?;
        }
        active_layer(&s)
    })();
    let top = match built {
        Ok(l) => l,
        Err(e) => return b.errors.push((name.into(), e)),
    };
    let mut harness = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(4).build_eframe(move |cc| {
        photocraft_ui_egui::PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        photocraft_ui_egui::PhotocraftApp::with_context(cc.egui_ctx.clone(), s, photocraft_ui_egui::Services::default())
    });
    harness.run_steps(6);
    b.current = Some(name.to_string());
    b.sampler.reset();
    let mut samples = Vec::new();
    let pixels = u64::from(w) * u64::from(h);
    let run = (|| -> Res<()> {
        for i in 0..10 {
            harness.state_mut().run("layer.setProps", json!({"layer": top, "visible": i % 2 == 1}))?;
            harness.state_mut().perf.last_refresh_px = 0;
            let t = Instant::now();
            harness.step();
            samples.push(ms(t));
            // A damage refresh counts its reduced texels times the factor squared, which can fall
            // a few rows and columns short of the document when the factor doesn't divide it.
            let perf = &harness.state().perf;
            if !matches!(perf.last_refresh, "full" | "rect") || perf.last_refresh_px.saturating_mul(100) < pixels.saturating_mul(95) {
                return Err(format!("frame {i} refreshed {} px ({}), not the whole {pixels} px on the CPU", perf.last_refresh_px, perf.last_refresh));
            }
        }
        Ok(())
    })();
    let st = std::mem::take(&mut harness.state_mut().session);
    b.record(name, &st, &samples, &[], run);
}

/// The whole app (kittest harness, CPU canvas) with a 24 MP document: frame times while a
/// Gaussian Blur r 50 job runs, one sample per frame.
fn frame_scenario(b: &mut Bench, name: &str, w: u32, h: u32) {
    let mut s = match open_photo(w, h) {
        Ok(s) => s,
        Err(e) => return b.errors.push((name.into(), e)),
    };
    let doc = std::mem::take(&mut s);
    let mut harness = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(4).build_eframe(move |cc| {
        photocraft_ui_egui::PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = photocraft_ui_egui::PhotocraftApp::with_context(cc.egui_ctx.clone(), doc, photocraft_ui_egui::Services::default());
        app.background_jobs = true;
        app
    });
    // Warm up: first frames build the canvas cache of the 24 MP document.
    harness.run_steps(6);
    b.current = Some(name.to_string());
    b.sampler.reset();
    let mut samples = Vec::new();
    let run = (|| -> Res<()> {
        let r = harness.state_mut().run("filter.blur.gaussianBlur", json!({"radius": 50}))?;
        if r.get("pending").is_none() {
            return Err("the blur did not start as a job".into());
        }
        let t0 = Instant::now();
        while harness.state().session.has_jobs() {
            let t = Instant::now();
            harness.step();
            samples.push(ms(t));
            if t0.elapsed().as_secs() > 120 {
                return Err("the job did not finish".into());
            }
        }
        if samples.len() < 10 {
            return Err(format!("only {} frames while the job ran", samples.len()));
        }
        Ok(())
    })();
    // The rows' document handle: the harness's session.
    let st = std::mem::take(&mut harness.state_mut().session);
    b.record(name, &st, &samples, &[], run);
}

/// #211 rows: selection algorithms, Content-Aware Scale and Select Subject on 24 MP, and a brush
/// dab on an A4 300 ppi CMYK document.
fn algorithm_scenarios(b: &mut Bench, sz: &Sizes) {
    let reps = b.reps.min(5);
    let names = [
        "Select > Modify > Smooth r 50 on 24 MP",
        "Select > Modify > Feather r 50 on 24 MP",
        "Select Subject 24 MP (repeat)",
        "Content-Aware Scale 24 MP to 90 % width",
    ];
    if names.iter().any(|n| b.wanted(n)) {
        let (w, h) = sz.big_photo;
        match open_photo(w, h) {
            Ok(mut s) => {
                for (name, op) in [(names[0], "select.modify.smooth"), (names[1], "select.modify.feather")] {
                    b.time(name, &mut s, reps, false, |_, s, _| {
                        exec(s, "select.rect", json!({"x": w / 6, "y": h / 6, "width": w * 2 / 3, "height": h * 2 / 3, "ellipse": true}))?;
                        let t = Instant::now();
                        exec(s, op, json!({"radius": 50}))?;
                        let v = ms(t);
                        exec(s, "select.deselect", json!({}))?;
                        Ok(v)
                    });
                }
                b.time(names[2], &mut s, reps, true, |_, s, _| {
                    let t = Instant::now();
                    exec(s, "select.subject", json!({}))?;
                    let v = ms(t);
                    exec(s, "select.deselect", json!({}))?;
                    Ok(v)
                });
                // One run: today this takes far longer than its budget.
                b.time(names[3], &mut s, 1, false, |_, s, _| {
                    let t = Instant::now();
                    exec(s, "edit.contentAwareScale", json!({"scaleX": 90, "scaleY": 100}))?;
                    let v = ms(t);
                    exec(s, "edit.undo", json!({}))?;
                    Ok(v)
                });
            }
            Err(e) => b.errors.push((names[0].into(), e)),
        }
    }
    liquify_preview_scenario(b);
    huge_new_scenario(b, sz);
    let cmyk = "brush dab on A4 300 ppi CMYK + refresh";
    if b.wanted(cmyk) {
        let (w, h) = sz.a4;
        let mut s = Session::new();
        let setup = exec(&mut s, "file.new", json!({"width": w, "height": h, "mode": "cmyk", "resolution": 300, "background": "white"}))
            .and_then(|_| exec(&mut s, "layer.new.layer", json!({"name": "paint"})));
        if let Err(e) = setup {
            b.errors.push((cmyk.into(), e));
            return;
        }
        let _ = b.refresh(&s, true);
        let reps = b.reps;
        b.time(cmyk, &mut s, reps, true, |b, s, i| {
            let (x, y) = (200 + (i as u32 * 97) % (w - 400), 200 + (i as u32 * 61) % (h - 400));
            let t = Instant::now();
            exec(s, "paint.stroke", json!({"points": [[x, y]], "size": 40, "hardness": 0.8, "color": "#c03020"}))?;
            b.after_cmd(s, t, false)
        });
    }
    // P32: releasing a long stroke. The canvas draws it live (untimed here); the release offers
    // those pixels to the commit and re-composites only what the canvas hadn't shown yet.
    let release = "brush release: 600-point stroke, 200 px soft, 24 MP";
    if b.wanted(release) {
        let (w, h) = sz.big_photo;
        let mut s = Session::new();
        if let Err(e) = exec(&mut s, "file.new", json!({"width": w, "height": h, "background": "white"}))
            .and_then(|_| exec(&mut s, "layer.new.layer", json!({"name": "paint"})))
        {
            b.errors.push((release.into(), e));
            return;
        }
        let _ = b.refresh(&s, true);
        let reps = b.reps.min(5);
        b.time(release, &mut s, reps, false, |b, s, i| {
            use photocraft_engine::paint::StrokePoint;
            let (fw, fh) = (f64::from(w), f64::from(h));
            let pts: Vec<[f64; 3]> = (0..600)
                .map(|k| {
                    let t = k as f64 / 599.0;
                    [fw * (0.1 + 0.8 * t), fh * (0.5 + 0.35 * (t * 12.0 + i as f64).sin()), 0.6 + 0.4 * (t * 7.0).sin().abs()]
                })
                .collect();
            let mut p = json!({"points": [pts[0]], "size": 200, "hardness": 0.0, "color": "#c03020", "smoothing": 0.0});
            let mut live = photocraft_engine::brush_cmds::LiveStroke::begin(s, &p).map_err(|e| e.to_string())?;
            for c in pts[1..].chunks(4) {
                let sp: Vec<StrokePoint> = c.iter().map(|q| StrokePoint::new(q[0], q[1], q[2] as f32)).collect();
                live.push(&sp).map_err(|e| e.to_string())?;
            }
            p["points"] = json!(pts);
            p["seed"] = json!(live.seed);
            let t = Instant::now();
            s.offer_live_stroke(live).map_err(|e| e.to_string())?;
            let r = exec(s, "paint.stroke", p);
            s.clear_live_stroke();
            if r?.get("fromLive").and_then(Value::as_bool) != Some(true) {
                return Err("the release rendered the stroke again".into());
            }
            // The canvas already shows every step of the stroke: nothing left to re-composite.
            Ok(ms(t) + b.refresh_rect(s, photocraft_geom::Rect::EMPTY)?)
        });
    }
}

/// #4017: File > New at 10 × 5 m, 200 ppi (3.1 GP), and the first refresh of the canvas that
/// draws a document too large for GPU textures (the reduced CPU canvas).
fn huge_new_scenario(b: &mut Bench, sz: &Sizes) {
    let name = "new 3 GP document + first reduced canvas refresh";
    if !b.wanted(name) {
        return;
    }
    let (w, h) = sz.huge_new;
    let reps = b.reps.min(3);
    b.time(name, &mut Session::new(), reps, false, |_, s, _| {
        let t = Instant::now();
        exec(s, "file.new", json!({"width": w, "height": h, "resolution": 200, "background": "white"}))?;
        let doc = &s.active().ok_or("no document")?.doc;
        let factor = w.max(h).div_ceil(photocraft_ui_egui::canvas::MAX_TEXTURE).max(1);
        let reduced = photocraft_compose::render_reduced(doc, w / factor, h / factor);
        if reduced.px.first() != Some(&[1.0; 4]) {
            return Err("the new document is not white".into());
        }
        let v = ms(t);
        exec(s, "file.close", json!({}))?;
        Ok(v)
    });
}

/// A source-resolution Liquify brush update on the visible part of a 3500×2200 layer.
/// Reports the old whole-document proxy cost alongside the full-resolution cropped update.
fn liquify_preview_scenario(b: &mut Bench) {
    let name = "Liquify 800 px brush on 3500x2200 at full resolution";
    if !b.wanted(name) {
        return;
    }
    let canvas = Rect::new(0, 0, 3500, 2200);
    let view = Rect::new(1150, 700, 2350, 1500);
    let source = Surface::with_default(PixelFormat::new(ColorMode::Rgb, SampleType::U8, true), &[0.32, 0.48, 0.64, 1.0]);
    let proxy = ProxyImage::new(&source, canvas, 1600);
    let mut low_out = vec![[0u8; 4]; proxy.w * proxy.h];
    let (vw, vh) = (view.width() as usize, view.height() as usize);
    let mut full_out = vec![[0u8; 4]; vw * vh];
    let mut source_scratch = Vec::new();
    let mut stroke = LiquifyStroke::new(LiquifyTool::ForwardWarp, 800.0);
    stroke.density = 100.0;
    stroke.points = vec![vec![1470.0, 1100.0, 1.0], vec![1530.0, 1100.0, 1.0]];
    let base = LiquifyField::new(canvas, auto_cell(canvas));
    let update = |field: &mut LiquifyField, out: &mut [[u8; 4]], scratch: &mut Vec<[f32; 4]>, full_res: bool| -> Res<f64> {
        let t = Instant::now();
        let dirty = field.stroke_segment(&stroke, [1470.0, 1100.0, 1.0], [1530.0, 1100.0, 1.0]);
        let ok = if full_res {
            ProxyImage::render_full_resolution(&source, field, view, dirty, out, scratch)
        } else {
            proxy.render(field, proxy.proxy_rect(dirty), out);
            true
        };
        if !ok {
            return Err("full-resolution preview could not allocate or render its visible region".into());
        }
        Ok(ms(t))
    };

    // Warm both paths, then compare identical field updates. The old renderer shades a downsampled
    // proxy; the new one produces one source pixel per preview texel at 100% zoom.
    let mut warm_low = base.clone();
    let _ = update(&mut warm_low, &mut low_out, &mut source_scratch, false);
    let mut warm_full = base.clone();
    let warm = update(&mut warm_full, &mut full_out, &mut source_scratch, true);
    if let Err(e) = warm {
        return b.errors.push((name.into(), e));
    }

    let mut low_samples = Vec::new();
    let mut samples = Vec::new();
    b.current = Some(name.into());
    b.sampler.reset();
    for _ in 0..b.reps.clamp(1, 5) {
        let mut field = base.clone();
        match update(&mut field, &mut low_out, &mut source_scratch, false) {
            Ok(t) => low_samples.push(t),
            Err(e) => return b.errors.push((name.into(), e)),
        }
        let mut field = base.clone();
        match update(&mut field, &mut full_out, &mut source_scratch, true) {
            Ok(t) => samples.push(t),
            Err(e) => return b.errors.push((name.into(), e)),
        }
    }
    let low_sorted = {
        let mut v = low_samples.clone();
        v.sort_by(f64::total_cmp);
        v
    };
    if let Some(median) = low_sorted.get(low_sorted.len() / 2) {
        println!("  existing 1600 px proxy update p50 {median:.2} ms (lower-resolution output)");
    }
    b.record(name, &Session::new(), &samples, &[], Ok(()));
}

/// The share of the canvas `r` covers.
fn coverage(doc: &photocraft_doc::Document, r: Rect) -> f64 {
    r.intersect(&doc.bounds()).size().area() as f64 / doc.bounds().size().area().max(1) as f64
}

/// The content bounds of `layer`'s pixels.
fn layer_bounds(s: &Session, layer: u64) -> Res<Rect> {
    let doc = &s.active().ok_or("no document")?.doc;
    doc.layer(photocraft_doc::LayerId(layer)).and_then(|l| l.surface()).map(|p| p.content_bounds()).ok_or_else(|| "layer has no pixels".to_string())
}

/// A document with one painted layer covering the whole canvas; returns it and the layer.
fn full_layer_doc(w: u32, h: u32, depth: u32) -> Res<(Session, u64)> {
    let mut s = Session::new();
    exec(&mut s, "file.new", json!({"width": w, "height": h, "depth": depth, "background": "white"}))?;
    exec(&mut s, "layer.new.layer", json!({"name": "full"}))?;
    exec(&mut s, "edit.fill", json!({"color": "#6080a0"}))?;
    let layer = active_layer(&s)?;
    let doc = s.active().ok_or("no document")?.doc.clone();
    let cover = coverage(&doc, layer_bounds(&s, layer)?);
    if cover < 0.95 {
        return Err(format!("path check: the painted layer covers {:.1} % of the canvas, not >= 95 %", cover * 100.0));
    }
    Ok((s, layer))
}

/// The index of `layer` among the document's top-level layers (bottom first).
fn top_index(s: &Session, layer: u64) -> Res<usize> {
    let doc = &s.active().ok_or("no document")?.doc;
    doc.layers.iter().position(|l| l.id.0 == layer).ok_or_else(|| "layer is not top-level".to_string())
}

/// The composite pixel at (`x`, `y`).
fn composite_px(s: &Session, x: i32, y: i32) -> Res<Vec<f32>> {
    let doc = &s.active().ok_or("no document")?.doc;
    Ok(photocraft_compose::render(doc, Rect::new(x, y, x + 1, y + 1)).px.first().ok_or("empty render")?.to_vec())
}

/// #9329 PR B: the layered document with a Curves above panel 2, masked to a small rect inside
/// the panel. Returns the session, the Curves and a probe point inside the mask.
fn masked_curves_doc(w: u32, h: u32) -> Res<(Session, u64, (i32, i32))> {
    let (mut s, _) = layered_doc(w, h)?;
    let panel = s.active().ok_or("no document")?.doc.layers.iter().find(|l| l.name == "panel 2").map(|l| l.id.0).ok_or("no panel 2")?;
    exec(&mut s, "layer.select", json!({"layer": panel}))?;
    let (x, y, mw, mh) = (2 * w / 3 + w / 12, h / 8, w / 10, h / 10);
    exec(&mut s, "select.rect", json!({"x": x, "y": y, "width": mw, "height": mh}))?;
    let curves =
        exec(&mut s, "layer.newAdjustmentLayer.curves", json!({"points": [[0, 0], [90, 170], [255, 255]]}))?["layer"].as_u64().ok_or("no curves id")?;
    let doc = s.active().ok_or("no document")?.doc.clone();
    let above = doc.layers.len() - 1 - top_index(&s, curves)?;
    if above < 4 {
        return Err(format!("path check: {above} layers above the Curves, not >= 4 (the prefix cache would cover it)"));
    }
    let mask = doc.layer(photocraft_doc::LayerId(curves)).and_then(|l| l.mask.as_ref()).ok_or("path check: the Curves has no mask")?;
    let share = coverage(&doc, mask.surface.content_bounds());
    if mask.value(0, 0) != 0.0 || share > 0.05 {
        return Err(format!("path check: the mask reveals {:.2} % of the canvas, not <= 5 %", share * 100.0));
    }
    let probe = ((x + mw / 2) as i32, (y + mh / 2) as i32);
    let shown = composite_px(&s, probe.0, probe.1)?;
    exec(&mut s, "layer.setProps", json!({"layer": curves, "visible": false}))?;
    let hidden = composite_px(&s, probe.0, probe.1)?;
    exec(&mut s, "layer.setProps", json!({"layer": curves, "visible": true}))?;
    if shown == hidden {
        return Err("path check: toggling the Curves changes no pixel inside its mask".into());
    }
    Ok((s, curves, probe))
}

/// #9329 PR B: the many-layer document with a small layer added directly above `mid`,
/// overlapping it. Returns the session, `mid` and the neighbour.
fn reorder_doc(w: u32, h: u32, n: usize) -> Res<(Session, u64, u64)> {
    let (mut s, mid) = many_layers_doc(w, h, n)?;
    let mb = layer_bounds(&s, mid)?;
    exec(&mut s, "layer.select", json!({"layer": mid}))?;
    exec(&mut s, "layer.new.layer", json!({"name": "neighbour"}))?;
    let next = active_layer(&s)?;
    exec(&mut s, "select.rect", json!({"x": mb.x0 + mb.size().width as i32 / 3, "y": mb.y0 + mb.size().height as i32 / 3, "width": w / 10, "height": h / 10}))?;
    exec(&mut s, "edit.fill", json!({"color": "#3050d0"}))?;
    exec(&mut s, "select.deselect", json!({}))?;
    exec(&mut s, "layer.select", json!({"layer": mid}))?;
    let doc = s.active().ok_or("no document")?.doc.clone();
    let share = coverage(&doc, mb);
    if share > 0.02 {
        return Err(format!("path check: the layer covers {:.2} % of the canvas, not <= 2 %", share * 100.0));
    }
    if top_index(&s, next)? != top_index(&s, mid)? + 1 {
        return Err("path check: the neighbour is not directly above the layer".into());
    }
    if layer_bounds(&s, next)?.intersect(&mb).is_empty() {
        return Err("path check: the layer does not overlap the neighbour it passes".into());
    }
    Ok((s, mid, next))
}

/// #9329: the redraw area of edits where redrawing the whole document is the expensive cliff
/// (PR A: full-canvas layers; PR B: a masked adjustment mid-stack and a reorder). Each row checks it hits that path and prints `refresh px`.
fn redraw_area_scenarios(b: &mut Bench, sz: &Sizes) {
    let undo = "undo a brush dab on a full-canvas 16-bit 15000x10000 layer + refresh";
    if b.wanted(undo) {
        b.current = Some(undo.to_string());
        let (w, h) = sz.huge16;
        match full_layer_doc(w, h, 16) {
            Err(e) => b.errors.push((undo.to_string(), e)),
            Ok((mut s, _)) => {
                let _ = b.refresh(&s, true);
                // Two 1.2 GB layers and, before the fix, a 150 MP refresh per sample.
                let reps = b.reps.min(5);
                b.time(undo, &mut s, reps, true, |b, s, i| {
                    let (x, y) = (200 + (i as u32 * 97) % (w - 400), 200 + (i as u32 * 61) % (h - 400));
                    exec(s, "paint.stroke", json!({"points": [[x, y]], "size": 60, "hardness": 0.8, "color": "#c03020"}))?;
                    b.refresh(s, false)?;
                    let before = s.active().ok_or("no document")?.doc.clone();
                    let t = Instant::now();
                    exec(s, "edit.undo", json!({}))?;
                    let took = b.after_cmd(s, t, false)?;
                    b.px.borrow_mut().push(b.last_px.get());
                    let after = s.active().ok_or("no document")?.doc.clone();
                    if photocraft_engine::layer_multi_cmds::step_damage(&before, &after).is_some_and(|r| r.is_empty()) {
                        return Err("path check: the undo changed no pixels".into());
                    }
                    Ok(took)
                });
            }
        }
    }

    let fill = "fill a 2 % selection on a full-canvas 24 MP layer + refresh";
    if b.wanted(fill) {
        b.current = Some(fill.to_string());
        let (w, h) = sz.big_photo;
        let built = full_layer_doc(w, h, 8).and_then(|(mut s, layer)| {
            exec(&mut s, "select.rect", json!({"x": w / 3, "y": h / 3, "width": w / 8, "height": h / 8}))?;
            let doc = s.active().ok_or("no document")?.doc.clone();
            let sel = doc.selection.as_ref().map(|m| m.content_bounds()).ok_or("no selection")?;
            let share = coverage(&doc, sel);
            if share > 0.02 {
                return Err(format!("path check: the selection covers {:.2} % of the canvas, not <= 2 %", share * 100.0));
            }
            Ok((s, layer))
        });
        match built {
            Err(e) => b.errors.push((fill.to_string(), e)),
            Ok((mut s, _)) => {
                let _ = b.refresh(&s, true);
                let reps = b.reps;
                b.time(fill, &mut s, reps, true, |b, s, i| {
                    // The colour alternates, so every sample changes pixels.
                    let color = if i % 2 == 0 { "#20c040" } else { "#c02040" };
                    let before = s.active().ok_or("no document")?.doc.clone();
                    let t = Instant::now();
                    exec(s, "edit.fill", json!({"color": color}))?;
                    let took = b.after_cmd(s, t, false)?;
                    b.px.borrow_mut().push(b.last_px.get());
                    let after = s.active().ok_or("no document")?.doc.clone();
                    if photocraft_engine::layer_multi_cmds::step_damage(&before, &after).is_some_and(|r| r.is_empty()) {
                        return Err("path check: the fill changed no pixels".into());
                    }
                    Ok(took)
                });
            }
        }
    }

    let toggle = "toggle a masked adjustment mid-stack in the layered document + refresh";
    if b.wanted(toggle) {
        b.current = Some(toggle.to_string());
        let (w, h) = sz.layered;
        match masked_curves_doc(w, h) {
            Err(e) => b.errors.push((toggle.to_string(), e)),
            Ok((mut s, curves, _)) => {
                let _ = b.refresh(&s, true);
                let reps = b.reps;
                b.time(toggle, &mut s, reps, true, |b, s, i| {
                    let t = Instant::now();
                    exec(s, "layer.setProps", json!({"layer": curves, "visible": i % 2 == 1}))?;
                    let took = ms(t) + b.refresh(s, false)?;
                    b.px.borrow_mut().push(b.last_px.get());
                    Ok(took)
                });
            }
        }
    }

    let reorder = "bring forward / send backward a small layer in the many-layer document + refresh";
    if b.wanted(reorder) {
        b.current = Some(reorder.to_string());
        let (w, h) = sz.layered;
        match reorder_doc(w, h, sz.many_layers) {
            Err(e) => b.errors.push((reorder.to_string(), e)),
            Ok((mut s, mid, _)) => {
                let _ = b.refresh(&s, true);
                let reps = b.reps;
                b.time(reorder, &mut s, reps, true, |b, s, i| {
                    let before = top_index(s, mid)?;
                    let cmd = if i % 2 == 0 { "layer.arrange.bringForward" } else { "layer.arrange.sendBackward" };
                    let t = Instant::now();
                    exec(s, cmd, json!({"layer": mid}))?;
                    let took = ms(t) + b.refresh(s, false)?;
                    b.px.borrow_mut().push(b.last_px.get());
                    if top_index(s, mid)? == before {
                        return Err("path check: the layer's index did not change".into());
                    }
                    Ok(took)
                });
            }
        }
    }

    let paste = "app frame after Paste Into on 24 MP (CPU canvas)";
    if b.wanted(paste) {
        let (w, h) = sz.big_photo;
        paste_into_frame_scenario(b, paste, w, h);
    }
}

/// #9329 PR C: the whole app (kittest harness, CPU canvas) with a 24 MP photo. Each sample runs
/// Paste Into a 5 % selection (untimed, after a frame that shows the selection), then times the
/// next frame, then undoes the paste and the selection (untimed). Paste Into is a compound command (several
/// revisions), so the frame's refresh goes through the real `damage_since` path.
fn paste_into_frame_scenario(b: &mut Bench, name: &str, w: u32, h: u32) {
    // 0.224² ≈ 5 % of the canvas.
    let sel = json!({"x": w / 2, "y": h / 2, "width": w * 224 / 1000, "height": h * 224 / 1000});
    let built = open_photo(w, h).and_then(|mut s| {
        exec(&mut s, "select.rect", json!({"x": w / 10, "y": h / 10, "width": w / 5, "height": h / 5}))?;
        exec(&mut s, "edit.copy", json!({}))?;
        Ok(s)
    });
    let mut s = match built {
        Ok(s) => s,
        Err(e) => return b.errors.push((name.into(), e)),
    };
    let doc = std::mem::take(&mut s);
    let mut harness = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(4).build_eframe(move |cc| {
        photocraft_ui_egui::PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        photocraft_ui_egui::PhotocraftApp::with_context(cc.egui_ctx.clone(), doc, photocraft_ui_egui::Services::default())
    });
    // Warm up: first frames build the canvas cache of the 24 MP document.
    harness.run_steps(6);
    b.current = Some(name.to_string());
    b.sampler.reset();
    b.px.borrow_mut().clear();
    let mut samples = Vec::new();
    let run = (|| -> Res<()> {
        let layers = |h: &egui_kittest::Harness<'_, Box<photocraft_ui_egui::PhotocraftApp>>| h.state().session.active().map(|d| d.doc.layers.len());
        let base_layers = layers(&harness);
        let past = |h: &egui_kittest::Harness<'_, Box<photocraft_ui_egui::PhotocraftApp>>| h.state().session.active().map(|d| d.history.past_len());
        let base_past = past(&harness);
        for i in 0..=b.reps.max(1) {
            let rev = |h: &egui_kittest::Harness<'_, Box<photocraft_ui_egui::PhotocraftApp>>| h.state().session.active().map(|d| d.revision);
            // Untimed: Paste Into turns the selection into the pasted layer's
            // mask, so each sample re-creates the same ~5 % selection (the
            // clipboard is not consumed), and shows it for a frame, as the app
            // does between a selection and the next command. Without that frame
            // the canvas would last have shown the revision before `select.rect`,
            // two commands back, and redraw everything whatever Paste Into reports.
            harness.state_mut().run("select.rect", sel.clone())?;
            harness.step();
            let before = rev(&harness).ok_or("no document")?;
            harness.state_mut().run("edit.pasteSpecial.pasteInto", json!({}))?;
            let after = rev(&harness).ok_or("no document")?;
            // The path claim: a multi-revision command.
            if after < before + 2 {
                return Err(format!("path check: Paste Into moved revision by {}, not >= 2", after - before));
            }
            harness.state_mut().perf.last_refresh_px = 0;
            let t = Instant::now();
            harness.step();
            let took = ms(t);
            let px = harness.state().perf.last_refresh_px;
            if px == 0 {
                return Err("path check: the frame after Paste Into recorded no refresh".into());
            }
            // Untimed: undo the paste and then the selection (one history step each), so every
            // sample pastes onto the same document rather than onto the layers earlier samples
            // pasted, and starts from the same history rather than one more selection state per
            // sample. The next sample's selection frame shows the undone document before its timer.
            harness.state_mut().run("edit.undo", json!({}))?;
            if layers(&harness) != base_layers {
                return Err("path check: undoing Paste Into did not restore the layer stack".into());
            }
            harness.state_mut().run("edit.undo", json!({}))?;
            if past(&harness) != base_past {
                return Err("path check: undoing Paste Into and the selection did not restore the history".into());
            }
            // Sample 0 is the warm-up.
            if i > 0 {
                samples.push(took);
                b.px.borrow_mut().push(px);
            }
        }
        Ok(())
    })();
    // The rows' document handle: the harness's session.
    let st = std::mem::take(&mut harness.state_mut().session);
    b.record(name, &st, &samples, &[], run);
}

/// The share of a surface's stored tiles that are its own (not one shared tile standing for
/// many, as a solid fill or `Surface::share_uniform_tiles` leaves them).
fn distinct_tile_share(surf: &Surface) -> f64 {
    let distinct: std::collections::HashSet<_> = surf.tiles().map(|(_, t)| std::sync::Arc::as_ptr(t)).collect();
    distinct.len() as f64 / surf.tile_count().max(1) as f64
}

/// `move_ui::LIVE_LIMIT`: a Move drag of layers storing more than this shows a snapshot instead
/// of copying them for every frame.
const MOVE_LIVE_LIMIT: u64 = 512 << 20;

/// #9332: a layer of photo pixels (every tile its own, unlike the solid fills P14 and the
/// full-canvas drag rows move, which `Surface::translated` shares as one tile), copied from the
/// Background of a 36 MP photo (Layer via Copy) in a two-layer document: moved by a command,
/// a simulated live-move copy of it plus canvas refresh (the engine move and refresh `drag_frame`
/// calls directly, not the Move tool's input routing or a full UI frame), and the photo pasted
/// into its layer mask.
fn photo_layer_scenarios(b: &mut Bench, sz: &Sizes) {
    let mv = "move photo layer 36 MP + refresh";
    let drag = "simulated live-move copy + canvas refresh, 36 MP photo layer";
    let paste = "paste 36 MP into a layer mask + refresh";
    if !b.wanted(mv) && !b.wanted(drag) && !b.wanted(paste) {
        return;
    }
    let first = [mv, drag, paste].into_iter().find(|n| b.wanted(n)).unwrap_or(mv);
    b.current = Some(first.to_string());
    let (w, h) = sz.photo_36mp;
    let built = open_photo(w, h).and_then(|mut s| {
        exec(&mut s, "layer.new.layerViaCopy", json!({}))?;
        let layer = active_layer(&s)?;
        let doc = &s.active().ok_or("no document")?.doc;
        let surf = doc.layer(photocraft_doc::LayerId(layer)).and_then(photocraft_doc::Layer::surface).ok_or("the copy has no pixels")?;
        let share = distinct_tile_share(surf);
        if share < 0.9 {
            return Err(format!("path check: only {:.0} % of the photo layer's tiles are its own, not >= 90 %", share * 100.0));
        }
        if doc.layers.len() != 2 {
            return Err(format!("path check: the document has {} layers, not 2", doc.layers.len()));
        }
        Ok((s, layer))
    });
    let (mut s, layer) = match built {
        Ok(v) => v,
        Err(e) => return b.errors.push((first.to_string(), e)),
    };
    let _ = b.refresh(&s, true);
    let reps = b.reps;

    // Each sample moves from the same place: the move is undone (untimed), so History doesn't
    // grow with the reps and later rows start from the same document.
    b.time(mv, &mut s, reps, true, |b, s, _| {
        let before = s.active().ok_or("no document")?.doc.clone();
        let t = Instant::now();
        exec(s, "layer.translate", json!({"layer": layer, "dx": 7, "dy": 3}))?;
        let took = b.after_cmd(s, t, false)?;
        let after = s.active().ok_or("no document")?.doc.clone();
        if photocraft_engine::layer_multi_cmds::step_damage(&before, &after).is_some_and(|r| r.is_empty()) {
            return Err("path check: the move changed no pixels".into());
        }
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(took)
    });

    if b.wanted(drag) {
        // The live path: each frame copies the layer (`move_ui::display_doc`), not a snapshot.
        let stored = s
            .active()
            .and_then(|st| st.doc.layer(photocraft_doc::LayerId(layer)))
            .and_then(photocraft_doc::Layer::surface)
            .map(|surf| photocraft_raster::stored_tiles_bytes(surf.tile_count() as u64, &surf.format()));
        match stored {
            Some(bytes) if bytes < MOVE_LIVE_LIMIT => {
                let _ = b.refresh(&s, true);
                b.time(drag, &mut s, reps, true, |b, s, i| b.drag_frame(s, layer, i));
            }
            Some(bytes) => b.errors.push((drag.to_string(), format!("path check: the layer stores {} MB, past the live drag limit", bytes >> 20))),
            None => b.errors.push((drag.to_string(), "the photo layer has no pixels".into())),
        }
    }

    if !b.wanted(paste) {
        return;
    }
    // The clipboard holds the whole photo; the copy layer gets a hide-all mask, which each
    // sample's paste fills with the photo's luminosity (`fill_cmds::composite_over`) and then
    // undoes, untimed.
    b.current = Some(paste.to_string());
    let ready = (|| -> Res<()> {
        exec(&mut s, "layer.select", json!({"layer": layer}))?;
        exec(&mut s, "select.all", json!({}))?;
        exec(&mut s, "edit.copy", json!({}))?;
        exec(&mut s, "select.deselect", json!({}))?;
        exec(&mut s, "layer.layerMask.hideAll", json!({}))?;
        Ok(())
    })();
    if let Err(e) = ready {
        return b.errors.push((paste.to_string(), e));
    }
    let _ = b.refresh(&s, true);
    let mask_at = |s: &Session, x: i32, y: i32| -> Res<f32> {
        let doc = &s.active().ok_or("no document")?.doc;
        let l = doc.layer(photocraft_doc::LayerId(layer)).ok_or("no photo layer")?;
        Ok(l.mask.as_ref().ok_or("the photo layer has no mask")?.value(x, y))
    };
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    b.time(paste, &mut s, reps.min(5), true, |b, s, _| {
        let layers = s.active().ok_or("no document")?.doc.layers.len();
        let t = Instant::now();
        let r = exec(s, "edit.paste", json!({"target": "mask"}))?;
        let took = b.after_cmd(s, t, false)?;
        if r.get("target").and_then(Value::as_str) != Some("mask") || s.active().ok_or("no document")?.doc.layers.len() != layers {
            return Err("path check: the paste did not go into the mask".into());
        }
        if mask_at(s, cx, cy)? <= 0.0 {
            return Err("path check: the paste left the hide-all mask unchanged".into());
        }
        exec(s, "edit.undo", json!({}))?;
        b.refresh(s, false)?;
        Ok(took)
    });
}
