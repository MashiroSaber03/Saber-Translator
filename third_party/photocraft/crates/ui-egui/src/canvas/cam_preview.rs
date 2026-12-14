//! Content-Aware Move's Transform On Drop box shown with the result: once the box rests for a
//! moment, the move is computed as a background job
//! ([`photocraft_engine::retouch_cmds::content_aware_move_preview`]: a smaller sampling window than
//! the command) and the canvas shows the document with it. A selection too large to solve at once
//! shows a coarse result first (solved scaled down), then the exact one, computed as a second job.
//! Any change of the offset, scale or rotation cancels the jobs and starts the wait again, so the
//! UI never waits for the blend (not available on wasm: no threads).
//!
//! During a drag the canvas keeps the source and shows a copy of the selected pixels at the
//! pointer's offset ([`drag_doc`], #12195); the outline follows and the tool's readout shows the
//! offset (`tools::retouch`). Enter, or a release with Transform On Drop off, runs the exact
//! `paint.contentAwareMove`. The document is untouched until then.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};

use craft::imaging::ui::live_preview::{LivePreview, PreviewKey, PreviewLane, PreviewSession, settings_hash};
use craft::ui::canvas::PixelRect;
use photocraft_doc::{DocId, Document, LayerId};
use photocraft_engine::jobs::JobCtx;
use photocraft_engine::retouch_cmds::ContentAwarePreview;
use photocraft_geom::Rect;
use serde_json::Value;

use crate::PhotocraftApp;
use crate::state::Tool;

/// How long (s) the move must stay unchanged before a preview is computed.
const SETTLE_S: f64 = 0.15;

struct Running {
    key: PreviewKey,
    ctx: JobCtx,
    rx: Receiver<photocraft_engine::Result<Document>>,
    /// Test-only notification sent after this worker publishes its real result.
    #[cfg(test)]
    finished: Receiver<()>,
    /// The full-resolution job that follows a coarse one.
    refine: Option<ContentAwarePreview>,
    /// This job refines a coarse preview already shown: its failure leaves that one shown.
    refining: bool,
}

pub(crate) struct CamPreview {
    /// The session (document, revision, active layer) and the settle time of the move's keys.
    live: LivePreview,
    /// The key of the params the move has now.
    key: PreviewKey,
    /// The key whose preview failed (a locked layer, say): not tried again.
    failed: Option<PreviewKey>,
    running: Option<Running>,
    /// The latest finished preview, with the key it shows under: `key.stage(1)` for a coarse result, the key itself
    /// for the exact one.
    shown: Option<(PreviewKey, Arc<Document>)>,
}

impl CamPreview {
    fn stop(&mut self) {
        if let Some(r) = self.running.take() {
            r.ctx.cancel();
        }
    }

    /// Whether the shown result is of `key`'s move, coarse or exact: an older one would show a wrong place.
    fn shows(&self, key: PreviewKey) -> bool {
        self.shown.as_ref().is_some_and(|s| s.0 == key || s.0 == key.stage(1))
    }
}

impl Drop for CamPreview {
    fn drop(&mut self) {
        self.stop();
    }
}

/// `paint.contentAwareMove`'s params for what the pointer or the box has now; `None` without a
/// move to preview.
fn wanted(app: &mut PhotocraftApp) -> Option<Value> {
    if app.ui.tool != Tool::ContentAwareMove || cfg!(target_arch = "wasm32") {
        return None;
    }
    // A drag keeps the source and paints a copy (`drag_doc`). The filled result
    // is only for the Transform On Drop box.
    let t = app.ui.cam_transform.as_ref()?;
    let place = crate::cam_transform::placement(t)?;
    if place.offset == [0, 0] && place.is_plain_move() {
        return None;
    }
    Some(crate::cam_transform::params(app, &place))
}

/// The document to show for the move on document `idx`: with the move applied, once its preview
/// has been computed for the current offset and transform. The move settles on the pass's time.
pub(crate) fn display_doc(app: &mut PhotocraftApp, idx: usize) -> Option<(Arc<Document>, u64)> {
    if app.session.active_index() != Some(idx) {
        return None;
    }
    if let Some(shown) = drag_doc(app) {
        return Some(shown);
    }
    let now = app.ctx().input(|i| i.time) * 1000.0;
    step(app, now)
}

/// The most pixels a drag copies: a larger selection drags its outline and readout only.
const DRAG_COPY_LIMIT: u64 = 8_000_000;

/// A Content-Aware Move drag shown live: the document keeps the source, and a copy of the active
/// layer's selected pixels sits at the pointer's offset, over what is there.
pub(crate) struct CamDrag {
    doc: DocId,
    revision: u64,
    /// The document, revision and active layer; each offset shown is a key recorded with the area
    /// its copy covers.
    live: LivePreview,
    /// The selected pixels in straight RGBA, alpha scaled by the selection, and their area. `None`
    /// with nothing to copy or a selection past [`DRAG_COPY_LIMIT`].
    copy: Option<(Rect, Vec<[f32; 4]>)>,
    /// The offset shown, its key and the document with the copy there.
    shown: Option<([i32; 2], PreviewKey, Arc<Document>)>,
    /// What the copy was taken for: the release target and Sample All Layers. Another one (⌘\ to the mask, say) takes
    /// the copy again and drops the shown document.
    source: Value,
}

/// The offset of the Content-Aware Move drag of the selection in progress (not a lasso, not the
/// Transform On Drop box).
pub(crate) fn drag_offset(app: &mut PhotocraftApp) -> Option<[i32; 2]> {
    if app.ui.tool != Tool::ContentAwareMove || app.ui.cam_transform.is_some() {
        return None;
    }
    let retouch = &app.canvas_tools.retouch;
    let press = retouch.press().filter(|p| p.tool == Tool::ContentAwareMove)?;
    let (start, mods, end) = (press.start, press.modifiers, retouch.last_point());
    if !crate::retouch_ui::patch_drags_selection(app, start, mods) {
        return None;
    }
    Some(crate::retouch_ui::patch_offset(app, start, end))
}

/// The readout beside the pointer for a drag by `offset`: an arrow for each direction and the
/// distance, as the Move tool shows it.
pub(crate) fn drag_readout(offset: [i32; 2]) -> [(&'static str, String); 2] {
    let x = if offset[0] < 0 { "←" } else { "→" };
    let y = if offset[1] < 0 { "↑" } else { "↓" };
    [(x, format!("{} px", offset[0].unsigned_abs())), (y, format!("{} px", offset[1].unsigned_abs()))]
}

/// The active document while a Content-Aware Move drag is under way: the source kept, a copy of
/// the selected pixels at the offset. `None` without such a drag, at offset (0, 0), or when there
/// is nothing to copy.
fn drag_doc(app: &mut PhotocraftApp) -> Option<(Arc<Document>, u64)> {
    let Some(offset) = drag_offset(app) else {
        app.cam_drag = None;
        return None;
    };
    let st = app.session.active()?;
    let (doc_id, revision, b) = (st.doc.id, st.revision, st.doc.bounds());
    let session = PreviewSession::new(doc_id.0, revision, st.active_layer.map_or(0, |l| l.0 + 1));
    // The surface release edits: the layer's pixels, or its mask or a channel when one is targeted.
    let target = target_params(app);
    let source = serde_json::json!({"target": target["target"], "sampleAll": app.ui.tool_options.sample_all.content_aware_move});
    if app.cam_drag.as_ref().is_none_or(|d| d.live.session() != Some(session) || d.source != source) {
        let mut live = LivePreview::new(PreviewLane::Tool);
        live.begin(session, PixelRect::new(b.x0, b.y0, b.x1, b.y1));
        let copy = drag_copy(app);
        app.cam_drag = Some(CamDrag { doc: doc_id, revision, live, copy, shown: None, source });
    }
    if offset == [0, 0] {
        return None;
    }
    let now_s = app.ctx().input(|i| i.time);
    // The colour channels the move keeps itself to, as release applies them.
    let colors = photocraft_engine::color_channels::target(&app.session, &target).ok().flatten();
    let d = app.cam_drag.as_mut()?;
    if d.shown.as_ref().is_none_or(|s| s.0 != offset) {
        let (area, pixels) = d.copy.as_ref()?;
        let st = app.session.active()?;
        let (doc, changed) = with_copy(&st.doc, st.active_layer?, &target, colors, *area, pixels, offset)?;
        // Duotone documents display through their inks.
        let doc = photocraft_engine::mode_cmds::display_document(&doc).unwrap_or(doc);
        // What the copy was taken for is part of the key: a copy taken again at the same offset redraws.
        let source_key = d.source.to_string();
        let settings = settings_hash(&[b"drag", source_key.as_bytes(), &offset[0].to_le_bytes(), &offset[1].to_le_bytes()]);
        let key = d.live.key_in(settings, now_s, PixelRect::new(changed.x0, changed.y0, changed.x1, changed.y1));
        d.shown = Some((offset, key, Arc::new(doc)));
    }
    let (_, key, doc) = d.shown.as_ref()?;
    Some((doc.clone(), key.raw()))
}

/// `paint.contentAwareMove`'s target for the active layer, as release sends it.
fn target_params(app: &PhotocraftApp) -> Value {
    serde_json::json!({"target": crate::canvas::paint_target(app)})
}

/// The pixels release moves, under the selection, alpha scaled by its coverage, and their area: the targeted surface
/// (the layer's pixels, mask or a channel), or with Sample All Layers on a pixel target the visible composite.
fn drag_copy(app: &mut PhotocraftApp) -> Option<(Rect, Vec<[f32; 4]>)> {
    let st = app.session.active()?;
    let (key, sel, canvas) = (u64::MAX - st.doc.id.0, st.doc.selection.clone()?, st.doc.bounds());
    let area = app.cached_bounds(key, &sel).intersect(&canvas);
    if area.is_empty() || u64::from(area.width()) * u64::from(area.height()) > DRAG_COPY_LIMIT {
        return None;
    }
    let target = target_params(app);
    let all_layers = app.ui.tool_options.sample_all.content_aware_move
        && photocraft_engine::channel_cmds::target_of(&target) == photocraft_engine::channel_cmds::Target::Pixels;
    let st = app.session.active()?;
    let w = area.width() as usize;
    let mut pixels = if all_layers {
        photocraft_compose::render(&st.doc, area).into_px()
    } else {
        let surf = photocraft_engine::channel_cmds::read_target_surface(&st.doc, st.active_layer, &target).ok()?;
        let mut pixels = vec![[0.0f32; 4]; w * area.height() as usize];
        surf.read_rgba_into(area, &mut pixels);
        pixels
    };
    let mut cover = vec![0.0f32; w];
    for (row, y) in pixels.chunks_exact_mut(w).zip(area.y0..area.y1) {
        sel.sample_row_strided(y, area.x0, 1, 0, &mut cover);
        for (px, c) in row.iter_mut().zip(&cover) {
            px[3] = px[3].clamp(0.0, 1.0) * c.clamp(0.0, 1.0);
        }
    }
    Some((area, pixels))
}

/// `doc` with `pixels` (of `area`, straight RGBA) composited over layer `layer`'s surface that `target` names at
/// `offset`, and the area that changed; with `colors`, only those colour channels change. `None` when the copy lands
/// off the canvas or there is no such surface.
fn with_copy(
    doc: &Document,
    layer: LayerId,
    target: &Value,
    colors: Option<photocraft_engine::color_channels::ColorChannels>,
    area: Rect,
    pixels: &[[f32; 4]],
    offset: [i32; 2],
) -> Option<(Document, Rect)> {
    let to = area.translate(offset[0], offset[1]).intersect(&doc.bounds());
    if to.is_empty() {
        return None;
    }
    let before = photocraft_engine::channel_cmds::read_target_surface(doc, Some(layer), target).ok()?.clone();
    let mut doc = doc.clone();
    let (surf, _) = photocraft_engine::channel_cmds::target_surface(&mut doc, Some(layer), target).ok()?;
    let fmt = surf.format();
    let (w, h, aw) = (to.width() as usize, to.height() as usize, area.width() as usize);
    let (sx0, sy0) = (usize::try_from(to.x0 - offset[0] - area.x0).ok()?, usize::try_from(to.y0 - offset[1] - area.y0).ok()?);
    // The output begins with the destination's native samples. They are already straight RGBA
    // for an RGB layer with alpha, so that path can blend each pixel without a second buffer.
    let under = (fmt.mode != photocraft_doc::ColorMode::Rgb || !fmt.alpha).then(|| {
        let mut rgba = vec![[0.0; 4]; w * h];
        surf.read_rgba_into(to, &mut rgba);
        rgba
    });
    // Pixels the copy does not reach keep their own samples (a CMYK or Lab layer would not survive
    // a trip through RGB).
    let mut out = surf.read_region(to);
    let n = fmt.channels();
    for y in 0..h {
        for x in 0..w {
            let s = pixels[(sy0 + y) * aw + sx0 + x];
            if s[3] <= 0.0 {
                continue;
            }
            let pixel = y * w + x;
            let i = pixel * n;
            let dst = &mut out[i..i + n];
            let d = under.as_ref().map_or_else(|| photocraft_raster::to_rgba(&fmt, dst), |rgba| rgba[pixel]);
            let a = s[3] + d[3] * (1.0 - s[3]);
            let c = |i: usize| (s[i] * s[3] + d[i] * d[3] * (1.0 - s[3])) / a;
            photocraft_raster::from_rgba_into(&fmt, [c(0), c(1), c(2), a], dst);
        }
    }
    surf.write_region(to, &out);
    if let Some(colors) = colors {
        photocraft_engine::color_channels::restrict_region(&before, surf, colors, to).ok()?;
    }
    Some((doc, to))
}

/// What changed between the drag's keys `seen` and `now` on document `doc` at `revision`: where
/// the copy was and is. `None` when either key isn't this drag's.
pub(crate) fn drag_damage(app: &PhotocraftApp, doc: DocId, revision: u64, seen: u64, now: u64) -> Option<Rect> {
    let d = app.cam_drag.as_ref().filter(|d| d.doc == doc && d.revision == revision)?;
    if seen == now {
        return None;
    }
    let r = d.live.changed(PreviewKey::from_raw(seen), PreviewKey::from_raw(now))?;
    Some(Rect::new(r.x0, r.y0, r.x1, r.y1))
}

/// Whether the canvas shows a Content-Aware Move drag's copy.
pub(crate) fn drag_showing(app: &PhotocraftApp) -> bool {
    app.cam_drag.as_ref().is_some_and(|d| d.shown.is_some())
}

/// One pass at `now` (ms): the keys take seconds, the clock of [`LivePreview`].
fn step(app: &mut PhotocraftApp, now: f64) -> Option<(Arc<Document>, u64)> {
    let now_s = now / 1000.0;
    let Some(params) = wanted(app) else {
        app.cam_preview = None;
        return None;
    };
    let st = app.session.active()?;
    let session = PreviewSession::new(st.doc.id.0, st.revision, st.active_layer.map_or(0, |l| l.0 + 1));
    let b = st.doc.bounds();
    if app.cam_preview.as_ref().is_some_and(|p| p.live.session() != Some(session)) {
        app.cam_preview = None;
    }
    let p = app.cam_preview.get_or_insert_with(|| CamPreview {
        live: LivePreview::new(PreviewLane::Tool),
        key: PreviewKey::NONE,
        failed: None,
        running: None,
        shown: None,
    });
    p.live.begin(session, PixelRect::new(b.x0, b.y0, b.x1, b.y1));
    let key = p.live.key(settings_hash(&[params.to_string().as_bytes()]), now_s);
    if p.key != key {
        p.key = key;
        // What is computing is already out of date.
        if p.running.as_ref().is_some_and(|r| r.key != key) {
            p.stop();
        }
    }
    if let Some(r) = &p.running {
        match r.rx.try_recv() {
            Ok(result) => {
                let r = p.running.take();
                match (result, r) {
                    (Ok(d), Some(r)) => {
                        // Duotone documents display through their inks.
                        let d = photocraft_engine::mode_cmds::display_document(&d).unwrap_or(d);
                        // A coarse result shows under its stage key while the exact one follows.
                        let shown_key = if r.refine.is_some() { r.key.stage(1) } else { r.key };
                        p.shown = Some((shown_key, Arc::new(d)));
                        if let Some(job) = r.refine {
                            p.running = spawn(job, r.key, true);
                        }
                    }
                    // A failed refinement leaves the coarse result shown.
                    (_, Some(r)) if r.refining => {}
                    (_, Some(r)) => p.failed = Some(r.key),
                    _ => {}
                }
            }
            Err(TryRecvError::Disconnected) => {
                if let Some(r) = p.running.take().filter(|r| !r.refining) {
                    p.failed = Some(r.key);
                }
            }
            Err(TryRecvError::Empty) => {}
        }
    }
    let settled = !p.live.settling(now_s, SETTLE_S);
    // A coarse result whose refinement failed counts as done: it stays shown.
    let done = p.shows(key);
    if settled && !done && p.running.is_none() && p.failed != Some(key) {
        match start(app, &params, key) {
            Some(r) => app.cam_preview.as_mut()?.running = Some(r),
            None => app.cam_preview.as_mut()?.failed = Some(key),
        }
    }
    let p = app.cam_preview.as_ref()?;
    // Only a preview of the move as it is now.
    let (shown_key, d) = p.shown.as_ref().filter(|_| p.shows(key))?;
    Some((d.clone(), shown_key.raw()))
}

/// Compute the preview of `params` on a worker thread.
fn start(app: &PhotocraftApp, params: &Value, key: PreviewKey) -> Option<Running> {
    let job = photocraft_engine::retouch_cmds::content_aware_move_preview(&app.session, params).ok()?;
    spawn(job, key, false)
}

/// Run `job` on a worker thread (`refining` a coarse preview already shown).
fn spawn(job: ContentAwarePreview, key: PreviewKey, refining: bool) -> Option<Running> {
    let refine = job.refine();
    let ctx = JobCtx::new();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = ctx.clone();
    #[cfg(test)]
    let (finished_tx, finished) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("cam-preview".into())
        .spawn(move || {
            let _ = tx.send(job.run(&worker).map(|(d, _)| d));
            #[cfg(test)]
            let _ = finished_tx.send(());
        })
        .ok()?;
    Some(Running {
        key,
        ctx,
        rx,
        #[cfg(test)]
        finished,
        refine,
        refining,
    })
}

/// Whether the canvas shows a preview.
pub(crate) fn showing(app: &PhotocraftApp) -> bool {
    app.cam_preview.as_ref().is_some_and(|p| p.shows(p.key))
}

#[cfg(test)]
#[path = "cam_drag_preview_tests.rs"]
mod cam_drag_preview_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::{ToolEvent, tool_event};
    use serde_json::json;

    /// The settle time in ms, the clock of `step`.
    const SETTLE_MS: f64 = SETTLE_S * 1000.0;

    fn blue(d: &Document, x: i32, y: i32) -> bool {
        d.layers[0].surface().unwrap().rgba(x, y)[0] < 0.5
    }

    #[test]
    fn the_drag_keeps_the_document_and_release_commits_the_move() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 100, "height": 60})).unwrap();
        app.run("paint.pencil", json!({"points": [[16, 30], [28, 30]], "size": 4, "color": "#0000ff"})).unwrap();
        app.run("select.lasso", json!({"points": [[6, 14], [38, 14], [38, 46], [6, 46]]})).unwrap();
        app.ui.tool = Tool::ContentAwareMove;
        app.ui.tool_options.cam_transform_on_drop = false;
        let m = egui::Modifiers::NONE;
        let steps = app.session.active().unwrap().history.past_len();

        tool_event(&mut app, ToolEvent::Down { x: 22.0, y: 30.0, pressure: 1.0 }, m);
        assert!(step(&mut app, 0.0).is_none() && app.cam_preview.is_none());
        tool_event(&mut app, ToolEvent::Move { x: 72.0, y: 30.0, pressure: 1.0 }, m);
        // Resting no longer swaps in the filled result: the source stays as the document.
        assert!(step(&mut app, 1000.0).is_none() && app.cam_preview.is_none());
        assert!(step(&mut app, 1000.0 + SETTLE_MS).is_none() && app.cam_preview.is_none());
        let doc = app.session.active().unwrap().doc.clone();
        assert!(blue(&doc, 22, 30) && !blue(&doc, 72, 30), "the document is untouched");
        assert_eq!(app.session.active().unwrap().history.past_len(), steps);

        tool_event(&mut app, ToolEvent::Up { x: 72.0, y: 30.0 }, m);
        assert!(step(&mut app, 1000.0 + SETTLE_MS + 10.0).is_none() && app.cam_preview.is_none());
        let doc = app.session.active().unwrap().doc.clone();
        assert!(blue(&doc, 72, 30) && !blue(&doc, 22, 30), "release still runs the move");
        assert_eq!(app.session.journal.last().map(|(id, p)| (id.as_str(), p["offset"].clone())), Some(("paint.contentAwareMove", json!([50, 0]))));
        assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1);
    }

    #[test]
    fn the_transform_on_drop_box_previews_the_dropped_patch() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 100, "height": 60})).unwrap();
        app.run("paint.pencil", json!({"points": [[16, 30], [28, 30]], "size": 4, "color": "#0000ff"})).unwrap();
        app.run("select.lasso", json!({"points": [[6, 14], [38, 14], [38, 46], [6, 46]]})).unwrap();
        app.ui.tool = Tool::ContentAwareMove;
        app.ui.tool_options.cam_transform_on_drop = true;
        let m = egui::Modifiers::NONE;
        tool_event(&mut app, ToolEvent::Down { x: 22.0, y: 30.0, pressure: 1.0 }, m);
        tool_event(&mut app, ToolEvent::Move { x: 72.0, y: 30.0, pressure: 1.0 }, m);
        tool_event(&mut app, ToolEvent::Up { x: 72.0, y: 30.0 }, m);
        assert!(crate::cam_transform::active(&app));
        let mut now = 0.0;
        let (preview, _) = wait_for(&mut app, &mut now, 0).expect("the box shows the result");
        assert!(blue(&preview, 72, 30) && !blue(&preview, 22, 30));
        // Cancelling the box drops the preview.
        crate::cam_transform::cancel(&mut app);
        assert!(step(&mut app, now + 1.0).is_none() && app.cam_preview.is_none());
    }

    /// Wait for the specific worker to publish its result, then let the normal non-blocking
    /// `step` path consume it. Coverage instrumentation can make a solve much slower than a
    /// fixed polling loop; the watchdog bounds a stuck worker without setting its expected speed. Returns the first
    /// shown result whose key is not `skip` (a raw key; 0 takes any).
    fn wait_for(app: &mut PhotocraftApp, now: &mut f64, skip: u64) -> Option<(Arc<Document>, u64)> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
        loop {
            let shown = step(app, *now);
            if shown.as_ref().is_some_and(|s| s.1 != skip) {
                return shown;
            }
            let p = app.cam_preview.as_ref()?;
            if let Some(running) = &p.running {
                let remaining = deadline.checked_duration_since(std::time::Instant::now())?;
                running.finished.recv_timeout(remaining).ok()?;
            } else if shown.is_some() || p.failed == Some(p.key) {
                return None;
            } else if p.live.settling(*now / 1000.0, SETTLE_S) {
                // Advance the simulated settle clock without sleeping in real time.
                *now += SETTLE_MS + 1.0;
            } else {
                return None;
            }
        }
    }

    #[test]
    fn a_large_selection_shows_a_coarse_result_then_the_exact_one() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        // The selection is just past the engine's full-resolution preview budget (256 x 256 pixels), the one condition
        // for the coarse stage; the solve's cost grows with the selection and the canvas, so both stay as small as the
        // move to x 250..507 allows (#15652).
        app.run("file.new", json!({"width": 520, "height": 280})).unwrap();
        app.run("paint.pencil", json!({"points": [[150, 160], [170, 160]], "size": 12, "color": "#0000ff"})).unwrap();
        app.run("select.rect", json!({"x": 10, "y": 10, "width": 257, "height": 256})).unwrap();
        app.ui.tool = Tool::ContentAwareMove;
        app.ui.tool_options.cam_transform_on_drop = true;
        let m = egui::Modifiers::NONE;
        tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, m);
        tool_event(&mut app, ToolEvent::Move { x: 340.0, y: 100.0, pressure: 1.0 }, m);
        assert!(step(&mut app, 0.0).is_none() && app.cam_preview.is_none(), "a drag shows the document, not the filled result");
        tool_event(&mut app, ToolEvent::Up { x: 340.0, y: 100.0 }, m);
        assert!(crate::cam_transform::active(&app), "the box keeps today's result preview");
        let mut now = SETTLE_MS + 1.0;
        // First the coarse result, while the exact one computes.
        let (coarse, first) = wait_for(&mut app, &mut now, 0).expect("a coarse preview");
        assert!(blue(&coarse, 400, 160) && !blue(&coarse, 160, 160), "the coarse preview shows the move");
        let key = app.cam_preview.as_ref().unwrap().key;
        assert_eq!(first, key.stage(1).raw(), "the coarse result shows under the stage key");
        let refining = app.cam_preview.as_ref().unwrap().running.as_ref().is_some_and(|r| r.refining);
        assert!(refining, "the exact result follows");
        // Then the exact one: the command's own result, under the key itself.
        let (exact, second) = wait_for(&mut app, &mut now, first).expect("the exact preview");
        assert_eq!(second, key.raw());
        assert!(app.cam_preview.as_ref().unwrap().running.is_none() && showing(&app));
        assert!(!blue(&app.session.active().unwrap().doc, 400, 160), "the document is untouched");
        crate::cam_transform::commit(&mut app);
        let doc = app.session.active().unwrap().doc.clone();
        let b = doc.bounds();
        assert!(
            exact.layers[0].surface().unwrap().read_region(b) == doc.layers[0].surface().unwrap().read_region(b),
            "the exact preview is what the commit makes"
        );
    }

    #[test]
    fn a_failed_preview_is_not_retried() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 100, "height": 60})).unwrap();
        app.run("select.rect", json!({"x": 6, "y": 14, "width": 32, "height": 32})).unwrap();
        app.run("layer.lockLayers", json!({"pixels": true})).unwrap();
        app.ui.tool = Tool::ContentAwareMove;
        app.ui.tool_options.cam_transform_on_drop = true;
        let m = egui::Modifiers::NONE;
        tool_event(&mut app, ToolEvent::Down { x: 22.0, y: 30.0, pressure: 1.0 }, m);
        tool_event(&mut app, ToolEvent::Move { x: 72.0, y: 30.0, pressure: 1.0 }, m);
        assert!(step(&mut app, 0.0).is_none() && app.cam_preview.is_none(), "a drag does not start the filled preview");
        tool_event(&mut app, ToolEvent::Up { x: 72.0, y: 30.0 }, m);
        assert!(crate::cam_transform::active(&app));
        assert_failed_preview_is_not_retried(&mut app, 0.0);
    }

    #[test]
    fn a_preview_rejected_by_its_worker_is_not_retried() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 128, "height": 64})).unwrap();
        app.run("select.rect", json!({"x": 96, "y": 22, "width": 20, "height": 20, "ellipse": true})).unwrap();
        app.ui.tool = Tool::ContentAwareMove;
        app.ui.tool_options.cam_transform_on_drop = true;
        // The pointer helper renders frames. Hold their clock until the test advances the preview.
        crate::canvas::testing::still_clock(&mut app);
        // The translated bounds reach (127, 0), but the ellipse leaves its bottom-left corner
        // empty. The bounds check passes; the worker's selected-pixel check rejects the drop.
        crate::cam_no_pixels_alert_tests::drag(&mut app, &[[106.0, 32.0], [137.0, -9.0]]);
        assert_eq!(wanted(&mut app).expect("the transform box is active")["offset"], json!([31, -41]));
        let released = app.ctx().input(|input| input.time);
        assert!(step(&mut app, released * 1000.0).is_none());
        let preview = app.cam_preview.as_ref().unwrap();
        assert!(preview.live.settling(released, SETTLE_S), "the preview starts settling at the canvas time");
        assert!(preview.running.is_none(), "the worker waits for the preview to settle");
        let now = released * 1000.0 + SETTLE_MS + 1.0;
        assert!(step(&mut app, now).is_none());
        assert!(app.cam_preview.as_ref().unwrap().running.is_some(), "the landing check must run on a worker");
        assert_failed_preview_is_not_retried(&mut app, now);
    }

    fn assert_failed_preview_is_not_retried(app: &mut PhotocraftApp, mut now: f64) {
        assert!(wait_for(app, &mut now, 0).is_none(), "a failed move shows no preview");
        let p = app.cam_preview.as_ref().unwrap();
        let key = p.key;
        assert!(p.running.is_none() && p.shown.is_none());
        assert_eq!(p.failed, Some(key), "the failed request must be recorded");
        // Resting longer starts nothing new for the same failed request.
        assert!(step(app, now + 1000.0).is_none());
        let p = app.cam_preview.as_ref().unwrap();
        assert_eq!(p.key, key);
        assert!(p.running.is_none(), "the failed key must not start another worker");
    }
}
