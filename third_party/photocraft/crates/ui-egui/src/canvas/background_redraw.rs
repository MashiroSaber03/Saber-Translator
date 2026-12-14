//! Full CPU redraws of the GPU canvas off the UI thread (#4024). When the wgpu compositor can't
//! draw a full refresh (the layers exceed its memory budget, or the document uses something it
//! doesn't cover), the CPU compositor redraws the whole document: minutes on a multi-gigabyte
//! PSB. With background jobs (the desktop app) a worker composites it in blocks instead, the
//! visible ones first, and each frame uploads the blocks that are done, so the window keeps
//! drawing and answering while the rest of the canvas fills in. Until a block lands the texture
//! keeps what it showed before.
//!
//! An edit while it runs restarts the worker on the new document with the blocks still to draw;
//! the edit's own damage is drawn by the canvas as usual. A full change (a new preview, a new
//! display transform) starts over. Without background jobs (web, tests) the canvas keeps the
//! synchronous [`GpuCanvas::upload_composite`].
//!
//! The last finished redraws are kept ([`Kept`]), keyed by the whole document they drew (#6528):
//! going back to a state drawn a moment ago (⌥-click on an eye and again, an undo and its redo)
//! uploads those blocks instead of compositing every layer again.
//!
//! Zoomed out to 50% or less, the worker first composites a reduced copy of the document at the
//! view's scale ([`preview_document`]) and the canvas puts it in the mip level the view samples,
//! so a whole picture shows in a fraction of the full redraw's time. Each full-resolution block
//! rebuilds its mip levels from level 0 as it lands, replacing the reduced picture there, so the
//! finished canvas is the same as without it.

use photocraft_engine::color_cmds::ColorExt;
use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Weak};

use photocraft_doc::{DocId, Document, Effect, Fill, FxPaint, Layer, LayerContent};
use photocraft_engine::display_color::CanvasDisplay;
use photocraft_geom::{Affine, Rect};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::PhotocraftApp;
use crate::gpu_canvas::GpuCanvas;

/// Side of a block in document pixels: whole render tiles, and a power of two so each block's
/// mip levels don't depend on its neighbours. A canvas's own side (`GpuCanvas::redraw_block`) is
/// this for every real canvas; a test canvas asks for a smaller one so a small document still has
/// more than [`BATCH`] blocks to draw (#15370).
pub(crate) const BLOCK: i32 = 1024;

/// Blocks composited at once (in parallel, on top of each block's own tiles), and how many
/// finished blocks may wait for the UI thread: bounds the memory a redraw holds.
const BATCH: usize = 4;

/// Finished redraws kept: a state and the one before it (a solo and its restore).
const KEEP: usize = 2;

/// [`GpuCanvas::refresh`] kind of a redraw served from a [`Kept`] composite.
pub(crate) const KEPT: &str = "kept";

/// Tests hold the redraw worker before it draws a batch, so an edit lands while blocks are still
/// to come. A real run never waits: a fast machine draws a test document before its next frame,
/// leaving nothing drawn "before" the edit.
#[cfg(test)]
static HOLD: AtomicBool = AtomicBool::new(false);

/// Identity of the next spawned redraw worker: lets a test tell the worker it watched from a
/// replacement that [`restart`] spawns after an edit.
#[cfg(test)]
static NEXT_WORKER_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Hold the redraw worker until the guard drops.
#[cfg(test)]
pub(crate) fn hold_redraws() -> HoldRedraws {
    HOLD.store(true, Ordering::SeqCst);
    HoldRedraws
}

/// Wait until worker `generation` of document `doc`'s [`Redraw`] has reached its pre-batch
/// [`HOLD`]. A replacement worker has another generation, so an edit only lands while the worker
/// the test watched still has its blocks to draw. Returns `false` after `timeout`.
#[cfg(test)]
pub(crate) fn wait_for_held_redraw(app: &PhotocraftApp, doc: DocId, generation: u64, timeout: std::time::Duration) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if let Some(r) = app.redraws.get(&doc)
            && r.worker_generation == generation
            && r.reached_hold.load(Ordering::SeqCst)
        {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Releases [`hold_redraws`], including while a test unwinds.
#[cfg(test)]
pub(crate) struct HoldRedraws;

#[cfg(test)]
impl Drop for HoldRedraws {
    fn drop(&mut self) {
        HOLD.store(false, Ordering::SeqCst);
    }
}

/// The coarsest mip level a reduced first picture goes to (1/16 of the document's size): finer
/// than any view zoomed out further needs, and already a small fraction of the full redraw.
const MAX_PREVIEW_LEVEL: u32 = 4;

/// What the worker hands over, as texels of the canvas texture.
enum Piece {
    /// One finished block.
    Block { block: usize, texels: Vec<u8> },
    /// The reduced first picture: `rect` of mip `level`.
    Preview { level: u32, rect: Rect, texels: Vec<u8> },
}

/// A redraw in progress for one document's GPU texture.
pub(crate) struct Redraw {
    blocks: Vec<Rect>,
    pending: Vec<bool>,
    left: usize,
    /// Pixels uploaded so far.
    drawn: u64,
    /// The mip level of a reduced first picture still to land.
    preview: Option<u32>,
    /// The reduced picture once it landed (mip level, its rect there, texels; about the size of
    /// the view), put back along each finished block's pending neighbours (see [`poll`]).
    shown: Option<(u32, Rect, Vec<u8>)>,
    rx: Receiver<Piece>,
    stop: Arc<AtomicBool>,
    started_ms: f64,
    fallback: Option<crate::render_path::CpuReason>,
    /// Time spent on the failed GPU composite attempts that led to this redraw (ms), recorded once
    /// when it ends.
    gpu_attempt_ms: f64,
    /// The state the blocks are drawn from, and what the texels depend on besides it.
    doc: Arc<Document>,
    display: u64,
    text_gamma: u32,
    format: eframe::wgpu::TextureFormat,
    /// Uploaded blocks of `doc` kept for [`Kept`] (empty once over `cap`), and their bytes.
    collected: Vec<Option<Vec<u8>>>,
    collected_bytes: u64,
    /// Bytes the kept composites may hold: what Memory Usage leaves beside the document.
    cap: u64,
    /// Set when this worker first reaches the test [`HOLD`], and this worker's generation.
    #[cfg(test)]
    reached_hold: Arc<AtomicBool>,
    #[cfg(test)]
    worker_generation: u64,
}

impl Redraw {
    /// The text gamma changed while it runs (even if back since): its blocks may mix both, so
    /// none of them are kept. Checked every frame for every redraw, shown or not ([`retain`]); a
    /// change and back between two frames (one batch of agent commands) isn't seen.
    fn forget_if_gamma_changed(&mut self, gamma: u32) {
        if self.text_gamma != gamma {
            self.collected = Vec::new();
            self.collected_bytes = 0;
        }
    }

    /// Share of the document drawn, 0..=1.
    pub fn fraction(&self) -> f32 {
        if self.blocks.is_empty() { 1.0 } else { 1.0 - self.left as f32 / self.blocks.len() as f32 }
    }
}

impl Drop for Redraw {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A finished redraw: the canvas texels of every block of `doc`.
pub(crate) struct Kept {
    /// Weak, so a kept composite never keeps a state alive (and its tiles allocated, outside Memory
    /// Usage) once History has dropped it; such an entry is dead and goes at the next trim.
    doc: Weak<Document>,
    id: DocId,
    display: u64,
    text_gamma: u32,
    format: eframe::wgpu::TextureFormat,
    blocks: Vec<Rect>,
    texels: Vec<Vec<u8>>,
    bytes: u64,
}

impl Kept {
    /// Whether these are the texels a redraw of `doc` would draw. The key is the whole document
    /// (layers and their pixels, visibility, opacity, blending, masks, adjustments and everything
    /// else it holds), so a stale composite can't come back; Arc-shared tiles compare without
    /// reading their pixels. Besides the document, the display transform and the text gamma
    /// ([`text_gamma`]) decide the texels.
    fn matches(&self, doc: &Arc<Document>, display: u64, text_gamma: u32, format: eframe::wgpu::TextureFormat, blocks: &[Rect]) -> bool {
        self.display == display
            && self.text_gamma == text_gamma
            && self.format == format
            && self.blocks == blocks
            && self.doc.upgrade().is_some_and(|kept| Arc::ptr_eq(&kept, doc) || *kept == **doc)
    }
}

/// The last [`KEEP`] finished redraws, newest first, within a byte cap.
#[derive(Default)]
pub(crate) struct KeptComposites {
    entries: VecDeque<Kept>,
    /// The entries' documents and their revisions, and Memory Usage, when the cap was last taken.
    capped: (Vec<(DocId, u64)>, u64),
}

impl KeptComposites {
    /// The kept redraw of exactly this state, now the newest.
    fn find(&mut self, doc: &Arc<Document>, display: u64, text_gamma: u32, format: eframe::wgpu::TextureFormat, blocks: &[Rect]) -> Option<&Kept> {
        let i = self.entries.iter().position(|k| k.matches(doc, display, text_gamma, format, blocks))?;
        let k = self.entries.remove(i)?;
        self.entries.push_front(k);
        self.entries.front()
    }

    /// Keep `k`, the redraw of `doc` (in place of an entry of the same state), within `cap` bytes
    /// in all.
    fn store(&mut self, k: Kept, doc: &Arc<Document>, cap: u64) {
        // Another list: [`retain`] takes the cap over all its documents again.
        self.capped = Default::default();
        self.entries.retain(|e| !e.matches(doc, k.display, k.text_gamma, k.format, &k.blocks));
        self.entries.push_front(k);
        self.trim(cap);
    }

    /// Drop dead entries (their state is gone), then the oldest until at most [`KEEP`], holding at
    /// most `cap` bytes, are left.
    fn trim(&mut self, cap: u64) {
        self.entries.retain(|k| k.doc.strong_count() > 0);
        while self.entries.len() > KEEP || self.bytes() > cap {
            self.entries.pop_back();
        }
    }

    fn bytes(&self) -> u64 {
        self.entries.iter().fold(0, |n, k| n.saturating_add(k.bytes))
    }

    fn retain(&mut self, live: impl Fn(DocId) -> bool) {
        self.entries.retain(|k| live(k.id));
    }
}

/// Color Settings › "Blend Text Colors Using Gamma": type layers composite with it, but it is an
/// application setting, not part of the document. Read from the session's settings, which the
/// engine keeps in step with the process-wide value compose reads (`psblend::set_text_gamma`).
fn text_gamma(app: &PhotocraftApp) -> u32 {
    app.session.color().settings.text_gamma().to_bits()
}

/// Bytes kept composites of document `doc` may hold: what Memory Usage leaves beside its pixels
/// and History. It shrinks as the document grows, which drops them under memory pressure.
fn keep_cap(app: &PhotocraftApp, doc: DocId) -> u64 {
    let budget = app.session.prefs().performance.history_budget_bytes() as u64;
    let used = app.session.documents().iter().find(|st| st.doc.id == doc).map_or(u64::MAX, |st| st.memory_bytes() as u64);
    budget.saturating_sub(used)
}

/// Bytes the CPU compositor's prefix cache may hold while it draws document `doc`: what
/// [`keep_cap`] leaves beside the kept composites, at most
/// [`photocraft_compose::PREFIX_CACHE_BYTES`].
pub(crate) fn prefix_budget(app: &PhotocraftApp, doc: DocId) -> u64 {
    keep_cap(app, doc).saturating_sub(app.kept.bytes()).min(photocraft_compose::PREFIX_CACHE_BYTES)
}

/// Whether full CPU refreshes run in the background here.
pub(crate) fn enabled(app: &PhotocraftApp) -> bool {
    cfg!(not(target_arch = "wasm32")) && app.background_jobs
}

/// `bounds` cut into `block`-sized blocks, row by row.
fn blocks(bounds: Rect, block: i32) -> Vec<Rect> {
    // At least 1: `GpuCanvas::redraw_block` is `BLOCK` or a test's side, and the loop must advance.
    let block = block.max(1);
    let mut out = Vec::new();
    let mut y = bounds.y0;
    while y < bounds.y1 {
        let mut x = bounds.x0;
        while x < bounds.x1 {
            out.push(Rect::new(x, y, (x + block).min(bounds.x1), (y + block).min(bounds.y1)));
            x += block;
        }
        y += block;
    }
    out
}

/// The mip level a view at `scale` (screen pixels per document pixel) samples, if a reduced
/// first picture is worth drawing there: at 50% or less, capped at [`MAX_PREVIEW_LEVEL`].
fn preview_level(scale: f32) -> Option<u32> {
    (scale.is_finite() && scale > 0.0 && scale <= 0.5).then(|| ((-scale.log2()).floor() as u32).clamp(1, MAX_PREVIEW_LEVEL))
}

/// `r` (document pixels) in the pixels of a level `k` times smaller, covering every pixel `r`
/// touches.
fn reduce(r: Rect, k: i32) -> Rect {
    Rect::new(
        r.x0.div_euclid(k),
        r.y0.div_euclid(k),
        r.x1.div_euclid(k) + i32::from(r.x1.rem_euclid(k) != 0),
        r.y1.div_euclid(k) + i32::from(r.y1.rem_euclid(k) != 0),
    )
}

/// `doc` scaled down by `k` for a reduced first picture: [`photocraft_compose::proxy::proxy_document`]
/// with what is measured in document pixels scaled too (layer effects and their pattern tiles,
/// mask and shape feathers, vector mask and shape paths, stroke widths, pattern fill tiles), so styled documents look right
/// at the reduced size. Only a stand-in: the full redraw replaces it.
pub(crate) fn preview_document(doc: &Document, k: u32) -> Document {
    fn scale_layer(l: &mut Layer, k: f32) {
        photocraft_engine::image_cmds::scale_effects_preview(&mut l.effects, 1.0 / k);
        // Pattern tiles and offsets the style scaling leaves alone.
        for e in &mut l.effects.items {
            match e {
                Effect::OuterGlow(g) | Effect::InnerGlow(g) => {
                    if let FxPaint::Pattern { scale, .. } = &mut g.paint {
                        *scale /= k;
                    }
                }
                Effect::BevelEmboss(b) => {
                    if let Some(t) = &mut b.texture {
                        t.phase = (t.phase.0 / k, t.phase.1 / k);
                    }
                }
                Effect::PatternOverlay { phase, .. } => *phase = (phase.0 / k, phase.1 / k),
                _ => {}
            }
        }
        l.effects.reference = l.effects.reference.map(|(x, y)| (x / f64::from(k), y / f64::from(k)));
        if let Some(m) = &mut l.mask {
            m.feather /= k;
        }
        if let Some(v) = &mut l.vector_mask {
            // A frame's mask is its outline, which `proxy_document` already redrew at the reduced size.
            if l.frame.is_none() {
                v.path = v.path.transform(&Affine::scale(1.0 / f64::from(k)));
            }
            v.feather /= k;
        }
        match &mut l.content {
            // The compositor re-renders a stroked shape from its path (split into fill and stroke),
            // so the path and stroke shrink with the pixels.
            LayerContent::Shape(sh) => {
                photocraft_engine::vector_cmds::transform_shape(sh, &Affine::scale(1.0 / f64::from(k)));
                sh.feather /= k;
                if let Some(st) = &mut sh.stroke {
                    st.width /= k;
                }
            }
            LayerContent::Group(g) => {
                for c in &mut g.children {
                    scale_layer(c, k);
                }
            }
            // The tile is kept at full size, so it is drawn smaller. A cached render (already
            // downsampled) stays in use: its fill changes with the layer's. A stale one goes, as
            // the scaled fill could come to equal it.
            LayerContent::Fill(f @ Fill::Pattern { .. }) => {
                let cached = l.fill_cache.as_ref().is_some_and(|c| c.fill == *f);
                if let Fill::Pattern { scale, phase, .. } = f {
                    *scale /= k;
                    *phase = (phase.0 / k, phase.1 / k);
                }
                match &mut l.fill_cache {
                    Some(c) if cached => c.fill = f.clone(),
                    stale => *stale = None,
                }
            }
            _ => {}
        }
    }
    let mut p = photocraft_compose::proxy::proxy_document(doc, k);
    if k > 1 {
        for l in &mut p.layers {
            scale_layer(l, k as f32);
        }
    }
    p
}

/// The area (document pixels) a reduced first picture covers: the blocks still to draw, `todo`,
/// that the view shows. The others aren't in sight, and draw as they come.
fn preview_area(blocks: &[Rect], todo: &[usize], visible: Rect) -> Rect {
    todo.iter().map(|&i| blocks[i]).filter(|b| !b.intersect(&visible).is_empty()).fold(Rect::EMPTY, |r, b| if r.is_empty() { b } else { r.union(&b) })
}

/// The order to draw `wanted` blocks in: those `visible` shows first, then the rest, each group
/// nearest the view's centre first.
fn order(blocks: &[Rect], wanted: impl Iterator<Item = usize>, visible: Rect) -> Vec<usize> {
    let (cx, cy) = ((visible.x0 as i64 + visible.x1 as i64) / 2, (visible.y0 as i64 + visible.y1 as i64) / 2);
    let mut out: Vec<usize> = wanted.collect();
    out.sort_by_key(|&i| {
        let b = blocks[i];
        let (bx, by) = ((b.x0 as i64 + b.x1 as i64) / 2, (b.y0 as i64 + b.y1 as i64) / 2);
        (b.intersect(&visible).is_empty(), (bx - cx).pow(2) + (by - cy).pow(2))
    });
    out
}

/// Redraw `region` of document `doc` (`doc.id`'s texture, prepared by
/// [`GpuCanvas::refresh_with`]) in the background, for a view at `scale` screen pixels per
/// document pixel. A redraw already running for it continues on `doc` with `region`'s blocks
/// added.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    gpu: &GpuCanvas,
    doc: Arc<Document>,
    display: Option<Arc<CanvasDisplay>>,
    visible: Rect,
    scale: f32,
    region: Rect,
    fallback: Option<crate::render_path::CpuReason>,
    gpu_attempt_ms: f64,
) {
    let all = blocks(doc.bounds(), gpu.redraw_block());
    // What the texture stores, like `texture_key`: a Multichannel document's inks follow the Spot
    // dot gain, so blocks drawn with another gain aren't this state's.
    let display_key = display.as_deref().map_or(0, |d| d.texture_key) ^ super::display::ink_preview_key(&doc);
    let gamma = text_gamma(app);
    // Taken again when a running redraw continues: the edit (or Memory Usage) may have changed it.
    let cap = keep_cap(app, doc.id);
    app.kept.trim(cap);
    let (mut pending, since, fallback, gpu_attempt_ms, mut keep, preview, shown) = match app.redraws.remove(&doc.id) {
        Some(mut old) if old.blocks == all => {
            // Blocks drawn from another state aren't part of this one's composite.
            let same = old.display == display_key && old.text_gamma == gamma && (Arc::ptr_eq(&old.doc, &doc) || *old.doc == *doc);
            let (collected, bytes) =
                if same && old.collected_bytes <= cap { (std::mem::take(&mut old.collected), old.collected_bytes) } else { (vec![None; all.len()], 0) };
            // A landed reduced picture is still put back along finished blocks while it shows
            // this state; after an edit it would cover what the edit drew.
            let shown = old.shown.take().filter(|_| same);
            (
                std::mem::take(&mut old.pending),
                (old.started_ms, old.drawn),
                fallback.or_else(|| old.fallback.take()),
                gpu_attempt_ms + old.gpu_attempt_ms,
                (collected, bytes, cap),
                old.preview,
                shown,
            )
        }
        _ => (vec![false; all.len()], (crate::gpu_canvas::now_ms(), 0), fallback, gpu_attempt_ms, (vec![None; all.len()], 0, cap), None, None),
    };
    for (p, b) in pending.iter_mut().zip(&all) {
        *p |= !b.intersect(&region).is_empty();
    }
    if !pending.contains(&true) {
        return;
    }
    // A reduced first picture when the redraw covers what the view shows (one still to land is
    // drawn again from `doc`).
    let in_view = visible.intersect(&doc.bounds());
    let preview = preview_level(scale).filter(|_| !in_view.is_empty() && region.contains_rect(&in_view)).or(preview);
    let Some(format) = gpu.prepare_texture(doc.id.0, &doc) else { return };
    // This exact state was drawn a moment ago: upload its blocks rather than composite them.
    if let Some(k) = app.kept.find(&doc, display_key, gamma, format, &all) {
        let t0 = crate::gpu_canvas::now_ms();
        let mut px = 0u64;
        for (i, p) in pending.iter_mut().enumerate() {
            if let (true, Some(b), Some(t)) = (*p, all.get(i), k.texels.get(i))
                && gpu.upload_rect(doc.id.0, [b.x0 as u32, b.y0 as u32], [b.width(), b.height()], t)
            {
                *p = false;
                px = px.saturating_add(b.width() as u64 * b.height() as u64);
            }
        }
        if !pending.contains(&true) {
            app.perf.record(KEPT, px, 0.0, crate::gpu_canvas::now_ms() - t0);
            return;
        }
        keep = (vec![None; all.len()], 0, keep.2);
    }
    let prefix = gpu.cpu_prefix();
    spawn(
        app,
        ctx,
        Spawn {
            doc,
            display,
            display_key,
            text_gamma: gamma,
            format,
            visible,
            blocks: all,
            pending,
            preview,
            shown,
            since,
            fallback,
            gpu_attempt_ms,
            keep,
            prefix,
        },
    );
}

/// After an edit drew its own damage: continue document `doc.id`'s redraw, if one is running, on
/// the edited document, so blocks still to come don't bring back what was there before it.
pub(crate) fn restart(app: &mut PhotocraftApp, ctx: &egui::Context, gpu: &GpuCanvas, doc: Arc<Document>, display: Option<Arc<CanvasDisplay>>, visible: Rect) {
    if app.redraws.contains_key(&doc.id) {
        start(app, ctx, gpu, doc, display, visible, 1.0, Rect::EMPTY, None, 0.0);
    }
}

/// Upload the blocks document `doc`'s redraw has finished since the last frame. When the last one
/// lands, the redraw is recorded like the synchronous refresh it replaces (and explained once if
/// it was slow).
/// Lands every running redraw's finished blocks: the document area's host work (`canvas::document_area`), run every
/// pass before the area's view, so blocks land while the view replays.
pub(crate) fn poll_all(app: &mut PhotocraftApp) {
    let Some(gpu) = app.gpu.clone() else { return };
    let docs: Vec<DocId> = app.redraws.keys().copied().collect();
    for doc in docs {
        poll(app, &gpu, doc);
    }
}

pub(crate) fn poll(app: &mut PhotocraftApp, gpu: &GpuCanvas, doc: DocId) {
    let gamma = text_gamma(app);
    let Some(r) = app.redraws.get_mut(&doc) else { return };
    r.forget_if_gamma_changed(gamma);
    let mut landed = 0;
    let finished = loop {
        match r.rx.try_recv() {
            Ok(Piece::Block { block, texels }) => {
                let b = r.blocks[block];
                if r.pending[block] && gpu.upload_rect(doc.0, [b.x0 as u32, b.y0 as u32], [b.width(), b.height()], &texels) {
                    r.pending[block] = false;
                    r.left -= 1;
                    r.drawn += b.width() as u64 * b.height() as u64;
                    // Rebuilding the block's mip levels pads each level by a texel, which spills
                    // into the reduced picture of pending neighbours (from their stale level 0):
                    // put it back there.
                    if let Some((level, rect, texels)) = &r.shown {
                        upload_preview(r, gpu, doc, *level, *rect, texels, Some(b.inflate(1)));
                    }
                    collect(r, block, texels);
                    landed += 1;
                }
            }
            Ok(Piece::Preview { level, rect, texels }) => {
                upload_preview(r, gpu, doc, level, rect, &texels, None);
                r.preview = None;
                r.shown = Some((level, rect, texels));
                // Counted like a block: the document area's version changes, so the picture shows.
                landed += 1;
            }
            Err(TryRecvError::Empty) => break false,
            Err(TryRecvError::Disconnected) => break true,
        }
    };
    app.redraw_landed += landed;
    if !finished {
        return;
    }
    let Some(mut r) = app.redraws.remove(&doc) else { return };
    if r.left > 0 {
        log::warn!("canvas redraw stopped with {} of {} blocks left", r.left, r.blocks.len());
        return;
    }
    if r.collected.len() == r.blocks.len() && r.collected.iter().all(Option::is_some) {
        let texels = std::mem::take(&mut r.collected).into_iter().flatten().collect();
        let k = Kept {
            doc: Arc::downgrade(&r.doc),
            id: r.doc.id,
            display: r.display,
            text_gamma: r.text_gamma,
            format: r.format,
            blocks: r.blocks.clone(),
            texels,
            bytes: r.collected_bytes,
        };
        // The cap as it is now, not when the redraw began (once per redraw, not per frame).
        let cap = keep_cap(app, doc);
        app.kept.store(k, &r.doc, cap);
    }
    let ms = crate::gpu_canvas::now_ms() - r.started_ms;
    app.perf.record("background", r.drawn, ms, 0.0);
    app.perf.record_gpu_attempt(r.gpu_attempt_ms);
    crate::notices::slow_cpu_refresh(app, doc.0, ms, r.fallback.as_ref());
}

/// Keep uploaded block `block`'s `texels` for [`Kept`], unless the composite would pass the cap.
fn collect(r: &mut Redraw, block: usize, texels: Vec<u8>) {
    let len = texels.len() as u64;
    let Some(slot) = r.collected.get_mut(block) else { return };
    let before = slot.as_ref().map_or(0, |t| t.len() as u64);
    let bytes = r.collected_bytes.saturating_sub(before).saturating_add(len);
    if bytes > r.cap {
        r.collected = Vec::new();
        r.collected_bytes = 0;
        return;
    }
    *slot = Some(texels);
    r.collected_bytes = bytes;
}

/// Put a reduced first picture (`rect` of mip `level`) where blocks are still to come: they
/// replace it as they land. Elsewhere the texture already shows the finished composite. With
/// `near`, only under the pending blocks that touch it.
fn upload_preview(r: &Redraw, gpu: &GpuCanvas, doc: DocId, level: u32, rect: Rect, texels: &[u8], near: Option<Rect>) {
    let (k, stride) = (1 << level, rect.width());
    let px = stride as usize * rect.height() as usize;
    if px == 0 || !texels.len().is_multiple_of(px) {
        return;
    }
    let bpp = texels.len() / px;
    let put = |at: Rect| {
        let at = at.intersect(&rect);
        if at.is_empty() {
            return;
        }
        let offset = ((at.y0 - rect.y0) as usize * stride as usize + (at.x0 - rect.x0) as usize) * bpp;
        if let Some(t) = texels.get(offset..) {
            gpu.upload_level(doc.0, level, [at.x0 as u32, at.y0 as u32], [at.width(), at.height()], stride, t);
        }
    };
    let touched = |b: &Rect| !reduce(*b, k).intersect(&rect).is_empty() && near.is_none_or(|n| !b.intersect(&n).is_empty());
    // A fresh redraw: every block under the picture is pending, so one upload covers them all.
    if near.is_none() && r.blocks.iter().zip(&r.pending).all(|(b, &p)| p || !touched(b)) {
        put(rect);
    } else {
        for (b, _) in r.blocks.iter().zip(&r.pending).filter(|(b, p)| **p && touched(b)) {
            put(reduce(*b, k));
        }
    }
}

/// The active document's redraw as the status bar shows it: "Redrawing" and how much is done.
pub(crate) fn progress(app: &PhotocraftApp) -> Option<crate::panels::status_bar::Progress> {
    let r = app.session.active().and_then(|st| app.redraws.get(&st.doc.id))?;
    Some(crate::panels::status_bar::Progress { label: tl!("Redrawing").to_owned(), fraction: Some(r.fraction()), cancel: None, refused: None })
}

/// Stop document `doc`'s redraw (its canvas was redrawn some other way, or is gone).
pub(crate) fn cancel(app: &mut PhotocraftApp, doc: DocId) {
    app.redraws.remove(&doc);
}

/// Stop redraws of documents that are no longer open.
pub(crate) fn retain(app: &mut PhotocraftApp) {
    let docs = app.session.documents();
    app.redraws.retain(|id, _| docs.iter().any(|st| st.doc.id == *id));
    app.kept.retain(|id| docs.iter().any(|st| st.doc.id == id));
    let gamma = text_gamma(app);
    for r in app.redraws.values_mut() {
        r.forget_if_gamma_changed(gamma);
    }
    // Not only when the next redraw starts: states History dropped (purged or trimmed) go at once,
    // and the cap is taken again when a kept document (its pixels and History) or Memory Usage
    // changed.
    app.kept.entries.retain(|k| k.doc.strong_count() > 0);
    if app.kept.entries.is_empty() {
        return;
    }
    let docs = app.session.documents();
    let mut ids: Vec<(DocId, u64)> = app.kept.entries.iter().filter_map(|k| docs.iter().find(|st| st.doc.id == k.id).map(|st| (k.id, st.revision))).collect();
    ids.dedup();
    let capped = (ids, app.session.prefs().performance.history_budget_bytes() as u64);
    if capped != app.kept.capped {
        let cap = capped.0.iter().map(|&(id, _)| keep_cap(app, id)).min().unwrap_or(0);
        app.kept.capped = capped;
        app.kept.trim(cap);
    }
}

/// What [`spawn`] starts a redraw with.
struct Spawn {
    doc: Arc<Document>,
    display: Option<Arc<CanvasDisplay>>,
    display_key: u64,
    text_gamma: u32,
    format: eframe::wgpu::TextureFormat,
    visible: Rect,
    blocks: Vec<Rect>,
    pending: Vec<bool>,
    /// The mip level of a reduced first picture to draw first.
    preview: Option<u32>,
    /// One that already landed ([`Redraw::shown`]).
    shown: Option<(u32, Rect, Vec<u8>)>,
    /// When it started and the pixels uploaded so far.
    since: (f64, u64),
    fallback: Option<crate::render_path::CpuReason>,
    gpu_attempt_ms: f64,
    /// Blocks collected for [`Kept`], their bytes, and the cap.
    keep: (Vec<Option<Vec<u8>>>, u64, u64),
    /// The GPU canvas's CPU prefix cache the blocks composite through.
    prefix: Arc<photocraft_compose::PrefixCache>,
}

fn spawn(app: &mut PhotocraftApp, ctx: &egui::Context, s: Spawn) {
    let Spawn {
        doc,
        display,
        display_key,
        text_gamma,
        format,
        visible,
        blocks,
        pending,
        preview,
        shown,
        since: (started_ms, drawn),
        fallback,
        gpu_attempt_ms,
        keep: (collected, collected_bytes, cap),
        prefix,
    } = s;
    let id = doc.id;
    let kept_doc = doc.clone();
    let todo = order(&blocks, (0..blocks.len()).filter(|&i| pending[i]), visible);
    let first = preview.map(|level| (level, preview_area(&blocks, &todo, visible))).filter(|(_, area)| !area.is_empty());
    let left = todo.len();
    let (tx, rx) = std::sync::mpsc::sync_channel(BATCH);
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(test)]
    let reached_hold = Arc::new(AtomicBool::new(false));
    #[cfg(test)]
    let worker_generation = NEXT_WORKER_GENERATION.fetch_add(1, Ordering::SeqCst);
    #[cfg(test)]
    let worker_hold = reached_hold.clone();
    let work = (blocks.clone(), stop.clone(), ctx.clone());
    let spawned = std::thread::Builder::new().name("canvas-redraw".into()).spawn(move || {
        let (blocks, stop, ctx) = work;
        // A panic stops the redraw: the receiver sees the worker gone and drops it.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            draw(&doc, display.as_deref(), &prefix, format, first, &blocks, &todo, &stop, &tx, &ctx, &worker_hold);
            #[cfg(not(test))]
            draw(&doc, display.as_deref(), &prefix, format, first, &blocks, &todo, &stop, &tx, &ctx);
        }));
        ctx.request_repaint();
    });
    if let Err(e) = spawned {
        log::warn!("couldn't start the canvas redraw: {e}");
        return;
    }
    app.redraws.insert(
        id,
        Redraw {
            blocks,
            pending,
            left,
            drawn,
            preview,
            shown,
            rx,
            stop,
            started_ms,
            fallback,
            gpu_attempt_ms,
            doc: kept_doc,
            display: display_key,
            text_gamma,
            format,
            collected,
            collected_bytes,
            cap,
            #[cfg(test)]
            reached_hold,
            #[cfg(test)]
            worker_generation,
        },
    );
}

/// The worker: composite the reduced first picture of `first`'s area (mip level, document
/// pixels), if any, then `todo`'s blocks of `doc` in batches, handing each over, until done or
/// stopped.
#[allow(clippy::too_many_arguments)]
fn draw(
    doc: &Document,
    display: Option<&CanvasDisplay>,
    prefix: &photocraft_compose::PrefixCache,
    format: eframe::wgpu::TextureFormat,
    first: Option<(u32, Rect)>,
    blocks: &[Rect],
    todo: &[usize],
    stop: &AtomicBool,
    tx: &SyncSender<Piece>,
    ctx: &egui::Context,
    #[cfg(test)] reached_hold: &AtomicBool,
) {
    if let Some((level, area)) = first {
        let k = 1 << level;
        let small = preview_document(doc, k as u32);
        let rect = reduce(area, k).intersect(&small.bounds());
        let texels = crate::gpu_canvas::display_texels(format, display, &photocraft_compose::render(&small, rect));
        if stop.load(Ordering::Relaxed) || tx.send(Piece::Preview { level, rect, texels }).is_err() {
            return;
        }
        ctx.request_repaint();
    }
    for batch in todo.chunks(BATCH) {
        // A test may hold the worker here; a cancelled redraw must still exit, not wait for release.
        #[cfg(test)]
        while HOLD.load(Ordering::SeqCst) && !stop.load(Ordering::Relaxed) {
            // This worker, identified by its own acknowledgement, reached the hold: a replacement
            // spawned after the edit starts with another one and can't satisfy the test's wait.
            reached_hold.store(true, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if stop.load(Ordering::Relaxed) {
            return;
        }
        // Never reached in the browser ([`enabled`]); it only has to build there, without rayon.
        #[cfg(not(target_arch = "wasm32"))]
        let batch = batch.par_iter();
        #[cfg(target_arch = "wasm32")]
        let batch = batch.iter();
        let pieces: Vec<Piece> = batch
            .map(|&block| Piece::Block {
                block,
                texels: crate::gpu_canvas::display_texels(format, display, &photocraft_compose::render_cached(doc, blocks[block], prefix)),
            })
            .collect();
        for p in pieces {
            if stop.load(Ordering::Relaxed) || tx.send(p).is_err() {
                return;
            }
            ctx.request_repaint();
        }
    }
}

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;
