//! Full-resolution refinement of Camera Raw's interactive proxy. Native work is off the
//! UI thread; only one develop runs at a time, and obsolete results never replace new edits.
//! The source asks for the develop it wants and the part on screen ([`DetailPreview::want`]); the
//! after picture collects it each pass ([`DetailPreview::refresh`]) and shows each refined part of
//! the wanted develop over the proxy as it lands.
//!
//! Only the part on screen is developed, with the whole develop's pixels there (the develop reads the
//! reach of its filters around it and takes the frame's measurements once per setting, see
//! [`prepared`]), and a part refined for the same settings stays and is not developed again after a pan.
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::imaging::scopes::ClippingMask;
#[cfg(test)]
use craft::imaging::scopes::clipping;
use craft::ui::canvas::PixelRect as RasterRect;
use egui::{Color32, ColorImage, Context};
use photocraft_algo::camera_raw::{DevelopInputs, PreparedRegion};
use photocraft_engine::lens_cmds::RegionDevelop;
use photocraft_geom::Rect as PixelRect;
use photocraft_raster::Surface;
use std::sync::mpsc::TryRecvError;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc::Receiver,
};

#[derive(Clone)]
pub(crate) enum Coverage {
    Selection(Surface),
    Mask(photocraft_doc::LayerMask),
    None,
}

/// A finished develop: its order and the part it refined.
type DetailResult = Result<(u64, Tile), String>;

/// Refined parts kept for one develop; the oldest goes first.
const MAX_TILES: usize = 8;

/// The largest area one refinement develops: the engine's pipeline needs several float copies of it.
const MAX_DEVELOP_PIXELS: u64 = 64_000_000;

/// The raw-stage sliders the open-time dialog applies by re-toning (see [`retone`]).
fn raw_tone(params: &CameraRaw) -> photocraft_io::raw::Tone {
    photocraft_io::raw::Tone { shadows: params.shadows, highlights: params.highlights, clarity: params.clarity, texture: params.texture, dehaze: params.dehaze }
}

/// `params` without the raw-stage sliders, which the re-tone applied.
fn without_raw_tone(params: &CameraRaw) -> CameraRaw {
    let mut rest = params.clone();
    (rest.shadows, rest.highlights, rest.clarity, rest.texture, rest.dehaze) = (0.0, 0.0, 0.0, 0.0, 0.0);
    rest
}

/// One refined part: `rect` (document pixels) of `surface` holds the develop.
struct Tile {
    rect: PixelRect,
    surface: Surface,
}

/// The source re-toned for one raw-stage setting under one camera tone curve, kept for the next develop.
type Retoned = Option<(photocraft_io::raw::Tone, Arc<Vec<[f32; 2]>>, Surface)>;

/// What the frame's measurements are taken for: a develop's own settings, its inputs and the camera tone curve.
type PreparedKey = (CameraRaw, DevelopInputs, Option<Arc<Vec<[f32; 2]>>>);

/// The frame's measurements for one [`PreparedKey`], kept for the next parts of the same develop.
type Prepared = Option<(PreparedKey, Arc<PreparedRegion>)>;

/// The develop the source last asked for: its order (the source's develop counter, which changes
/// with every settings change, unlike the request's revision) and what it runs with.
struct Wanted {
    order: u64,
    params: CameraRaw,
    inputs: DevelopInputs,
    ctx: Context,
}

pub(crate) struct DetailPreview {
    source: Surface,
    /// The open-time dialog's camera tone curve: Shadows, Highlights, Clarity, Texture and Dehaze
    /// then act on the raw data, in linear light before it (see [`retone`]).
    pub(crate) raw_curve: Option<Arc<Vec<[f32; 2]>>>,
    area: PixelRect,
    coverage: Coverage,
    /// The refined parts of the develop `tiles_order`, oldest first.
    tiles: Vec<Tile>,
    tiles_order: u64,
    /// Counts the parts that landed, so the after picture's revision changes with each.
    landed: u64,
    /// The develop running: its order, the part it refines, its result and the flag that stops it.
    pending: Option<(u64, PixelRect, Receiver<DetailResult>, Arc<AtomicBool>)>,
    cancel: Arc<AtomicBool>,
    pub(crate) error: Option<String>,
    failed_revision: Option<u64>,
    /// The clipping mask of the refined area, made on first ask and kept with its revision.
    mask: Option<(u64, Arc<ClippingMask>)>,
    /// The develop of the settings in force; kept while the view needs none, so zooming back in
    /// does not develop the same settings again.
    wanted: Option<Wanted>,
    /// The part on screen (document pixels, within the area).
    visible: PixelRect,
    /// Whether the view shows more pixels than the proxy has, so the wanted develop is shown.
    active: bool,
    /// Whether the refined parts of the wanted develop cover the part on screen.
    pub(crate) ready: bool,
    /// The open-time re-tone of the whole area, kept while the raw-stage sliders stay.
    retoned: Arc<Mutex<Retoned>>,
    /// The frame's measurements of the last develop that needed them, kept while its settings stay.
    prepared: Arc<Mutex<Prepared>>,
}

impl Drop for DetailPreview {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// `rect` without the parts `tiles` cover: the bounding box of what is left, empty when they cover it.
fn uncovered(rect: PixelRect, tiles: &[Tile]) -> PixelRect {
    let mut left = vec![rect];
    for t in tiles.iter().map(|t| t.rect) {
        left = left
            .into_iter()
            .flat_map(|r| {
                let i = r.intersect(&t);
                if i.is_empty() {
                    return vec![r];
                }
                // What lies above, below, left and right of the covered part.
                [
                    PixelRect::new(r.x0, r.y0, r.x1, i.y0),
                    PixelRect::new(r.x0, i.y1, r.x1, r.y1),
                    PixelRect::new(r.x0, i.y0, i.x0, i.y1),
                    PixelRect::new(i.x1, i.y0, r.x1, i.y1),
                ]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect()
            })
            .collect();
    }
    left.iter().fold(PixelRect::EMPTY, |acc, r| acc.union(r))
}

/// The texels `0..n` from `origin`, one per `factor` pixels, whose blocks, clipped to `lo..hi` of the
/// area, lie in `from..to` of a part: the first and the end of the run.
fn texel_run(origin: i32, factor: u32, (from, to): (i32, i32), (lo, hi): (i32, i32), n: usize) -> Option<(usize, usize)> {
    let f = i64::from(factor.max(1));
    let covered = |t: usize| {
        let a = (i64::from(origin) + t as i64 * f).max(i64::from(lo));
        let b = (i64::from(origin) + (t as i64 + 1) * f).min(i64::from(hi));
        b > a && a >= i64::from(from) && b <= i64::from(to)
    };
    let first = (0..n).find(|t| covered(*t))?;
    Some((first, first + (first..n).take_while(|t| covered(*t)).count()))
}

impl DetailPreview {
    pub(crate) fn new(source: Surface, area: PixelRect, coverage: Coverage) -> Self {
        Self {
            source,
            raw_curve: None,
            area,
            coverage,
            tiles: Vec::new(),
            tiles_order: 0,
            landed: 0,
            pending: None,
            cancel: Arc::new(AtomicBool::new(false)),
            error: None,
            failed_revision: None,
            mask: None,
            wanted: None,
            visible: area,
            active: false,
            ready: false,
            retoned: Arc::default(),
            prepared: Arc::default(),
        }
    }

    pub(crate) fn pending(&self) -> bool {
        self.pending.is_some()
    }

    /// `rect` in the previewed area's pixels (the workspace's, from 0) as document pixels.
    pub(crate) fn to_document(&self, rect: RasterRect) -> PixelRect {
        PixelRect::new(rect.x0, rect.y0, rect.x1, rect.y1).translate(self.area.x0, self.area.y0)
    }

    /// Asks for the develop `order` of `params` with `visible` (document pixels) on screen: what is not
    /// refined yet starts once the running develop is done, and the after picture shows each part once
    /// it lands. The same settings keep the develop already wanted and its refined parts: the workspace
    /// asks again for every pan and zoom.
    pub(crate) fn want(&mut self, ctx: &Context, order: u64, params: &CameraRaw, inputs: &DevelopInputs, visible: PixelRect) {
        if !self.wanted.as_ref().is_some_and(|w| w.params == *params && w.inputs == *inputs) {
            self.wanted = Some(Wanted { order, params: params.clone(), inputs: *inputs, ctx: ctx.clone() });
            // The develop of older settings is not shown any more: it stops at its next stage, and the develop of these
            // settings starts behind it.
            if let Some((_, _, _, stop)) = self.pending.take() {
                stop.store(true, Ordering::Relaxed);
            }
        }
        self.visible = visible.intersect(&self.area);
        self.active = true;
        self.refresh();
    }

    /// The view needs no refinement: the after picture shows the proxy, and nothing new starts.
    pub(crate) fn unwant(&mut self) {
        self.active = false;
        self.ready = false;
    }

    /// The refined parts the after picture shows: the wanted develop's, while the view needs them.
    fn shown_tiles(&self) -> &[Tile] {
        let current = self.active && self.wanted.as_ref().is_some_and(|w| w.order == self.tiles_order);
        if current { &self.tiles } else { &[] }
    }

    /// What the after picture shows of the refinement (the develop's order and how many parts had
    /// landed), for its revision; `None` while it shows none.
    pub(crate) fn shown(&self) -> Option<(u64, u64)> {
        (!self.shown_tiles().is_empty()).then_some((self.tiles_order, self.landed))
    }

    /// Collects a finished develop, starts the develop of what is on screen and not refined yet when
    /// none runs, and says whether the part on screen is refined.
    pub(crate) fn refresh(&mut self) {
        self.poll();
        let missing = uncovered(self.visible, self.shown_tiles());
        self.ready = self.active && missing.is_empty();
        if !self.active || self.ready || self.pending.is_some() {
            return;
        }
        // Planned while `wanted` is in place: the parts shown are the wanted develop's.
        let rect = self.wanted.is_some().then(|| self.develop_rect(missing));
        if let (Some(rect), Some(Wanted { order, params, inputs, ctx })) = (rect, self.wanted.take()) {
            self.request(&ctx, order, &params, &inputs, rect);
            self.wanted = Some(Wanted { order, params, inputs, ctx });
        }
    }

    /// The part a develop refines to cover `missing`.
    fn develop_rect(&self, missing: PixelRect) -> PixelRect {
        // With every slot taken, the new part covers the whole view, so dropping the oldest part when it lands
        // (`poll`) loses nothing the view needs.
        let missing = if self.shown_tiles().len() >= MAX_TILES { self.visible } else { missing };
        missing.intersect(&self.area)
    }

    /// Takes a finished develop off the worker: kept when it is the wanted one, dropped when the
    /// settings moved on while it ran. A failure of the wanted develop is reported and not retried.
    fn poll(&mut self) {
        let Some((requested, _, rx, _)) = &self.pending else { return };
        let requested = *requested;
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("RAW Develop detail preview worker stopped".into()),
        };
        self.pending = None;
        let wanted = self.wanted.as_ref().map(|w| w.order);
        match result {
            Ok((order, tile)) if Some(order) == wanted => {
                if self.tiles_order != order {
                    self.tiles.clear();
                    self.tiles_order = order;
                }
                self.tiles.push(tile);
                if self.tiles.len() > MAX_TILES {
                    self.tiles.remove(0);
                }
                self.landed += 1;
                self.mask = None;
                self.error = None;
            }
            Ok(_) => {} // A setting changed while the worker was developing this one.
            Err(e) => {
                if Some(requested) == wanted {
                    self.error = Some(e);
                }
                self.failed_revision = Some(requested);
            }
        }
    }

    /// Starts the full-resolution develop of `rect` (document pixels, within the area) for `revision`
    /// unless one runs or that revision failed. `inputs` carry the seed and encoding gamma; the
    /// refinement runs at pixel scale 1.
    pub(crate) fn request(&mut self, ctx: &Context, revision: u64, params: &CameraRaw, inputs: &DevelopInputs, rect: PixelRect) {
        if self.pending.is_some() || self.failed_revision == Some(revision) || rect.is_empty() {
            return;
        }
        self.mask = None;
        self.error = None;
        // The engine's full-image pipeline needs multiple temporary float buffers. Never start
        // an unbounded allocation just because a huge sparse document was zoomed into. The develop reads
        // the part and its filters' reach ([`develop_read`]); the open-time re-tone and the frame's
        // measurements read the whole area whatever part is developed. A refusal is this part's: a
        // smaller part of the same settings may still start.
        let pixels = |r: PixelRect| u64::from(r.width()) * u64::from(r.height());
        let retones = self.raw_curve.is_some() && !raw_tone(params).is_neutral();
        let rest = if self.raw_curve.is_some() { without_raw_tone(params) } else { params.clone() };
        let whole = retones || photocraft_algo::camera_raw::region_needs_frame(&rest);
        let read = develop_read(self.area, rect, &rest, &DevelopInputs { pixel_scale: 1.0, ..*inputs });
        if pixels(read) > MAX_DEVELOP_PIXELS || (whole && pixels(self.area) > MAX_DEVELOP_PIXELS) {
            self.error = Some("Full-resolution RAW Develop preview is limited to 64 megapixels; the proxy remains available".into());
            return;
        }
        let source = self.source.clone();
        let raw_curve = self.raw_curve.clone();
        let retoned = self.retoned.clone();
        let prepared = self.prepared.clone();
        let area = self.area;
        let coverage = self.coverage.clone();
        let params = params.clone();
        let inputs = DevelopInputs { pixel_scale: 1.0, ..*inputs };
        let cancel = self.cancel.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let ctx = ctx.clone();
        let (tx, rx) = std::sync::mpsc::channel::<DetailResult>();
        let work = move || {
            // The dialog closed, or newer settings replaced this develop.
            let stale = || cancel.load(Ordering::Relaxed) || stopped.load(Ordering::Relaxed);
            if stale() {
                return;
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let Ok(base) = retone(&source, raw_curve.as_ref(), area, &params, &retoned, &stale) else { return None };
                let base = base.as_ref().unwrap_or(&source);
                let rest = if raw_curve.is_some() { without_raw_tone(&params) } else { params.clone() };
                let key = (params.clone(), inputs, raw_curve.clone());
                let Ok(frame) = self::prepared(base, area, key, &rest, &prepared, &stale) else { return None };
                let (rect, surface) = develop_part(base, area, rect, &rest, &inputs, frame.as_deref(), &stale)?;
                mix_coverage(&source, surface, rect, &coverage, &stale).map(|surface| Tile { rect, surface })
            }));
            let result = match result {
                Ok(Some(tile)) => Ok((revision, tile)),
                Ok(None) => return,
                Err(_) => Err("RAW Develop detail preview failed; the proxy remains available".into()),
            };
            if !stale() {
                let _ = tx.send(result);
                ctx.request_repaint();
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            // A closed dialog can leave one non-interruptible engine stage finishing. Serialize
            // that work with the next dialog instead of multiplying its peak memory.
            static WORKER: std::sync::Mutex<()> = std::sync::Mutex::new(());
            match std::thread::Builder::new().name("camera-raw-preview".into()).spawn(move || {
                let _guard = WORKER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                work();
            }) {
                Ok(_) => self.pending = Some((revision, rect, rx, stop)),
                Err(e) => {
                    self.error = Some(format!("Cannot start RAW Develop preview: {e}"));
                    self.failed_revision = Some(revision);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // No browser worker/executor is available here. Preserve the interactive proxy
            // instead of blocking its UI with the full-image engine pipeline.
            drop(work);
            drop(rx);
            self.error = Some("Full-resolution filtered preview requires a native RAW Develop worker; the web preview keeps the proxy".into());
            self.failed_revision = Some(revision);
        }
    }

    /// The part the running develop refines, for the tests.
    #[cfg(test)]
    pub(crate) fn developing(&self) -> Option<PixelRect> {
        self.pending.as_ref().map(|(_, rect, _, _)| *rect)
    }

    /// The order of the running develop, for the tests.
    #[cfg(test)]
    pub(crate) fn developing_order(&self) -> Option<u64> {
        self.pending.as_ref().map(|(order, _, _, _)| *order)
    }

    /// The refined parts the after picture shows, for the tests.
    #[cfg(test)]
    pub(crate) fn refined(&self) -> Vec<PixelRect> {
        self.shown_tiles().iter().map(|t| t.rect).collect()
    }

    /// The area the refinement covers at most (document pixels), for the tests.
    #[cfg(test)]
    pub(crate) fn area(&self) -> PixelRect {
        self.area
    }

    /// Shows `surface` as the refinement of the whole area for the develop `order`, as a landed develop would.
    #[cfg(test)]
    fn show_whole(&mut self, order: u64, surface: Surface) {
        self.wanted = Some(Wanted { order, params: CameraRaw::default(), inputs: DevelopInputs::default(), ctx: Context::default() });
        self.tiles = vec![Tile { rect: self.area, surface }];
        self.tiles_order = order;
        self.visible = self.area;
        self.active = true;
        self.ready = true;
    }

    /// Writes the refined develop of `region` (document pixels) into `out`, one texel per `factor`
    /// pixels each way, as the canvas shows it (sRGBA, premultiplied): each texel the average of its
    /// block, transparent where the block leaves the area. `false` when the refined parts of the wanted
    /// develop don't cover the region, and the caller then reads the proxy and lays [`Self::overlay`]
    /// over it. Only `out`'s texels are converted, so a view of the whole image at Fit is served as
    /// well as a 1:1 crop.
    pub(crate) fn read(&self, region: PixelRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay, out: &mut ColorImage) -> bool {
        let tiles = self.shown_tiles();
        if tiles.is_empty() {
            return false;
        }
        if !self.covers(region, factor, out.size) {
            return false;
        }
        out.pixels.fill(Color32::TRANSPARENT);
        self.overlay(region, factor, display, out);
        true
    }

    /// Whether every texel of an `size` read of `region` whose block meets the area lies, block and all,
    /// in one refined part: the texels [`Self::overlay`] writes.
    fn covers(&self, region: PixelRect, factor: u32, size: [usize; 2]) -> bool {
        let (a, f) = (self.area, factor.max(1));
        let runs: Vec<_> = self
            .shown_tiles()
            .iter()
            .filter_map(|t| {
                Some((
                    texel_run(region.x0, f, (t.rect.x0, t.rect.x1), (a.x0, a.x1), size[0])?,
                    texel_run(region.y0, f, (t.rect.y0, t.rect.y1), (a.y0, a.y1), size[1])?,
                ))
            })
            .collect();
        let (Some((nx0, nx1)), Some((ny0, ny1))) =
            (texel_run(region.x0, f, (a.x0, a.x1), (a.x0, a.x1), size[0]), texel_run(region.y0, f, (a.y0, a.y1), (a.y0, a.y1), size[1]))
        else {
            return true;
        };
        (ny0..ny1).all(|ty| {
            let mut row: Vec<(usize, usize)> = runs.iter().filter(|(_, (y0, y1))| (*y0..*y1).contains(&ty)).map(|(x, _)| *x).collect();
            row.sort_unstable();
            let mut reach = nx0;
            for (x0, x1) in row {
                if x0 > reach {
                    break;
                }
                reach = reach.max(x1);
            }
            reach >= nx1
        })
    }

    /// Writes the texels of `out` (as in [`Self::read`]) whose blocks the refined parts of the wanted
    /// develop cover, and leaves the others as they are: the proxy shows there until its part lands.
    pub(crate) fn overlay(&self, region: PixelRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay, out: &mut ColorImage) {
        let [out_w, out_h] = out.size;
        let area = self.area;
        let span = |origin: i32, part: (i32, i32), clip: (i32, i32), n: usize| texel_run(origin, factor, part, clip, n);
        let raster = RasterRect::new(region.x0, region.y0, region.x1, region.y1);
        for tile in self.shown_tiles() {
            let t = tile.rect;
            let (Some((tx0, tx1)), Some((ty0, ty1))) =
                (span(region.x0, (t.x0, t.x1), (area.x0, area.x1), out_w), span(region.y0, (t.y0, t.y1), (area.y0, area.y1), out_h))
            else {
                continue;
            };
            let texels = PixelRect::new(tx0 as i32, ty0 as i32, tx1 as i32, ty1 as i32);
            let image = display_image(texels, display, |band, px| block_averages(&tile.surface, area, raster, factor, band, px));
            let tw = tx1 - tx0;
            for (y, row) in image.pixels.chunks_exact(tw.max(1)).enumerate() {
                let start = (ty0 + y) * out_w + tx0;
                if let Some(dst) = out.pixels.get_mut(start..start + row.len()) {
                    dst.copy_from_slice(row);
                }
            }
        }
    }

    /// The refined part that covers the whole area, for the tests' whole-area reads.
    #[cfg(test)]
    fn whole(&self) -> Option<&Surface> {
        self.shown_tiles().iter().find(|t| t.rect.contains_rect(&self.area)).map(|t| &t.surface)
    }

    #[cfg(test)]
    /// The clipped channels of every pixel of the refined area, with the revision they were made
    /// from; `None` while the whole area is not refined for the current revision. Made once per revision.
    pub(crate) fn clipping(&mut self) -> Option<(Arc<ClippingMask>, u64)> {
        let surface = self.whole()?.clone();
        let revision = self.tiles_order;
        if let Some((r, mask)) = &self.mask
            && *r == revision
        {
            return Some((mask.clone(), *r));
        }
        let (w, h) = (self.area.width() as usize, self.area.height() as usize);
        let mut mask = ClippingMask::new([w, h]);
        if let Some(band_rows) = CROP_BAND_PIXELS.checked_div(w) {
            // Read in bands of rows: a whole-area float copy of a large refinement would be gigabytes.
            let band_rows = band_rows.max(1);
            let mut band = vec![[0.0f32; 4]; band_rows * w];
            let mut y = 0;
            while y < h {
                let rows = band_rows.min(h - y);
                let y0 = self.area.y0 + y as i32;
                surface.read_rgba_into(PixelRect::new(self.area.x0, y0, self.area.x1, y0 + rows as i32), &mut band[..rows * w]);
                for (i, pixel) in band[..rows * w].iter().enumerate() {
                    let clipped = clipping(*pixel);
                    mask.shadows[y * w + i] = clipped.shadows;
                    mask.highlights[y * w + i] = clipped.highlights;
                }
                y += rows;
            }
        }
        let mask = Arc::new(mask);
        self.mask = Some((revision, mask.clone()));
        Some((mask, revision))
    }

    #[cfg(test)]
    pub(crate) fn sample(&self, p: [f32; 2], revision: u64, before: bool, params: &CameraRaw) -> Option<[f32; 4]> {
        if !self.ready || !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
            return None;
        }
        let source = if before || params.is_identity() {
            &self.source
        } else if self.tiles_order == revision
            && let Some(source) = self.whole()
        {
            source
        } else {
            return None;
        };
        let x = self.area.x0 + ((p[0] * self.area.width() as f32) as i32).min((self.area.width() - 1) as i32);
        let y = self.area.y0 + ((p[1] * self.area.height() as f32) as i32).min((self.area.height() - 1) as i32);
        Some(source.rgba(x, y))
    }
}

/// The source with a raw file's tone `curve` and the raw-stage sliders of `params` applied to the
/// whole area, from the whole frame's maps as Open computes them ([`photocraft_io::raw::retone`]);
/// `None` without a curve or with neutral sliders. Kept in `kept` for the next develop with the same
/// sliders, so a change of another setting develops only the part on screen. It retones the developed
/// pixels, which already carry the black point, so it differs from Open only in the deepest shadows,
/// as `retone` documents. `stop` is asked before the re-tone and between the bands it writes back:
/// [`Stopped`] when it ended early, and nothing is kept.
fn retone(
    source: &Surface,
    curve: Option<&Arc<Vec<[f32; 2]>>>,
    area: PixelRect,
    params: &CameraRaw,
    kept: &Mutex<Retoned>,
    stop: &dyn Fn() -> bool,
) -> Result<Option<Surface>, Stopped> {
    let tone = raw_tone(params);
    let Some(curve) = curve.filter(|_| !tone.is_neutral()) else { return Ok(None) };
    let mut kept = kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((t, c, surface)) = kept.as_ref()
        && *t == tone
        && Arc::ptr_eq(c, curve)
    {
        return Ok(Some(surface.clone()));
    }
    if stop() {
        return Err(Stopped);
    }
    let (w, h) = (area.width() as usize, area.height() as usize);
    let mut px = vec![[0.0f32; 4]; w * h];
    source.read_rgba_into(area, &mut px);
    photocraft_io::raw::retone(&mut px, w, h, curve, tone);
    let fmt = source.format();
    let n = fmt.channels();
    // Written back in bands of rows, so only one band-sized buffer lives next to `px`
    // (a whole-area one is another 4 bytes per channel and pixel). Each band is read from
    // the source first to keep its stored alpha.
    let mut out = source.clone();
    let band = (65_536 / w.max(1)).max(1);
    let mut data = Vec::new();
    for (b, rows) in px.chunks(band * w.max(1)).enumerate() {
        if stop() {
            return Err(Stopped);
        }
        let y0 = area.y0 + (b * band) as i32;
        let rect = PixelRect::new(area.x0, y0, area.x1, y0 + (rows.len() / w.max(1)) as i32);
        source.read_region_into(rect, &mut data);
        for (o, q) in data.chunks_exact_mut(n).zip(rows) {
            let alpha = if fmt.alpha { o.get(n - 1).copied() } else { None };
            photocraft_raster::from_rgba_into(&fmt, *q, o);
            if let (Some(a), Some(last)) = (alpha, o.get_mut(n - 1)) {
                *last = a;
            }
        }
        out.write_region(rect, &data);
    }
    if stop() {
        return Err(Stopped);
    }
    *kept = Some((tone, curve.clone(), out.clone()));
    Ok(Some(out))
}

/// A re-tone that ended early because its develop is no longer wanted.
#[derive(Debug, PartialEq)]
struct Stopped;

/// The full-size result of `params` over `rect` of `base` (the source, or its re-tone when the
/// open-time dialog applied the raw-stage sliders, see [`retone`]): at 1:1 the preview shows close to
/// what Open will make. The selection or mask `coverage` mixes it with `source`. `stop` is asked between the develop's
/// stages and before each row it mixes: `None` when it ended early. The refinement develops parts ([`develop_part`]);
/// the tests compare with this whole develop.
#[cfg(test)]
fn develop(
    source: &Surface,
    base: Option<&Surface>,
    rect: PixelRect,
    params: &CameraRaw,
    inputs: &DevelopInputs,
    coverage: &Coverage,
    stop: &dyn Fn() -> bool,
) -> Option<Surface> {
    let result = photocraft_engine::lens_cmds::camera_raw_surface_until(base.unwrap_or(source), rect, params, inputs, stop)?;
    mix_coverage(source, result, rect, coverage, stop)
}

/// The frame's measurements a part of `area` of `base` developed with `params` needs, as the whole develop takes
/// them; `None` when the settings need none or they can't be taken (the part then develops the whole area). Kept
/// in `kept` under `key` (what makes `base` and `params`), so the next part of the same develop measures nothing.
/// [`Stopped`] when `stop` ended it.
fn prepared(
    base: &Surface,
    area: PixelRect,
    key: PreparedKey,
    params: &CameraRaw,
    kept: &Mutex<Prepared>,
    stop: &dyn Fn() -> bool,
) -> Result<Option<Arc<PreparedRegion>>, Stopped> {
    if !photocraft_algo::camera_raw::region_needs_frame(params) {
        return Ok(None);
    }
    let mut kept = kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let same = |(p, i, c): &PreparedKey| {
        *p == key.0
            && *i == key.1
            && match (c, &key.2) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (a, b) => a.is_none() && b.is_none(),
            }
    };
    if let Some((k, frame)) = kept.as_ref()
        && same(k)
    {
        return Ok(Some(frame.clone()));
    }
    let frame = photocraft_engine::lens_cmds::camera_raw_prepare_until(base, area, params, &key.1, stop).map(Arc::new);
    if stop() {
        return Err(Stopped);
    }
    if let Some(frame) = &frame {
        *kept = Some((key, frame.clone()));
    }
    Ok(frame)
}

/// The pixels a develop of `params` over `rect` of `area` reads at most ([`develop_part`]): the part and its filters'
/// reach, or the whole area when the part can't be developed on its own. The frame's measurements add no reach
/// (the Clarity guide they may keep only takes some away), so this is the reach without them.
fn develop_read(area: PixelRect, rect: PixelRect, params: &CameraRaw, inputs: &DevelopInputs) -> PixelRect {
    let mut reach = params.clone();
    (reach.dehaze, reach.shadows, reach.highlights, reach.whites, reach.blacks) = (0.0, 0.0, 0.0, 0.0, 0.0);
    photocraft_engine::lens_cmds::camera_raw_region_read(area, rect, &reach, inputs, None).unwrap_or(area)
}

/// The develop of `params` over `rect` of `base` with the whole develop of `area`'s pixels there, and the part it
/// holds: `rect`, or the whole `area` when the part can't be developed on its own. `frame` holds the frame's
/// measurements the settings need ([`prepared`]). `None` when `stop` ended it.
fn develop_part(
    base: &Surface,
    area: PixelRect,
    rect: PixelRect,
    params: &CameraRaw,
    inputs: &DevelopInputs,
    frame: Option<&PreparedRegion>,
    stop: &dyn Fn() -> bool,
) -> Option<(PixelRect, Surface)> {
    match photocraft_engine::lens_cmds::camera_raw_region_until(base, area, rect, params, inputs, frame, stop) {
        RegionDevelop::Done(surface) => Some((rect, surface)),
        RegionDevelop::Stopped => None,
        RegionDevelop::Unsupported => Some((area, photocraft_engine::lens_cmds::camera_raw_surface_until(base, area, params, inputs, stop)?)),
    }
}

/// `result`, the develop of `rect`, mixed with `source` by the selection or mask `coverage`. `stop` is asked before
/// each row: `None` when it ended early.
fn mix_coverage(source: &Surface, mut result: Surface, rect: PixelRect, coverage: &Coverage, stop: &dyn Fn() -> bool) -> Option<Surface> {
    if matches!(coverage, Coverage::None) {
        return Some(result);
    }
    let width = rect.width() as usize;
    let channels = source.channels();
    let mut original = Vec::new();
    let mut row = Vec::new();
    for y in rect.y0..rect.y1 {
        if stop() {
            return None;
        }
        let line = PixelRect::new(rect.x0, y, rect.x1, y + 1);
        source.read_region_into(line, &mut original);
        result.read_region_into(line, &mut row);
        for (x, (out, original)) in row.chunks_exact_mut(channels).zip(original.chunks_exact(channels)).take(width).enumerate() {
            let x = rect.x0 + x as i32;
            let alpha = match coverage {
                Coverage::Selection(mask) => mask.sample_channel(x, y, 0),
                Coverage::Mask(mask) => mask.value(x, y),
                Coverage::None => 1.0,
            }
            .clamp(0.0, 1.0);
            for (out, original) in out.iter_mut().zip(original) {
                *out = *original + (*out - *original) * alpha;
            }
        }
        result.write_region(line, &row);
    }
    Some(result)
}

/// Pixels per band [`display_image`] reads and colour-converts at once: at least `craft-cms`'s
/// parallel threshold (16K pixels), and small enough that a band's float scratch is 1 MiB.
const CROP_BAND_PIXELS: usize = 64 * 1024;

/// The texels `texels` (one per `factor` pixels each way from `region`'s origin) of `surface`'s
/// `area` into `out`, straight RGBA: each the alpha-weighted average of the pixels of its block that
/// lie in `area`, transparent where none does. Reads the area's rows once per band.
fn block_averages(surface: &Surface, area: PixelRect, region: RasterRect, factor: u32, texels: PixelRect, out: &mut [[f32; 4]]) {
    let f = i64::from(factor.max(1));
    let tw = texels.width() as usize;
    out.fill([0.0; 4]);
    if tw == 0 {
        return;
    }
    // Document columns of the texel row, clipped to the area.
    let x0 = (i64::from(region.x0) + i64::from(texels.x0) * f).max(i64::from(area.x0));
    let x1 = (i64::from(region.x0) + i64::from(texels.x1) * f).min(i64::from(area.x1));
    if x1 <= x0 {
        return;
    }
    let (Ok(x0), Ok(x1)) = (i32::try_from(x0), i32::try_from(x1)) else { return };
    let mut row = vec![[0.0f32; 4]; (x1 - x0) as usize];
    let mut sums = vec![[0.0f32; 5]; tw];
    for (ty, texel_row) in (texels.y0..texels.y1).zip(out.chunks_exact_mut(tw)) {
        sums.fill([0.0; 5]);
        let top = i64::from(region.y0) + i64::from(ty) * f;
        let (y0, y1) = (top.max(i64::from(area.y0)), (top + f).min(i64::from(area.y1)));
        for y in y0..y1 {
            let Ok(y) = i32::try_from(y) else { continue };
            surface.read_rgba_into(PixelRect::new(x0, y, x1, y + 1), &mut row);
            for (i, p) in row.iter().enumerate() {
                let x = i64::from(x0) + i as i64;
                let column = (x - i64::from(region.x0)) / f - i64::from(texels.x0);
                if let Some(sum) = usize::try_from(column).ok().and_then(|c| sums.get_mut(c)) {
                    let a = p[3];
                    sum[0] += p[0] * a;
                    sum[1] += p[1] * a;
                    sum[2] += p[2] * a;
                    sum[3] += a;
                    sum[4] += 1.0;
                }
            }
        }
        for (o, sum) in texel_row.iter_mut().zip(&sums) {
            if sum[4] > 0.0 && sum[3] > 0.0 {
                *o = [sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3], sum[3] / sum[4]];
            }
        }
    }
}

/// The visible pixels of `surface`, as the canvas shows them: the tests' whole-area reference for [`display_image`].
#[cfg(test)]
fn crop_image(surface: &Surface, area: PixelRect, display: &photocraft_engine::display_color::CanvasDisplay) -> ColorImage {
    display_image(area, display, |rect, out| surface.read_rgba_into(rect, out))
}

/// `area` as the canvas shows it, with `read` filling each band's float pixels. Converted in
/// bands of rows, in parallel off wasm, not one row or one whole copy at a time: a row is below
/// `craft-cms`'s parallel threshold, so a per-row conversion ran the display transform (any
/// document profile other than the monitor's, such as an Adobe RGB photo on sRGB) on one core of
/// the UI thread for every edit (#4682).
pub(crate) fn display_image(
    area: PixelRect,
    display: &photocraft_engine::display_color::CanvasDisplay,
    read: impl Fn(PixelRect, &mut [[f32; 4]]) + Sync,
) -> ColorImage {
    let (width, height) = (area.width() as usize, area.height() as usize);
    let mut pixels = vec![Color32::TRANSPARENT; width * height];
    if width == 0 {
        return ColorImage::new([width, height], pixels);
    }
    let band_rows = (CROP_BAND_PIXELS / width).max(1);
    let band = |index: usize, out: &mut [Color32]| {
        let y0 = area.y0.saturating_add((index * band_rows) as i32);
        let rect = PixelRect::new(area.x0, y0, area.x1, y0.saturating_add((out.len() / width) as i32));
        let mut buf = photocraft_compose::Buffer { rect, px: vec![[0.0; 4]; out.len()] };
        read(rect, &mut buf.px);
        let img = display.to_rgba8(&buf);
        for (o, &[r, g, b, a]) in out.iter_mut().zip(img.pixels.as_chunks::<4>().0) {
            *o = Color32::from_rgba_unmultiplied(r, g, b, a);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels.par_chunks_mut(band_rows * width).enumerate().for_each(|(i, out)| band(i, out));
    }
    #[cfg(target_arch = "wasm32")]
    for (i, out) in pixels.chunks_mut(band_rows * width).enumerate() {
        band(i, out);
    }
    ColorImage::new([width, height], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::PixelFormat;

    fn exposure_only(exposure: f32) -> CameraRaw {
        let mut params = CameraRaw::default();
        params.exposure = exposure;
        params
    }

    /// The refinement's inputs: full resolution, so pixel scale 1.
    fn inputs() -> DevelopInputs {
        DevelopInputs { pixel_scale: 1.0, ..Default::default() }
    }

    #[test]
    fn refinement_uses_the_engine_at_source_resolution_and_respects_selection() {
        let area = PixelRect::new(10, -5, 42, 19);
        let mut source = Surface::new(PixelFormat::RGBA8);
        let mut values = vec![0.0; 32 * 24 * 4];
        for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            p.copy_from_slice(&[if i % 2 == 0 { 0.1 } else { 0.8 }, 0.3, 0.6, 1.0]);
        }
        source.write_region(area, &values);
        let mut params = CameraRaw::default();
        (params.exposure, params.texture, params.grain_amount) = (0.5, 15.0, 30.0);
        let expected = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
        assert_eq!(develop(&source, None, area, &params, &inputs(), &Coverage::None, &|| false).expect("a develop never told to stop finishes"), expected);
        let mask = Surface::with_default(PixelFormat::GRAY8, &[0.0]);
        assert_eq!(
            develop(&source, None, area, &params, &inputs(), &Coverage::Selection(mask), &|| false).expect("a develop never told to stop finishes"),
            source
        );
    }
    #[test]
    fn a_raw_open_refines_raw_stage_sliders_from_the_whole_frame() {
        // Shadows on a raw being opened: the full-size refinement retones the whole frame (as
        // Open does) and runs the rest of the pipeline after, instead of the filter's Shadows.
        let area = PixelRect::new(0, 0, 96, 64);
        let mut source = Surface::new(PixelFormat::RGBA16);
        let mut values = vec![0.0; 96 * 64 * 4];
        for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if (i % 96) < 48 { 0.12 } else { 0.7 };
            p.copy_from_slice(&[v, v * 0.9, v * 0.8, 1.0]);
        }
        source.write_region(area, &values);
        let curve = [[0.01, 0.01], [0.05, 0.12], [0.3, 0.6], [1.0, 1.0]];
        let mut params = CameraRaw::default();
        (params.shadows, params.exposure) = (80.0, 0.25);
        let base =
            retone(&source, Some(&Arc::new(curve.to_vec())), area, &params, &Mutex::new(None), &|| false).expect("a re-tone never told to stop finishes");
        let refined = develop(&source, base.as_ref(), area, &without_raw_tone(&params), &inputs(), &Coverage::None, &|| false)
            .expect("a develop never told to stop finishes");
        let mut px = vec![[0.0f32; 4]; 96 * 64];
        source.read_rgba_into(area, &mut px);
        let tone = photocraft_io::raw::Tone { shadows: 80.0, ..Default::default() };
        photocraft_io::raw::retone(&mut px, 96, 64, &curve, tone);
        let mut retoned = source.clone();
        let flat: Vec<f32> = px.iter().flatten().copied().collect();
        retoned.write_region(area, &flat);
        let expected = photocraft_engine::lens_cmds::camera_raw_surface(&retoned, area, &exposure_only(0.25), &inputs());
        let (a, b) = (refined.rgba(10, 30), expected.rgba(10, 30));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 2e-4), "{a:?} vs {b:?}");
        assert!(
            refined.rgba(10, 30)[0] > source.rgba(10, 30)[0] + 0.02,
            "the shadow side is lifted: {:?} from {:?}, retoned {:?}",
            refined.rgba(10, 30),
            source.rgba(10, 30),
            retoned.rgba(10, 30)
        );
        // Without a raw curve Shadows is the filter's.
        let filter = develop(&source, None, area, &params, &inputs(), &Coverage::None, &|| false).expect("a develop never told to stop finishes");
        assert_eq!(filter, photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs()));
    }

    /// A re-tone whose develop is replaced stops before it ends and keeps nothing for the next develop.
    #[test]
    fn a_stopped_retone_ends_early_and_keeps_nothing() {
        let area = PixelRect::new(0, 0, 64, 2048);
        let source = Surface::with_default(PixelFormat::RGBA16, &[0.2, 0.3, 0.4, 1.0]);
        let curve = Arc::new(vec![[0.01, 0.01], [0.05, 0.12], [0.3, 0.6], [1.0, 1.0]]);
        let mut params = CameraRaw::default();
        params.shadows = 60.0;
        let kept = Mutex::new(None);
        // Told to stop once it has started writing back its bands.
        let asks = std::cell::Cell::new(0);
        let stop = || {
            asks.set(asks.get() + 1);
            asks.get() > 2
        };
        assert_eq!(retone(&source, Some(&curve), area, &params, &kept, &stop), Err(Stopped), "a stopped re-tone reports it");
        assert!(kept.lock().unwrap().is_none(), "and keeps no part-way surface");
        assert!(retone(&source, Some(&curve), area, &params, &kept, &|| false).is_ok_and(|s| s.is_some()), "never told to stop, it finishes");
        assert!(kept.lock().unwrap().is_some(), "and is kept for the next develop");
    }

    /// A develop replaced while it mixes the selection's coverage stops there instead of mixing every row.
    #[test]
    fn a_develop_stopped_while_mixing_coverage_ends_early() {
        let area = PixelRect::new(0, 0, 32, 64);
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.2, 0.3, 0.4, 1.0]);
        let params = exposure_only(0.5);
        let mask = || Coverage::Selection(Surface::with_default(PixelFormat::GRAY8, &[0.5]));
        // How often the engine's stages ask, so the stop below comes only after they are all done.
        let engine_asks = std::cell::Cell::new(0);
        develop(&source, None, area, &params, &inputs(), &Coverage::None, &|| {
            engine_asks.set(engine_asks.get() + 1);
            false
        })
        .expect("a develop never told to stop finishes");
        let asks = std::cell::Cell::new(0);
        let stop = || {
            asks.set(asks.get() + 1);
            asks.get() > engine_asks.get()
        };
        assert!(develop(&source, None, area, &params, &inputs(), &mask(), &stop).is_none(), "told to stop while mixing, it ends early");
        assert!(develop(&source, None, area, &params, &inputs(), &mask(), &|| false).is_some(), "never told to stop, it finishes");
    }

    #[test]
    fn stale_refinements_and_failed_old_revisions_do_not_replace_new_settings() {
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.2, 0.4, 0.6, 1.0]);
        let mut preview = DetailPreview::new(source.clone(), PixelRect::new(0, 0, 16, 16), Coverage::None);
        let whole = PixelRect::new(0, 0, 16, 16);
        let tile = |surface: &Surface| Tile { rect: whole, surface: surface.clone() };
        preview.wanted = Some(Wanted { order: 2, params: CameraRaw::default(), inputs: inputs(), ctx: Context::default() });
        preview.active = true;
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((1, whole, rx, Arc::default()));
        tx.send(Ok((1, tile(&source)))).unwrap();
        preview.poll();
        assert!(preview.tiles.is_empty());
        assert!(!preview.pending());
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((1, whole, rx, Arc::default()));
        tx.send(Err("old failure".into())).unwrap();
        preview.poll();
        assert_eq!(preview.failed_revision, Some(1), "a failure must not suppress the new revision");
        assert!(preview.error.is_none(), "an old failure is not the wanted develop's");
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((2, whole, rx, Arc::default()));
        tx.send(Ok((2, tile(&source)))).unwrap();
        preview.refresh();
        assert_eq!((preview.tiles_order, preview.tiles.len()), (2, 1));
        assert!(preview.ready && preview.shown().map(|s| s.0) == Some(2), "the wanted develop is shown");
        assert!(preview.error.is_none());
        preview.unwant();
        assert!(!preview.ready && preview.shown().is_none(), "a view the proxy serves shows the proxy");
        // Zoomed in again with the same settings: the develop that landed is shown, none starts.
        preview.want(&Context::default(), 9, &CameraRaw::default(), &inputs(), whole);
        assert!(preview.shown().map(|s| s.0) == Some(2) && !preview.pending(), "the same settings are not developed again");
    }

    /// The refinement is collected outside tests too (#17012): asked for, it lands and is shown, and the
    /// develop of newer settings replaces it.
    #[test]
    fn a_wanted_develop_lands_and_follows_newer_settings() {
        let area = PixelRect::new(0, 0, 8, 4);
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.25, 0.25, 0.25, 1.0]);
        let mut preview = DetailPreview::new(source, area, Coverage::None);
        let ctx = Context::default();
        let wait = |preview: &mut DetailPreview, order: u64| {
            for _ in 0..3000 {
                preview.refresh();
                if preview.shown().map(|s| s.0) == Some(order) && preview.ready {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            panic!("the develop {order} never landed: pending {}, error {:?}", preview.pending(), preview.error);
        };
        preview.want(&ctx, 1, &exposure_only(0.0), &inputs(), area);
        wait(&mut preview, 1);
        let first = preview.tiles[0].surface.rgba(3, 2);
        // A pan asks again with the same settings: the landed develop stays shown, nothing is developed again.
        preview.want(&ctx, 7, &exposure_only(0.0), &inputs(), area);
        assert!(preview.shown().map(|s| s.0) == Some(1) && !preview.pending(), "the same settings are not developed again");
        preview.want(&ctx, 2, &exposure_only(1.0), &inputs(), area);
        assert!(!preview.ready, "the old develop is not shown for new settings");
        wait(&mut preview, 2);
        let second = preview.tiles[0].surface.rgba(3, 2);
        assert!(second[0] > first[0] + 0.1, "the newer settings are developed: {second:?} after {first:?}");
    }

    /// A reduced read averages each texel's block, so a view of the whole refined image (Fit) reads it too.
    #[test]
    fn a_reduced_read_averages_blocks_and_leaves_the_outside_transparent() {
        let area = PixelRect::new(0, 0, 4, 2);
        let mut source = Surface::new(PixelFormat::RGBA8);
        let values: Vec<f32> = (0..8).flat_map(|i| if i % 2 == 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
        source.write_region(area, &values);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(4, 2), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        preview.show_whole(1, source);
        let mut out = ColorImage::new([3, 1], vec![Color32::RED; 3]);
        assert!(preview.read(PixelRect::new(0, 0, 6, 2), 2, &display, &mut out));
        let grey = out.pixels[0];
        assert!(grey.r() > 110 && grey.r() < 150 && grey.a() == 255, "white and black average to mid grey: {grey:?}");
        assert_eq!(out.pixels[1], grey);
        assert_eq!(out.pixels[2], Color32::TRANSPARENT, "past the refined area");
    }

    #[test]
    fn full_resolution_sampling_and_crops_keep_fine_detail_at_every_supported_depth() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            for mode in [ColorMode::Rgb, ColorMode::Grayscale] {
                let format = PixelFormat { mode, sample: depth, alpha: true };
                let area = PixelRect::new(-12, 8, 28, 38);
                let mut source = Surface::new(format);
                let channels = format.channels();
                let mut pixels = vec![0.0; 40 * 30 * channels];
                for (i, pixel) in pixels.chunks_exact_mut(channels).enumerate() {
                    pixel.fill(if i % 2 == 0 { 0.1 } else { 0.9 });
                    pixel[channels - 1] = 1.0;
                }
                source.write_region(area, &pixels);
                let mut params = CameraRaw::default();
                (params.exposure, params.sharpen_amount, params.grain_amount) = (0.5, 20.0, 30.0);
                let full = develop(&source, None, area, &params, &inputs(), &Coverage::None, &|| false).expect("a develop never told to stop finishes");
                let expected = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
                assert_eq!(full, expected);
                let mut preview = DetailPreview::new(source, area, Coverage::None);
                preview.show_whole(1, full);
                let dark = preview.sample([0.0, 0.0], 1, false, &params).unwrap();
                let light = preview.sample([1.0 / 40.0, 0.0], 1, false, &params).unwrap();
                assert!(light[0] - dark[0] > 0.5, "native alternating pixels survive: {mode:?}/{depth:?}");
                let mut doc =
                    photocraft_doc::Document::new("test", photocraft_geom::Size::new(40, 30), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
                doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
                let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
                assert_eq!(crop_image(&expected, PixelRect::new(-12, 8, -10, 9), &display).size, [2, 1]);
                assert!(preview.sample([f32::NAN, 0.0], 1, false, &params).is_none());
                assert!(preview.sample([0.5, 0.5], 2, false, &params).is_none());
            }
        }
    }

    #[test]
    fn refined_crop_uses_linear_document_display_encoding() {
        let area = PixelRect::new(0, 0, 1, 1);
        let mut source =
            Surface::new(photocraft_color::PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample: photocraft_color::SampleType::F32, alpha: true });
        source.write_region(area, &[0.25, 0.25, 0.25, 1.0]);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(1, 1), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::F32);
        doc.icc_profile = Some(craft::cms::Builtin::LinearSrgb.profile().to_bytes());
        let mut color = photocraft_engine::color_cmds::ColorState::default();
        color.settings.monitor_profile = "srgb".into();
        let display = color.canvas_display(&doc).unwrap();
        let image = crop_image(&source, area, &display);
        assert!(image.pixels[0].r() > 130, "linear 0.25 should be shown as encoded sRGB");
    }

    #[test]
    fn huge_sparse_images_keep_the_proxy_without_starting_an_unbounded_worker() {
        let source = Surface::new(PixelFormat::RGBA8);
        let mut preview = DetailPreview::new(source, PixelRect::new(0, 0, 8001, 8000), Coverage::None);
        preview.request(&Context::default(), 1, &exposure_only(1.0), &inputs(), PixelRect::new(0, 0, 8001, 8000));
        assert!(!preview.pending());
        assert!(preview.error.as_deref().unwrap().contains("64 megapixels"));
        // The refusal is the oversized part's: a part of the same settings within the limit starts.
        preview.request(&Context::default(), 1, &exposure_only(1.0), &inputs(), PixelRect::new(0, 0, 1000, 800));
        assert!(preview.pending() && preview.error.is_none(), "{:?}", preview.error);
    }

    /// The open-time re-tone reads the whole area, so an oversized area keeps the proxy for raw-stage sliders even
    /// when the part on screen is small; without them the small part starts.
    #[test]
    fn an_oversized_whole_area_retone_keeps_the_proxy() {
        let mut preview = DetailPreview::new(Surface::new(PixelFormat::RGBA8), PixelRect::new(0, 0, 8001, 8000), Coverage::None);
        preview.raw_curve = Some(Arc::new(vec![[0.0, 0.0], [1.0, 1.0]]));
        let part = PixelRect::new(0, 0, 500, 400);
        let mut shadows = CameraRaw::default();
        shadows.shadows = 40.0;
        preview.request(&Context::default(), 1, &shadows, &inputs(), part);
        assert!(!preview.pending() && preview.error.as_deref().is_some_and(|e| e.contains("64 megapixels")));
        preview.request(&Context::default(), 1, &exposure_only(0.5), &inputs(), part);
        assert!(preview.pending(), "{:?}", preview.error);
    }

    /// With every slot holding a part the view needs, the next develop covers the whole view, so dropping the oldest
    /// part when it lands loses nothing and the view becomes refined (a part per gap would evict another needed part
    /// each time).
    #[test]
    fn a_full_cache_refines_the_whole_view_in_one_part() {
        let area = PixelRect::new(0, 0, 4000, 400);
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.3, 0.3, 0.3, 1.0]);
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        preview.show_whole(1, source.clone());
        // Eight narrow parts the view needs, and a gap left of them.
        preview.tiles = (0..MAX_TILES as i32).map(|i| Tile { rect: PixelRect::new(500 + 250 * i, 0, 750 + 250 * i, 400), surface: source.clone() }).collect();
        let visible = PixelRect::new(0, 0, 2500, 400);
        let ctx = Context::default();
        preview.want(&ctx, 1, &CameraRaw::default(), &inputs(), visible);
        let developing = preview.developing().expect("the gap is refined");
        assert!(developing.contains_rect(&visible), "one part covers the whole view: {developing:?}");
        for _ in 0..3000 {
            preview.refresh();
            if preview.ready {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(preview.ready && preview.tiles.len() <= MAX_TILES, "{} parts, error {:?}", preview.tiles.len(), preview.error);
    }

    /// A reduced read whose texel block spans two parts is not served from the parts (the overlay can't write it):
    /// the caller reads the proxy instead of a transparent seam.
    #[test]
    fn a_block_across_two_parts_is_not_read_from_them() {
        let area = PixelRect::new(0, 0, 2002, 4);
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.5, 0.5, 0.5, 1.0]);
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        preview.show_whole(1, source.clone());
        preview.tiles =
            vec![Tile { rect: PixelRect::new(0, 0, 1001, 4), surface: source.clone() }, Tile { rect: PixelRect::new(1001, 0, 2002, 4), surface: source }];
        let mut doc =
            photocraft_doc::Document::new("test", photocraft_geom::Size::new(2002, 4), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut out = ColorImage::new([2, 2], vec![Color32::RED; 4]);
        assert!(!preview.read(PixelRect::new(1000, 0, 1004, 4), 2, &display, &mut out), "the block 1000..1002 spans both parts");
        let mut out = ColorImage::new([2, 2], vec![Color32::RED; 4]);
        assert!(preview.read(PixelRect::new(1002, 0, 1006, 4), 2, &display, &mut out), "blocks inside one part are read");
        assert!(out.pixels.iter().all(|p| p.a() == 255));
    }

    #[test]
    fn read_converts_only_the_asked_part_and_clipping_follows_the_refined_area() {
        let area = PixelRect::new(4, 2, 8, 4);
        let mut source = Surface::new(PixelFormat::RGBA8);
        let values: Vec<f32> = (0..8).flat_map(|i| if i % 4 == 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.5, 0.5, 0.5, 1.0] }).collect();
        source.write_region(area, &values);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(16, 8), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        let mut out = ColorImage::new([4, 2], vec![Color32::RED; 8]);
        assert!(!preview.read(PixelRect::new(2, 2, 6, 4), 1, &display, &mut out), "nothing refined yet: the caller reads the proxy");
        assert!(preview.clipping().is_none());
        preview.show_whole(3, source);
        // Columns 2 and 3 lie left of the area and stay transparent; column 4 is the first refined one.
        assert!(preview.read(PixelRect::new(2, 2, 6, 4), 1, &display, &mut out));
        assert_eq!(out.pixels[0], Color32::TRANSPARENT);
        assert_eq!(out.pixels[1], Color32::TRANSPARENT);
        assert_eq!(out.pixels[2], Color32::WHITE);
        assert_ne!(out.pixels[3], Color32::WHITE);
        let (mask, revision) = preview.clipping().unwrap();
        assert_eq!((revision, mask.size), (3, [4, 2]));
        assert_eq!(mask.at(0, 0).highlights, craft::imaging::scopes::ChannelMask::RGB);
        assert!(mask.at(1, 0).highlights.is_empty());
    }

    #[test]
    fn banded_crop_matches_one_conversion_of_the_whole_area() {
        // Several bands, a ragged last one and an area off the image origin, through a real
        // transform (an Adobe RGB document on an sRGB monitor) and without one.
        let area = PixelRect::new(-3, 5, 1021, 5 + 2 * (CROP_BAND_PIXELS / 1024) as i32 + 7);
        let mut source = Surface::new(PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample: photocraft_color::SampleType::U8, alpha: true });
        let n = (area.width() * area.height()) as usize;
        let px: Vec<f32> = (0..n).flat_map(|i| [(i % 251) as f32 / 255.0, (i % 241) as f32 / 255.0, (i % 239) as f32 / 255.0, (i % 7) as f32 / 6.0]).collect();
        source.write_region(area, &px);
        for profile in [craft::cms::Builtin::AdobeRgbCompat, craft::cms::Builtin::Srgb] {
            let mut doc =
                photocraft_doc::Document::new("test", photocraft_geom::Size::new(1024, 1024), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
            doc.icc_profile = Some(profile.profile().to_bytes());
            let mut color = photocraft_engine::color_cmds::ColorState::default();
            color.settings.monitor_profile = "srgb".into();
            let display = color.canvas_display(&doc).unwrap();
            assert_eq!(display.transform.is_some(), profile == craft::cms::Builtin::AdobeRgbCompat);
            let mut whole = photocraft_compose::Buffer { rect: area, px: vec![[0.0; 4]; n] };
            source.read_rgba_into(area, &mut whole.px);
            let expected = display.to_rgba8(&whole);
            let image = crop_image(&source, area, &display);
            assert_eq!(image.size, [area.width() as usize, area.height() as usize]);
            let expected: Vec<Color32> = expected.pixels.as_chunks::<4>().0.iter().map(|&[r, g, b, a]| Color32::from_rgba_unmultiplied(r, g, b, a)).collect();
            assert_eq!(image.pixels, expected, "{profile:?}");
        }
        assert_eq!(
            crop_image(
                &source,
                PixelRect::new(0, 0, 0, 4),
                &photocraft_engine::color_cmds::ColorState::default()
                    .canvas_display(&photocraft_doc::Document::new(
                        "t",
                        photocraft_geom::Size::new(1, 1),
                        photocraft_doc::ColorMode::Rgb,
                        photocraft_doc::SampleType::U8
                    ))
                    .unwrap()
            )
            .size,
            [0, 4]
        );
    }
}

#[cfg(test)]
mod frame_wide_tests;
