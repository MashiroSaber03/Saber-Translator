use craft::behavior::PixelSize;
use craft::behavior::geometry::Homography;
use craft::behavior::kurbo::Point;
use craft::imaging::ui::transform_preview::{PreviewMask, PreviewPixels, PreviewTextures, StyledPreview};
use craft::ui::canvas::{PixelRect, RasterSource};
use craft::ui::primitives::Revision;

use super::begin::{Entry, selected_now};
use super::{Arc, Color32, Document, Follow, LayerContent, LayerId, OpenPreview, PhotocraftApp, Several, cancel, json};
use crate::state::FreeTransform;

/// The two halves of the same snapshot: display the document without the moving pixels only
/// once the texture to draw in their place is ready.
pub(crate) struct Prepared {
    doc: Arc<Document>,
    pixels: PreviewPixels,
    above: Option<Above>,
    several: Option<Several>,
    hidden: Vec<LayerId>,
    area: Option<photocraft_geom::Rect>,
    opacity: f32,
    styled: bool,
}

impl Prepared {
    pub(super) fn install(self, app: &mut PhotocraftApp, session: u64, revision: u64, selected: Option<Vec<LayerId>>) {
        app.transform_area = self.area.map(|area| super::OpenArea { doc: self.doc.id, key: super::preview_key(session), revision, area });
        let textures = PreviewTextures::new(&mut app.texture_serials, format!("transform-{session}"), self.pixels);
        let mut preview = match app.transform_preview.take().filter(|p| p.session == session) {
            Some(mut preview) => {
                preview.doc = self.doc;
                preview.textures = textures;
                preview.preparation = Preparation::Ready;
                preview
            }
            None => OpenPreview::new(session, self.doc, textures, app.ui.tool),
        };
        preview.opacity = self.opacity;
        preview.above = self.above;
        preview.several = self.several;
        preview.styled = self.styled.then(|| StyledPreview::new(format!("transform-{session}-styled")));
        preview.follow = selected.map(|ids| Follow { revision, hidden: self.hidden, selected: Some(ids) });
        app.transform_preview = Some(preview);
    }
}

type PreviewResult = Result<Prepared, String>;

pub(super) enum Preparation {
    Pending(PendingPreview),
    Ready,
    Failed,
}

/// The session owns both its cancellation flag and its result. A result from a closed
/// box therefore cannot be installed in the next one, even on the same document and layer.
pub(super) struct PendingPreview {
    result: std::sync::mpsc::Receiver<PreviewResult>,
    inline: Option<Box<dyn FnOnce() + Send>>,
    cancel: craft::host::queue::Cancel,
    frame: u64,
    revision: u64,
}

impl PendingPreview {
    fn new(app: &PhotocraftApp, ctx: &egui::Context, revision: u64, prepare: impl FnOnce(&dyn Fn() -> bool) -> PreviewResult + Send + 'static) -> Self {
        let (tx, result) = std::sync::mpsc::sync_channel(1);
        let cancel = craft::host::queue::Cancel::new();
        let token = cancel.clone();
        let repaint = ctx.clone();
        let build: Box<dyn FnOnce() + Send> = Box::new(move || {
            if !token.is_cancelled() {
                let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&|| token.is_cancelled())))
                    .unwrap_or_else(|_| Err("Free Transform preview failed".into()));
                let _ = tx.send(prepared);
                repaint.request_repaint();
            }
        });
        let inline = if app.session.cooperative_jobs() || cfg!(target_arch = "wasm32") {
            Some(build)
        } else {
            app.framework.host().jobs().spawn("transform-preview", build);
            None
        };
        ctx.request_repaint();
        Self { result, inline, cancel, revision, frame: ctx.cumulative_frame_nr() }
    }

    fn take(&mut self, ctx: &egui::Context, wait: bool) -> Option<PreviewResult> {
        let frame = ctx.cumulative_frame_nr();
        if !wait && self.frame == frame {
            return None;
        }
        self.frame = frame;
        if let Some(build) = self.inline.take() {
            build();
        }
        if wait {
            return Some(self.result.recv().unwrap_or_else(|_| Err("Free Transform preview stopped".into())));
        }
        match self.result.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err("Free Transform preview stopped".into())),
        }
    }
}

impl Drop for PendingPreview {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Open the controls' session before its first gesture update. Commands that need their
/// prepared preview immediately use the same snapshot builder inline.
pub(super) fn open_preview(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    entry: Entry,
    transform: FreeTransform,
    doc: Arc<Document>,
    prepare: impl FnOnce(&dyn Fn() -> bool) -> PreviewResult + Send + 'static,
) -> Result<(), String> {
    let revision = app.session.active().ok_or("no document")?.revision;
    let selected = if transform.target.is_none() || crate::frame_tool::frame_transform(&transform) { selected_now(app) } else { None };
    let session = transform.id;
    if entry == Entry::Command {
        prepare(&|| false)?.install(app, session, revision, selected);
    } else {
        let pending = PendingPreview::new(app, ctx, revision, prepare);
        let textures = PreviewTextures::new(
            &mut app.texture_serials,
            format!("transform-{session}-pending"),
            PreviewPixels::new(egui::ColorImage::new([1, 1], vec![Color32::TRANSPARENT]), [1.0, 1.0]),
        );
        let mut preview = OpenPreview::new(session, doc, textures, app.ui.tool);
        preview.preparation = Preparation::Pending(pending);
        preview.follow = selected.map(|ids| Follow { revision, hidden: Vec::new(), selected: Some(ids) });
        app.transform_preview = Some(preview);
    }
    app.ui.transform = Some(transform);
    Ok(())
}

pub(crate) fn poll_preview(app: &mut PhotocraftApp, ctx: &egui::Context) {
    finish_preview(app, ctx, false);
}

/// Publish the prepared snapshot and its moving pixels together. An explicit switch to Warp
/// needs the original texels before it can replace them with their unwarped version.
pub(super) fn finish_preview(app: &mut PhotocraftApp, ctx: &egui::Context, wait: bool) {
    let Some(pv) = app.transform_preview.as_mut() else { return };
    let Preparation::Pending(pending) = &mut pv.preparation else { return };
    let Some(result) = pending.take(ctx, wait) else { return };
    let (revision, session) = (pending.revision, pv.session);
    let selected = pv.follow.as_mut().and_then(|f| f.selected.take());
    match result {
        Ok(prepared) => prepared.install(app, session, revision, selected),
        Err(error) => {
            pv.preparation = Preparation::Failed;
            if pv.committing.is_none() {
                cancel(app);
            }
            crate::notices::error(app, error);
        }
    }
}

fn check_cancel(canceled: &dyn Fn() -> bool) -> Result<(), String> {
    if canceled() { Err("Free Transform preview canceled".into()) } else { Ok(()) }
}

pub(super) fn prepare_layer(
    doc: &Arc<Document>,
    id: LayerId,
    b: photocraft_geom::Rect,
    max_side: usize,
    frame_only: bool,
    plan: AbovePlan,
    canceled: &dyn Fn() -> bool,
) -> Result<Prepared, String> {
    let layer = doc.layer(id).ok_or("no layer")?;
    // Preview document: the moving pixels removed (layer hidden, or the selection lifted out).
    let mut pd = (**doc).clone();
    let mut lifted = None;
    // Type, shapes and smart objects move whole, selection or not (#2630): only pixels are lifted.
    if let Some(sel) = doc.selection.clone().filter(|_| !photocraft_engine::transform_cmds::moves_whole(layer) && layer.surface().is_some()) {
        if let Some(surf) = pd.layer_mut(id).and_then(|l| l.surface_mut()) {
            let (l, rest) = photocraft_engine::transform_cmds::split_selected(surf, &sel).map_err(|e| e.to_string())?;
            *surf = rest;
            lifted = Some(l);
        }
    } else if let Some(l) = pd.layer_mut(id) {
        l.visible = false;
    }
    plan.hide_in(&mut pd.layers);
    // What the preview document changes: the moving layer and the covering layers it leaves
    // out, so the canvas redraws only there (`transform_tool::damage`), not the whole document.
    let canvas = doc.bounds();
    let area = std::iter::once(id)
        .chain(plan.ids.iter().copied())
        .map(|l| doc.layer(l).map_or(Some(canvas), |l| photocraft_compose::change_bounds(l, canvas)))
        .try_fold(photocraft_geom::Rect::EMPTY, |r, b| {
            let b = b?;
            Some(if r.is_empty() {
                b
            } else if b.is_empty() {
                r
            } else {
                r.union(&b)
            })
        });
    let whole = lifted.is_none();
    let styled = whole && photocraft_compose::effects::has_effects(layer);
    check_cancel(canceled)?;
    let above = plan.image(max_side);
    check_cancel(canceled)?;
    let (image, uv) = preview_image(doc, id, lifted.as_ref(), b, max_side, styled);
    Ok(Prepared {
        doc: if frame_only { doc.clone() } else { Arc::new(pd) },
        pixels: PreviewPixels::new(image, uv),
        above: (!frame_only).then(|| Above::from_plan(max_side, plan, above)),
        hidden: (whole && !frame_only).then_some(id).into_iter().collect(),
        area,
        styled: styled && !frame_only,
        opacity: layer.opacity * layer.fill_opacity,
        several: None,
    })
}

pub(super) fn prepare_several(
    doc: &Document,
    ids: Vec<LayerId>,
    top: LayerId,
    b: photocraft_geom::Rect,
    session: u64,
    max_side: usize,
    canceled: &dyn Fn() -> bool,
) -> PreviewResult {
    use photocraft_engine::transform_cmds as tc;
    // `under`: the canvas under the box, without the moving pixels. `moving`: those pixels alone.
    let mut under = doc.clone();
    let mut lifted = Vec::new();
    let mut hidden = Vec::new();
    for &id in &ids {
        check_cancel(canceled)?;
        let Some(l) = doc.layer(id) else { continue };
        match (doc.selection.as_ref().filter(|_| !tc::moves_whole(l)), l.surface()) {
            (Some(sel), Some(surf)) => {
                let (part, rest) = tc::split_selected(surf, sel).map_err(|e| e.to_string())?;
                if let Some(s) = under.layer_mut(id).and_then(|l| l.surface_mut()) {
                    *s = rest;
                }
                lifted.push((id, part));
            }
            _ => {
                if let Some(l) = under.layer_mut(id) {
                    l.visible = false;
                }
                hidden.push(id);
            }
        }
    }

    check_cancel(canceled)?;
    let above = Above::new(doc, top, max_side);
    above.hide_in(&mut under.layers);
    // Opacity, fill, masks and styles are in the composite already.
    let mut several = Several { name: format!("transform-{session}"), max_side, moving: Several::shown(doc, &ids, &lifted), lifted, ids, frame: b, rect: b };
    check_cancel(canceled)?;
    let pixels = several.pixels();
    Ok(Prepared { doc: Arc::new(under), pixels, above: Some(above), hidden, area: None, styled: false, opacity: 1.0, several: Some(several) })
}

pub(super) fn prepare_lone(
    doc: &Document,
    surf: &photocraft_raster::Surface,
    target: &serde_json::Value,
    layer: LayerId,
    b: photocraft_geom::Rect,
    max_side: usize,
    canceled: &dyn Fn() -> bool,
) -> PreviewResult {
    use photocraft_engine::transform_cmds as tc;
    let whole;
    let sel = match &doc.selection {
        Some(s) => s,
        None => {
            let mut s = photocraft_raster::Surface::new(photocraft_color::PixelFormat::GRAY8);
            s.fill_rect(b, &[1.0]);
            whole = s;
            &whole
        }
    };
    let (lifted, rest) = tc::split_gray_selected(surf, sel).map_err(|e| e.to_string())?.ok_or("this channel can't be transformed")?;
    check_cancel(canceled)?;
    let mut pd = doc.clone();
    let tp = json!({ "target": target });
    if let Ok(Some(s)) = tc::lone_target_mut(&mut pd, Some(layer), &tp) {
        *s = rest;
    }
    Ok(Prepared {
        doc: Arc::new(pd),
        pixels: read_surface(&lifted, b, max_side),
        above: None,
        hidden: Vec::new(),
        area: None,
        styled: false,
        opacity: 0.6,
        several: None,
    })
}

/// How a source rectangle is read into texels: the integer factor `k` that brings its long side
/// within the GPU's texture limit, and the texel counts that follow. The pixels and a mask of the
/// same rectangle use one `Reduction`, so the mask has one value per texel.
struct Reduction {
    /// Source pixels wide and high.
    size: [usize; 2],
    /// Source pixels per texel along each axis.
    k: usize,
    /// Texels wide and high.
    texels: [usize; 2],
}

impl Reduction {
    /// `None` for an empty rectangle.
    fn of(b: photocraft_geom::Rect, max_side: usize) -> Option<Self> {
        let (w, h) = (b.width() as usize, b.height() as usize);
        if w == 0 || h == 0 {
            return None;
        }
        let k = w.max(h).div_ceil(max_side.max(1)).max(1);
        Some(Self { size: [w, h], k, texels: [w.div_ceil(k), h.div_ceil(k)] })
    }

    /// The uv extent of the texels that covers the source.
    fn uv(&self) -> [f32; 2] {
        [self.size[0] as f32 / (self.texels[0] * self.k) as f32, self.size[1] as f32 / (self.texels[1] * self.k) as f32]
    }
}

/// `out` in rows of `len` texels, each with its row index, in parallel on native targets.
fn par_rows<T: Send>(out: &mut [T], len: usize, row: impl Fn(usize, &mut [T]) + Sync) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(len.max(1)).enumerate().for_each(|(i, o)| row(i, o));
    }
    #[cfg(target_arch = "wasm32")]
    for (i, o) in out.chunks_mut(len.max(1)).enumerate() {
        row(i, o);
    }
}

/// Reads `b` of `surf` as premultiplied texels, at full resolution when it fits in `max_side`
/// (else box-filtered down by the smallest integer factor that fits), with the uv extent of them
/// that covers `b`. The layer's masks are [`read_mask`]'s, applied with `PreviewPixels::masked`.
pub(crate) fn read_surface(surf: &photocraft_raster::Surface, b: photocraft_geom::Rect, max_side: usize) -> PreviewPixels {
    let Some(r) = Reduction::of(b, max_side) else {
        return PreviewPixels::new(egui::ColorImage::new([1, 1], vec![Color32::TRANSPARENT]), [1.0, 1.0]);
    };
    let (w, k, [tw, th]) = (r.size[0], r.k, r.texels);
    let mut px = vec![Color32::TRANSPARENT; tw * th];
    // Read several output rows at once, so a tile read guard covers a band instead of one row.
    // Limit staging to 16 source rows and 1 MiB per batch, unless one output row already needs more.
    let source_rows_per_batch = 16.min((1024 * 1024 / size_of::<[u8; 4]>()) / w);
    let output_rows_per_batch = (source_rows_per_batch / k).clamp(1, th);
    par_rows(&mut px, tw * output_rows_per_batch, |batch, out| {
        let first_row = batch * output_rows_per_batch * k;
        let rows = (out.len() / tw * k).min(r.size[1] - first_row);
        let y0 = b.y0 + first_row as i32;
        let y1 = y0 + rows as i32;
        let mut buf = vec![[0u8; 4]; w * rows];
        surf.read_rgba8_into(photocraft_geom::Rect::new(b.x0, y0, b.x1, y1), &mut buf);
        if k == 1 {
            for (o, p) in out.iter_mut().zip(&buf) {
                *o = if p[3] == 255 { Color32::from_rgb(p[0], p[1], p[2]) } else { Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]) };
            }
            return;
        }
        for (source_rows, output_row) in buf.chunks(w * k).zip(out.chunks_mut(tw)) {
            for (tx, o) in output_row.iter_mut().enumerate() {
                let (x0, x1) = (tx * k, ((tx + 1) * k).min(w));
                let mut acc = [0u32; 4];
                let mut n = 0u32;
                for row in source_rows.chunks_exact(w) {
                    for p in &row[x0..x1] {
                        let c = Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]);
                        for (a, v) in acc.iter_mut().zip(c.to_array()) {
                            *a += u32::from(v);
                        }
                        n += 1;
                    }
                }
                let n = n.max(1);
                let v = acc.map(|a| ((a + n / 2) / n) as u8);
                *o = Color32::from_rgba_premultiplied(v[0], v[1], v[2], v[3]);
            }
        }
    });
    PreviewPixels::new(egui::ColorImage::new([tw, th], px), r.uv())
}

/// The mask `surface` over `b` at the factor [`read_surface`] reads `b` with: one value per texel
/// (the mean of the source pixels it covers), 0 hiding and 255 showing, at `density`.
pub(crate) fn read_mask(surface: &photocraft_raster::Surface, b: photocraft_geom::Rect, max_side: usize, density: f32) -> PreviewMask {
    let Some(r) = Reduction::of(b, max_side) else { return PreviewMask::new(vec![255], density) };
    let (w, k, [tw, th]) = (r.size[0], r.k, r.texels);
    let channels = surface.channels().max(1);
    let mut values = vec![255u8; tw * th];
    par_rows(&mut values, tw, |ty, out| {
        let y0 = b.y0 + (ty * k) as i32;
        let y1 = (y0 + k as i32).min(b.y1);
        let rows = (y1 - y0).max(0) as usize;
        let read = surface.read_region(photocraft_geom::Rect::new(b.x0, y0, b.x1, y1));
        let at = |x: usize, row: usize| read.get((row * w + x) * channels).copied().unwrap_or(1.0);
        for (tx, o) in out.iter_mut().enumerate() {
            let (x0, x1) = (tx * k, ((tx + 1) * k).min(w));
            let (mut sum, mut n) = (0.0f32, 0u32);
            for row in 0..rows {
                for x in x0..x1 {
                    sum += at(x, row);
                    n += 1;
                }
            }
            *o = ((sum / n.max(1) as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    PreviewMask::new(values, density)
}

/// Texels of the moving pixels over `b`: full resolution unless the long side exceeds the GPU's
/// `max_side` (#91: this used to be capped at 2048 px, so big layers previewed blurry), plus the
/// uv extent covering `b`. `bare` leaves the layer's own style, opacity and fill out of a
/// flattened render: the styled preview applies them to the moved pixels itself.
pub(super) fn preview_image(
    doc: &Document,
    id: LayerId,
    lifted: Option<&photocraft_raster::Surface>,
    b: photocraft_geom::Rect,
    max_side: usize,
    bare: bool,
) -> (egui::ColorImage, [f32; 2]) {
    let layer = doc.layer(id);
    // Groups and type/fill layers preview from a flattened render of just that layer.
    let rendered;
    let surf: Option<&photocraft_raster::Surface> = match (lifted, layer.and_then(|l| l.surface())) {
        (Some(s), _) => Some(s),
        (None, Some(s)) if layer.is_some_and(|l| matches!(l.content, LayerContent::Raster(_))) => Some(s),
        _ => {
            let mut solo = doc.clone();
            if layer.is_some() {
                solo_layer(&mut solo.layers, id);
            } else {
                // Keep the previous fallback for an invalid id: render the document, with only
                // top-level clipping disabled. Production callers get ids from this document.
                for l in &mut solo.layers {
                    l.clipped = false;
                }
            }
            if let Some(l) = solo.layer_mut(id).filter(|_| bare) {
                l.effects.enabled = false;
                l.opacity = 1.0;
                l.fill_opacity = 1.0;
            }
            let buf = photocraft_compose::render(&solo, b);
            let mut s = photocraft_raster::Surface::new(photocraft_color::PixelFormat::RGBA8);
            let flat: Vec<f32> = buf.px.iter().flat_map(|p| *p).collect();
            s.write_region(b, &flat);
            rendered = s;
            Some(&rendered)
        }
    };
    let Some(surf) = surf else { return (egui::ColorImage::new([1, 1], vec![Color32::TRANSPARENT]), [1.0, 1.0]) };
    let pixels = read_surface(surf, b, max_side);
    // A flattened render already has the masks applied; linked masks move with the pixels of a
    // raster layer, so its moving texels carry them (#205).
    let raw = lifted.is_some() || layer.is_some_and(|l| matches!(l.content, LayerContent::Raster(_)));
    let pixels = match layer.filter(|_| raw).and_then(|l| preview_mask(l, b, max_side)) {
        Some(mask) => pixels.masked(&mask),
        None => pixels,
    };
    (pixels.image, pixels.base_uv)
}

/// The layer's masks as the moving texels carry them: the enabled masks when all of them are linked
/// (the vector mask and feathering folded in as the compositor applies them), else the linked
/// pixel mask alone. `None` when no enabled mask moves with the pixels.
fn preview_mask(l: &photocraft_doc::Layer, b: photocraft_geom::Rect, max_side: usize) -> Option<PreviewMask> {
    let pixel = l.mask.as_ref().filter(|m| m.enabled);
    let vector = l.vector_mask.as_ref().filter(|v| v.enabled);
    let linked_pixel = pixel.filter(|m| m.linked);
    if pixel.is_none_or(|m| m.linked)
        && vector.is_none_or(|v| v.linked)
        && let Some(surface) = photocraft_compose::masks::combined_mask(l, b)
    {
        return Some(read_mask(&surface, b, max_side, 1.0));
    }
    linked_pixel.map(|m| read_mask(&m.surface, b, max_side, m.density))
}

/// The layers covering the moving one ([`covering`]), composited on their own and drawn over its
/// preview, so the layer keeps its place in the stack while the box is open (#2439): they cover
/// it, as in Photoshop, instead of the moving pixels covering the whole document. The canvas
/// under the box leaves them out ([`Above::hide_in`]). Built when the session starts and again
/// when an edit changes the document; the box itself moves without re-compositing.
pub(super) struct Above {
    pub(super) max_side: usize,
    /// The covering layers (whole layers or groups, at any depth).
    pub(super) ids: Vec<LayerId>,
    /// Their composite (premultiplied texels) and the canvas area it covers; `None` when nothing
    /// visible covers the layer.
    pub(super) shown: Option<(egui::ColorImage, photocraft_geom::Rect)>,
    /// Counts the composites made, for the raster display's texture cache.
    revision: u64,
}

/// What covers a layer ([`covering`]) and the document to composite it from: the cheap half of
/// [`Above`], so the composite ([`AbovePlan::image`]) can run off the UI thread.
pub(super) struct AbovePlan {
    pub(super) ids: Vec<LayerId>,
    up: Document,
    rect: photocraft_geom::Rect,
}

impl AbovePlan {
    pub(super) fn new(doc: &Document, id: LayerId) -> Self {
        let (mut ids, mut applied) = (Vec::new(), Vec::new());
        covering(&doc.layers, id, &mut ids, &mut applied);
        let mut up = doc.clone();
        let mut covers = doc.clone();
        show_only(&mut covers.layers, &ids);
        // Adjustment layers over the covering ones (`applied`) stay in the document under the box
        // as well, and are composited with the covering layers so those keep the adjustment.
        let keep: Vec<LayerId> = ids.iter().chain(&applied).copied().collect();
        show_only(&mut up.layers, &keep);
        let canvas = up.bounds();
        // An adjustment touches only pixels the covering layers have, so they alone bound the composite.
        let rect = covers
            .layers
            .iter()
            .filter(|l| l.visible)
            .fold(photocraft_geom::Rect::EMPTY, |r, l| r.union(&photocraft_compose::composite_bounds(l, canvas).unwrap_or(canvas)))
            .intersect(&canvas);
        Self { ids, up, rect }
    }

    /// How many canvas pixels the covering composite spans.
    pub(super) fn area(&self) -> u64 {
        self.rect.size().area()
    }

    /// The covering layers' composite (the heavy part; any thread). `None` when nothing covers.
    pub(super) fn image(&self, max_side: usize) -> Option<(egui::ColorImage, [f32; 2])> {
        (!self.rect.is_empty()).then(|| composite_image(&self.up, self.rect, max_side))
    }

    /// Leave the covering layers out of `layers` (the document under the box).
    pub(super) fn hide_in(&self, layers: &mut [photocraft_doc::Layer]) {
        hide_ids(&self.ids, layers);
    }
}

fn hide_ids(ids: &[LayerId], layers: &mut [photocraft_doc::Layer]) {
    for l in layers.iter_mut() {
        if ids.contains(&l.id) {
            l.visible = false;
        } else if let LayerContent::Group(g) = &mut l.content {
            hide_ids(ids, &mut g.children);
        }
    }
}

impl Above {
    // PLAN: `new` and `from_plan` lost their `ctx` and `name` arguments (the composite is a
    // `RasterSource`, not an uploaded texture); the callers in begin.rs (tools-w27) pass neither.
    pub(super) fn new(doc: &Document, id: LayerId, max_side: usize) -> Self {
        let plan = AbovePlan::new(doc, id);
        let image = plan.image(max_side);
        Self::from_plan(max_side, plan, image)
    }

    /// An `Above` from its plan and the composite made from it.
    pub(super) fn from_plan(max_side: usize, plan: AbovePlan, image: Option<(egui::ColorImage, [f32; 2])>) -> Self {
        Self { max_side, ids: plan.ids, shown: image.map(|(image, _)| (image, plan.rect)), revision: 0 }
    }

    /// Composite what covers layer `id` of `doc` (the live document) again.
    pub(super) fn rebuild(&mut self, doc: &Document, id: LayerId) {
        let plan = AbovePlan::new(doc, id);
        let image = plan.image(self.max_side);
        let revision = self.revision + 1;
        *self = Self::from_plan(self.max_side, plan, image);
        self.revision = revision;
    }

    /// Leave the covering layers out of `layers` (the document under the box).
    pub(super) fn hide_in(&self, layers: &mut [photocraft_doc::Layer]) {
        hide_ids(&self.ids, layers);
    }

    /// The map that places the composite's unit square on the canvas area it covers; `None` when
    /// nothing covers the layer.
    pub(super) fn frame(&self) -> Option<Homography> {
        let (_, r) = self.shown.as_ref()?;
        let at = |x: i32, y: i32| Point::new(f64::from(x), f64::from(y));
        Homography::unit_to_quad([at(r.x0, r.y0), at(r.x1, r.y0), at(r.x1, r.y1), at(r.x0, r.y1)])
    }
}

/// The composite as a raster source: the texels as they are, at the composite's own size (it can
/// be smaller than the area it covers when the area was reduced to fit the texture limit; the
/// display's [frame](Above::frame) scales it).
impl RasterSource for Above {
    fn size(&self) -> PixelSize {
        self.shown.as_ref().map_or(PixelSize::new(0, 0), |(image, _)| PixelSize::new(image.size[0] as u32, image.size[1] as u32))
    }

    fn revision(&self) -> Revision {
        Revision::new(self.revision)
    }

    fn damage(&self, since: Revision) -> Option<PixelRect> {
        // A new composite replaces every texel, so only an unchanged revision has no damage.
        (since == self.revision()).then(PixelRect::default)
    }

    fn read(&self, region: PixelRect, factor: u32, out: &mut egui::ColorImage) {
        let Some((image, _)) = &self.shown else { return };
        let factor = factor.max(1) as i64;
        let [width, height] = image.size;
        let [out_width, out_height] = out.size;
        for y in 0..out_height {
            for x in 0..out_width {
                let sx = i64::from(region.x0) + x as i64 * factor;
                let sy = i64::from(region.y0) + y as i64 * factor;
                let inside = sx >= 0 && sy >= 0 && (sx as usize) < width && (sy as usize) < height;
                let texel = if inside { image.pixels.get(sy as usize * width + sx as usize).copied() } else { None };
                if let Some(o) = out.pixels.get_mut(y * out_width + x) {
                    *o = texel.unwrap_or(Color32::TRANSPARENT);
                }
            }
        }
    }
}

/// `rect` of `doc`'s composite as premultiplied texels: full resolution when it fits in
/// `max_side`, composited in bands (no full-size float copy), else area-averaged down to fit.
pub(super) fn composite_image(doc: &Document, rect: photocraft_geom::Rect, max_side: usize) -> (egui::ColorImage, [f32; 2]) {
    let (w, h) = (rect.width() as usize, rect.height() as usize);
    let to_color = |p: &[u8; 4]| Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]);
    if w.max(h) <= max_side.max(1) {
        let mut px = Vec::with_capacity(w * h);
        let _ = photocraft_compose::render_bands(doc, rect, 0, |band| {
            px.extend(band.to_rgba8().pixels.as_chunks::<4>().0.iter().map(to_color));
            Ok::<(), ()>(())
        });
        px.resize(w * h, Color32::TRANSPARENT);
        return (egui::ColorImage::new([w, h], px), [1.0, 1.0]);
    }
    let k = w.max(h).div_ceil(max_side.max(1));
    let (tw, th) = (w.div_ceil(k).max(1), h.div_ceil(k).max(1));
    let buf = photocraft_compose::render_reduced_rect(doc, rect, tw as u32, th as u32);
    let px: Vec<Color32> = buf.to_rgba8().pixels.as_chunks::<4>().0.iter().map(to_color).collect();
    let [bw, bh] = [buf.rect.width() as usize, buf.rect.height() as usize];
    if px.len() != bw * bh || bw == 0 || bh == 0 {
        return (egui::ColorImage::new([1, 1], vec![Color32::TRANSPARENT]), [1.0, 1.0]);
    }
    (egui::ColorImage::new([bw, bh], px), [1.0, 1.0])
}

/// A layer that composites over anything the same as over transparency, so it can be drawn over
/// the moving pixels on its own: a Normal layer that isn't an adjustment, or a Normal or Pass
/// Through group of such layers (hidden layers count, they draw nothing). Adjustment layers and
/// the other blend modes depend on what is under them.
fn plain(l: &photocraft_doc::Layer) -> bool {
    use photocraft_color::BlendMode;
    !l.visible
        || match &l.content {
            LayerContent::Adjustment(_) => false,
            LayerContent::Group(g) => matches!(l.blend, BlendMode::Normal | BlendMode::PassThrough) && g.children.iter().all(plain),
            _ => l.blend == BlendMode::Normal,
        }
}

/// The layers over `id` in `layers` (bottom to top, groups holding `id` searched too) that cover
/// it in the preview, into `out`: every [`plain`] one, from the top down. A layer that isn't plain
/// (an adjustment, a blend mode) is passed over and stays in the document under the box: it can't
/// be drawn on its own, so the plain layers under it no longer wait for it to cover the moving
/// layer (#9387). An adjustment layer over covering layers goes to `applied`: it stays under the
/// box and is composited with them as well, so they keep its adjustment. A clipping group goes as
/// a whole, and the layers clipped to `id` (or to the group holding it) stay with it.
pub(super) fn covering(layers: &[photocraft_doc::Layer], id: LayerId, out: &mut Vec<LayerId>, applied: &mut Vec<LayerId>) {
    // Adjustments met since the last covering layer: they count once one lies under them.
    let mut pending: Vec<LayerId> = Vec::new();
    let mut end = layers.len();
    while end > 0 {
        // The clipping group ending at `end`: its base and the layers clipped to it.
        let mut start = end - 1;
        while start > 0 && layers.get(start).is_some_and(|l| l.clipped) {
            start -= 1;
        }
        let unit = layers.get(start..end).unwrap_or_default();
        if unit.iter().any(|l| contains(l, id)) {
            // A group holding `id` with nothing clipped to it: go on inside it.
            if let [g] = unit
                && g.id != id
                && let LayerContent::Group(group) = &g.content
                && matches!(g.blend, photocraft_color::BlendMode::Normal | photocraft_color::BlendMode::PassThrough)
            {
                let before = out.len();
                covering(&group.children, id, out, applied);
                if out.len() > before {
                    applied.append(&mut pending);
                }
            }
            return;
        }
        if unit.iter().all(plain) {
            out.extend(unit.iter().map(|l| l.id));
            if unit.iter().any(|l| l.visible) {
                applied.append(&mut pending);
            }
        } else if let [l] = unit
            && l.visible
            && matches!(l.content, LayerContent::Adjustment(_))
        {
            pending.push(l.id);
        }
        end = start;
    }
}

/// Hide everything in `layers` but the `keep` layers and the groups holding them.
pub(super) fn show_only(layers: &mut [photocraft_doc::Layer], keep: &[LayerId]) {
    for l in layers.iter_mut() {
        if keep.contains(&l.id) {
            continue;
        }
        match &mut l.content {
            LayerContent::Group(g) if g.children.iter().any(|c| keep.iter().any(|k| contains(c, *k))) => {
                // This ancestor only clips the covering children. Its background is already
                // on the base canvas; drawing it again would cover the moving layer in white.
                if let Some(board) = &mut g.artboard {
                    board.background = photocraft_doc::ArtboardBackground::Transparent;
                }
                show_only(&mut g.children, keep);
            }
            _ => l.visible = false,
        }
    }
}

/// Leave only `id`, its descendants and the groups holding it visible. Every layer on that path
/// is detached from its clipping base because the base is hidden in this isolated render (#5239).
/// Hide every layer but `id` and the groups holding it, and unclip those, so a render shows that
/// layer alone (the Free Transform preview, Liquify's one-layer backdrop).
pub(crate) fn solo_layer(layers: &mut [photocraft_doc::Layer], id: LayerId) {
    for l in layers {
        if l.id == id {
            l.clipped = false;
            continue;
        }
        match &mut l.content {
            LayerContent::Group(g) if g.children.iter().any(|c| contains(c, id)) => {
                l.clipped = false;
                // Isolate the child, not the artboard's paper. Keep the board for clipping.
                if let Some(board) = &mut g.artboard {
                    board.background = photocraft_doc::ArtboardBackground::Transparent;
                }
                solo_layer(&mut g.children, id);
            }
            _ => l.visible = false,
        }
    }
}

fn contains(l: &photocraft_doc::Layer, id: LayerId) -> bool {
    l.id == id || matches!(&l.content, LayerContent::Group(g) if g.children.iter().any(|c| contains(c, id)))
}
