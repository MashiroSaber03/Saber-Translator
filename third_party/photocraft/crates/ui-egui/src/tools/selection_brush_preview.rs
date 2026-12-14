//! The Selection Brush's live preview (#20340): while a stroke is dragged, the canvas shows the
//! selection the stroke will commit, the old selection with the stroke so far composited over it
//! (Add or Subtract, the tool's size, hardness and opacity), as a tint on the selected area in place
//! of the marching ants.
//!
//! The coverage and the compositing are the command's own (`selection_brush_cmds::LiveStroke` and
//! `composite_rect`), so release changes nothing the preview showed. Each new segment rewrites only
//! the area its dabs reach, and the canvas display reads back only that area ([`RasterSource::damage`]),
//! so a stroke on a large document costs what the stroke covers, not the canvas. The closed-stroke
//! fill is not previewed: the reference application fills a closed loop's inside with the release.
//!
//! Outside a stroke the same tint shows the document's selection while the tool is active
//! ([`SelectionTint`], #16849), in the colour of the options bar's Overlay Option.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use craft::behavior::PixelSize;
use craft::ui::canvas::{PixelRect, RasterSource};
use craft::ui::primitives::Revision;
use egui::{Color32, ColorImage};
use photocraft_color::PixelFormat;
use photocraft_doc::DocId;
use photocraft_engine::selection_brush_cmds::{LiveStroke, composite_rect};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use crate::PhotocraftApp;
use crate::state::{SelectionOverlayColor, Tool};

/// The tint's alpha over a fully selected pixel, the same for every overlay colour: 140/255 times the
/// selection value (measured, #16849).
const TINT_ALPHA: f32 = 140.0 / 255.0;

/// How many changes a preview remembers for [`RasterSource::damage`]: a display that lags further
/// behind reads the whole document once.
const LOG_LEN: usize = 16;

/// Keeps each preview's revisions apart from every earlier preview's.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// One stroke's preview.
pub struct Preview {
    doc: DocId,
    /// The document revision and size the preview was built over: an undo, a canvas resize or a
    /// rotation in the middle of the drag rebuilds it over the new selection.
    revision: u64,
    size: [u32; 2],
    /// The floating piece's offset the base was taken at: moving the piece moves the base too.
    floating: Option<(i32, i32)>,
    /// The stroke's tip, opacity and mode, as the command will get them.
    params: Params,
    stroke: LiveStroke,
    /// Drag points fed so far.
    fed: usize,
    /// The selection before the stroke (GRAY8), `None` for no selection.
    base: Option<Surface>,
    /// The selection the stroke commits if released now.
    shown: Surface,
    serial: u64,
    step: u64,
    /// The area each step changed, oldest first.
    log: VecDeque<(u64, Rect)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    size: f32,
    hardness: f32,
    opacity: f32,
    subtract: bool,
}

impl Params {
    /// The values the stroke's `select.brush` call gets (`retouch_ui::selection_brush_settings`),
    /// read back from per cent as the command reads them, so both composite with the same values.
    fn of(app: &PhotocraftApp, alt: bool) -> Self {
        let s = crate::retouch_ui::selection_brush_settings(app, alt);
        Params { size: s.size, hardness: s.hardness / 100.0, opacity: s.opacity / 100.0, subtract: s.subtract }
    }
}

impl Preview {
    fn new(doc: DocId, revision: u64, size: [u32; 2], selection: Option<&Surface>, params: Params) -> Self {
        let base = selection.map(|s| if s.format() == PixelFormat::GRAY8 { s.clone() } else { s.convert(PixelFormat::GRAY8) });
        let shown = base.clone().unwrap_or_else(|| Surface::new(PixelFormat::GRAY8));
        let canvas = Rect::new(0, 0, size[0] as i32, size[1] as i32);
        Preview {
            doc,
            revision,
            size,
            floating: None,
            params,
            stroke: LiveStroke::new(params.size, params.hardness, canvas),
            fed: 0,
            base,
            shown,
            serial: SERIAL.fetch_add(1, Ordering::Relaxed),
            step: 0,
            log: VecDeque::new(),
        }
    }

    /// Feeds the drag points not seen yet and rewrites the selection where they changed it.
    fn feed(&mut self, points: &[[f64; 3]]) {
        let new: Vec<[f64; 2]> = points.get(self.fed..).unwrap_or(&[]).iter().map(|p| [p[0], p[1]]).collect();
        self.fed = points.len();
        if new.is_empty() {
            return;
        }
        let area = self.stroke.push(&new);
        let Params { opacity, subtract, .. } = self.params;
        let mut changed = Rect::EMPTY;
        // Subtracting from no selection leaves none, as the command does.
        if !area.is_empty() && !(subtract && self.base.is_none()) {
            // Rows of at most 256 pixels, so a big tip never needs one large buffer.
            let mut y = area.y0;
            while y < area.y1 {
                let r = Rect::new(area.x0, y, area.x1, (y + 256).min(area.y1));
                y = r.y1;
                let cov = self.stroke.values(r);
                if composite_rect(self.base.as_ref(), &mut self.shown, r, &cov, opacity, subtract) {
                    changed = changed.union(&r);
                }
            }
        }
        if changed.is_empty() {
            return;
        }
        self.step += 1;
        self.log.push_back((self.step, changed));
        if self.log.len() > LOG_LEN {
            self.log.pop_front();
        }
    }

    /// The selection the stroke commits if released now (GRAY8; empty for none).
    pub fn selection(&self) -> &Surface {
        &self.shown
    }

    /// The tint over document `idx`'s canvas in `color`, for the canvas's raster display.
    pub fn source(&self, color: SelectionOverlayColor) -> TintSource<'_> {
        TintSource { preview: self, rgb: color.rgb() }
    }

    fn revision_at(&self, step: u64) -> Revision {
        Revision::of(&(self.serial, step, self.size))
    }
}

/// Feeds the Selection Brush stroke's drag `points` (the whole stroke so far) to the preview, which
/// the first call of a stroke makes. `alt`: Alt was held at the press. A Bitmap document shows no
/// preview, as the command selects nothing there.
pub(crate) fn feed(app: &mut PhotocraftApp, points: &[[f64; 3]], alt: bool) {
    let Some(st) = app.session.active() else {
        app.selection_brush_preview = None;
        return;
    };
    if st.doc.mode == photocraft_doc::ColorMode::Bitmap {
        app.selection_brush_preview = None;
        return;
    }
    let (doc, revision, size) = (st.doc.id, st.revision, [st.doc.size.width, st.doc.size.height]);
    // A floating piece moved during the drag moves no revision but moves the selection it drops to.
    let floating = photocraft_engine::float_cmds::floating(st).map(|f| f.offset);
    let params = Params::of(app, alt);
    let stale = app
        .selection_brush_preview
        .as_ref()
        .is_none_or(|p| p.doc != doc || p.revision != revision || p.size != size || p.floating != floating || p.params != params);
    if stale {
        // A new stroke, or the document changed under it: the whole stroke again over today's selection.
        // The selection the command meets on release: a floating piece drops first, moving it (#20340).
        let selection = app.session.active().and_then(photocraft_engine::float_cmds::selection_after_drop);
        let mut preview = Preview::new(doc, revision, size, selection.as_deref(), params);
        preview.floating = floating;
        app.selection_brush_preview = Some(preview);
    }
    if let Some(preview) = app.selection_brush_preview.as_mut() {
        preview.feed(points);
    }
}

/// Drops the preview: the stroke ended (committed, cancelled or replaced by another).
pub(crate) fn clear(app: &mut PhotocraftApp) {
    app.selection_brush_preview = None;
}

/// The preview document `doc` shows now: only while a Selection Brush stroke is being dragged on it.
pub(crate) fn live(app: &PhotocraftApp, doc: DocId) -> Option<&Preview> {
    let stroking = crate::canvas::paint_tool::stroking(app).is_some_and(|s| s.tool == Tool::SelectionBrush);
    let current = app.session.documents().iter().find(|st| st.doc.id == doc).map(|st| (st.revision, [st.doc.size.width, st.doc.size.height]));
    app.selection_brush_preview.as_ref().filter(|p| stroking && p.doc == doc && current == Some((p.revision, p.size)))
}

/// The preview's tint as a raster display reads it.
pub struct TintSource<'a> {
    preview: &'a Preview,
    rgb: [u8; 3],
}

impl RasterSource for TintSource<'_> {
    fn size(&self) -> PixelSize {
        PixelSize::new(self.preview.size[0], self.preview.size[1])
    }

    fn revision(&self) -> Revision {
        Revision::of(&(self.preview.revision_at(self.preview.step), self.rgb))
    }

    fn damage(&self, since: Revision) -> Option<PixelRect> {
        let p = self.preview;
        if since == self.revision() {
            return Some(PixelRect::default());
        }
        // The step `since` showed, if still remembered; the changes after it are what it lacks.
        let first = p.log.front().map_or(p.step, |(s, _)| s - 1);
        let seen = (first..p.step).find(|&s| Revision::of(&(p.revision_at(s), self.rgb)) == since)?;
        let r = p.log.iter().filter(|(s, _)| *s > seen).fold(Rect::EMPTY, |acc, (_, r)| acc.union(r));
        Some(PixelRect::new(r.x0, r.y0, r.x1, r.y1))
    }

    fn read(&self, region: PixelRect, factor: u32, out: &mut ColorImage) {
        let factor = factor.max(1);
        let r = Rect::new(region.x0, region.y0, region.x1, region.y1);
        let px = tint_pixels(&self.preview.shown, r, factor, self.rgb);
        if px.len() == out.pixels.len() {
            out.pixels = px;
        }
    }
}

/// The tint the selection shows in while the Selection Brush is active and no stroke runs (#16849):
/// the document's selection in the Overlay Option colour, in place of the marching ants.
pub struct SelectionTint<'a> {
    selection: &'a Surface,
    size: [u32; 2],
    rgb: [u8; 3],
}

impl<'a> SelectionTint<'a> {
    /// The tint of `selection` over a `size` document in `color`.
    pub fn new(selection: &'a Surface, size: [u32; 2], color: SelectionOverlayColor) -> Self {
        SelectionTint { selection, size, rgb: color.rgb() }
    }
}

impl RasterSource for SelectionTint<'_> {
    fn size(&self) -> PixelSize {
        PixelSize::new(self.size[0], self.size[1])
    }

    /// Every selection change makes a new surface generation, so an undo, a Deselect or a script
    /// redraws the tint at once.
    fn revision(&self) -> Revision {
        Revision::of(&(self.selection.generation(), self.size, self.rgb))
    }

    /// A new selection or colour reads the whole tint again: the selection keeps no record of where it changed.
    fn damage(&self, since: Revision) -> Option<PixelRect> {
        (since == self.revision()).then(PixelRect::default)
    }

    fn read(&self, region: PixelRect, factor: u32, out: &mut ColorImage) {
        let r = Rect::new(region.x0, region.y0, region.x1, region.y1);
        let px = tint_pixels(self.selection, r, factor.max(1), self.rgb);
        if px.len() == out.pixels.len() {
            out.pixels = px;
        }
    }
}

/// Whether document views show the selection as the Selection Brush's tint instead of marching
/// ants: while the tool is active (#16849).
pub(crate) fn tints_selection(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::SelectionBrush
}

/// The tint over `r` of the selection `s` in `rgb`, one texel per `factor` pixels each way, premultiplied.
pub(crate) fn tint_pixels(s: &Surface, r: Rect, factor: u32, rgb: [u8; 3]) -> Vec<Color32> {
    crate::canvas::channel_view::mask_px(s, r, factor, |v| tint(v, rgb))
}

/// The tint in `rgb` over a pixel of selection value `v` (0..1), premultiplied.
fn tint(v: f32, rgb: [u8; 3]) -> Color32 {
    let a = v.clamp(0.0, 1.0) * TINT_ALPHA;
    let c = |x: u8| (f32::from(x) * a + 0.5) as u8;
    Color32::from_rgba_premultiplied(c(rgb[0]), c(rgb[1]), c(rgb[2]), (a * 255.0 + 0.5) as u8)
}

#[cfg(test)]
#[path = "../selection_brush_preview_tests.rs"]
mod selection_brush_preview_tests;
