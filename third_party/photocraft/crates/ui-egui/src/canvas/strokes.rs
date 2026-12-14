use photocraft_engine::brush_cmds::LiveStrokeExt;
use photocraft_engine::presets::PresetsExt;
use photocraft_engine::retouch_cmds::LiveRetouchExt;
use std::sync::Arc;

use craft::behavior::PixelSize;
use craft::ui::canvas::{PixelRect, RasterSource};
use craft::ui::primitives::Revision;
use egui::{Color32, ColorImage};

use super::PhotocraftApp;
use super::display::{canvas_display, display_image};
use super::paint_thread::{PaintThread, Step};
use super::paint_tool::PaintStroke;
use super::textures::shown_as_document;
use crate::state::Tool;
use photocraft_geom::Rect as DRect;
use serde_json::json;

/// The clone overlay's pixels for the last hover point, kept because the dab coverage and
/// `clone_preview_periodic` are the expensive part and the key includes the hover point.
pub(crate) struct ClonePreviewCache {
    pub(super) key: String,
    // Reopening a file can retain its document id and revision; distinguish its new snapshot.
    // A weak reference detects that replacement without keeping a closed image's pixels alive.
    source_document: Option<std::sync::Weak<photocraft_doc::Document>>,
    /// The brush a clipped overlay took its coverage from: a hardness or tip change redraws it.
    pub(super) brush: Option<photocraft_paint::BrushSettings>,
    /// The document area the pixels cover.
    pub(super) rect: DRect,
    /// The overlay as it shows: opacity, invert, blend and the coverage clip are in the pixels.
    pub(super) pixels: Arc<ColorImage>,
    /// Counts the rebuilds, so the source's revision changes with the pixels.
    pub(super) revision: u64,
}

/// The clone overlay as a raster source: the source image under the brush, with its place in the
/// document. The display that shows it maps its pixels onto `corners`.
pub(crate) struct CloneSource {
    /// The document-space corners of the dab rect, in the order of the unit square's: top left,
    /// top right, bottom right, bottom left.
    pub(crate) corners: [[f64; 2]; 4],
    pixels: Arc<ColorImage>,
    revision: Revision,
}

impl RasterSource for CloneSource {
    fn size(&self) -> PixelSize {
        let [w, h] = self.pixels.size;
        PixelSize::new(u32::try_from(w).unwrap_or(u32::MAX), u32::try_from(h).unwrap_or(u32::MAX))
    }

    fn revision(&self) -> Revision {
        self.revision
    }

    /// The overlay is rebuilt whole when it changes, so a display always reads everything.
    fn damage(&self, _since: Revision) -> Option<PixelRect> {
        None
    }

    fn read(&self, region: PixelRect, factor: u32, out: &mut ColorImage) {
        let factor = usize::try_from(factor.max(1)).unwrap_or(1);
        let [w, h] = self.pixels.size;
        let [out_w, out_h] = out.size;
        for oy in 0..out_h {
            for ox in 0..out_w {
                let sx = i64::from(region.x0) + (ox * factor) as i64;
                let sy = i64::from(region.y0) + (oy * factor) as i64;
                let px = match (usize::try_from(sx), usize::try_from(sy)) {
                    (Ok(x), Ok(y)) if x < w && y < h => self.pixels.pixels.get(y * w + x).copied().unwrap_or(Color32::TRANSPARENT),
                    _ => Color32::TRANSPARENT,
                };
                if let Some(dst) = out.pixels.get_mut(oy * out_w + ox) {
                    *dst = px;
                }
            }
        }
    }
}

/// The most document pixels one dab's coverage is rendered over for the overlay: a 1000 px brush,
/// the largest the overlay draws, at hardness 0 reaches about 1.73 × its radius (`tip_reach`).
const CLONE_PREVIEW_MAX_PIXELS: u64 = 1800 * 1800;

/// The largest side `retouch_cmds::clone_preview_periodic` samples, for the overlay's area and for
/// the source area it reads (`Mapping::source_rect`: the overlay's, mapped, with a 2 px apron).
pub(super) const CLONE_PREVIEW_MAX_SIDE: u32 = 1024;

/// The coverage of one dab of `brush` at `at`, including flow, tip, angle, roundness and
/// hardness (a soft tip reaches past its radius). Stroke opacity is applied when drawing. The area
/// it covers and its `width × height` coverage values in 0..1. A very large soft tip, or a source
/// the Clone Source panel scales down (which reads a larger area than it covers), is cropped
/// around `at` to the sampling budget, keeping the middle of the dab.
fn clone_dab_coverage(
    brush: &photocraft_paint::BrushSettings,
    at: [f64; 2],
    map: &photocraft_engine::presets::clone_source::Mapping,
    flow: f32,
) -> Option<(DRect, Vec<f32>)> {
    let brush = photocraft_paint::BrushSettings { opacity: 1.0, flow, erase: false, ..brush.clone() };
    let stroke = photocraft_paint::Stroke { brush, points: vec![photocraft_paint::StrokePoint::new(at[0], at[1], 1.0)] };
    let (rect, cov) = photocraft_paint::retouch::stroke_coverage_within(&stroke, CLONE_PREVIEW_MAX_PIXELS)?;
    let fits = |r: DRect| r.width() <= CLONE_PREVIEW_MAX_SIDE && r.height() <= CLONE_PREVIEW_MAX_SIDE;
    let (cx, cy) = (at[0].floor() as i32, at[1].floor() as i32);
    let around = |half: i32| rect.intersect(&DRect::new(cx.saturating_sub(half), cy.saturating_sub(half), cx.saturating_add(half), cy.saturating_add(half)));
    // The source area scales with the overlay's: shrink by what overflows, a few times for the
    // apron's rounding.
    let mut half = i32::try_from((CLONE_PREVIEW_MAX_SIDE - 4) / 2).unwrap_or(510);
    let mut window = around(half);
    for _ in 0..8 {
        let src = map.source_rect(window);
        if fits(window) && fits(src) {
            break;
        }
        let over = f64::from(src.width().max(src.height())) / f64::from(CLONE_PREVIEW_MAX_SIDE - 4);
        half = ((f64::from(half) / over.max(1.0)).floor() as i32).saturating_sub(2).max(1);
        window = around(half);
    }
    if window.is_empty() || !fits(window) || !fits(map.source_rect(window)) {
        return None;
    }
    if window == rect {
        return Some((rect, cov));
    }
    let stride = rect.width() as usize;
    let mut cropped = Vec::with_capacity(window.width() as usize * window.height() as usize);
    for y in window.y0..window.y1 {
        let row = (y - rect.y0) as usize * stride;
        let from = row + (window.x0 - rect.x0) as usize;
        cropped.extend_from_slice(cov.get(from..from + window.width() as usize)?);
    }
    Some((window, cropped))
}

/// The transient source image beneath the brush outline at document point `at`; never part of the
/// document render. The Clone Source panel drives the Clone Stamp and the Healing Brush alike, so
/// both show it. `None` when the overlay is off, hidden by Auto Hide during a stroke, or there is
/// nothing to show; the pixels are rebuilt only when the key (document, revision, hover point,
/// source mapping and document, overlay settings) changes.
///
/// PLAN: the contract's `(app, at)` has no display argument, so the overlay is drawn for the main
/// display's colour management; a second window on another monitor shows it through the main one's.
pub(crate) fn clone_source(app: &mut PhotocraftApp, at: [f64; 2]) -> Option<CloneSource> {
    use photocraft_engine::presets::clone_source::overlay_blend;
    let overlay = app.session.presets().clone.overlay.clone();
    let tool = app.ui.tool;
    if !matches!(tool, Tool::CloneStamp | Tool::Healing) || !overlay.show || (overlay.auto_hide && super::paint_tool::stroking(app).is_some()) {
        return None;
    }
    let slot = app.session.presets().clone.active().clone();
    let map = crate::preset_panels::clone_mapping_at(app, Some(at))?;
    let radius = f64::from(app.session.tools.brush.size) / 2.0;
    if !radius.is_finite() || radius <= 0.0 || radius > 500.0 || !at.iter().all(|v| v.is_finite() && v.abs() < 1_000_000.0) {
        return None;
    }
    // Both tools repeat source reads in Pattern Preview; this also refreshes a stationary hover.
    let wrap = app.ui.view.pattern_preview;
    let st = app.session.active()?;
    let target = paint_target(app);
    if slot.document.is_some_and(|id| id != st.doc.id) && photocraft_engine::channel_cmds::gray_target(&json!({"target": target})).is_some() {
        // Strokes reject these cross-document targets, including a mask selected only in the UI.
        return None;
    }
    let source_revision =
        slot.document.and_then(|id| app.session.documents().iter().find(|st| st.doc.id == id)).map(|st| (st.doc.id, st.revision, st.active_layer));
    let source_document = slot.document.and_then(|id| app.session.documents().iter().find(|st| st.doc.id == id)).map(|st| Arc::downgrade(&st.doc));
    let (display, display_key) = canvas_display(app, &st.doc, None);
    // Clone Stamp sends its opacity/flow with every stroke; Healing Brush uses full strength.
    let brush_alpha = if tool == Tool::CloneStamp {
        app.session.tools.brush.opacity.clamp(0.0, 1.0) * if overlay.clipped { 1.0 } else { app.session.tools.brush.flow.clamp(0.0, 1.0) }
    } else {
        1.0
    };
    let key = format!(
        "{tool:?}:{source_revision:?}:{:?}:{}:{:?}:{:?}:{map:?}:{:?}:{}:{}:{}:{}:{wrap}:{}:{}:{}:{}",
        st.doc.id,
        st.revision,
        st.active_layer,
        at.map(f64::to_bits),
        slot.layer,
        app.ui.tool_options.clone_sample,
        display_key,
        overlay.invert,
        overlay.blend,
        overlay.clipped,
        overlay.opacity.to_bits(),
        radius.to_bits(),
        brush_alpha.to_bits()
    );
    let brush = overlay.clipped.then_some(&*app.session.tools.brush);
    if app.clone_preview.as_ref().is_none_or(|c| {
        let same_source = match (&c.source_document, &source_document) {
            (Some(a), Some(b)) => std::sync::Weak::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        c.key != key || c.brush.as_ref() != brush || !same_source
    }) {
        // Clipped (Photoshop's default): the dab the tool paints here, so a soft brush previews
        // soft and a shaped tip keeps its outline. Unclipped: the brush's whole square.
        let (rect, coverage) = match brush {
            Some(b) => {
                let flow = if tool == Tool::CloneStamp { b.flow } else { 1.0 };
                let (rect, coverage) = clone_dab_coverage(b, at, &map, flow)?;
                (rect, Some(coverage))
            }
            None => (
                DRect::new((at[0] - radius).floor() as i32, (at[1] - radius).floor() as i32, (at[0] + radius).ceil() as i32, (at[1] + radius).ceil() as i32),
                None,
            ),
        };
        let mut buf = if tool == Tool::Healing {
            photocraft_engine::retouch_cmds::healing_preview_periodic(&app.session, rect, &map, &app.ui.tool_options.clone_sample, wrap)
        } else {
            photocraft_engine::retouch_cmds::clone_preview_periodic(&app.session, rect, &map, &app.ui.tool_options.clone_sample, wrap)
        }
        .ok()?;
        if overlay.invert {
            for px in &mut buf.px {
                for c in px.iter_mut().take(3) {
                    *c = 1.0 - *c;
                }
            }
        }
        // Darken, Lighten and Difference mix the source with the image under the brush (the
        // composite, whatever Sample reads), so Difference turns black where they line up.
        if overlay.blend != "normal" {
            let under = photocraft_engine::retouch_cmds::clone_destination_preview(&app.session, rect, wrap).ok()?;
            for (px, d) in buf.px.iter_mut().zip(&under.px) {
                *px = overlay_blend(&overlay.blend, *px, *d);
            }
        }
        if let Some(coverage) = &coverage {
            for (px, c) in buf.px.iter_mut().zip(coverage) {
                px[3] *= c.clamp(0.0, 1.0);
            }
        }
        let mut image = display_image(display.as_deref(), &buf);
        // The overlay's opacity and the Clone Stamp's strength, in the pixels: the display that
        // shows them applies none.
        let alpha = f32::from((overlay.opacity.clamp(0.0, 100.0) * brush_alpha * 2.55).round() as u8) / 255.0;
        for px in &mut image.pixels {
            *px = px.gamma_multiply(alpha);
        }
        let brush = brush.cloned();
        let revision = app.clone_preview.as_ref().map_or(0, |c| c.revision + 1);
        app.clone_preview = Some(ClonePreviewCache { key, source_document, brush, rect, pixels: Arc::new(image), revision });
    }
    let cache = app.clone_preview.as_ref()?;
    let r = cache.rect;
    let (x0, y0, x1, y1) = (f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1));
    Some(CloneSource { corners: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], pixels: Arc::clone(&cache.pixels), revision: Revision::of(&cache.revision) })
}

/// The engine's live stroke of a tool: the Brush, Pencil and Eraser paint dabs; the Clone Stamp,
/// Healing Brush and History Brush composite their source.
pub(super) enum EngineStroke {
    Brush(Box<photocraft_engine::brush_cmds::LiveStroke>),
    Retouch(Box<photocraft_engine::retouch_cmds::LiveRetouch>),
    Dab(Box<photocraft_engine::retouch_cmds::LiveDab>),
    Mixer(Box<photocraft_engine::brush_cmds::mixer_live::LiveMixer>),
}

impl EngineStroke {
    fn auto_erase_background(&self) -> Option<bool> {
        match self {
            Self::Brush(stroke) => stroke.auto_erase_background,
            _ => None,
        }
    }

    /// The brush engine's strokes can change while the pointer is held still (see
    /// `LiveStroke::wants_time`); the retouch strokes don't.
    pub(super) fn wants_time(&self) -> bool {
        match self {
            EngineStroke::Brush(l) => l.wants_time(),
            EngineStroke::Mixer(l) => l.wants_time(),
            EngineStroke::Retouch(_) | EngineStroke::Dab(_) => false,
        }
    }

    pub(super) fn doc(&self) -> &std::sync::Arc<photocraft_doc::Document> {
        match self {
            Self::Brush(s) => &s.doc,
            Self::Retouch(s) => &s.doc,
            Self::Dab(s) => &s.doc,
            Self::Mixer(s) => &s.doc,
        }
    }
    fn bounds(&self) -> DRect {
        match self {
            Self::Brush(s) => s.bounds(),
            Self::Retouch(s) => s.bounds(),
            Self::Dab(s) => s.bounds(),
            Self::Mixer(s) => s.bounds(),
        }
    }
    pub(super) fn push(&mut self, pts: &[photocraft_engine::paint::StrokePoint]) -> photocraft_engine::Result<DRect> {
        match self {
            Self::Brush(s) => s.push(pts),
            Self::Retouch(s) => s.push(pts),
            Self::Dab(s) => s.push(pts),
            Self::Mixer(s) => s.push(pts),
        }
    }
    /// The jitter seed the commit must reuse (the Clone Stamp's comes from the session brush).
    fn seed(&self) -> Option<u64> {
        match self {
            Self::Brush(s) => Some(s.seed),
            Self::Mixer(s) => Some(s.seed),
            Self::Retouch(_) => None,
            Self::Dab(_) => None,
        }
    }
}

/// A stroke shown while it is drawn: the engine renders the real result onto a copy of the
/// document, on a thread of its own (`PaintThread`), and the canvas redraws only what each step
/// changed.
pub(crate) struct LiveStroke {
    pub(super) preview_failed: bool,
    pub(super) paint: PaintThread,
    /// The jitter seed the commit must reuse (`EngineStroke::seed`).
    pub(super) seed: Option<u64>,
    auto_erase_background: Option<bool>,
    pub(super) doc: photocraft_doc::DocId,
    revision: u64,
    /// Preview key of the stroke; step `n` displays as `key + n`.
    pub(super) key: u64,
    /// Damage of each step (step 0 = the document before the stroke).
    pub(super) damage: Vec<DRect>,
    /// Drag points rendered so far.
    fed: usize,
}

/// The previous Pencil decision belongs to the exact paint target that produced its endpoint.
#[derive(Clone, Debug)]
pub(crate) struct PencilAutoEraseChain {
    target: (photocraft_doc::DocId, Option<photocraft_doc::LayerId>, serde_json::Value),
    background: Option<bool>,
}

impl PencilAutoEraseChain {
    pub(super) fn at_press(app: &PhotocraftApp, connecting: bool) -> Option<Self> {
        let st = app.session.active().filter(|st| st.symmetry.is_none())?;
        let target = (st.doc.id, st.active_layer, paint_target(app));
        let background = app.pencil_auto_erase_chain.as_ref().filter(|chain| connecting && chain.target == target).and_then(|chain| chain.background);
        Some(Self { target, background })
    }
}

impl LiveStroke {
    /// The document as the stroke last painted it.
    pub(super) fn doc(&self) -> &std::sync::Arc<photocraft_doc::Document> {
        &self.paint.shown().doc
    }

    /// See `EngineStroke::wants_time`.
    pub(super) fn wants_time(&self) -> bool {
        self.paint.shown().wants_time
    }

    /// See `photocraft_engine::brush_cmds::LiveStroke::smoothing_string`.
    pub(crate) fn smoothing_string(&self) -> Option<([f64; 2], [f64; 2])> {
        self.paint.shown().smoothing_string
    }

    /// See `photocraft_engine::brush_cmds::LiveStroke::pulled_string`.
    pub(crate) fn pulled_string(&self) -> Option<([f64; 2], f64)> {
        self.paint.shown().pulled_string
    }

    pub(super) fn display_key(&self) -> u64 {
        self.key + self.damage.len() as u64
    }

    /// What changed since the canvas showed preview `key` (0 = the document before the stroke).
    pub(super) fn since(&self, key: u64) -> Option<DRect> {
        let seen = if key == 0 { 0 } else { usize::try_from(key.checked_sub(self.key)?).ok()? };
        Some(self.damage.get(seen..)?.iter().fold(DRect::EMPTY, |a, r| a.union(r)))
    }
}

/// A live stroke whose pixels its commit took over (`"fromLive"`): document `doc` at `revision`
/// holds exactly the live stroke's last step, so a cache that showed step `n` of it only misses
/// the steps after `n` (step 0 = the document before the stroke: everything).
pub(crate) struct CommittedStroke {
    pub(crate) doc: photocraft_doc::DocId,
    pub(crate) revision: u64,
    key: u64,
    damage: Vec<DRect>,
    /// What the commit repaints beyond the stroke whatever a cache showed: the layer's whole
    /// composite when effects laid out over its frame moved with it (a Gradient Overlay spans the
    /// grown layer, #4053; `photocraft_compose::relayout_damage`).
    pub(super) relayout: DRect,
}

impl CommittedStroke {
    #[cfg(test)]
    pub(crate) fn for_test(key: u64, damage: Vec<DRect>) -> Self {
        Self { doc: photocraft_doc::DocId(0), revision: 0, key, damage, relayout: DRect::EMPTY }
    }

    /// The raw preview key of the live stroke's last step: what a cache showed at release.
    #[cfg(test)]
    pub(crate) fn last_key(&self) -> u64 {
        self.key + self.damage.len() as u64
    }

    /// What a cache that showed raw preview `key` of this stroke at the revision before misses.
    pub(crate) fn since(&self, key: u64) -> Option<DRect> {
        let seen = if key == 0 { 0 } else { usize::try_from(key.checked_sub(self.key)?).ok()? };
        Some(self.damage.get(seen..)?.iter().fold(DRect::EMPTY, |a, r| a.union(r)))
    }
}

/// The live stroke on document `idx`, while it is current. The paint tool drops `app.live_stroke`
/// with its stroke, so a live stroke that exists belongs to a running gesture.
pub(crate) fn live_stroke(app: &PhotocraftApp, idx: usize) -> Option<&LiveStroke> {
    let st = app.session.documents().get(idx)?;
    app.live_stroke.as_ref().filter(|l| l.doc == st.doc.id && l.revision == st.revision)
}

/// `paint.stroke` params for a Brush/Eraser drag (shared by the live preview and the commit). The
/// stroke smoothing is the session brush's (the options bar's Smoothing %), except on a ⇧-click
/// line, which isn't smoothed (#11887).
pub(super) fn stroke_params(app: &PhotocraftApp, d: &PaintStroke, points: &[Vec<f64>]) -> serde_json::Value {
    let tool = d.tool;
    let mut p = json!({ "points": points, "erase": d.erase, "zoom": app.point_zoom(), "target": paint_target(app) });
    // Project opt-in stylus eraser tip geometry into both live preview and commit params.
    if tool == Tool::Eraser
        && let Some(tip) = crate::stylus::Stylus::eraser_tip_params(app)
    {
        p["brush"] = tip;
    }
    unsmoothed_line(&mut p, d.line);
    if d.clear {
        p["mode"] = json!("clear");
    }
    if tool == Tool::Pencil {
        p["autoErase"] = json!(app.ui.tool_options.pencil_auto_erase);
        if let Some(background) = d.pencil_auto_erase_chain.as_ref().and_then(|chain| chain.background) {
            p["autoEraseBackground"] = json!(background);
        }
    }
    // Block mode: the engine sizes the square from the stroke's zoom (16 / zoom px, #2770).
    if crate::eraser_ui::block_mode(app, tool) {
        p["block"] = json!(true);
    }
    p
}

/// A ⇧-click line isn't smoothed, so it ends at the click whatever Catch-up on Stroke End is set
/// to (#11887). Applied to the params of every painting tool's live preview and commit alike, so
/// a retouching stroke's commit still takes the pixels its preview drew.
pub(crate) fn unsmoothed_line(p: &mut serde_json::Value, line: bool) {
    if line && let Some(o) = p.as_object_mut() {
        o.insert("smoothing".into(), json!(0.0));
    }
}

/// Tools whose strokes the engine renders while they are drawn (`LiveStroke`).
pub(crate) fn strokes_live(tool: Tool) -> bool {
    matches!(
        tool,
        Tool::Brush
            | Tool::Pencil
            | Tool::MixerBrush
            | Tool::Eraser
            | Tool::ColorReplacement
            | Tool::Blur
            | Tool::Sharpen
            | Tool::Smudge
            | Tool::Dodge
            | Tool::Burn
            | Tool::Sponge
    ) || live_retouch_command(tool).is_some()
}

/// The retouching tools drawn live (`LiveRetouch`; the Background Eraser's and an Impressionist
/// Pattern Stamp's dabs are laid one by one, `LiveDab`), by the command their live stroke
/// previews. The Healing Brush shows its texture while drawing; the blend comes on release.
pub(super) fn live_retouch_command(tool: Tool) -> Option<&'static str> {
    match tool {
        Tool::CloneStamp => Some("paint.cloneStamp"),
        Tool::Healing => Some("paint.healingBrush"),
        Tool::HistoryBrush => Some("paint.historyBrush"),
        Tool::PatternStamp => Some("paint.patternStamp"),
        Tool::BackgroundEraser => Some("paint.backgroundEraser"),
        _ => None,
    }
}

/// The command a live-stroking tool commits: the Pencil's (and the Pencil- or Block-mode
/// Eraser's) `paint.pencil`, else `paint.stroke`.
pub(crate) fn stroke_command(app: &PhotocraftApp, tool: Tool) -> &'static str {
    if tool == Tool::Pencil || crate::eraser_ui::pencil_mode(app, tool) || crate::eraser_ui::block_mode(app, tool) { "paint.pencil" } else { "paint.stroke" }
}

/// Starts the live preview of `d`, from the params its tool commits. `None` without an active
/// document, or when the tool's preview can't begin.
pub(super) fn begin_live_stroke(app: &PhotocraftApp, d: &PaintStroke) -> Option<LiveStroke> {
    static STROKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let st = app.session.active()?;
    let stroke = if d.tool == Tool::MixerBrush {
        let points = app.stylus.stroke_points(&d.points);
        let p = stroke_params(app, d, points.get(..1)?);
        EngineStroke::Mixer(Box::new(photocraft_engine::brush_cmds::mixer_live::LiveMixer::begin(&app.session, &p).ok()?))
    } else if d.tool == Tool::ColorReplacement {
        // The params `retouch_ui::finish_stroke` commits.
        let mut p = crate::retouch_ui::color_replacement_params(app);
        p["points"] = json!(d.points);
        unsmoothed_line(&mut p, d.line);
        EngineStroke::Dab(Box::new(photocraft_engine::brush_cmds::live_color_replacement(&app.session, &p).ok()?))
    } else if let Some((cmd, mut p)) = crate::retouch_ui::dab_params(app, d.tool) {
        // The params `retouch_ui::finish_stroke` commits; Sample All Layers isn't previewed.
        crate::retouch_ui::alt_finger_painting(d.tool, d.modifiers.alt, &mut p);
        p["points"] = json!(d.points);
        p["target"] = paint_target(app);
        unsmoothed_line(&mut p, d.line);
        EngineStroke::Dab(Box::new(photocraft_engine::retouch_cmds::LiveDab::begin(&app.session, cmd, &p).ok()?))
    } else if d.tool == Tool::PatternStamp {
        // The params `retouch_ui::finish_stroke` commits.
        let mut p = crate::retouch_ui::pattern_stamp_params(app, &d.points);
        p["points"] = json!(d.points);
        p["target"] = paint_target(app);
        unsmoothed_line(&mut p, d.line);
        if app.ui.tool_options.pattern_stamp_impressionist {
            EngineStroke::Dab(Box::new(photocraft_engine::retouch_cmds::live_pattern_impressionist(&app.session, &p).ok()?))
        } else {
            EngineStroke::Retouch(Box::new(photocraft_engine::retouch_cmds::LiveRetouch::begin(&app.session, "paint.patternStamp", &p).ok()?))
        }
    } else if d.tool == Tool::BackgroundEraser {
        // The params `eraser_ui::finish_stroke` commits (layer pixels only).
        let mut p = crate::eraser_ui::background_eraser_params(app, &d.points);
        unsmoothed_line(&mut p, d.line);
        EngineStroke::Dab(Box::new(photocraft_engine::eraser_cmds::live_background_eraser(&app.session, &p).ok()?))
    } else if let Some(cmd) = live_retouch_command(d.tool) {
        // The params `retouch_ui::finish_stroke` commits.
        let mut p = if d.tool == Tool::HistoryBrush {
            d.history_params.clone().unwrap_or_else(|| crate::retouch_ui::history_brush_params(app))
        } else {
            crate::retouch_ui::clone_params(app)?
        };
        p["points"] = json!(d.points);
        p["target"] = paint_target(app);
        unsmoothed_line(&mut p, d.line);
        EngineStroke::Retouch(Box::new(photocraft_engine::retouch_cmds::LiveRetouch::begin(&app.session, cmd, &p).ok()?))
    } else {
        let p = stroke_params(app, d, &app.stylus.stroke_points(&d.points));
        EngineStroke::Brush(Box::new(photocraft_engine::brush_cmds::LiveStroke::begin_with(&app.session, stroke_command(app, d.tool), &p).ok()?))
    };
    let n = STROKES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0xff_ffff;
    let damage = vec![stroke.bounds()];
    Some(LiveStroke {
        seed: stroke.seed(),
        auto_erase_background: stroke.auto_erase_background(),
        paint: PaintThread::start(stroke),
        doc: st.doc.id,
        revision: st.revision,
        key: (1 << 44) | (n << 20),
        damage,
        fed: if d.tool == Tool::MixerBrush { 1 } else { d.points.len() },
        preview_failed: false,
    })
}

/// Render the points of `stroke` the live stroke hasn't seen yet, with the pen pressure, tilt and
/// rotation the commit's `paint.stroke` gets for them. The paint tool calls it once per pass, after
/// the pass's moves, and again at the release; a second call in a pass with no new points feeds
/// nothing.
pub(super) fn feed_live_stroke(app: &mut PhotocraftApp, stroke: &PaintStroke) {
    feed_live_stroke_waiting(app, stroke, LIVE_STROKE_WAIT);
}

/// [`feed_live_stroke`], waiting at most `wait` for the stroke to paint (tests: not at all, to
/// hand points to a stroke that is busy).
pub(super) fn feed_live_stroke_waiting(app: &mut PhotocraftApp, stroke: &PaintStroke, wait: std::time::Duration) {
    let Some(l) = app.live_stroke.as_mut() else { return };
    if l.preview_failed {
        return;
    }
    let pts: Vec<_> = (l.fed..stroke.points.len())
        .filter_map(|i| {
            let p = stroke.points.get(i)?;
            Some(app.stylus.stroke_point(i, p))
        })
        .collect();
    l.fed = stroke.points.len();
    let started = crate::gpu_canvas::now_ms();
    l.paint.push(pts);
    let steps = l.paint.catch_up(wait);
    take_steps(app, stroke.tool, steps);
    app.perf.stage.stroke_ms += crate::gpu_canvas::now_ms() - started;
}

/// How long a frame waits for the live stroke to paint the points it was just given. A light
/// brush is done well within it and shows them in the same frame, as when it painted on the UI
/// thread; a heavy one shows them in a later frame instead of holding this one up. Tests wait for
/// every step, so they see each one.
const LIVE_STROKE_WAIT: std::time::Duration = if cfg!(test) { std::time::Duration::MAX } else { std::time::Duration::from_millis(LIVE_STROKE_WAIT_MS) };
const LIVE_STROKE_WAIT_MS: u64 = 6;

/// Record painted steps on the live stroke. A failed one drops the live stroke (the commit then
/// renders the stroke itself), except the Mixer Brush's, which keeps its last valid preview.
fn take_steps(app: &mut PhotocraftApp, tool: Tool, steps: Vec<Step>) {
    let Some(l) = app.live_stroke.as_mut() else { return };
    for step in steps {
        match step {
            Ok(r) => l.damage.push(r),
            Err(e) => {
                if tool == Tool::MixerBrush {
                    // Keep the last valid preview and its document/revision guard. All input
                    // stays in the drag; release replays it without the preview tile budget.
                    l.preview_failed = true;
                    app.ui.status = e.to_string();
                    app.ui.status_error = true;
                } else {
                    app.live_stroke = None;
                }
                return;
            }
        }
    }
}

/// Is the live stroke still painting points it was given?
pub(super) fn live_stroke_busy(app: &PhotocraftApp) -> bool {
    app.live_stroke.as_ref().is_some_and(|l| l.paint.busy())
}

impl PhotocraftApp {
    /// Is the live stroke still painting, or holding steps the canvas hasn't shown yet? Lets a
    /// test read the canvas only once what it shows is the whole stroke so far (#13477).
    pub fn live_stroke_busy(&self) -> bool {
        live_stroke_busy(self)
    }
}

/// The points the live retouching stroke has rendered.
#[cfg(test)]
pub(crate) fn live_retouch_points(app: &PhotocraftApp) -> Option<Vec<photocraft_engine::paint::StrokePoint>> {
    app.live_stroke.as_ref()?.paint.peek(|stroke| match stroke {
        EngineStroke::Retouch(l) => Some(l.points().to_vec()),
        _ => None,
    })?
}

/// Offer the Clone Stamp's or History Brush's live stroke, or a Dodge, Burn, Sponge, Blur, Sharpen
/// or Smudge one, with the drag points it hasn't rendered yet, to the command
/// `retouch_ui::finish_stroke` commits, which then takes its pixels instead of rendering the
/// stroke again.
pub(super) fn offer_live_retouch(app: &mut PhotocraftApp, d: &PaintStroke) {
    let dab = crate::retouch_ui::dab_params(app, d.tool).is_some();
    if !dab && !matches!(d.tool, Tool::CloneStamp | Tool::HistoryBrush) {
        return;
    }
    let Some(LiveStroke { paint, fed, .. }) = app.live_stroke.take() else { return };
    let (steps, Some(stroke)) = paint.finish() else { return };
    if steps.iter().any(Result::is_err) {
        return;
    }
    let rest: Vec<_> = d.points.get(fed..).unwrap_or_default().iter().map(|q| photocraft_engine::paint::StrokePoint::new(q[0], q[1], q[2] as f32)).collect();
    // A refused offer (the brush changed mid-stroke, say) leaves the commit to render the stroke.
    match stroke {
        EngineStroke::Retouch(live) if !dab => offer_retouch(app, live, &rest),
        EngineStroke::Dab(live) if dab => offer_dab(app, live, &rest),
        _ => {}
    }
}

fn offer_retouch(app: &mut PhotocraftApp, mut live: Box<photocraft_engine::retouch_cmds::LiveRetouch>, rest: &[photocraft_engine::paint::StrokePoint]) {
    if rest.is_empty() || live.push(rest).is_ok() {
        let _ = app.session.offer_live_retouch(*live);
    }
}

fn offer_dab(app: &mut PhotocraftApp, mut live: Box<photocraft_engine::retouch_cmds::LiveDab>, rest: &[photocraft_engine::paint::StrokePoint]) {
    if rest.is_empty() || live.push(rest).is_ok() {
        let _ = app.session.offer_live_dab(*live);
    }
}

/// A pen tap (a drag still at its one press point when released) paints its dab at the highest
/// pressure the pen reached during the contact, not just the first sample's (#1798). A mouse is
/// unchanged at full pressure.
// PLAN: the contract says `&PaintStroke`; the tap raises the stroke's one point, so this takes `&mut`.
pub(super) fn tap_at_peak_pressure(app: &mut PhotocraftApp, stroke: &mut PaintStroke) {
    if app.stylus.sample().is_none() || stroke.points.len() != 1 {
        return;
    }
    let peak = f64::from(app.stylus.tap_pressure());
    let Some(p) = stroke.points.first_mut() else { return };
    let refresh_mixer = stroke.tool == Tool::MixerBrush && peak > p[2];
    p[2] = p[2].max(peak);
    if refresh_mixer {
        app.live_stroke = begin_live_stroke(app, stroke);
    }
}

/// While a stroke is held still, its point repeats this often (in ms) so time-based brush
/// features (airbrush build-up, smoothing catch-up) keep going, as when the pen moves.
pub(super) const HOLD_REPEAT_MS: f64 = 16.0;

/// Is the live stroke one that changes while the pointer is held still (airbrush Build-up, or
/// smoothing catching up)? Only then does a held pointer repeat its point and keep repainting.
pub(super) fn stroke_wants_time(app: &PhotocraftApp) -> bool {
    app.live_stroke.as_ref().is_some_and(LiveStroke::wants_time)
}

/// Ends a painting gesture at its release: the painting part of the old gesture finish. A click
/// with no drag leaves the one press point (already snapped at the press), so it commits that
/// one dab and moves nothing.
pub(crate) fn finish(app: &mut PhotocraftApp, stroke: PaintStroke) {
    let d = stroke;
    // Control can select a different tool and release before the next frame cancels the gesture.
    // Cancel before even recording a Shift-stroke anchor, including the preview fallback paths.
    if d.tool == Tool::MixerBrush && app.ui.tool != Tool::MixerBrush {
        app.live_stroke = None;
        return;
    }
    let mut end = d.points.last().copied().unwrap_or([d.start[0], d.start[1], 1.0]);
    let (sx, sy) = snap_aliased_tip(app, d.tool, end[0], end[1]);
    end[0] = sx;
    end[1] = sy;
    // Where the next ⇧-click line starts.
    if crate::stroke_constraint::connects(d.tool)
        && let Some(st) = app.session.active()
    {
        app.last_stroke_end = Some((st.doc.id, end));
        app.pencil_auto_erase_chain = None;
    }
    if d.tool == Tool::MixerBrush {
        finish_mixer(app, &d);
        return;
    }
    // A live retouching preview ends here; the commit below replaces it (the Clone Stamp's,
    // History Brush's and sequential-dab tools' with the pixels it already drew).
    offer_live_retouch(app, &d);
    if live_retouch_command(d.tool).is_some() || crate::retouch_ui::dab_params(app, d.tool).is_some() || d.tool == Tool::ColorReplacement {
        app.live_stroke = None;
    }
    let finished = crate::adjustment_brush::finish_stroke(app, d.tool, &d.points, d.line)
        || crate::eraser_ui::finish_stroke(app, d.tool, &d.points, d.line, d.background_mouse_line)
        || crate::retouch_ui::finish_stroke_with(app, d.tool, &d.points, d.modifiers, d.line, d.history_params.clone());
    app.session.clear_live_stroke();
    if finished {
        if d.tool == Tool::HistoryBrush
            && d.history_params.as_ref().and_then(|params| params.get("eraseToHistory")).and_then(serde_json::Value::as_bool) == Some(true)
            && app.ui.status_error
            && app.ui.status == "Cannot erase to history because the source history state has no matching layer."
        {
            // Only the missing-layer mask refusal is an alert. A source without the mask itself,
            // channels, and the History Brush keep their existing status-bar handling.
            app.ui.status.clear();
            app.ui.status_error = false;
            let _ = crate::dialogs::alerts::alert(app, tl!("Cannot erase to history because the source history state has no matching layer."));
        }
        return;
    }
    if matches!(d.tool, Tool::Brush | Tool::Pencil | Tool::Eraser) {
        let background = commit_brush_stroke(app, &d);
        if let (Some(mut chain), Some(background)) = (d.pencil_auto_erase_chain, background) {
            chain.background = Some(background);
            app.pencil_auto_erase_chain = Some(chain);
        }
    }
}

/// The Mixer Brush's release: its live stroke's pixels are committed when the preview held, else
/// the whole stroke is rendered by the command.
fn finish_mixer(app: &mut PhotocraftApp, d: &PaintStroke) {
    // The release can carry a new endpoint. Feed those samples before offering the
    // already-rendered document for commit.
    feed_live_stroke(app, d);
    let Some(l) = app.live_stroke.take() else {
        // No preview (a tip above its size): render the whole stroke now.
        let p = stroke_params(app, d, &app.stylus.stroke_points(&d.points));
        let _ = app.run("paint.mixerBrush", p);
        return;
    };
    // What the stroke's thread was still painting.
    let (painted, engine) = l.paint.finish();
    let failed = l.preview_failed || painted.iter().any(Result::is_err);
    let steps = (l.damage.len() + painted.len()) as u64;
    let (doc, key, seed) = (l.doc, l.key, l.seed);
    match engine {
        Some(EngineStroke::Mixer(mixer)) if !failed => match mixer.prepare_commit(&mut app.session) {
            Ok(p) => {
                if app.run("paint.mixerBrush", p).is_ok() {
                    shown_as_document(app, doc, |k| k == 0 || (key..=key + steps).contains(&k));
                }
            }
            Err(e) => {
                app.ui.status = e.to_string();
                app.ui.status_error = true;
            }
        },
        // A step failed, or the thread stopped mid-step: render the whole stroke.
        other => {
            drop(other);
            let mut p = stroke_params(app, d, &app.stylus.stroke_points(&d.points));
            if let Some(seed) = seed {
                p["seed"] = json!(seed);
            }
            let _ = app.run("paint.mixerBrush", p);
        }
    }
}

/// Commit a Brush, Pencil or Eraser drag. The live stroke already rendered it: its pixels are
/// offered to the commit (`Session::offer_live_stroke`), so release costs no second render, and
/// the canvas then refreshes only what it hadn't shown yet (`CommittedStroke`).
pub(super) fn commit_brush_stroke(app: &mut PhotocraftApp, d: &PaintStroke) -> Option<bool> {
    let live = app.live_stroke.take();
    let mut p = stroke_params(app, d, &app.stylus.stroke_points(&d.points));
    if let Some(seed) = live.as_ref().and_then(|l| l.seed) {
        p["seed"] = json!(seed);
    }
    let Some(l) = live else {
        return app.run(stroke_command(app, d.tool), p).ok()?.get("autoEraseBackground").and_then(serde_json::Value::as_bool);
    };
    // Points the live stroke hasn't rendered yet (the release frame's last moves).
    let rest: Vec<_> = (l.fed..d.points.len())
        .filter_map(|i| {
            let q = d.points.get(i)?;
            Some(app.stylus.stroke_point(i, q))
        })
        .collect();
    // What the live stroke's thread was still painting, then those points.
    let LiveStroke { paint, doc, key, mut damage, auto_erase_background, .. } = l;
    let (steps, stroke) = paint.finish();
    let painted = stroke.and_then(|mut stroke| {
        for step in steps.into_iter().chain((!rest.is_empty()).then(|| stroke.push(&rest))) {
            damage.push(step.ok()?);
        }
        Some(stroke)
    });
    // The live stroke can't show these points: the commit renders the stroke itself.
    let Some(stroke) = painted else {
        return app.run(stroke_command(app, d.tool), p).ok()?.get("autoEraseBackground").and_then(serde_json::Value::as_bool);
    };
    let before = app.session.documents().iter().find(|st| st.doc.id == doc).map(|st| st.doc.clone());
    if let EngineStroke::Brush(stroke) = stroke
        && app.session.offer_live_stroke(*stroke).is_err()
    {
        app.session.clear_live_stroke();
    }
    let started = crate::gpu_canvas::now_ms();
    let result = app.run(stroke_command(app, d.tool), p);
    app.perf.stage.stroke_ms += crate::gpu_canvas::now_ms() - started;
    app.session.clear_live_stroke();
    let r = result.ok()?;
    let after = app.session.documents().iter().find(|st| st.doc.id == doc).map(|st| (st.revision, st.doc.clone()));
    let from_live = r.get("fromLive").and_then(serde_json::Value::as_bool) == Some(true);
    if from_live && let Some((revision, after)) = after {
        let relayout = before.map_or(DRect::EMPTY, |b| photocraft_compose::relayout_damage(&b, &after));
        app.committed_stroke = Some(CommittedStroke { doc, revision, key, damage, relayout });
    } else {
        // Rendered again from scratch: the commit's damage rect refreshes the stroke.
        let shown = CommittedStroke { doc, revision: 0, key, damage, relayout: DRect::EMPTY };
        // Raw preview key 0 = the document itself (its colour display folded in).
        shown_as_document(app, doc, |k| shown.since(k).is_some());
    }
    if from_live { auto_erase_background } else { r.get("autoEraseBackground").and_then(serde_json::Value::as_bool) }
}

/// Pencil (and a Pencil-mode Eraser) dabs sit on the pixel grid. Clicks anywhere inside one
/// pixel must produce the same point, or a ⇧-click line changes with the sub-pixel position.
pub(super) fn snap_aliased_tip(app: &PhotocraftApp, tool: Tool, x: f64, y: f64) -> (f64, f64) {
    let pencil = tool == Tool::Pencil || crate::eraser_ui::pencil_mode(app, tool);
    if !pencil {
        return (x, y);
    }
    let (cx, cy) = photocraft_engine::paint::grid_center(x, y, app.session.tools.brush.size);
    (f64::from(cx), f64::from(cy))
}

/// "mask" when the Layers panel targets (or the canvas shows) the active layer's mask, or the layer
/// is an adjustment layer with one (it has no pixels: #4298), else "pixels".
pub fn paint_target(app: &PhotocraftApp) -> serde_json::Value {
    app.session.active().map_or_else(|| json!("pixels"), |st| paint_target_for_document(app, st))
}

/// The same target policy for a live document that is not necessarily the active tab.
pub(crate) fn paint_target_for_document(app: &PhotocraftApp, st: &photocraft_engine::DocState) -> serde_json::Value {
    use photocraft_engine::channel_cmds::ChannelTarget;
    // A targeted alpha channel (Channels panel) or Quick Mask mode wins over the layer.
    match st.channel_view.target {
        ChannelTarget::Alpha(i) if i < st.doc.channels.len() => return json!({ "channel": i }),
        ChannelTarget::Composite if st.doc.quick_mask.is_some() => return json!("quickMask"),
        ChannelTarget::LayerMask => return json!("mask"),
        ChannelTarget::Color(_) => {
            if let Some(view) = photocraft_engine::mask_view_cmds::current(st) {
                return json!(if view.filter { "filterMask" } else { "mask" });
            }
            // A colour set edits a raster layer's own pixels. The rows stay selected across layer
            // switches, so an adjustment layer's mask and a layer that needs rasterizing first
            // keep the layer's own target below.
            let raster = st.active_layer.and_then(|id| st.doc.layer(id)).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)));
            if raster && let Some(colors) = st.channel_view.color_selection(photocraft_engine::channel_cmds::color_count(&st.doc)) {
                return colors.params();
            }
        }
        _ => {}
    }
    // A smart object's targeted (or shown) filter mask takes the paint (FILE-215-3).
    if app.filter_mask_targeted_for_document(st) {
        return json!("filterMask");
    }
    let has_mask = st.active_layer.and_then(|id| st.doc.layer(id)).is_some_and(|l| l.mask.is_some());
    // Viewing the mask (⌥-click its thumbnail, #196) paints the mask.
    let viewing = photocraft_engine::mask_view_cmds::current(st).is_some_and(|v| !v.filter);
    let mask = app.ui.mask_target || viewing || crate::adjustment_layer_active(st);
    json!(if mask && has_mask { "mask" } else { "pixels" })
}

/// Colour rows can remain selected behind a viewed mask; restrictions follow what is edited.
/// Several rows stop Move and transforms on any layer, which the engine refuses there too.
pub(crate) fn multiple_color_target(app: &PhotocraftApp) -> bool {
    let Some(st) = app.session.active() else { return false };
    matches!(st.channel_view.target, photocraft_engine::channel_cmds::ChannelTarget::Color(_))
        && photocraft_engine::mask_view_cmds::current(st).is_none()
        && photocraft_engine::color_channels::selected(&app.session).is_some_and(|colors| colors.len() > 1)
}

/// A real Eraser mode change starts a new sequence of Shift-click strokes.
pub(crate) fn set_eraser_mode(app: &mut PhotocraftApp, mode: &str) {
    if app.ui.tool_options.eraser_mode != mode {
        app.ui.tool_options.eraser_mode = mode.into();
        app.last_stroke_end = None;
    }
}

#[cfg(test)]
#[path = "eraser_shift_click_mode_change_tests.rs"]
mod eraser_shift_click_mode_change_tests;

#[cfg(test)]
#[path = "eraser_block_anchor_tests.rs"]
mod eraser_block_anchor_tests;
