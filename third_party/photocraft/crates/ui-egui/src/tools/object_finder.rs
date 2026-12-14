//! Object Selection › Object Finder (#4087): with the Object Selection tool active, resting the
//! pointer on the canvas highlights the object a click there would select, as Photoshop's Object
//! Finder does. A click (without dragging) commits that object (`select.object` with `"point"`;
//! ⇧ adds, ⌥ subtracts, ⇧⌥ intersects); dragging keeps the rectangle mode.
//!
//! The lookup is `photocraft_engine::smartselect_cmds::find_object`, run after the pointer has
//! been still for [`DEBOUNCE`] seconds on a worker thread (inline on the web), so the UI never
//! waits for it. The job also reduces the object to the framework's `HoverMask` and asks for a
//! repaint when it sends. Results go into the session's `object_finder` cache, which the click
//! reuses and which serves every point of an object already found; it is keyed by the document's
//! pixels, so an edit drops it. The preview itself is keyed by document revision, sampled layer and
//! Sample All Layers, and clears when the pointer leaves the canvas, the tool changes, a button
//! goes down or the option is off. Quality of the object found is out of scope here (#2788).
//!
//! The options bar has a Refresh button and a gear menu (#12857): Object Finder on/off, Object
//! Subtract (stored only) and Object Finder Mode. Auto Refresh re-analyses after every edit, as
//! above. Manual Refresh keeps the analysed pixels (`Finder::basis`) across the pointer leaving,
//! a tool switch and selection-only changes; it analyses nothing until Refresh is clicked
//! ([`refresh`]): not on the first hover, on another document, or after a pixel edit.
//!
//! Show all objects (#18430, the bar's square toggle): every object the finder detects is tinted at
//! once, with no pointer over the canvas needed. `find_all_objects` runs once per finder on a
//! worker thread, like the hover lookup, and the objects are drawn as one hover mask together with
//! the object under the pointer. It is a preview only: nothing in the document changes. A switch to
//! another tool turns the toggle off ([`show_all_ends_with_tool`]).

use photocraft_engine::smartselect_cmds::SmartSelectExt;
use std::sync::Arc;

use craft::behavior::kurbo::{Point, Rect};
use craft::ui::canvas_controls::{HoverMask, HoverOutline, HoverShape};
use craft::ui::contract::Show as _;
use craft::ui::style::DataColor;
use egui::Color32;
use photocraft_algo::selection::Region;
use photocraft_doc::{DocId, Document, LayerId};
use photocraft_engine::smartselect_cmds::{click_reports_sampled_pixels_error, find_all_objects, find_object, plain_group_active, sampled_target};

use crate::PhotocraftApp;
use crate::canvas::tools::in_gesture;
use crate::state::{ObjectFinderMode, OverlayShow, Tool, ToolOptions};

/// Seconds the pointer must rest before an object is looked up.
pub const DEBOUNCE: f64 = 0.12;

/// What a lookup job sends: the object. Its hover mask is made on the UI thread, whose
/// `texture_serials` number it.
type Found = Option<Arc<Region>>;

/// A lookup running off the UI thread.
struct Job {
    at: [i32; 2],
    doc: Arc<Document>,
    rx: std::sync::mpsc::Receiver<Found>,
}

/// Every object of the sampled pixels (Show all objects, #18430).
type AllObjects = Arc<[Arc<Region>]>;

/// The Show all objects lookup running off the UI thread.
struct AllJob {
    doc: Arc<Document>,
    rx: std::sync::mpsc::Receiver<Vec<Region>>,
}

/// The hover state of the active document (`PhotocraftApp::object_finder`).
pub(crate) struct Finder {
    doc: DocId,
    revision: u64,
    target: Option<LayerId>,
    all_layers: bool,
    /// The pointer pixel and when it got there.
    at: [i32; 2],
    since: f64,
    job: Option<Job>,
    /// Points already looked up that found nothing (the background).
    misses: Vec<[i32; 2]>,
    shown: Option<Arc<Region>>,
    /// The hover mask of `shown`, with the object it was made from.
    mask: Option<(Arc<Region>, HoverMask)>,
    /// Started for the Adjustment Brush's "Choose an object" (#17619): never kept as Object
    /// Selection's Manual Refresh analysis.
    brush: bool,
    /// The document whose pixels were last analysed (Manual Refresh compares against it).
    basis: Arc<Document>,
    /// Show all objects: the lookup of every object while it runs, then what it found.
    all_job: Option<AllJob>,
    all: Option<AllObjects>,
    /// The one hover mask of `all` and the hovered object, with the hovered object it was made with.
    all_mask: Option<(Option<Arc<Region>>, HoverMask)>,
}

/// What [`update`] decided.
#[derive(Clone, Debug, Default)]
pub(crate) struct Update {
    /// The object to highlight.
    pub shown: Option<Arc<Region>>,
    /// Show all objects: every object found, once the lookup is done.
    pub all: Option<AllObjects>,
    /// A lookup is pending or running: a repaint is already asked for.
    #[cfg(test)]
    pub busy: bool,
    /// Why nothing can be found here: [`empty_layer_hint`] when the sampled layer has no pixels under the pointer.
    pub hint: Option<&'static str>,
}

/// The status-bar hint while hovering where the click answers #5246's error ([`click_reports_sampled_pixels_error`]).
fn empty_layer_hint() -> &'static str {
    tl!("The active layer has no pixels here — turn on Sample All Layers or select a layer with pixels")
}

/// Whether the finder runs at all for the active tool: Object Selection with its Object Finder
/// option, or the Adjustment Brush while its "Choose an object" toggle is on (#17619) — that toggle
/// does not follow Object Selection's own option.
pub(crate) fn lets_find(app: &PhotocraftApp) -> bool {
    match app.ui.tool {
        Tool::ObjectSelection => app.ui.tool_options.object_finder,
        Tool::AdjustmentBrush => app.ui.tool_options.adjustment_brush_choose_object,
        _ => false,
    }
}

/// Whether the finder samples the composite: Object Selection follows its own Sample All Layers,
/// while the Adjustment Brush finds the object on the composite whatever layer is active (#17619).
fn samples_all(app: &PhotocraftApp) -> bool {
    match app.ui.tool {
        Tool::AdjustmentBrush => true,
        _ => app.ui.tool_options.sample_all.object_selection,
    }
}

/// Whether Object Selection's Manual Refresh mode applies: the Adjustment Brush's toggle always
/// analyses on hover (#17619).
fn manual_refresh(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::ObjectSelection && app.ui.tool_options.object_finder_mode == ObjectFinderMode::Manual
}

/// Whether the preview applies now (`pressed`: a pointer button is down).
fn active(app: &PhotocraftApp, pressed: bool) -> bool {
    lets_find(app) && !pressed && !in_gesture(app) && app.ui.transform.is_none() && app.session.active().is_some()
}

/// The colour a hand-written or stale setting that names no colour in the list tints with: the
/// measured default.
const DEFAULT_OVERLAY_RGB: [u8; 3] = [0xCC, 0x1A, 0x7E];

/// The gear popup's Overlay Options › Color list (#12860), in the reference application's order and
/// wording: `(id, label, swatch rgb)`. The names, their order and the Magenta default are measured;
/// what each name is worth in RGB is not (#12860 measured no tint on its screen at all), so the
/// nine names the app already draws as a layer label keep that swatch
/// (`theme::AppTheme::layer_label_colors`) and the four it has no label for take the same
/// lightness at their own hue.
pub(crate) const OVERLAY_COLORS: [(&str, &str, [u8; 3]); 13] = [
    ("blue", "Blue", [0x78, 0xAD, 0xF6]),
    ("green", "Green", [0x85, 0xDC, 0x6A]),
    ("chartreuse", "Chartreuse", [0xB5, 0xDC, 0x6A]),
    ("yellow", "Yellow", [0xDC, 0xD6, 0x4B]),
    ("orange", "Orange", [0xF7, 0x97, 0x44]),
    ("red", "Red", [0xFC, 0x5D, 0x5B]),
    ("magenta", "Magenta", DEFAULT_OVERLAY_RGB),
    ("purple", "Purple", [0xA9, 0x6A, 0xDC]),
    ("indigo", "Indigo", [0x54, 0x4B, 0xE7]),
    ("fuchsia", "Fuchsia", [0xB0, 0x14, 0xC0]),
    ("seafoam", "Seafoam", [0x1C, 0x84, 0x88]),
    ("white", "White", [0xF2, 0xF2, 0xF2]),
    ("black", "Black", [0x1A, 0x1A, 0x1A]),
];

/// The Opacity field's measured range, in percents (#12860).
pub(crate) const OVERLAY_OPACITY_RANGE: std::ops::RangeInclusive<f32> = 0.0..=100.0;

/// The Outline field's measured range, in px (#12860): document pixels of edge along the mask.
pub(crate) const OVERLAY_OUTLINE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=50.0;

/// What the gear's Overlay Options ask the hover tint to look like (#12860): the colour of the
/// chosen name, the opacity as a share 0..=1 and the outline width in document pixels (0: none).
/// `None` draws nothing, which is what Never Show Overlay means; Always keeps today's preview, as
/// the issue leaves it.
pub(crate) struct OverlayLook {
    pub color: Color32,
    pub opacity: f32,
    pub outline: f32,
}

/// A remembered number that the options bar never showed: a hand-edited preference can hold a
/// number outside the field's range or not a number at all (`tool_memory::sanitize` does not know
/// these fields), and the tint must not go invisible or infinite. `def` is the measured default.
fn overlay_fit(value: f32, range: std::ops::RangeInclusive<f32>, def: f32) -> f32 {
    if value.is_finite() { value.clamp(*range.start(), *range.end()) } else { def }
}

/// The look [`show`] draws for `options`, or `None` when nothing is drawn.
pub(crate) fn overlay_look(options: &ToolOptions) -> Option<OverlayLook> {
    if options.object_overlay_show == OverlayShow::Never {
        return None;
    }
    let rgb = OVERLAY_COLORS.iter().find(|(id, ..)| *id == options.object_overlay_color).map_or(DEFAULT_OVERLAY_RGB, |(.., rgb)| *rgb);
    let opacity = overlay_fit(options.object_overlay_opacity, OVERLAY_OPACITY_RANGE, 32.0) / *OVERLAY_OPACITY_RANGE.end();
    let outline = overlay_fit(options.object_overlay_outline, OVERLAY_OUTLINE_RANGE, 0.0);
    Some(OverlayLook { color: Color32::from_rgb(rgb[0], rgb[1], rgb[2]), opacity, outline })
}

/// Whether `look` draws anything on the canvas: at 0 % Opacity with no outline there is nothing to
/// draw, like Never Show Overlay (which leaves no look at all); an outline still draws at 0 %.
pub(crate) fn overlay_draws(look: &OverlayLook) -> bool {
    look.opacity > 0.0 || look.outline > 0.0
}

/// The hover mask of an object: the one place a region becomes the tint the outline shows.
/// `serials` (the app's `texture_serials`) keeps its texture apart from earlier masks'.
fn mask_of(serials: &mut craft::ui::primitives::Serials, r: &Region) -> HoverMask {
    let b = r.bbox;
    HoverMask::sampled(serials, Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)), |x, y| r.at(x.floor() as i32, y.floor() as i32))
}

/// Advances the hover preview with the pointer at `at` (document px; `None` = off the canvas)
/// at time `now` (seconds). The state it keeps is the finder's own: a second pass in the same
/// frame finds the finished job already taken and the same object shown, so it changes nothing.
/// While the rest has not yet lasted [`DEBOUNCE`] it asks `ctx` for one repaint at its end.
pub(crate) fn update(app: &mut PhotocraftApp, at: Option<[f64; 2]>, pressed: bool, now: f64, ctx: &egui::Context) -> Update {
    let at = at.filter(|p| p[0].is_finite() && p[1].is_finite());
    // Show all objects needs no pointer over the canvas (#18430).
    let show_all = app.ui.tool_options.object_show_all_objects;
    if !active(app, pressed) || (at.is_none() && !show_all) {
        idle(app);
        return Update::default();
    }
    trade(app, app.ui.tool == Tool::AdjustmentBrush);
    let Some(st) = app.session.active() else { return Update::default() };
    let all_layers = samples_all(app);
    let target = sampled_target(&st.doc, st.active_layer, all_layers);
    let (doc, revision, layer) = (st.doc.id, st.revision, st.active_layer);
    let fresh = app.object_finder.as_ref().is_some_and(|f| {
        f.doc == doc && f.revision == revision && f.target == target && f.all_layers == all_layers && f.brush == (app.ui.tool == Tool::AdjustmentBrush)
    });
    let doc_arc = Arc::clone(&st.doc);
    // A plain group's click commits the whole canvas (#12863): a settled highlight on a
    // composite object under the pointer would name an object the click does not select, so
    // hover shows nothing in exactly that state (#15472 review).
    if plain_group_active(&app.session, all_layers) {
        return Update::default();
    }
    if !fresh {
        let manual = manual_refresh(app);
        match app.object_finder.as_mut() {
            // Manual Refresh: a selection-only change keeps the analysis, a pixel edit makes it stale.
            // A finder kept from the Adjustment Brush is not Object Selection's analysis.
            Some(f) if manual && f.doc == doc && !f.brush => {
                if f.target == target && f.all_layers == all_layers && photocraft_engine::layer_multi_cmds::same_pixels(&f.basis, &doc_arc) {
                    f.revision = revision;
                } else {
                    return Update::default();
                }
            }
            // Manual Refresh analyses nothing until Refresh is clicked: no finder yet, or one kept
            // for another document, waits for [`refresh`] (#12857).
            _ if manual => return Update::default(),
            _ => app.object_finder = start(app),
        }
    }
    let Some(f) = app.object_finder.as_mut() else { return Update::default() };
    let all = if show_all {
        advance_all(f, &doc_arc, layer, all_layers, ctx)
    } else {
        f.all_job = None;
        f.all = None;
        f.all_mask = None;
        None
    };
    #[cfg(test)]
    let all_busy = f.all_job.is_some();
    let Some(at) = at else {
        // Show all objects with the pointer off the canvas: no object under it.
        f.shown = None;
        f.mask = None;
        f.job = None;
        return Update {
            all,
            #[cfg(test)]
            busy: all_busy,
            ..Update::default()
        };
    };
    let px = [at[0].floor() as i32, at[1].floor() as i32];
    // The click answers #5246's error at exactly the points the shared predicate names; the
    // hover hints there, and nowhere else on the canvas (#15472 review).
    let here = photocraft_geom::Rect::from_xywh(px[0], px[1], 1, 1);
    if doc_arc.bounds().contains(px[0], px[1]) && click_reports_sampled_pixels_error(&app.session, all_layers, here) {
        return Update {
            all,
            #[cfg(test)]
            busy: all_busy,
            hint: Some(empty_layer_hint()),
            ..Update::default()
        };
    }
    if f.at != px {
        f.at = px;
        f.since = now;
    }
    // A finished lookup: remember it (only for the pixels it was computed from).
    if let Some(job) = &f.job {
        match job.rx.try_recv() {
            Ok(found) => {
                if let Some(r) = found {
                    if photocraft_engine::layer_multi_cmds::same_pixels(&job.doc, &doc_arc) {
                        app.session.object_finder_mut().insert(&doc_arc, target, Arc::clone(&r));
                        let mask = mask_of(&mut app.texture_serials, &r);
                        f.mask = Some((r, mask));
                    }
                } else {
                    f.misses.push(job.at);
                    if f.misses.len() > 64 {
                        f.misses.remove(0);
                    }
                }
                f.job = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => f.job = None,
        }
    }
    let inside = |r: &Region| r.at(px[0], px[1]) >= 0.5;
    if !f.shown.as_deref().is_some_and(inside) {
        f.shown = app.session.object_finder().lookup(&doc_arc, target, at[0] as f32, at[1] as f32);
    }
    match &f.shown {
        Some(r) if !f.mask.as_ref().is_some_and(|(m, _)| Arc::ptr_eq(m, r)) => f.mask = Some((Arc::clone(r), mask_of(&mut app.texture_serials, r))),
        None => f.mask = None,
        _ => {}
    }
    let missed = f.misses.iter().any(|m| (m[0] - px[0]).abs() <= 2 && (m[1] - px[1]).abs() <= 2);
    if f.shown.is_none() && f.job.is_none() && !missed && now - f.since >= DEBOUNCE && doc_arc.bounds().contains(px[0], px[1]) {
        f.job = Some(spawn(Arc::clone(&doc_arc), layer, all_layers, px, at, ctx.clone()));
    }
    let resting = f.shown.is_none() && !missed && now - f.since < DEBOUNCE;
    if resting {
        craft::ui::runtime::frame::request_repaint_after(ctx, DEBOUNCE - (now - f.since));
    }
    #[cfg(test)]
    let busy = f.job.is_some() || resting || all_busy;
    Update {
        shown: f.shown.clone(),
        all,
        #[cfg(test)]
        busy,
        hint: None,
    }
}

/// Show all objects: takes a finished lookup of every object (only for the pixels it was computed
/// from) or starts one, and gives what the finder has found so far (`None` while it runs).
fn advance_all(f: &mut Finder, doc: &Arc<Document>, layer: Option<LayerId>, all_layers: bool, ctx: &egui::Context) -> Option<AllObjects> {
    if let Some(job) = &f.all_job {
        match job.rx.try_recv() {
            Ok(found) => {
                if photocraft_engine::layer_multi_cmds::same_pixels(&job.doc, doc) {
                    f.all = Some(found.into_iter().map(Arc::new).collect());
                    f.all_mask = None;
                }
                f.all_job = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            // No thread, or the lookup failed: show nothing rather than retry every frame.
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                f.all = Some(Arc::from([]));
                f.all_job = None;
            }
        }
    }
    if f.all.is_none() && f.all_job.is_none() {
        f.all_job = Some(spawn_all(Arc::clone(doc), layer, all_layers, ctx.clone()));
    }
    f.all.clone()
}

/// Starts the lookup of every object; the job asks `ctx` for a repaint when it has sent its result.
fn spawn_all(doc: Arc<Document>, layer: Option<LayerId>, all_layers: bool, ctx: egui::Context) -> AllJob {
    let (tx, rx) = std::sync::mpsc::channel();
    let work = {
        let doc = Arc::clone(&doc);
        move || {
            let _ = tx.send(find_all_objects(&doc, layer, all_layers));
            ctx.request_repaint();
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let spawned = std::thread::Builder::new().name("object-finder-all".into()).spawn(work);
        if spawned.is_err() {
            // No thread: the receiver reports Disconnected.
        }
    }
    #[cfg(target_arch = "wasm32")]
    work();
    AllJob { doc, rx }
}

/// The one hover mask of every object in `all` and `hovered`, `None` when there is none.
fn mask_of_all(serials: &mut craft::ui::primitives::Serials, all: &[Arc<Region>], hovered: Option<&Arc<Region>>) -> Option<HoverMask> {
    let regions: Vec<&Region> = all.iter().chain(hovered).map(|r| &**r).collect();
    let b = regions.iter().map(|r| r.bbox).reduce(|a, b| a.union(&b))?;
    let at = |x: f64, y: f64| {
        let (x, y) = (x.floor() as i32, y.floor() as i32);
        regions.iter().map(|r| r.at(x, y)).fold(0.0, f32::max)
    };
    Some(HoverMask::sampled(serials, Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)), at))
}

/// Show all objects lives with the Object Selection tool (#18430): the frame after another tool is
/// picked (toolbar, key, automation) finds it off, so coming back to the tool finds it off. A
/// tool held only while its key is down is no switch.
pub(crate) fn show_all_ends_with_tool(app: &mut PhotocraftApp) {
    if app.ui.tool_options.object_show_all_objects && crate::tool_memory::selected(app) != Tool::ObjectSelection {
        app.ui.tool_options.object_show_all_objects = false;
    }
}

/// Starts the lookup at `at`; the job asks `ctx` for a repaint when it has sent its result.
fn spawn(doc: Arc<Document>, layer: Option<LayerId>, all_layers: bool, px: [i32; 2], at: [f64; 2], ctx: egui::Context) -> Job {
    let (tx, rx) = std::sync::mpsc::channel();
    let work = {
        let doc = Arc::clone(&doc);
        move || {
            let found = find_object(&doc, layer, all_layers, at[0] as f32, at[1] as f32).map(Arc::new);
            let _ = tx.send(found);
            ctx.request_repaint();
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let spawned = std::thread::Builder::new().name("object-finder".into()).spawn(work);
        if spawned.is_err() {
            // No thread: the receiver reports Disconnected and the next rest retries.
        }
    }
    #[cfg(target_arch = "wasm32")]
    work();
    Job { at: px, doc, rx }
}

/// Puts the finder of the tool that is not hovering aside and brings back the hovering tool's:
/// the Adjustment Brush's own finder never replaces Object Selection's (a Manual Refresh analysis
/// survives brush hovers), and the brush's is never kept. Only a Manual Refresh analysis is put
/// aside: an Auto Refresh finder is dropped, as a tool switch drops it.
fn trade(app: &mut PhotocraftApp, brush: bool) {
    drop_stale_kept(app);
    if app.object_finder.as_ref().is_some_and(|f| f.brush == brush) {
        return;
    }
    let current = app.object_finder.take();
    if app.object_finder_kept.as_ref().is_some_and(|f| f.brush == brush) {
        app.object_finder = app.object_finder_kept.take();
    }
    if let Some(f) = current.filter(|f| !f.brush && app.ui.tool_options.object_finder_mode == ObjectFinderMode::Manual) {
        app.object_finder_kept = Some(f);
    }
}

/// Drops the analysis put aside for Object Selection once it can't come back: Auto Refresh, or its
/// document closed. Runs before [`trade`] could restore it, on every idle pass and when the open
/// documents change (`sync_views`), so closing the last document, which leaves no canvas to pass
/// over, drops it too.
pub(crate) fn drop_stale_kept(app: &mut PhotocraftApp) {
    let manual = app.ui.tool_options.object_finder_mode == ObjectFinderMode::Manual;
    if app.object_finder_kept.as_ref().is_some_and(|f| !manual || !app.session.documents().iter().any(|st| st.doc.id == f.doc)) {
        app.object_finder_kept = None;
    }
}

/// Drops the preview. Auto Refresh forgets the finder; Manual Refresh keeps the analysed
/// pixels so the pointer leaving or a tool switch doesn't lose them.
fn idle(app: &mut PhotocraftApp) {
    drop_stale_kept(app);
    // Object Selection's own setting, whatever tool is active now: a switch away from it keeps
    // its Manual Refresh analysis. The Adjustment Brush's finder is never kept.
    if app.ui.tool_options.object_finder_mode == ObjectFinderMode::Manual
        && let Some(f) = app.object_finder.as_mut().filter(|f| !f.brush)
    {
        f.shown = None;
        f.job = None;
        f.mask = None;
        f.misses.clear();
    } else {
        app.object_finder = None;
    }
}

/// Clears the preview (a tool switch or an edit made elsewhere is caught by [`update`] too).
pub(crate) fn clear(app: &mut PhotocraftApp) {
    idle(app);
}

/// The options bar's Refresh button: the next [`update`] analyses the current pixels. Under
/// Manual Refresh this is the only way a finder starts.
pub(crate) fn refresh(app: &mut PhotocraftApp) {
    app.object_finder = start(app);
}

/// A new finder for the active document's current pixels, sampled layer and Sample All Layers.
/// Its pointer position is unset, so the first hover starts the debounce.
fn start(app: &PhotocraftApp) -> Option<Finder> {
    let st = app.session.active()?;
    let all_layers = samples_all(app);
    Some(Finder {
        doc: st.doc.id,
        revision: st.revision,
        target: sampled_target(&st.doc, st.active_layer, all_layers),
        all_layers,
        at: [i32::MIN, i32::MIN],
        since: 0.0,
        job: None,
        misses: Vec::new(),
        shown: None,
        mask: None,
        brush: app.ui.tool == Tool::AdjustmentBrush,
        basis: Arc::clone(&st.doc),
        all_job: None,
        all: None,
        all_mask: None,
    })
}

/// Updates the preview for this frame and shows the highlight over `rect`, the canvas body. `at` is
/// the pointer in document units on the active document's canvas, `None` anywhere else.
pub(crate) fn show(ui: &mut egui::Ui, app: &mut PhotocraftApp, rect: egui::Rect, at: Option<Point>) {
    let ctx = ui.ctx().clone();
    let (pressed, now) = ctx.input(|i| (i.pointer.any_down(), i.time));
    let up = update(app, at.map(|p| [p.x, p.y]), pressed, now, &ctx);
    match up.hint {
        Some(h) if app.ui.status != h => {
            app.ui.status = h.to_owned();
            app.ui.status_error = false;
        }
        // The pointer moved on: drop our hint, never another message.
        None if app.ui.status == empty_layer_hint() => app.ui.status.clear(),
        _ => {}
    }
    if up.shown.is_none() && up.all.is_none() {
        return;
    }
    // Object Selection's Overlay Options shape only its own preview: the Adjustment Brush's "Choose an
    // object" keeps the default hover look (#17619).
    let look = if app.ui.tool == Tool::AdjustmentBrush {
        None
    } else {
        let Some(look) = overlay_look(&app.ui.tool_options) else { return };
        if !overlay_draws(&look) {
            return;
        }
        Some(look)
    };
    let Some(f) = app.object_finder.as_mut() else { return };
    let mask = match &up.all {
        // Show all objects: every object and the one under the pointer, as one mask.
        Some(all) => {
            let current = f.all_mask.as_ref().is_some_and(|(h, _)| match (h, &up.shown) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            });
            if !current {
                f.all_mask = mask_of_all(&mut app.texture_serials, all, up.shown.as_ref()).map(|m| (up.shown.clone(), m));
            }
            f.all_mask.as_ref().map(|(_, m)| m)
        }
        None => f.mask.as_ref().map(|(_, m)| m),
    };
    let Some(mask) = mask else { return };
    // Shown at the body's rect: the control measures no size of its own, so `show` would place it
    // at an empty rect and the tint would never paint.
    let outline = HoverOutline::new(tl!("Object Finder"), Some(HoverShape::Mask(mask.clone())));
    let outline = match look {
        Some(look) => outline.color(DataColor::new(look.color)).tint_opacity(look.opacity).edge_width(look.outline),
        None => outline,
    };
    outline.show_at(ui, rect);
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A 200 × 160 document: a red disc (centre 100, 80, radius 45) on blue.
    pub(crate) fn disc_app() -> Box<PhotocraftApp> {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session.execute("file.new", json!({"width": 200, "height": 160})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                let s = doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
                s.fill_rect(photocraft_geom::Rect::new(0, 0, 200, 160), &[0.2, 0.4, 0.8, 1.0]);
                for y in 0..160 {
                    for x in 0..200 {
                        let (dx, dy) = (x as f32 + 0.5 - 100.0, y as f32 + 0.5 - 80.0);
                        if dx * dx + dy * dy <= 45.0 * 45.0 {
                            s.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &[0.9, 0.2, 0.1, 1.0]);
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
        app.ui.tool = Tool::ObjectSelection;
        app
    }

    /// Hovers at `at` until the lookup settles (time advances past the debounce).
    pub(crate) fn hover(app: &mut PhotocraftApp, at: [f64; 2]) -> Update {
        let ctx = app.ctx().clone();
        let mut t = 100.0;
        loop {
            let u = update(app, Some(at), false, t, &ctx);
            if !u.busy || t > 130.0 {
                return u;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            t += 0.05;
        }
    }

    #[test]
    fn hovering_an_object_highlights_it_after_a_rest() {
        let mut app = disc_app();
        let ctx = app.ctx().clone();
        // Not before the pointer has rested.
        let u = update(&mut app, Some([100.0, 80.0]), false, 50.0, &ctx);
        assert!(u.shown.is_none() && u.busy);
        let u = hover(&mut app, [100.0, 80.0]);
        let r = u.shown.expect("the disc is highlighted");
        assert!(r.at(100, 80) >= 0.5 && r.at(60, 80) >= 0.5 && r.at(5, 5) < 0.5);
        // Elsewhere on the same object: served from the cache, no new lookup.
        let u = update(&mut app, Some([120.0, 90.0]), false, 200.0, &ctx);
        assert!(u.shown.is_some_and(|s| Arc::ptr_eq(&s, &r)) && !u.busy);
        assert_eq!(app.session.object_finder().len(), 1);
        // The background highlights nothing.
        assert!(hover(&mut app, [4.0, 4.0]).shown.is_none());
    }

    #[test]
    fn hovering_an_empty_active_layer_gives_a_hint_not_silence() {
        let mut app = disc_app();
        let ctx = app.ctx().clone();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        let u = update(&mut app, Some([100.0, 80.0]), false, 100.0, &ctx);
        assert!(u.shown.is_none() && !u.busy);
        assert_eq!(u.hint, Some(empty_layer_hint()));
        // Sample All Layers on: no hint, the object is looked up.
        app.ui.tool_options.sample_all.object_selection = true;
        assert!(update(&mut app, Some([100.0, 80.0]), false, 100.0, &ctx).hint.is_none());
        assert!(hover(&mut app, [100.0, 80.0]).shown.is_some());
    }

    /// #15472 review round 2 (smartselect_cmds.rs:535): with a plain group active and Sample
    /// All Layers off, the click commits the whole canvas (#12863). Hovering the composite's
    /// object inside that group would name an object the click does not select - so hover
    /// stays silent in exactly that state.
    #[test]
    fn hovering_a_plain_group_highlights_nothing_the_click_would_not_select() {
        let mut app = disc_app();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                let s = doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
                for y in 0..160 {
                    for x in 0..200 {
                        let (dx, dy) = (x as f32 + 0.5 - 100.0, y as f32 + 0.5 - 80.0);
                        if dx * dx + dy * dy <= 45.0 * 45.0 {
                            s.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &[0.9, 0.2, 0.1, 1.0]);
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
        let card = app.session.active().unwrap().active_layer.unwrap();
        app.session.execute("layer.groupLayers", json!({"layer": card, "name": "Group"})).unwrap();
        let group = app.session.active().unwrap().doc.layers.iter().find(|l| l.name == "Group").unwrap().id;
        app.session.execute("layer.select", json!({"layer": group})).unwrap();
        let u = hover(&mut app, [100.0, 80.0]);
        assert!(u.shown.is_none(), "the group's click commits the whole canvas - hover names no composite object");
        assert!(u.hint.is_none(), "and the click gives no #5246 error - hover hints nothing");
        assert_eq!(app.session.object_finder().len(), 0, "the composite fallback never enters the cache");
    }

    /// #15472 review round 2 (retouch_ui.rs:612): the "no pixels" hint belongs where the click
    /// answers #5246's error - an empty sampled layer, on the canvas. Over the empty spot of a
    /// layer that has pixels elsewhere the click answers silently or with an area (#12863),
    /// so hover says nothing either.
    #[test]
    fn hovering_transparency_on_a_layer_with_pixels_elsewhere_stays_silent() {
        let mut app = disc_app();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                let s = doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
                for y in 40..120 {
                    for x in 60..140 {
                        s.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &[0.9, 0.2, 0.1, 1.0]);
                    }
                }
                Ok(())
            })
            .unwrap();
        let u = hover(&mut app, [4.0, 4.0]);
        assert!(u.hint.is_none(), "pixels elsewhere on the layer: no #5246 error at the spot, so no hint");
        assert!(u.shown.is_none(), "and nothing is highlighted there");
    }

    #[test]
    fn preview_clears_on_leave_tool_switch_button_option_and_edits() {
        let mut app = disc_app();
        let ctx = app.ctx().clone();
        assert!(hover(&mut app, [100.0, 80.0]).shown.is_some());
        assert!(update(&mut app, None, false, 300.0, &ctx).shown.is_none());
        assert!(app.object_finder.is_none());
        assert!(hover(&mut app, [100.0, 80.0]).shown.is_some());
        assert!(update(&mut app, Some([100.0, 80.0]), true, 300.0, &ctx).shown.is_none());
        app.ui.tool = Tool::Lasso;
        assert!(update(&mut app, Some([100.0, 80.0]), false, 300.0, &ctx).shown.is_none());
        app.ui.tool = Tool::ObjectSelection;
        app.ui.tool_options.object_finder = false;
        assert!(update(&mut app, Some([100.0, 80.0]), false, 300.0, &ctx).shown.is_none());
        app.ui.tool_options.object_finder = true;
        assert!(hover(&mut app, [100.0, 80.0]).shown.is_some());
        // A pixel edit: the cached object is dropped and the preview starts over.
        app.session.execute("paint.pencil", json!({"points": [[5, 5], [30, 5]], "size": 4, "color": "#000000"})).unwrap();
        let u = update(&mut app, Some([100.0, 80.0]), false, 400.0, &ctx);
        assert!(u.shown.is_none() && u.busy);
    }
}
