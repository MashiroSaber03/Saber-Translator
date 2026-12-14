//! The canvas's snapping data: View › Snap To and the document as the canvas `Snap` (cw.C16).
//!
//! [`snap`] gives the canvas the targets and options; the canvas sets the tolerance and the
//! tools snap through it. The tool host reports the lines that snapped and draws them. The
//! targets are cached because the canvas compares `Snap` by `Arc::ptr_eq`: a new `Arc` each
//! pass would count as a changed canvas input every pass.

use std::sync::Arc;

use craft::behavior::Axis;
use craft::behavior::geometry::{SnapKind, SnapOptions, SnapTarget, SnapTargets};
use craft::behavior::kurbo::{Point, Rect, Vec2};
use craft::imaging::ui::select::SelectPhase;
use craft::ui::canvas::Snap;
use craft::ui::style::DataColor;
use egui::Color32;
use photocraft_doc::{DocId, LayerId};
use photocraft_engine::layer_multi_cmds::move_targets;
use photocraft_engine::snap::{PointTypeGuides, layer_rect, point_type_guides, target_rect_of};

use crate::PhotocraftApp;
use crate::app::doc_queries::MovingLayers;
use crate::state::Tool;

/// What the cached targets were built from.
#[derive(PartialEq)]
struct Key {
    doc: DocId,
    revision: u64,
    options: SnapOptions,
    exclude: Vec<LayerId>,
    /// The grid step's bits: the preferences change it without a document edit.
    grid: Option<[u64; 2]>,
    /// Which font data the point-type targets could use, independent of document edits.
    fonts: Option<(u64, bool)>,
    /// The box a live Move-tool layer drag started from, while it runs: it joins the targets
    /// (#16855), and it changes with the drag rather than with the document.
    start: Option<[f64; 4]>,
    /// Whether a moved box snaps to equal spacing too (#19831).
    equal_gaps: bool,
    /// Whether the user slices' edges are targets (see [`snaps_to_slices`]).
    slices: bool,
}

/// The last built targets, kept at `PhotocraftApp::snap_cache`.
pub(crate) struct SnapCache {
    key: Key,
    targets: Arc<SnapTargets>,
}

/// Whether the Move tool owns the drag or would accept a press at the current modifiers.
fn moves_as_move_tool(app: &PhotocraftApp) -> bool {
    if app.ui.tool == Tool::Move {
        return true;
    }
    let mods = craft::ui::runtime::pointer::mods(app.ctx());
    if app.ui.tool == Tool::RotateView {
        // The host latches a stand-in press, even after Command is released.
        return app.canvas_tools.mover.has_active_press() || (mods.cmd && !mods.alt && app.ui.transform.is_none());
    }
    if app.ui.tool == Tool::PerspectiveCrop {
        let idle = crate::perspective_crop_ui::hands_command_to_move(&app.canvas_tools.perspective);
        return app.canvas_tools.mover.has_active_press() || (idle && mods.cmd && !mods.alt && app.ui.transform.is_none());
    }
    // A stand-in press keeps the drag after Command is let go, so it still decides what the drag moves.
    (mods.cmd || app.canvas_tools.mover.has_active_press()) && crate::canvas::tools::takes_command_stand_in(app.ui.tool)
}

fn moving_pixels(app: &PhotocraftApp) -> Option<bool> {
    moves_as_move_tool(app)
        .then(|| app.canvas_tools.mover.drag_moves_selection().unwrap_or_else(|| crate::move_ui::moves_selected_pixels_with(app, Tool::Move)))
}

/// The selected pixels move with the drag, so the selection is not a place to snap to (#6290).
fn selection_moves(app: &PhotocraftApp, moving_pixels: bool) -> bool {
    let transform = app.ui.transform.as_ref().is_some_and(|t| crate::transform_tool::moves_selection(app, t));
    moving_pixels || transform
}

/// The layers a drag moves or resizes: they are not targets. The selected layers when the Move tool drags and,
/// unless selected pixels float, what it moves whole (the layers linked to them and everything inside a group, so a
/// group does not snap to its own layers' starting edges), the type layer being edited (a paragraph-box handle drag
/// does not snap to the text it resizes, #6819), the layers of the open Free Transform and the shape layers the shape
/// scale box or a corner widget is pressing, the empty frame the Frame tool moves (#13871) and the shape layer whose
/// path a Path Selection drag moves (#19817).
pub(crate) fn moving_set(app: &PhotocraftApp) -> Vec<LayerId> {
    moving_set_for(app, moving_pixels(app))
}

fn moving_set_for(app: &PhotocraftApp, moving_pixels: Option<bool>) -> Vec<LayerId> {
    let mut set = Vec::new();
    if let Some(moving_pixels) = moving_pixels
        && let Some(st) = app.session.active()
    {
        let moving = app.doc_queries.moving(&app.session, st, || {
            let selected = st.selected_layers();
            let whole = crate::move_ui::with_descendants(&st.doc, &move_targets(&st.doc, selected));
            MovingLayers { selected: selected.into(), whole: whole.into() }
        });
        // Selected pixels float off the selected layers alone (a floating piece never snaps to its own layer), so
        // the layers linked to them stay put and stay targets.
        if !moving_pixels {
            set.extend_from_slice(&moving.whole);
        }
        set.extend_from_slice(&moving.selected);
    }
    if let Some(edit) = app.ui.text_edit.as_ref() {
        set.push(LayerId(edit.layer));
    }
    if let Some(t) = app.ui.transform.as_ref() {
        set.extend(crate::transform_tool::moving_layers(t));
    }
    set.extend(crate::shape_controls::pressed_layers(app));
    // An empty frame the Frame tool moves doesn't snap to its own starting edges (#13871).
    if let Some(id) = app.ui.frame_tool.moving {
        set.push(LayerId(id));
    }
    // Nor does a shape whose path Path Selection drags (#19817).
    set.extend(crate::vector_ui::path_selection_moving_layer(app));
    set
}

/// The Single Row and Single Column Marquee select the line under the pointer: the selection's edges are no target,
/// or a click on the last selected line would land on the line beside it (#18173). Their press inside the selection
/// and the selection drag already leave the selection out. With Command held the press goes to the Move stand-in,
/// whose layer move snaps to the selection as the Move tool's does. The press decides for its whole gesture: Command
/// pressed during a line drag leaves the release with the marquee, so the selection stays out until it ends.
fn line_marquee(app: &PhotocraftApp) -> bool {
    if !matches!(app.ui.tool, Tool::SingleRowMarquee | Tool::SingleColumnMarquee) || app.canvas_tools.mover.has_active_press() {
        return false;
    }
    app.canvas_tools.selection.marquee.phase() != SelectPhase::Idle || !moves_as_move_tool(app)
}

/// The box the live Move-tool drag started from, while a whole-layer drag of one single layer runs:
/// the start position counts as a target like another layer's box (#16855). The gate is one
/// non-group layer of any content kind, which is what the drag moves; a group, a multi-layer or
/// linked set, floating pixels, a Cmd stand-in and an open Free Transform keep today's behaviour, so
/// no box comes back for them. Which content kinds a single non-group layer may be is not measured
/// beyond the pixel layer of the issue's table, so the gate stays on the layer count.
fn start_box(app: &PhotocraftApp) -> Option<[f64; 4]> {
    start_target(app, app.canvas_tools.mover.dragged_box()?.0)
}

/// `rect`, the box a Move-tool drag started from, when it is a target: the Move tool itself drags one layer that is
/// not a group, with no transform box open. A locked drag's kept lines take the same rule (#19855).
fn start_target(app: &PhotocraftApp, rect: [f64; 4]) -> Option<[f64; 4]> {
    if app.ui.tool != Tool::Move || app.ui.transform.is_some() {
        return None;
    }
    let st = app.session.active()?;
    let moved = move_targets(&st.doc, st.selected_layers());
    let one_layer = matches!(moved.as_slice(), [only] if st.doc.layer(*only).is_some_and(|l| !l.is_group()));
    one_layer.then_some(rect)
}

/// Whether a moved box also snaps to where it makes equal gaps with the layers beside it (#19831): a Move-tool drag of
/// layers with Smart Guides on, as measured. A floating selection, an open Free Transform and the other tools keep
/// today's snapping, and with Snap To › Layers off there is no layer to space from.
fn pulls_to_equal_gaps(app: &PhotocraftApp, options: &SnapOptions, moving_pixels: Option<bool>) -> bool {
    options.smart_guides && moving_pixels == Some(false) && app.ui.transform.is_none()
}

/// View › Snap To and View › Show › Smart Guides.
pub(crate) fn options(app: &PhotocraftApp, doc: Option<DocId>) -> SnapOptions {
    let st = &app.ui.view.snap_to;
    let e = &app.ui.extras;
    let mut o = SnapOptions::default();
    o.on = app.document_snap(doc);
    o.guides = st.guides && e.guides && app.ui.view.shows(app.ui.view.show.canvas_guides);
    o.grid = st.grid && e.grid;
    o.layers = st.layers;
    o.document_bounds = st.document_bounds;
    o.selection = !selection_moves(app, moving_pixels(app).unwrap_or(false)) && !line_marquee(app);
    o.smart_guides = app.ui.view.shows(app.ui.view.show.smart_guides);
    o
}

/// Whether the user slices' edges are targets: View › Snap To › Slices while View › Show › Slices
/// is visible, for a Move-tool drag (#19609). Slices hidden, or another tool, keep today's behaviour.
fn snaps_to_slices(app: &PhotocraftApp) -> bool {
    app.ui.view.snap_to.slices && app.ui.view.shows(app.ui.view.show.slices) && moves_as_move_tool(app)
}

/// The edges of the user slices, and the canvas edges (the automatic slices' outer edges) once a
/// user slice exists. The automatic whole-image slice alone does not pull.
fn add_slice_targets(targets: &mut SnapTargets, doc: &photocraft_doc::Document, bounds: Rect) {
    let mut any = false;
    for slice in doc.slices.list.iter().filter(|s| s.origin == photocraft_doc::slices::SliceOrigin::User && !s.rect.is_empty()) {
        any = true;
        let r = slice.rect;
        for (along, position) in [(Axis::Y, r.x0), (Axis::Y, r.x1), (Axis::X, r.y0), (Axis::X, r.y1)] {
            targets.add(SnapTarget::new(along, position as f64, SnapKind::Guide));
        }
    }
    if any {
        for (along, position) in [(Axis::Y, bounds.x0), (Axis::Y, bounds.x1), (Axis::X, bounds.y0), (Axis::X, bounds.y1)] {
            targets.add(SnapTarget::new(along, position, SnapKind::Bounds));
        }
    }
}

/// The grid: major spacing over the subdivisions, per axis, counted from the origin.
fn grid(app: &PhotocraftApp, st: &photocraft_engine::DocState) -> (Point, Vec2) {
    let prefs = app.session.prefs();
    let g = &prefs.guides_grid_and_slices;
    let ppi = prefs.units_and_rulers.point_size.per_inch();
    let size = [st.doc.size.width as f64, st.doc.size.height as f64];
    let [x, y] = crate::rulers::grid_major_px(g, st.doc.resolution_dpi.max(1.0) as f64, size, ppi).map(|step| step / g.subdivisions.max(1) as f64);
    (Point::ORIGIN, Vec2::new(x, y))
}

fn add_point_type_targets(targets: &mut SnapTargets, geometry: PointTypeGuides, previous: [f64; 4]) {
    let [x0, y0, x1, y1] = geometry.glyphs.map(f64::round);
    targets.add_object(Rect::new(x0, y0, x1, y1));
    let [x, y] = geometry.origin;
    let [left, top, right, bottom] = previous;
    let edge = SnapKind::LayerEdge;
    let center = SnapKind::LayerCenter;
    for (along, position, kind, span) in [
        (Axis::X, y, edge, (x, x1.max(x))),
        (Axis::Y, x, edge, (y, y1.max(y))),
        (Axis::Y, x0, edge, (y0, y1)),
        (Axis::Y, x1, edge, (y0, y1)),
        (Axis::X, y0, edge, (x0, x1)),
        (Axis::X, y1, edge, (x0, x1)),
        (Axis::Y, left.midpoint(right), center, (top, bottom)),
        (Axis::X, top.midpoint(bottom), center, (left, right)),
    ] {
        let mut target = SnapTarget::new(along, position, kind);
        target.span = Some(span);
        targets.add(target);
    }
}

fn build(
    st: &photocraft_engine::DocState,
    options: &SnapOptions,
    exclude: &[LayerId],
    grid: (Point, Vec2),
    start: Option<[f64; 4]>,
    equal_gaps: bool,
    slices: bool,
) -> SnapTargets {
    let doc = &st.doc;
    let bounds = Rect::new(0.0, 0.0, doc.size.width as f64, doc.size.height as f64);
    let guides = doc.guides.vertical.iter().map(|g| (Axis::Y, *g)).chain(doc.guides.horizontal.iter().map(|g| (Axis::X, *g)));
    // Layer and selection edges snap a box beside them too, as in the reference application: their spans only shape
    // the drawn smart guide.
    let mut t = SnapTargets::new().reach_past_spans().with_document(options, bounds, guides, Some(grid));
    if equal_gaps {
        t = t.pull_to_equal_gaps();
    }
    if options.layers {
        for (_, _, l) in doc.walk() {
            if !l.visible || exclude.contains(&l.id) {
                continue;
            }
            if let Some(r) = target_rect_of(doc, l) {
                if let Some(geometry) = point_type_guides(doc, l) {
                    add_point_type_targets(&mut t, geometry, r);
                } else {
                    t.add_rect(Rect::new(r[0], r[1], r[2], r[3]), SnapKind::LayerEdge, SnapKind::LayerCenter);
                }
            }
        }
        // The live Move-tool drag's own start position joins the targets like another layer's box
        // (#16855). It was just excluded from the walk with the layers that move; its box at the
        // press stands in, so the drag lines up with and pulls to where it started.
        // Its edges and centres only, as `add_rect` adds them: the drag's own former position is no neighbour for
        // equal spacing (#19831; not measured, so it keeps today's snapping).
        if let Some([x0, y0, x1, y1]) = start {
            let (edge, center) = (SnapKind::LayerEdge, SnapKind::LayerCenter);
            for (along, position, kind, span) in [
                (Axis::Y, x0, edge, (y0, y1)),
                (Axis::Y, x1, edge, (y0, y1)),
                (Axis::Y, x0.midpoint(x1), center, (y0, y1)),
                (Axis::X, y0, edge, (x0, x1)),
                (Axis::X, y1, edge, (x0, x1)),
                (Axis::X, y0.midpoint(y1), center, (x0, x1)),
            ] {
                let mut target = SnapTarget::new(along, position, kind);
                target.span = Some(span);
                t.add(target);
            }
        }
    }
    if options.on && slices {
        add_slice_targets(&mut t, doc, bounds);
    }
    if options.selection
        && let Some(sel) = &doc.selection
    {
        let b = sel.content_bounds();
        if !b.is_empty() {
            t.add_rect(Rect::new(b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64), SnapKind::Selection, SnapKind::Selection);
        }
    }
    t
}

#[cfg(test)]
fn targets(app: &PhotocraftApp, idx: usize, exclude: &[LayerId]) -> Arc<SnapTargets> {
    let doc = app.session.documents().get(idx).map(|st| st.doc.id);
    let options = options(app, doc);
    targets_with_options(app, idx, exclude, options, pulls_to_equal_gaps(app, &options, moving_pixels(app)))
}

/// Once a Move gesture owns the press, use its actual kind and selection to exclude targets.
pub(crate) fn move_snap_targets(app: &PhotocraftApp, idx: usize, mut options: SnapOptions, moving_pixels: bool) -> Arc<SnapTargets> {
    options.selection = !selection_moves(app, moving_pixels);
    let exclude = moving_set_for(app, Some(moving_pixels));
    let equal_gaps = pulls_to_equal_gaps(app, &options, Some(moving_pixels));
    targets_with_options(app, idx, &exclude, options, equal_gaps)
}

/// [`move_snap_targets`] with the drag's start box `start` given by the caller: inside the tool pass the Move tool is
/// out of `app` and [`start_box`] cannot read it (#19855). `start` joins the targets only where [`start_box`] would
/// give it, so the kept lines match the live drag's.
pub(crate) fn move_snap_targets_from(
    app: &PhotocraftApp,
    idx: usize,
    mut options: SnapOptions,
    moving_pixels: bool,
    start: Option<[f64; 4]>,
) -> Arc<SnapTargets> {
    options.selection = !selection_moves(app, moving_pixels);
    let exclude = moving_set_for(app, Some(moving_pixels));
    let start = start.filter(|_| app.session.active_index() == Some(idx)).and_then(|rect| start_target(app, rect));
    let equal_gaps = pulls_to_equal_gaps(app, &options, Some(moving_pixels));
    targets_from(app, idx, &exclude, options, start, equal_gaps)
}

/// Build or reuse the snap targets for a document revision, options, grid and excluded layers. The
/// same `Arc` comes back while those stay, plus a live drag's start box and whether a moved box snaps to equal spacing.
fn targets_with_options(app: &PhotocraftApp, idx: usize, exclude: &[LayerId], options: SnapOptions, equal_gaps: bool) -> Arc<SnapTargets> {
    let start = if app.session.active_index() == Some(idx) { start_box(app) } else { None };
    targets_from(app, idx, exclude, options, start, equal_gaps)
}

/// [`targets_with_options`] with the start box `start`.
fn targets_from(app: &PhotocraftApp, idx: usize, exclude: &[LayerId], options: SnapOptions, start: Option<[f64; 4]>, equal_gaps: bool) -> Arc<SnapTargets> {
    let Some(st) = app.session.documents().get(idx) else { return Arc::new(SnapTargets::new()) };
    let grid = grid(app, st);
    let fonts = options.layers.then(|| {
        let generation = photocraft_text::fonts::shared_generation();
        (generation, generation != 0 && photocraft_text::try_shared().is_some())
    });
    let slices = app.session.active_index() == Some(idx) && snaps_to_slices(app);
    let key = Key {
        doc: st.doc.id,
        revision: st.revision,
        options,
        exclude: exclude.to_vec(),
        grid: Some([grid.1.x.to_bits(), grid.1.y.to_bits()]),
        fonts,
        start,
        equal_gaps,
        slices,
    };
    let mut cache = app.snap_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(c) = cache.as_ref().filter(|c| c.key == key) {
        return c.targets.clone();
    }
    let targets = Arc::new(build(st, &options, exclude, grid, start, equal_gaps, slices));
    *cache = Some(SnapCache { key, targets: targets.clone() });
    targets
}

/// The canvas `Snap` of document `idx`: View › Snap To over its targets, without the layers a drag moves, on the
/// pixel grid where `pixel_grid` says.
pub(crate) fn snap(app: &PhotocraftApp, idx: usize) -> Snap {
    let active = app.session.active_index() == Some(idx);
    let doc = app.session.documents().get(idx).map(|st| st.doc.id);
    Snap::new(canvas_targets(app, idx, None), options(app, doc)).whole_pixels(active && pixel_grid(app))
}

/// The targets [`snap`] gives the canvas for document `idx`, the same cached `Arc`, also without `moving`: a Path
/// Selection drag snaps its outline over them itself, to end its smart guides at the outline and to draw none for a
/// saved path (#19818). It names the shape it moves, since its release pass has already ended the drag
/// `moving_set` reads.
pub(crate) fn canvas_targets(app: &PhotocraftApp, idx: usize, moving: Option<LayerId>) -> Arc<SnapTargets> {
    let active = app.session.active_index() == Some(idx);
    let mut exclude = if active { moving_set(app) } else { Vec::new() };
    if let Some(id) = moving.filter(|id| !exclude.contains(id)) {
        exclude.push(id);
    }
    let doc = app.session.documents().get(idx).map(|st| st.doc.id);
    let options = options(app, doc);
    let equal_gaps = active && pulls_to_equal_gaps(app, &options, moving_pixels(app));
    targets_with_options(app, idx, &exclude, options, equal_gaps)
}

/// Whether the active document's points round to whole pixels: Preferences › Tools › Snap Vector Tools and
/// Transforms to Pixel Grid, for the vector tools' points (production `pixel_round`) and for an open Free Transform
/// of shape layers or a path, moved or scaled (#5751). The transform box rounds only an upright box at least a unit
/// wide.
fn pixel_grid(app: &PhotocraftApp) -> bool {
    if !app.session.prefs().tools.snap_vector_tools_and_transforms_to_pixel_grid {
        return false;
    }
    let Some(t) = app.ui.transform.as_ref() else {
        return matches!(
            app.ui.tool,
            Tool::Pen | Tool::CurvaturePen | Tool::Rectangle | Tool::EllipseShape | Tool::Triangle | Tool::Polygon | Tool::Star | Tool::Line
        );
    };
    if t.selection || t.session.warp().is_some() || t.content_aware.is_some() || t.target.is_some() {
        return false;
    }
    let shapes = |st: &photocraft_engine::DocState| {
        crate::transform_tool::moving_layers(t).iter().all(|id| st.doc.layer(*id).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Shape(_))))
    };
    t.path.is_some() || app.session.active().is_some_and(shapes)
}

/// The bounds of layer `id` as the Move tool moves and snaps it. `snap::layer_rect` skips groups,
/// which hold no pixels of their own: a group is the layers in it, whole even with a selection (it
/// moves them whole, so clipping its pixel layers to the selection would frame less than moves). An
/// artboard is its board, as the snap targets take it, since the whole board moves.
pub(crate) fn tree_rect(doc: &photocraft_doc::Document, id: LayerId) -> Option<[f64; 4]> {
    let l = doc.layer(id)?;
    let b = if let Some(a) = l.artboard() {
        a.rect
    } else if l.is_group() {
        photocraft_engine::transform_cmds::transform_bounds(doc, l)
    } else {
        return layer_rect(doc, id);
    };
    (!b.is_empty()).then(|| [b.x0, b.y0, b.x1, b.y1].map(f64::from))
}

/// The Smart Guides colour from Preferences › Guides, Grid & Slices; `None` when it does not parse
/// (the guides' own colour).
pub(crate) fn smart_guide_color(app: &PhotocraftApp) -> Option<DataColor> {
    photocraft_engine::prefs::parse_hex(&app.session.prefs().guides_grid_and_slices.smart_guide_color)
        .map(|c| DataColor::new(Color32::from_rgb(c[0], c[1], c[2])))
}

#[cfg(test)]
#[path = "snap_centre_line_tests.rs"]
mod snap_centre_line_tests;
#[cfg(test)]
#[path = "snap_equal_spacing_snap_tests.rs"]
mod snap_equal_spacing_snap_tests;
#[cfg(test)]
#[path = "snap_slices_target_tests.rs"]
mod snap_slices_target_tests;
#[cfg(test)]
#[path = "snap_start_position_tests.rs"]
mod snap_start_position_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "snap_type_baseline_tests.rs"]
mod snap_type_baseline_tests;

#[cfg(test)]
#[path = "../single_line_marquee_snap_tests.rs"]
mod single_line_marquee_snap_tests;
