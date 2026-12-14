use super::overlay::selected_saved_path_index;
use super::paths_panel::{PathEntry, PathRow, path_rows};
use super::pen::pen_commit;
use super::{Affine, Document, LayerContent, Path, PhotocraftApp, Tool, Value, json};
use crate::direct_select::PathRef;
use craft::behavior::kurbo::Point as EditPoint;
use craft::draw::ui::pen::{EditPath, EditSubpath, Knot as EditKnot};
use craft::ui::runtime::env::{Label, UnitKind, Units};

/// The path that path commands act on without a name: the one selected in the Paths panel, else
/// the work path while it is shown (not after Make Selection hid it, #6079), else the selected
/// layer's shape path or vector mask; `None` when there's none.
pub fn active_path_name(app: &PhotocraftApp) -> Option<String> {
    let st = app.session.active()?;
    let rows = path_rows(&st.doc, st.active_layer);
    let key = |r: &PathEntry| match r.kind {
        PathRow::Work => "work".to_string(),
        PathRow::Layer => "layer".to_string(),
        PathRow::Saved => r.name.clone(),
    };
    let selected = app.ui.selected_path.as_deref().filter(|s| rows.iter().any(|r| key(r) == *s)).map(str::to_string);
    let work = rows.iter().find(|r| r.kind == PathRow::Work).filter(|_| work_path_shown(app)).map(key);
    selected.or(work).or_else(|| rows.iter().find(|r| r.kind == PathRow::Layer).map(key))
}

/// The commands that create a fill or adjustment layer and take a `"path"` as its vector mask.
pub fn takes_path_mask(id: &str) -> bool {
    id.starts_with("layer.newFillLayer.") || id.starts_with("layer.newAdjustmentLayer.")
}

/// The work or saved path explicitly selected in the Paths panel (not a layer's own path).
pub fn selected_document_path(app: &PhotocraftApp) -> Option<String> {
    let st = app.session.active()?;
    let sel = app.ui.selected_path.as_deref()?;
    let listed = path_rows(&st.doc, st.active_layer).iter().any(|r| match r.kind {
        PathRow::Work => sel == "work",
        PathRow::Saved => r.name == sel,
        PathRow::Layer => false,
    });
    listed.then(|| sel.to_string())
}

/// New fill and adjustment layers take the path selected in the Paths panel as their vector mask,
/// as in Photoshop (#1419): the command gets it as `"path"` unless the caller set one (`null`
/// opts out). Only an explicitly selected work or saved path counts; deselect it by clicking the
/// panel's empty area.
pub fn with_active_path(app: &PhotocraftApp, id: &str, params: Value) -> Value {
    if !takes_path_mask(id) || params.get("path").is_some() {
        return params;
    }
    let Some(sel) = selected_document_path(app) else { return params };
    match params {
        Value::Object(mut m) => {
            m.insert("path".into(), json!(sel));
            Value::Object(m)
        }
        _ => json!({ "path": sel }),
    }
}

/// ⌘↩ / Ctrl+Enter (#306): load a path as a selection, like Photoshop with a Pen or Path
/// Selection tool or a path selected in the Paths panel. A path being drawn with the Pen is
/// finished first and loads; otherwise [`active_path_name`]. `params` may set feather, mode…
pub fn path_to_selection(app: &mut PhotocraftApp, params: Value) -> Result<Value, String> {
    if app.ui.pen.as_ref().is_some_and(|p| p.draft.knots.len() >= 2) {
        // The finished path becomes the work path, or a shape layer's path or a vector mask.
        if !pen_commit(app, false) {
            return Err(app.ui.status.clone());
        }
    }
    let name = active_path_name(app)
        .ok_or_else(|| tl!("No path to make a selection from: draw one with the Pen tool or select one in the Paths panel.").to_string())?;
    let mut p = params.as_object().cloned().unwrap_or_default();
    p.insert("name".into(), json!(name));
    let r = app.run("path.toSelection", Value::Object(p))?;
    deselect_loaded_path(app, &name);
    Ok(r)
}

/// The Pen options bar's Make Shape (Path mode, #10934): a new shape layer from the path being
/// drawn, or else from the Work Path or saved path that is the target path, with the shape tools'
/// fill and stroke, as one History step. A path being drawn is not committed: the shape takes what
/// the commit would have made (with a vector mask targeted, only the drawn path, and the mask
/// stays), see [`super::pen::make_shape_from_draft`]. A shape layer's own path or vector mask
/// isn't copied. The Work Path becomes the shape's path, so it is no longer selected in the Paths
/// panel.
pub fn make_shape(app: &mut PhotocraftApp) -> Result<Value, String> {
    // #12910 measured: with the Pen in an Indexed Color document the reference application shows this
    // alert with OK and changes nothing, so return before the draft is touched or any command runs.
    // The alert names the tool: #12840 measures the Freeform Pen with different wording, and the
    // other tools that share this button were not measured and keep today's behaviour. The engine's
    // `path.toShape` is left alone, as the issue's alert is the button's.
    if app.ui.tool == Tool::Pen && indexed_document(app) {
        let message = crate::i18n::fmt(tl!(crate::tools::brush_refusal::INDEXED), &[("tool", tl!("pen tool"))]);
        crate::dialogs::alerts::alert(app, message);
        return Ok(Value::Null);
    }
    super::cancel_stale_pen(app);
    if let Some(pen) = app.ui.pen.clone().filter(|p| p.draft.knots.len() >= 2) {
        let r = super::pen::make_shape_from_draft(app, &pen)?;
        super::host::drop_draft(app);
        return Ok(r);
    }
    let name =
        shape_source_path(app).ok_or_else(|| tl!("No path to make a shape from: draw one with the Pen tool or select one in the Paths panel.").to_string())?;
    let r = app.run(
        "path.toShape",
        json!({"name": name, "fill": super::shapes::fill_param(app), "stroke": super::shapes::stroke_param(app),
        "useAlignedRendering": app.ui.tool_options.align_edges}),
    )?;
    if name == "work" && app.ui.selected_path.as_deref() == Some("work") {
        app.ui.selected_path = None;
    }
    Ok(r)
}

/// Whether the active document is Indexed Color: the colour mode the reference application refuses the
/// Pen for (#12910; the Freeform Pen's own wording is #12840). Bitmap, Duotone and Multichannel were
/// not measured and keep today's behaviour.
pub(super) fn indexed_document(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| st.doc.mode == photocraft_doc::ColorMode::Indexed)
}

/// The path Make Shape makes a shape from without a draft: [`active_path_name`] when it is the
/// Work Path or a saved path, never a layer's own path (that would duplicate the shape or mask).
pub fn shape_source_path(app: &PhotocraftApp) -> Option<String> {
    active_path_name(app).filter(|n| n != "layer")
}

/// After the Pen or Path Selection tool made a selection from the path `name` (⌘↩, the canvas
/// menu's Make Selection…), Photoshop deselects it in the Paths panel and stops drawing it; the
/// path itself stays (#6079). The Work Path is hidden too when a saved path was loaded, so no
/// path is the target path afterwards. A shape layer's path or vector mask (`"layer"`) stays the active
/// path, so layer targeting is unchanged.
pub(crate) fn deselect_loaded_path(app: &mut PhotocraftApp, name: &str) {
    if name == "layer" {
        return;
    }
    app.ui.selected_path = None;
    // Whichever path was loaded, nothing is the target path afterwards: a shown Work Path would
    // otherwise become the active path (a second ⌘↩ or the canvas menu's Delete Path acting on it).
    app.ui.hidden_work_path = app.session.active().and_then(|st| st.doc.work_path.clone().map(|p| (st.doc.id.0, p)));
}

/// Path Selection has components of the saved path targeted in the Paths panel selected: what its bare Enter and
/// Esc deselect (#13287).
pub(crate) fn saved_path_components_selected(app: &PhotocraftApp) -> bool {
    selected_saved_path_index(app).is_some_and(|(index, _)| matches!(crate::path_components::selected(app), Some((PathRef::Saved(i), ..)) if i == index))
}

/// Is the active document's Work Path drawn and edited on the canvas? Not after
/// [`deselect_loaded_path`] hid it, until the Work Path is selected again in the Paths panel (which
/// ends the hide; a saved path or a layer's path doesn't show it) or it changes (a new one drawn, Make Work Path,
/// `path.set`…) (#6079).
pub(crate) fn work_path_shown(app: &PhotocraftApp) -> bool {
    app.session.active().is_none_or(|st| work_path_shown_in(app, &st.doc))
}

/// [`work_path_shown`] for `doc`, which the canvas may draw while another document is already
/// active (the frame a click into another arranged tile activates it). The Paths panel's
/// selection belongs to the active document only.
pub(crate) fn work_path_shown_in(app: &PhotocraftApp, doc: &Document) -> bool {
    let active = app.session.active().is_some_and(|st| st.doc.id == doc.id);
    if active && app.ui.selected_path.as_deref() == Some("work") {
        return true;
    }
    let Some((id, hidden)) = &app.ui.hidden_work_path else { return true };
    doc.id.0 != *id || doc.work_path.as_ref() != Some(hidden)
}

// ---------------------------------------------------------------------------------------------
// Path Selection

/// The work or saved path explicitly selected in the Paths panel, by name, and its geometry. Only
/// such a selection overrides the active layer's path.
pub(super) fn selected_document_geometry(app: &PhotocraftApp) -> Option<(String, &Path)> {
    let st = app.session.active()?;
    match app.ui.selected_path.as_deref()? {
        "work" => st.doc.work_path.as_ref().map(|p| ("work".into(), p)),
        "layer" => None,
        name => st.doc.paths.iter().find(|p| p.name == name).map(|p| (p.name.clone(), &p.path)),
    }
}

/// The targeted vector mask of the active layer, if the Layers panel targets it.
pub(crate) fn targeted_vector_mask(app: &PhotocraftApp) -> Option<(u64, Path)> {
    let id = targeted_vector_mask_id(app)?;
    let mask = app.session.active()?.doc.layer(photocraft_doc::LayerId(id))?.vector_mask.as_ref()?;
    Some((id, mask.path.clone()))
}

pub(super) fn targeted_vector_mask_id(app: &PhotocraftApp) -> Option<u64> {
    let st = app.session.active()?;
    let l = st.active_layer.and_then(|id| st.doc.layer(id))?;
    let targeted = app.ui.vector_mask_target || st.channel_view.target == photocraft_engine::channel_cmds::ChannelTarget::VectorMask;
    (targeted && !matches!(l.content, LayerContent::Shape(_))).then_some(())?;
    l.vector_mask.as_ref().map(|_| l.id.0)
}

/// The active type layer's path in document space, if it is type on a path (#9114).
pub(crate) fn active_type_path(app: &PhotocraftApp) -> Option<(u64, Path)> {
    let st = app.session.active()?;
    let l = st.active_layer.and_then(|id| st.doc.layer(id))?;
    match &l.content {
        LayerContent::Text(t) => photocraft_engine::type_extra_cmds::type_path(t).map(|p| (l.id.0, p)),
        _ => None,
    }
}

/// The active shape layer's path, if the active layer is a shape layer.
pub(crate) fn active_shape_path(app: &PhotocraftApp) -> Option<(u64, Path)> {
    let st = app.session.active()?;
    let l = st.active_layer.and_then(|id| st.doc.layer(id))?;
    match &l.content {
        LayerContent::Shape(sh) => Some((l.id.0, sh.path.clone())),
        _ => None,
    }
}

/// Does ⌫ / Delete delete the work path? With the Pen, Freeform Pen, Curvature Pen or Path
/// Selection tool, no path being drawn and the work path the one these tools show and edit (no
/// shape layer or targeted vector mask in front of it), as in Photoshop (#5702, #12695). It was
/// drawn whenever one of these tools was active, but the key reached Edit › Clear, so it looked
/// impossible to delete. A selected anchor goes first (the overlay's own key).
pub(crate) fn delete_key_deletes_work_path(app: &PhotocraftApp) -> bool {
    matches!(app.ui.tool, Tool::Pen | Tool::FreeformPen | Tool::CurvaturePen | Tool::PathSelection)
        && app.ui.pen.is_none()
        && app.ui.transform.is_none()
        && app.ui.view.shows(app.ui.view.show.target_path)
        && matches!(target_path(app), Some((PathRef::Work, _)))
}

/// What ⌫ / Delete edits besides an anchor (the overlay's own key): the command and its params.
/// With Direct Selection and a clicked segment (`[subpath, knot]` it leaves) and no selected
/// anchor, the segment goes on its own: its anchors stay and the subpath opens there, as in
/// Photoshop (#13203). With nothing selected, the path Direct Selection targets is deleted: a
/// saved path, the work path or a vector mask. The work path with the Pen, Freeform Pen,
/// Curvature Pen or Path Selection is [`delete_key_deletes_work_path`]. With Path Selection on a
/// shape layer, a saved path or a vector mask, the selected components go
/// (`path.deleteComponents`), or with none selected the targeted saved path (#13269); the layer
/// stays. Direct Selection's shape layer path isn't measured: the key keeps deleting the layer.
pub(crate) fn delete_key_edits_path(app: &PhotocraftApp) -> Option<(&'static str, Value)> {
    if delete_key_deletes_work_path(app) {
        return Some(("path.delete", json!({"name": "work"})));
    }
    if app.ui.tool == Tool::PathSelection
        && app.ui.pen.is_none()
        && app.ui.transform.is_none()
        && app.ui.direct_selection.editing.is_none()
        && app.ui.view.shows(app.ui.view.show.target_path)
    {
        return match crate::path_components::selected(app) {
            Some((target @ (PathRef::Layer(_) | PathRef::Saved(_)), _, heads)) => {
                let mut params = target.params(app);
                params["subpaths"] = json!(heads);
                Some(("path.deleteComponents", params))
            }
            Some(_) => None,
            None => {
                let (i, _) = selected_saved_path_index(app)?;
                Some(("path.delete", PathRef::Saved(i).params(app)))
            }
        };
    }
    let ds = &app.ui.direct_selection;
    let usable = app.ui.tool == Tool::DirectSelection
        && app.ui.pen.is_none()
        && app.ui.transform.is_none()
        && ds.editing.is_none()
        && app.ui.view.shows(app.ui.view.show.target_path);
    usable.then_some(())?;
    let holds = crate::direct_select::still_valid(app, ds);
    if holds
        && ds.anchors.is_empty()
        && let (Some([s, k]), Some(target)) = (ds.segment, ds.target)
    {
        let (_, path) = crate::direct_select::candidates(app).into_iter().find(|(r, _)| *r == target)?;
        path.subpaths.get(s)?.knots.get(k)?;
        crate::direct_select::writable(app, &target).then_some(())?;
        let mut params = json!({"subpath": s, "knot": k});
        if let (Some(p), Some(t)) = (params.as_object_mut(), target.params(app).as_object()) {
            p.extend(t.clone());
        }
        return Some(("path.deleteSegment", params));
    }
    (!holds || (ds.anchors.is_empty() && ds.segment.is_none())).then_some(())?;
    let st = app.session.active()?;
    match target_path(app)?.0 {
        PathRef::Work => Some(("path.delete", json!({"name": "work"}))),
        PathRef::Saved(i) => Some(("path.delete", json!({"name": st.doc.paths.get(i)?.name}))),
        // As the Paths panel's trash does with a vector mask's row.
        PathRef::Layer(id) if targeted_vector_mask_id(app) == Some(id) => Some(("layer.vectorMask.delete", json!({"layer": id}))),
        _ => None,
    }
}

/// The path Path Selection edits: the selected Work or saved path, the targeted vector mask, the
/// active shape layer's path (both `PathRef::Layer`), else the work path.
pub(super) fn target_path(app: &PhotocraftApp) -> Option<(PathRef, Path)> {
    target_path_ref(app).map(|(target, path)| (target, path.clone()))
}

fn target_path_ref(app: &PhotocraftApp) -> Option<(PathRef, &Path)> {
    let st = app.session.active()?;
    match app.ui.selected_path.as_deref() {
        Some("work") => {
            if let Some(path) = st.doc.work_path.as_ref() {
                return Some((PathRef::Work, path));
            }
        }
        Some(name) if name != "layer" => {
            if let Some((index, saved)) = st.doc.paths.iter().enumerate().find(|(_, saved)| saved.name == name) {
                return Some((PathRef::Saved(index), &saved.path));
            }
        }
        _ => {}
    }
    if let Some(id) = targeted_vector_mask_id(app)
        && let Some(mask) = st.doc.layer(photocraft_doc::LayerId(id)).and_then(|layer| layer.vector_mask.as_ref())
    {
        return Some((PathRef::Layer(id), &mask.path));
    }
    if let Some(layer) = st.active_layer.and_then(|id| st.doc.layer(id))
        && let LayerContent::Shape(shape) = &layer.content
    {
        return Some((PathRef::Layer(layer.id.0), &shape.path));
    }
    st.doc.work_path.as_ref().filter(|_| work_path_shown_in(app, &st.doc)).map(|path| (PathRef::Work, path))
}

/// A handle this close to its anchor is retracted for the engine's `bend_segment`, but the
/// overlay's `is_straight` compares exactly, so such a handle is set equal to its anchor.
const RETRACTED: f64 = 1e-9;

/// The overlay's `EditPath` of a document path, keyed `key` (`PathRef::key`). A Type Path takes no copies of its
/// subpaths: Direct Selection's ⌥ drag on its segment moves the subpath.
pub(crate) fn edit_path(path: &Path, key: u64) -> EditPath {
    let point = |p: &photocraft_geom::Point| EditPoint::new(p.x, p.y);
    let handle = |anchor: EditPoint, h: &photocraft_geom::Point| {
        let h = point(h);
        if h.distance(anchor) < RETRACTED { anchor } else { h }
    };
    let subpaths = path
        .subpaths
        .iter()
        .map(|s| {
            let knots = s
                .knots
                .iter()
                .map(|k| {
                    let anchor = point(&k.anchor);
                    EditKnot::new(anchor, handle(anchor, &k.in_ctrl), handle(anchor, &k.out_ctrl), k.smooth)
                })
                .collect();
            EditSubpath::new(knots, s.closed)
        })
        .collect();
    let copies = !matches!(PathRef::from_key(key), Some(PathRef::TypePath(_)));
    EditPath::new(key, subpaths).copies(copies)
}

/// Edit › Free Transform Path (⌘T with Path Selection or Direct Selection): the path the
/// box transforms (the one Path Selection edits) and `path.transform`'s params that name it.
///
/// Free Transform Points (#13209): when Direct Selection has anchors selected on that same path, the
/// params name those anchors as well, so the box transforms only them, and
/// [`free_transform_point_bounds`] is the frame they span. The reference application was measured on
/// a work or saved path with every selected anchor in one subpath and no segment selected; a
/// selection spanning no area (one straight anchor, anchors on one line) frames its whole component
/// and moves only those anchors (#19684). A shape layer's path, a vector mask, anchors across
/// subpaths, a segment on its own and no selection keep today's whole-path transform.
pub(crate) fn free_transform_path(app: &PhotocraftApp) -> Option<(Value, Path)> {
    if !matches!(app.ui.tool, Tool::PathSelection | Tool::DirectSelection) {
        return None;
    }
    let (target, path) = target_path(app)?;
    path.control_bounds()?;
    let mut params = target.params(app);
    if let Some(anchors) = free_transform_anchor_selection(app, target, &path) {
        params.as_object_mut()?.insert("anchors".into(), json!(anchors));
    }
    Some((params, path))
}

/// The anchors Free Transform Points acts on: the tool's own anchor selection of the path the box
/// transforms, in the configuration the reference application was measured in. `None` keeps the
/// whole-path transform. Every index addresses a knot of `path` and the selection is still the one
/// this document and revision made, so a selection left over from elsewhere cannot name a point that
/// is not there.
fn free_transform_anchor_selection(app: &PhotocraftApp, target: PathRef, path: &Path) -> Option<Vec<[usize; 2]>> {
    if app.ui.tool != Tool::DirectSelection || !matches!(target, PathRef::Work | PathRef::Saved(_)) {
        return None;
    }
    let ds = &app.ui.direct_selection;
    if ds.editing.is_some() || ds.segment.is_some() || ds.target != Some(target) || !crate::direct_select::still_valid(app, ds) {
        return None;
    }
    let anchors = &ds.anchors;
    let [sub, _] = *anchors.first()?;
    let mut out = Vec::with_capacity(anchors.len());
    for a in anchors {
        let [s, k] = *a;
        // Anchors on several subpaths were not measured: that selection keeps the whole path.
        if s != sub {
            return None;
        }
        path.subpaths.get(s)?.knots.get(k)?;
        out.push([s, k]);
    }
    // One straight anchor, or anchors on one line, span no area: the box then frames their whole
    // component and still moves only them (#19684), see [`free_transform_point_bounds`].
    Some(out)
}

/// The anchors Free Transform Points params name (`[subpath, knot]`, as `path.moveAnchors` names
/// them); `None` when the params transform the whole path (#13209).
pub(crate) fn free_transform_point_anchors(params: &Value) -> Option<Vec<[usize; 2]>> {
    let list = params.get("anchors")?.as_array()?;
    let mut out = Vec::with_capacity(list.len());
    for a in list {
        let pair = a.as_array().filter(|pair| pair.len() == 2)?;
        let (Some(s), Some(k)) = (pair[0].as_u64(), pair[1].as_u64()) else { return None };
        let (Ok(s), Ok(k)) = (usize::try_from(s), usize::try_from(k)) else { return None };
        out.push([s, k]);
    }
    (!out.is_empty()).then_some(out)
}

/// The frame the Free Transform box opens over: the bounds of the anchors and their own handles the
/// params name (Free Transform Points, #13209), so the options bar reads the selection's X, Y, W and
/// H. When the anchors span no area (one straight anchor, or anchors on one line), the box frames the
/// whole component they sit on, as the reference application does, and still moves only them
/// (#19684). `None` when the params name no anchors: the whole path's control bounds then frame the
/// box.
pub(crate) fn free_transform_point_bounds(params: &Value, path: &Path) -> Option<(f64, f64, f64, f64)> {
    let anchors = free_transform_point_anchors(params)?;
    let frame @ (x0, y0, x1, y1) = point_frame(path, &anchors)?;
    if x1 > x0 && y1 > y0 {
        return Some(frame);
    }
    let mut component: Vec<[usize; 2]> = Vec::new();
    for &[s, _] in &anchors {
        if !component.iter().any(|&[c, _]| c == s) {
            component.extend((0..path.subpaths.get(s)?.knots.len()).map(|k| [s, k]));
        }
    }
    point_frame(path, &component)
}

/// The bounds the knots `anchors` span: their anchors and their own handles, the same measure
/// [`Path::control_bounds`] is for the whole path. `None` when an index is not a knot of `path`.
fn point_frame(path: &Path, anchors: &[[usize; 2]]) -> Option<(f64, f64, f64, f64)> {
    let mut frame: Option<(f64, f64, f64, f64)> = None;
    for &[s, k] in anchors {
        let node = path.subpaths.get(s)?.knots.get(k)?;
        for p in [node.anchor, node.in_ctrl, node.out_ctrl] {
            frame = Some(match frame {
                Some((x0, y0, x1, y1)) => (x0.min(p.x), y0.min(p.y), x1.max(p.x), y1.max(p.y)),
                None => (p.x, p.y, p.x, p.y),
            });
        }
    }
    frame
}

fn point_in_subpath(sp: &photocraft_doc::vector::Subpath, pt: [f64; 2]) -> bool {
    if !sp.closed || sp.knots.len() < 3 {
        return false;
    }
    let mut inside = false;
    let n = sp.knots.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let xi = sp.knots[i].anchor.x;
        let yi = sp.knots[i].anchor.y;
        let xj = sp.knots[j].anchor.x;
        let yj = sp.knots[j].anchor.y;
        let intersect = ((yi > pt[1]) != (yj > pt[1])) && (pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi);
        if intersect {
            inside = !inside;
        }
    }
    inside
}

/// The topmost visible shape layer under `at` (document coordinates):
/// hits the shape path or anchor within `tol`, or any non-transparent pixel of the shape's raster surface,
/// or point inside the shape's filled geometry.
pub fn pick_shape_at(doc: &Document, at: [f64; 2], tol: f64) -> Option<photocraft_doc::LayerId> {
    pick_shape_among(doc, at, tol, |_| true)
}

/// The shape Path Selection picks at `at`: with Select: All Layers any shape ([`pick_shape_at`]), with Active Layers
/// only a shape of a selected layer (#13272).
pub(crate) fn path_selection_pick(app: &PhotocraftApp, at: [f64; 2], tol: f64) -> Option<photocraft_doc::LayerId> {
    let st = app.session.active()?;
    if app.ui.tool_options.path_select_all_layers {
        return pick_shape_at(&st.doc, at, tol);
    }
    let selected = st.selected_layers();
    pick_shape_among(&st.doc, at, tol, |id| selected.contains(&id))
}

/// [`pick_shape_at`] among the layers `keep` accepts.
fn pick_shape_among(doc: &Document, at: [f64; 2], tol: f64, keep: impl Fn(photocraft_doc::LayerId) -> bool) -> Option<photocraft_doc::LayerId> {
    let (x, y) = (at[0].floor() as i32, at[1].floor() as i32);
    for (path, _, l) in doc.walk().iter().rev() {
        if !l.visible || !(1..=path.len()).all(|n| doc.layer_at(&path[..n]).is_some_and(|a| a.visible)) || !keep(l.id) {
            continue;
        }
        let board = path.first().and_then(|i| doc.layers.get(*i)).and_then(|t| t.artboard());
        if board.is_some_and(|a| !a.rect.contains(x, y)) {
            continue;
        }
        if let LayerContent::Shape(sh) = &l.content {
            if near_outline(&sh.path, at, tol) && photocraft_vector::edit::hit(&sh.path, photocraft_geom::Point::new(at[0], at[1]), tol, &[]).is_some() {
                return Some(l.id);
            }
            if sh.fill.is_some() {
                if let Some(surf) = l.surface() {
                    let mut px = [[0.0f32; 4]; 1];
                    surf.read_rgba_into(photocraft_doc::Rect::from_xywh(x, y, 1, 1), &mut px);
                    if px[0][3] > 0.0 {
                        return Some(l.id);
                    }
                }
                if let Some(photocraft_doc::LiveShape::Rect { rect, .. }) = &sh.live {
                    let x0 = rect[0].min(rect[0] + rect[2]);
                    let x1 = rect[0].max(rect[0] + rect[2]);
                    let y0 = rect[1].min(rect[1] + rect[3]);
                    let y1 = rect[1].max(rect[1] + rect[3]);
                    if at[0] >= x0 && at[0] <= x1 && at[1] >= y0 && at[1] <= y1 {
                        return Some(l.id);
                    }
                }
                if let Some(photocraft_doc::LiveShape::Ellipse { rect }) = &sh.live {
                    let rx = rect[2].abs() / 2.0;
                    let ry = rect[3].abs() / 2.0;
                    if rx > 1e-6 && ry > 1e-6 {
                        let cx = rect[0] + rect[2] / 2.0;
                        let cy = rect[1] + rect[3] / 2.0;
                        let dx = (at[0] - cx) / rx;
                        let dy = (at[1] - cy) / ry;
                        if dx * dx + dy * dy <= 1.0 {
                            return Some(l.id);
                        }
                    }
                }
                if sh.path.subpaths.iter().any(|sp| point_in_subpath(sp, at)) {
                    return Some(l.id);
                }
            }
        }
    }
    None
}

/// Whether `at` lies within `tol` of the box round `path`'s anchors and control points, which
/// holds every curve of it (each segment stays inside its control points' hull). Outside it
/// `edit::hit` can't find an anchor or a segment, so the pick skips its curve sampling: the box's
/// side band asks on every hover frame, past every shape layer (#11473). The box is grown a hair
/// more than `tol` so rounding in the sampled distances never drops a hit.
fn near_outline(path: &Path, at: [f64; 2], tol: f64) -> bool {
    let Some((x0, y0, x1, y1)) = path.control_bounds() else { return false };
    let pad = tol * 1.001 + 1e-9 * (1.0 + at[0].abs() + at[1].abs());
    // Written so a NaN bound keeps the check (`edit::hit` decides), as an infinite one does.
    !(at[0] < x0 - pad || at[0] > x1 + pad || at[1] < y0 - pad || at[1] > y1 + pad)
}

/// How far a Path Selection drag from `start` to `end` moves its path: whole pixels. `None` for
/// a click (under half a pixel of travel), which picks a shape layer instead.
fn path_selection_offset(start: [f64; 2], end: [f64; 2]) -> Option<[f64; 2]> {
    snapped_offset(start, end, [0.0; 2])
}

/// [`path_selection_offset`] with the pull of View › Snap To (`snap`) added before the rounding. The
/// click test reads the pointer's own travel, so a snap never turns a drag into a click.
fn snapped_offset(start: [f64; 2], end: [f64; 2], snap: [f64; 2]) -> Option<[f64; 2]> {
    let (dx, dy) = (end[0] - start[0], end[1] - start[1]);
    if dx.abs() + dy.abs() < 0.5 {
        return None;
    }
    Some([(dx + snap[0]).round(), (dy + snap[1]).round()])
}

/// The bounds of `path`'s outline (its curves, not their handles), which a Path Selection drag snaps.
fn outline_bounds(path: &Path) -> Option<craft::behavior::kurbo::Rect> {
    use craft::behavior::kurbo::{CubicBez, ParamCurveExtrema, Rect};
    let point = |p: photocraft_geom::Point| EditPoint::new(p.x, p.y);
    let mut bounds: Option<Rect> = None;
    let mut add = |r: Rect| bounds = Some(bounds.map_or(r, |b| b.union(r)));
    for sub in &path.subpaths {
        let n = sub.knots.len();
        for knot in &sub.knots {
            add(Rect::from_points(point(knot.anchor), point(knot.anchor)));
        }
        let segments = if sub.closed { n } else { n.saturating_sub(1) };
        for i in 0..segments {
            let (a, b) = (&sub.knots[i], &sub.knots[(i + 1) % n]);
            add(CubicBez::new(point(a.anchor), point(a.out_ctrl), point(b.in_ctrl), point(b.anchor)).bounding_box());
        }
    }
    bounds.filter(|b| [b.x0, b.y0, b.x1, b.y1].iter().all(|v| v.is_finite()))
}

/// The outline a Path Selection drag snaps to View › Snap To targets (#19817): the whole saved
/// path, or a writable live box shape (rectangle, ellipse, polygon, triangle) moved alone. The
/// Work Path, selected components of a path, several selected layers, a vector mask, a line, a
/// shape that is no longer a live box (rotated, skewed, drawn with the Pen) and one with Align
/// Edges are not measured and move unsnapped, as before. With its bounds come the path and the
/// shape layer it belongs to: a shape's snap draws smart guides, a saved path snaps with none (#19818).
fn snapped_outline(app: &PhotocraftApp) -> Option<(craft::behavior::kurbo::Rect, &Path, Option<photocraft_doc::LayerId>)> {
    if crate::path_components::moved_selected(app, [0.0; 2]).is_some() {
        return None;
    }
    let st = app.session.active()?;
    let (target, path) = target_path_ref(app)?;
    match target {
        PathRef::Saved(_) => {}
        PathRef::Layer(id) => {
            if targeted_vector_mask_id(app) == Some(id) || st.selected_layers().len() > 1 || !crate::direct_select::writable(app, &target) {
                return None;
            }
            let LayerContent::Shape(shape) = &st.doc.layer(photocraft_doc::LayerId(id))?.content else { return None };
            let live_box = matches!(
                shape.live,
                Some(
                    photocraft_doc::LiveShape::Rect { .. }
                        | photocraft_doc::LiveShape::Ellipse { .. }
                        | photocraft_doc::LiveShape::Polygon { .. }
                        | photocraft_doc::LiveShape::Triangle { .. }
                )
            );
            if !live_box || shape.use_aligned_rendering {
                return None;
            }
        }
        PathRef::Work | PathRef::Pen | PathRef::TypePath(_) => return None,
    }
    let shape = match target {
        PathRef::Layer(id) => Some(photocraft_doc::LayerId(id)),
        _ => None,
    };
    Some((outline_bounds(path)?, path, shape))
}

/// How far View › Snap To pulls `moved`, the bounds of `path` after the pointer's `travel`, with the modifiers held
/// now (Control suspends it) and the canvas's pull distance, as `ToolContext::snap_rect` pulls a layer move; the
/// `shape` it belongs to is no target. For a shape with View › Show › Smart Guides on, the snap's smart guides go to
/// the host, each ending where the moved outline meets its line ([`meeting_line`]); a saved path snaps with none
/// (#19818).
fn outline_snap(
    app: &PhotocraftApp,
    cx: &mut craft::ui::canvas::ToolContext<'_>,
    path: &Path,
    moved: craft::behavior::kurbo::Rect,
    travel: craft::behavior::kurbo::Vec2,
    shape: Option<photocraft_doc::LayerId>,
) -> craft::behavior::kurbo::Vec2 {
    use craft::behavior::geometry::{SNAP_PX, SnapKinds};
    use craft::behavior::kurbo::Vec2;
    let (Some(idx), Some(reach)) = (app.session.active_index(), cx.space().map(|space| space.view.doc_len(SNAP_PX as f32))) else { return Vec2::ZERO };
    let options = crate::canvas::snap_ui::options(app, app.session.documents().get(idx).map(|st| st.doc.id));
    if !options.on || craft::ui::canvas::snap_suspended(cx.mods, craft::keymap::Platform::current(), options.suspend, false) {
        return Vec2::ZERO;
    }
    let targets = crate::canvas::snap_ui::canvas_targets(app, idx, shape);
    let (pull, lines) = targets.snap_rect_of(moved, reach, SnapKinds::ALL);
    if shape.is_some() && options.smart_guides {
        // Whole pixels, as `snapped_offset` moves the outline the preview shows and the release commits.
        let at = path.transform(&Affine::translate((travel.x + pull.x).round(), (travel.y + pull.y).round()));
        cx.add_snapped(lines.into_iter().map(|line| meeting_line(&targets, &at, line)));
    }
    pull
}

/// `line`, a smart guide of the snap of the moved outline `path`, reaching from the far end of its target to where
/// `path` meets the line, as in the reference application: an ellipse's edge line ends at its anchor on that edge,
/// not at the corner of its bounds. A line over the whole canvas (guides, the canvas centre and edges) stays.
fn meeting_line(
    targets: &craft::behavior::geometry::SnapTargets,
    path: &Path,
    line: craft::behavior::geometry::SnapLine,
) -> craft::behavior::geometry::SnapLine {
    use craft::behavior::geometry::SnapKinds;
    let Some(touch) = line.span.and(meets(path, line.along, line.position)) else { return line };
    // The target the snap drew the line for: the first of its kind on that line, as `snap_rect_of` takes it.
    let Some((lo, hi)) = targets.nearest_within(line.along, line.position, Some(touch), 1e-9, SnapKinds::only(line.kind)).and_then(|t| t.span) else {
        return line;
    };
    let mut ended = line;
    ended.span = Some((lo.min(touch.0), hi.max(touch.1)));
    ended
}

/// Where the outline of `path` meets the line at `position` that runs `along` an axis, as the extent along that line:
/// its anchors, curve extremes and crossings on the line. `None` when it does not reach the line.
fn meets(path: &Path, along: craft::behavior::Axis, position: f64) -> Option<(f64, f64)> {
    use craft::behavior::Axis;
    use craft::behavior::geometry::{across_axis, coordinate_across};
    use craft::behavior::kurbo::{CubicBez, Line, ParamCurve, ParamCurveExtrema, PathSeg};
    // Snapped offsets are whole pixels; this only absorbs the rounding of a curve's extreme.
    const ON_LINE: f64 = 1e-3;
    let point = |p: photocraft_geom::Point| EditPoint::new(p.x, p.y);
    let across = |p: EditPoint| coordinate_across(along, p);
    let on = |p: EditPoint| coordinate_across(across_axis(along), p);
    let b = outline_bounds(path)?;
    let probe =
        if along == Axis::X { Line::new((b.x0 - 1.0, position), (b.x1 + 1.0, position)) } else { Line::new((position, b.y0 - 1.0), (position, b.y1 + 1.0)) };
    let mut extent: Option<(f64, f64)> = None;
    let mut add = |p: EditPoint| {
        if (across(p) - position).abs() <= ON_LINE {
            let v = on(p);
            extent = Some(extent.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v))));
        }
    };
    for sub in &path.subpaths {
        let n = sub.knots.len();
        for knot in &sub.knots {
            add(point(knot.anchor));
        }
        let segments = if sub.closed { n } else { n.saturating_sub(1) };
        for i in 0..segments {
            let (a, c) = (&sub.knots[i], &sub.knots[(i + 1) % n]);
            let curve = CubicBez::new(point(a.anchor), point(a.out_ctrl), point(c.in_ctrl), point(c.anchor));
            for t in curve.extrema() {
                add(curve.eval(t));
            }
            for hit in PathSeg::Cubic(curve).intersect_line(probe) {
                add(probe.eval(hit.line_t));
            }
        }
    }
    extent
}

/// The layer whose path a Path Selection drag in progress moves: it is no snap target of that drag
/// (`snap_ui::moving_set`).
pub(crate) fn path_selection_moving_layer(app: &PhotocraftApp) -> Option<photocraft_doc::LayerId> {
    let d = app.canvas_tools.vector.path_selection.drag()?;
    if !d.owner.as_ref().is_some_and(|owner| owner.valid(app)) {
        return None;
    }
    match target_path_ref(app)? {
        (PathRef::Layer(id), _) => Some(photocraft_doc::LayerId(id)),
        _ => None,
    }
}

pub(super) fn path_selection_readout(units: &Units, [dx, dy]: [f64; 2]) -> Vec<(Label, String)> {
    let x_arrow = if dx < 0.0 { "←" } else { "→" };
    let y_arrow = if dy < 0.0 { "↑" } else { "↓" };
    let pixels = |offset: f64| units.text(UnitKind::Pixels, offset.abs(), 1..=1);
    vec![(Label::from(x_arrow), pixels(dx)), (Label::from(y_arrow), pixels(dy))]
}

/// What Path Selection reports to its host: the pass's press and release, drained by the Vector
/// family's `drain`, which does the press work and the release command with the app.
#[derive(Clone, Debug)]
pub(crate) enum PathSelectionEvent {
    /// A press at the document point, with Shift held.
    Press { at: [f64; 2], shift: bool },
    /// The release: the drag from `start` to `end`, pulled `snap` further by View › Snap To, with the
    /// press-time owner `drain` set (none when no owner was set).
    /// `shift` is Shift as held at the press: an empty click then keeps the selected layers.
    Release { start: [f64; 2], end: [f64; 2], snap: [f64; 2], shift: bool, owner: Option<super::VectorOwner> },
}

/// A Path Selection drag in progress.
#[derive(Clone, Debug)]
pub(crate) struct PathSelectionDrag {
    /// The press, in document points.
    pub start: [f64; 2],
    /// The pointer's last document point.
    pub last: [f64; 2],
    /// The modifiers held at the press; the cursor keeps them for the drag.
    pub mods: craft::keymap::Mods,
    /// What the press targeted; a drag whose owner is no longer valid shows and commits nothing.
    pub owner: Option<super::VectorOwner>,
    /// How far View › Snap To pulls the path at `last`, added to the pointer's travel (#19817).
    pub snap: [f64; 2],
}

/// The state of the Path Selection tool (A), kept across passes: the drag in progress and the
/// events the pass reports. [`PathSelectionPass`] runs it.
#[derive(Default)]
pub(crate) struct PathSelectionTool {
    drag: Option<PathSelectionDrag>,
    events: Vec<PathSelectionEvent>,
}

impl PathSelectionTool {
    /// The drag in progress.
    pub(super) fn drag(&self) -> Option<&PathSelectionDrag> {
        self.drag.as_ref()
    }

    /// Records what the press targeted. The Vector family's `drain` calls it after a `Press` event,
    /// as capturing the owner needs the app.
    // PLAN: tools-w33's `drain` calls `owned_by(VectorOwner::capture(app))` after the Press work
    pub(crate) fn owned_by(&mut self, owner: super::VectorOwner) {
        if let Some(d) = &mut self.drag {
            d.owner = Some(owner);
        }
    }

    /// The pass's events, in order.
    pub(crate) fn take_events(&mut self) -> Vec<PathSelectionEvent> {
        std::mem::take(&mut self.events)
    }
}

/// The Path Selection tool for one pass: a press selects, a drag moves the selected path or
/// components, a release commits through [`path_selection_finish`]. Its cursor reads the app
/// through the pass's scope.
pub(crate) struct PathSelectionPass<'a> {
    pub(crate) scope: &'a crate::canvas::tools::ToolScope<'a>,
    pub(crate) tool: &'a mut PathSelectionTool,
}

fn doc_point(pointer: &craft::ui::canvas::ToolPointer, cx: &craft::ui::canvas::ToolContext<'_>) -> Option<[f64; 2]> {
    let p = cx.space()?.view.to_doc(pointer.pos);
    Some([p.x, p.y])
}

impl PathSelectionPass<'_> {
    /// How far View › Snap To pulls the drag's outline ([`snapped_outline`]) with the pointer at `end`
    /// ([`outline_snap`], which also hands the host its smart guides). Nothing for a click, an outline that does not
    /// snap or a drag whose owner changed.
    fn snap_at(&self, drag: &PathSelectionDrag, end: [f64; 2], cx: &mut craft::ui::canvas::ToolContext<'_>) -> [f64; 2] {
        if path_selection_offset(drag.start, end).is_none() {
            return [0.0; 2];
        }
        let travel = craft::behavior::kurbo::Vec2::new(end[0] - drag.start[0], end[1] - drag.start[1]);
        let pull = self.scope.with_app(|app| {
            if !drag.owner.as_ref().is_some_and(|owner| owner.valid(app)) {
                return craft::behavior::kurbo::Vec2::ZERO;
            }
            let Some((outline, path, shape)) = snapped_outline(app) else { return craft::behavior::kurbo::Vec2::ZERO };
            outline_snap(app, cx, path, outline + travel, travel, shape)
        });
        if pull.x.is_finite() && pull.y.is_finite() { [pull.x, pull.y] } else { [0.0; 2] }
    }

    fn show_drag_readout(&self, drag: &PathSelectionDrag, cx: &mut craft::ui::canvas::ToolContext<'_>) {
        let Some(offset) = snapped_offset(drag.start, drag.last, drag.snap).filter(|o| o.iter().all(|v| v.is_finite())) else { return };
        let can_move = self.scope.with_app(|app| {
            if !drag.owner.as_ref().is_some_and(|owner| owner.valid(app)) {
                return false;
            }
            let target = target_path_ref(app).map(|(target, _)| target).or_else(|| {
                let st = app.session.active()?;
                let tol = crate::path_components::press_tolerance(app);
                pick_shape_at(&st.doc, drag.start, tol).map(|layer| PathRef::Layer(layer.0))
            });
            target.is_some_and(|target| crate::direct_select::writable(app, &target))
        });
        if can_move {
            cx.readout(path_selection_readout(&cx.units(), offset));
        }
    }
}

impl craft::ui::canvas::CanvasTool for PathSelectionPass<'_> {
    fn each_pass(&mut self, cx: &mut craft::ui::canvas::ToolContext<'_>) {
        if cx.gesture_id().is_some()
            && let Some(owner) = self.tool.drag.as_ref().and_then(|drag| drag.owner.as_ref())
            && !self.scope.with_app(|app| owner.valid(app))
        {
            // A stationary gesture can keep its last readout in the host. Clear its rows if its owner changed.
            cx.readout(Vec::new());
        }
    }

    fn press(&mut self, pointer: &craft::ui::canvas::ToolPointer, cx: &mut craft::ui::canvas::ToolContext<'_>) -> craft::ui::canvas::ToolAction {
        let Some(at) = doc_point(pointer, cx) else { return craft::ui::canvas::ToolAction::Ignored };
        self.tool.drag = Some(PathSelectionDrag { start: at, last: at, mods: pointer.mods, owner: None, snap: [0.0; 2] });
        self.tool.events.push(PathSelectionEvent::Press { at, shift: pointer.mods.shift });
        craft::ui::canvas::ToolAction::Claimed
    }

    fn drag(&mut self, pointer: &craft::ui::canvas::ToolPointer, cx: &mut craft::ui::canvas::ToolContext<'_>) {
        if let (Some(d), Some(at)) = (&mut self.tool.drag, doc_point(pointer, cx)) {
            d.last = at;
        }
        if let Some(d) = &self.tool.drag {
            let snap = self.snap_at(d, d.last, cx);
            if let Some(d) = &mut self.tool.drag {
                d.snap = snap;
            }
        }
        if let Some(d) = &self.tool.drag {
            self.show_drag_readout(d, cx);
        }
    }

    fn release(&mut self, pointer: &craft::ui::canvas::ToolPointer, cx: &mut craft::ui::canvas::ToolContext<'_>) {
        let Some(d) = self.tool.drag.take() else { return };
        let end = doc_point(pointer, cx).unwrap_or(d.last);
        let snap = self.snap_at(&d, end, cx);
        self.tool.events.push(PathSelectionEvent::Release { start: d.start, end, snap, shift: d.mods.shift, owner: d.owner });
    }

    fn cancel(&mut self, _reason: craft::behavior::CancelReason, _cx: &mut craft::ui::canvas::ToolContext<'_>) {
        self.tool.drag = None;
    }

    /// #13287: with components of the saved path targeted in the Paths panel selected, a bare Enter deselects the
    /// components and also untargets the path (its row and outline go), with no History step. With no component of
    /// that path selected, or a modifier held, Enter passes on. Esc is the window's idle Esc (`shortcuts::escape_keys`),
    /// after its pixel deselect.
    fn key(&mut self, key: &craft::ui::canvas::ToolKey, cx: &mut craft::ui::canvas::ToolContext<'_>) -> bool {
        if !matches!(key, craft::ui::canvas::ToolKey::Submit) || cx.mods != craft::keymap::Mods::NONE || self.tool.drag.is_some() {
            return false;
        }
        self.scope.with_app(|app| {
            if !saved_path_components_selected(app) {
                return false;
            }
            crate::path_components::deselect_components(app);
            if let Some(name) = app.ui.selected_path.clone() {
                deselect_loaded_path(app, &name);
            }
            true
        })
    }

    fn command_form(&self) -> craft::ui::canvas::ToolPath {
        craft::ui::canvas::ToolPath::Command("the Paths panel and Edit › Transform Path")
    }

    // The moved path shows through the overlay (`show_paths`), so the tool paints nothing.
    fn paint(&self, _draw: &craft::ui::primitives::Draw<'_>, _cx: &craft::ui::canvas::ToolContext<'_>) {}

    /// `cursor_policy::path_selection_cursor`, with the press's modifiers and point while a drag runs.
    fn cursor(&self, cx: &craft::ui::canvas::ToolContext<'_>) -> craft::behavior::Cursor {
        let (mods, at) = match &self.tool.drag {
            Some(d) => (d.mods, Some(d.start)),
            None => (cx.mods, cx.pointer.as_ref().and_then(|p| doc_point(p, cx))),
        };
        self.scope.with_app(|app| crate::canvas::cursor_policy::path_selection_cursor(app, mods, at, cx.precise()))
    }
}

/// The path a Path Selection drag in progress shows moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovedPath {
    Work,
    /// The saved path selected in the Paths panel.
    Saved,
    /// The path of the shape layer being dragged.
    Shape(u64),
}

/// The outline of a Path Selection drag, moved to the offset used by [`path_selection_finish`].
/// The preview never edits the document. A vector mask keeps its ordinary outline during a drag.
pub(crate) fn path_selection_preview(app: &PhotocraftApp, doc: &Document) -> Option<(MovedPath, Path)> {
    let d = app.canvas_tools.vector.path_selection.drag().filter(|d| d.owner.as_ref().is_some_and(|o| o.valid(app)))?;
    if app.session.active().is_none_or(|st| st.doc.id != doc.id) {
        return None;
    }
    let [dx, dy] = snapped_offset(d.start, d.last, d.snap).filter(|o| o.iter().all(|v| v.is_finite()))?;
    if let Some((r, path)) = crate::path_components::moved_selected(app, [dx, dy]) {
        return Some((preview_kind(app, doc, r, &path)?, path));
    }
    let (target, path) = target_path(app)?;
    let moved = preview_kind(app, doc, target, &path)?;
    Some((moved, path.transform(&Affine::translate(dx, dy))))
}

fn preview_kind(app: &PhotocraftApp, doc: &Document, target: PathRef, path: &Path) -> Option<MovedPath> {
    match target {
        PathRef::Work => Some(MovedPath::Work),
        PathRef::Saved(_) => Some(MovedPath::Saved),
        PathRef::Layer(id) => {
            let layer = doc.layer(photocraft_doc::LayerId(id))?;
            if !matches!(&layer.content, LayerContent::Shape(_)) || !crate::direct_select::writable(app, &target) {
                return None;
            }
            let selection = &app.ui.direct_selection;
            if selection.target == Some(target) && path.subpaths.len() > 1 {
                let components = path.components();
                let mut selected = components.iter().filter(|component| selection.anchors.iter().any(|[subpath, _]| component.contains(subpath)));
                if selected.nth(1).is_some() {
                    return None;
                }
            }
            Some(MovedPath::Shape(id))
        }
        PathRef::Pen | PathRef::TypePath(_) => None,
    }
}

/// Selects the layer a Path Selection click picked. With Select: Active Layers a pick of one of several selected layers
/// makes it the active layer and keeps the others selected, so their shapes stay pickable (#13272); otherwise it
/// becomes the only selected layer.
fn select_picked_layer(app: &mut PhotocraftApp, id: photocraft_doc::LayerId) {
    let keep = !app.ui.tool_options.path_select_all_layers
        && app.session.active().is_some_and(|st| st.selected_layers().len() > 1 && st.selected_layers().contains(&id));
    let _ = app.run("layer.select", if keep { json!({"layer": id.0, "mode": "add"}) } else { json!({"layer": id.0}) });
}

pub fn path_selection_finish(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2]) {
    path_selection_finish_snapped(app, start, end, [0.0; 2], false);
}

/// [`path_selection_finish`] for a drag View › Snap To pulled `snap` further than the pointer went (#19817), and for a
/// press with Shift held (`shift`), whose empty click keeps the selected layers.
pub(super) fn path_selection_finish_snapped(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2], snap: [f64; 2], shift: bool) {
    let tol = 6.0 / f64::from(app.point_zoom().max(0.01));
    let Some([dx, dy]) = snapped_offset(start, end, snap) else {
        match path_selection_pick(app, start, tol) {
            Some(id) => select_picked_layer(app, id),
            // With Select: All Layers a click on empty canvas, off every shape and path component, also deselects
            // every layer; with Active Layers, or with Shift held, it keeps them (#13272).
            None if app.ui.tool_options.path_select_all_layers
                && !shift
                && !crate::path_components::over_component(app, start)
                && app.session.active().is_some_and(|st| !st.selected_layers().is_empty()) =>
            {
                let _ = app.run("select.deselectLayers", json!({}));
            }
            None => {}
        }
        return;
    };
    if target_path(app).is_none()
        && let Some(id) = path_selection_pick(app, start, tol)
    {
        select_picked_layer(app, id);
    }
    // A snap that pulls the path back to where it started moves nothing, so it leaves no History step.
    if snap != [0.0; 2] && dx == 0.0 && dy == 0.0 {
        return;
    }
    // Selected components move on their own (`path_components`); with none, the whole path.
    if let Some(r) = crate::path_components::move_selected(app, [dx, dy]) {
        if let Err(e) = r {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        return;
    }
    let Some((target, path)) = target_path(app) else { return };
    let moved_json = || photocraft_engine::vector_cmds::path_json(&path.transform(&Affine::translate(dx, dy)));
    let _ = match target {
        // The targeted vector mask's pixels move through its own command; a shape layer's through the shape's.
        PathRef::Layer(id) if targeted_vector_mask(app).is_some_and(|(mask, _)| mask == id) => {
            app.run("layer.vectorMask.edit", json!({"layer": id, "path": moved_json()}))
        }
        PathRef::Layer(id) => app.run("shape.edit", json!({"layer": id, "move": [dx, dy]})),
        PathRef::Work | PathRef::Saved(_) => {
            let mut params = target.params(app);
            params["path"] = moved_json();
            app.run("path.set", params)
        }
        PathRef::TypePath(_) | PathRef::Pen => return,
    };
}
