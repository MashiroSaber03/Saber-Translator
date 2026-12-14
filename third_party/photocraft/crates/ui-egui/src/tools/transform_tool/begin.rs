use craft::behavior::geometry::{BoxAllow, BoxState};
use craft::behavior::kurbo::Rect;
use craft::draw::ui::transform::{TransformEdit, TransformSession};
use craft::imaging::ui::transform_preview::{PreviewPixels, PreviewTextures};

use super::commit::{DEGENERATE_BOX, cancel, commit};
#[cfg(test)]
use super::draw::texture_quad;
use super::preview::{Above, AbovePlan, Prepared, finish_preview, open_preview, prepare_layer, prepare_lone, prepare_several, preview_image};
use super::{
    Arc, BezierMesh, CAS_ONLY_SCALES, Color32, DocId, Document, Follow, Homography, LOCKED, LayerContent, LayerId, MadeLayer, OpenPreview, OtherTexels,
    PhotocraftApp, Warp, WarpStyle, default_interpolation, json, settings, swap_mode_texels,
};
use crate::state::{FreeTransform, Placed, SessionWarp, placed_state};

/// The source frame `r` (`[x0, y0, x1, y1]`) as the session's frame.
fn frame_of(r: [f64; 4]) -> Rect {
    Rect::new(r[0], r[1], r[2], r[3])
}

/// What the content allows: editable type refuses distort and perspective, everything else allows all.
fn type_allow(typed: bool) -> BoxAllow {
    if typed { BoxAllow::new(true, true, false) } else { BoxAllow::default() }
}

/// The session over the source frame `rect`: the stored settings, the interpolation default and the nudge pause.
/// `warp_ok` is false where the content cannot warp (a lone mask or channel, several layers, a group, Content-Aware Scale).
fn open_session(app: &PhotocraftApp, rect: [f64; 4], allow: BoxAllow, warp_ok: bool) -> TransformSession<SessionWarp> {
    configured(app, TransformSession::new(frame_of(rect)), allow, warp_ok)
}

/// `session` with what [`open_session`] gives every session.
fn configured(app: &PhotocraftApp, session: TransformSession<SessionWarp>, allow: BoxAllow, warp_ok: bool) -> TransformSession<SessionWarp> {
    session.allow(allow.with_warp(warp_ok)).settings(&settings(app), default_interpolation(app)).nudge_pause(crate::nudge_bundle::pause(app))
}

/// A smart object's box over its own bounds: the source rect (the session's frame, in source
/// pixels) and what the box needs to map document points ([`Placed`]), when `layer` has one
/// (`smart_cmds::placed_box`). `b` is the document-space rect the preview texture covers.
fn placed_of(doc: &Document, layer: &photocraft_doc::Layer, b: photocraft_geom::Rect) -> Option<([f64; 4], [[f64; 2]; 4], Placed)> {
    let (source, quad) = photocraft_engine::smart_cmds::placed_box(doc, layer)?;
    let LayerContent::Smart(sm) = &layer.content else { return None };
    let inverse = photocraft_engine::smart_cmds::placement(sm).inverse()?;
    let frame = Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1));
    Some((source, quad, Placed { inverse, quad: placed_state(quad).quad, frame }))
}

/// The session over a smart object's own bounds, starting on the box its placement gives them.
fn placed_session(app: &PhotocraftApp, source: [f64; 4], quad: [[f64; 2]; 4], allow: BoxAllow) -> TransformSession<SessionWarp> {
    configured(app, TransformSession::with_state(frame_of(source), placed_state(quad)), allow, true)
}

/// The "Don't show again" preference of the smart-filter notice.
pub(crate) const SMART_FILTERS_PREF: &str = "edit.freeTransform.smartFilters";
/// The smart-filter notice over one smart object.
pub(crate) const SMART_FILTERS_ONE: &str = "This layer has smart filters. They are applied again to the result when you commit the transform.";
/// The smart-filter notice over several layers or a group, one or more of the layers it moves filtered.
pub(crate) const SMART_FILTERS_SEVERAL: &str =
    "Some of the layers you are transforming have smart filters. They are applied again to the result when you commit the transform.";

/// Tells, with OK and "Don't show again", that the smart filters of the smart objects the box over
/// `ids` moves are applied again on commit, when one of them has any (#17909). A group counts the
/// layers in it. The notice adds no History step. A box opened by a press that is still held (a drag on
/// the Move tool's transform controls, the Frame tool) gets it when the button is let go
/// ([`show_held_notice`]), so the modal does not open in the middle of the drag.
fn warn_smart_filters(app: &mut PhotocraftApp, ctx: &egui::Context, doc: &Document, ids: &[LayerId]) {
    if !photocraft_engine::transform_cmds::smart_filtered_among(doc, ids) {
        return;
    }
    let one = matches!(ids, [id] if doc.layer(*id).is_some_and(|l| !l.is_group()));
    let message = if one { SMART_FILTERS_ONE } else { SMART_FILTERS_SEVERAL };
    if ctx.input(|i| i.pointer.any_down()) {
        app.held_notice = Some(message);
    } else {
        let _ = crate::dialogs::alerts::info_once(app, tl!(message), SMART_FILTERS_PREF);
    }
}

/// Shows the smart-filter notice [`warn_smart_filters`] held back while the press that opened the box was down, once
/// no button is down, if the box is still open or still preparing; a box the drag already closed drops it.
pub(crate) fn show_held_notice(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if app.held_notice.is_none() || ctx.input(|i| i.pointer.any_down()) {
        return;
    }
    let Some(message) = app.held_notice.take() else { return };
    if app.ui.transform.is_some() || app.transform_preparing.is_some() {
        let _ = crate::dialogs::alerts::info_once(app, tl!(message), SMART_FILTERS_PREF);
    }
}

/// The Frame tool's entry: [`begin`] with the session marked to commit when the press that opened it is released.
pub fn begin_from_frame(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    begin(app, ctx)?;
    app.ui.frame_tool.auto_transform = true;
    Ok(())
}

/// Start Free Transform on the active layer (or its selected pixels), or on the targeted unlinked
/// layer mask, alpha channel or Quick Mask.
pub fn begin(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    begin_with(app, ctx, Entry::Command)
}

pub(crate) fn begin_from_controls(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    begin_with(app, ctx, Entry::Controls)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    Command,
    Controls,
}

fn begin_with(app: &mut PhotocraftApp, ctx: &egui::Context, entry: Entry) -> Result<(), String> {
    if app.transform_preparing.is_some() {
        return Err("Free Transform is still preparing the layer".into());
    }
    if let Some((params, path)) = crate::vector_ui::free_transform_path(app) {
        return begin_path(app, params, path);
    }
    if crate::canvas::multiple_color_target(app) {
        return Err("Move and transforms on several colour channels are not implemented yet".into());
    }
    if app.session.active().is_some_and(|st| photocraft_engine::float_cmds::floating(st).is_some()) {
        app.run("select.drop", json!({}))?;
    }
    let target = crate::canvas::paint_target(app);
    let st = app.session.active().ok_or("no document")?;
    let doc = st.doc.clone();
    let lone = photocraft_engine::transform_cmds::lone_target(&doc, st.active_layer, &json!({ "target": target })).map_err(|e| e.to_string())?.cloned();
    if let Some(surf) = lone {
        return begin_lone(app, ctx, doc, surf, target, entry);
    }
    let id = st.active_layer.ok_or("no active layer")?;
    // Several layers selected: one box moves them all, as in Photoshop (#6501).
    let targets = photocraft_engine::transform_cmds::selection_targets(st);
    // The selection takes its linked layers along, as `edit.transform` does: in Photoshop the box
    // over one linked layer frames and moves the whole link group (#11217), but not a linked
    // Background (`box_targets`). Unlinked, unchanged.
    let targets = photocraft_engine::transform_cmds::box_targets(&doc, &targets);
    if targets != [id] {
        return begin_several(app, ctx, doc, id, targets, entry);
    }
    let layer = doc.layer(id).ok_or("no layer")?;
    let frame_only =
        app.ui.tool == crate::state::Tool::Frame && layer.frame.is_some() && crate::frame_tool::target(app, layer) == crate::frame_tool::Target::Frame;
    if photocraft_engine::transform_cmds::locked_for_transform(&doc, id) {
        // Photoshop refuses before the box opens rather than when it is committed (#2585).
        crate::dialogs::alerts::alert(app, tl!(LOCKED));
        return Err(LOCKED.into());
    }
    if matches!(layer.content, LayerContent::Adjustment(_)) && layer.mask.is_none() {
        return Err("Adjustment layers have nothing to transform".into());
    }
    // With a selection the box is the selection's (#5297).
    let b = photocraft_engine::transform_cmds::transform_frame(&doc, layer);
    if b.is_empty() {
        return Err("Could not transform: the layer is empty".into());
    }
    if !frame_only {
        warn_smart_filters(app, ctx, &doc, &[id]);
    }
    crate::type_tool::commit(app);
    let rect = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    // A smart object's box frames its own bounds, so it reopens on the object as placed. Its
    // pixels move whole, so no selection lifts any.
    let placed = if frame_only { None } else { placed_of(&doc, layer, b) };
    let session = app.ui.alloc_id();
    let allow = type_allow(matches!(layer.content, LayerContent::Text(_)));
    let warp_ok = !frame_only && !matches!(layer.content, LayerContent::Group(_));
    let transform = FreeTransform {
        session: match &placed {
            Some((source, quad, _)) => placed_session(app, *source, *quad, allow),
            None => open_session(app, rect, allow, warp_ok),
        },
        id: session,
        layer: id.0,
        layers: Vec::new(),
        selection: false,
        target: frame_only.then(|| json!({"frame": id.0})),
        path: None,
        made: None,
        content_aware: None,
        placed: placed.map(|(_, _, p)| p),
        free_transform_warp: false,
    };
    let max_side = texture_limit(app, ctx);
    let source = doc.clone();
    // Keyboard entry keeps the large-layer job and its progress window. A handle already owns
    // a gesture, so it opens the session immediately and prepares the pixels independently.
    let plan = (entry == Entry::Command).then(|| AbovePlan::new(&doc, id));
    let big = plan.as_ref().is_some_and(|p| p.area().saturating_add(b.size().area()) >= PREPARE_IN_BACKGROUND_PX);
    let prepare = move |canceled: &dyn Fn() -> bool| {
        let plan = plan.unwrap_or_else(|| AbovePlan::new(&source, id));
        prepare_layer(&source, id, b, max_side, frame_only, plan, canceled)
    };
    if entry == Entry::Controls || !big || !app.background_jobs {
        return open_preview(app, ctx, entry, transform, doc, prepare);
    }
    let doc_id = doc.id;
    let selected = selected_now(app);
    let finish = move |app: &mut PhotocraftApp, prepared: Prepared| -> Result<(), String> {
        let Some(revision) = app.session.active().filter(|st| Arc::ptr_eq(&st.doc, &doc) && st.active_layer == Some(id)).map(|st| st.revision) else {
            return Err("Free Transform: the document changed while it was preparing".into());
        };
        if selected_now(app) != selected {
            return Err("Free Transform: the layer selection changed while it was preparing".into());
        }
        prepared.install(app, session, revision, selected);
        app.ui.transform = Some(transform);
        Ok(())
    };
    let out = std::sync::Arc::new(std::sync::Mutex::new(None));
    let slot = out.clone();
    let started = app
        .session
        .start_job(
            "edit.freeTransform",
            json!({}),
            tl!("Preparing Free Transform"),
            true,
            move |job| {
                job.progress(0.0, "Reading the layer");
                let prepared = prepare(&|| job.cancelled());
                job.check()?;
                let prepared = prepared.map_err(photocraft_engine::EngineError::Other)?;
                if let Ok(mut s) = slot.lock() {
                    *s = Some(prepared);
                }
                Ok(())
            },
            |_, ()| Ok(json!({})),
        )
        .map_err(|e| e.to_string())?;
    match started {
        photocraft_engine::jobs::Started::Job(job) => {
            app.transform_preparing = Some(super::Preparing { job, out, finish: Box::new(finish), layer: (doc_id, id), made: None });
            Ok(())
        }
        // Ran inline after all (a session without workers).
        photocraft_engine::jobs::Started::Done(_) => {
            let prepared = out.lock().ok().and_then(|mut o| o.take()).ok_or("Free Transform: nothing was prepared")?;
            finish(app, prepared)
        }
    }
}

/// A single video layer whose content the Edit transform command would put in the box.
pub(crate) fn video_layer_to_convert(app: &PhotocraftApp) -> Option<(DocId, u64, LayerId)> {
    if app.ui.transform.is_some() || app.transform_preparing.is_some() {
        return None;
    }
    let state = app.session.active()?;
    let layer = state.active_layer?;
    if state.doc.layer(layer)?.video.is_none()
        || photocraft_engine::transform_cmds::locked_for_transform(&state.doc, layer)
        || crate::canvas::paint_target(app).as_str() != Some("pixels")
        || crate::vector_ui::free_transform_path(app).is_some()
    {
        return None;
    }
    let targets = photocraft_engine::transform_cmds::selection_targets(state);
    (photocraft_engine::transform_cmds::box_targets(&state.doc, &targets) == [layer]).then_some((state.doc.id, state.revision, layer))
}

/// A layer box whose moving and covering pixels add up to this many prepares in the background
/// (16 MP: about a 4096 × 4096 layer, a few tenths of a second to read and composite).
const PREPARE_IN_BACKGROUND_PX: u64 = 16 << 20;

fn texture_limit(app: &PhotocraftApp, ctx: &egui::Context) -> usize {
    ctx.input(|i| i.max_texture_side).max(app.gpu.as_ref().map_or(1, |g| g.max_texture_side()))
}

/// The preparing job of a large layer's box ended: open the box, or drop it (canceled, failed).
/// `true` when the event was that job's.
pub(crate) fn on_prepared(app: &mut PhotocraftApp, e: &photocraft_engine::jobs::JobEvent) -> bool {
    if app.transform_preparing.as_ref().is_none_or(|p| p.job != e.id) {
        return false;
    }
    let Some(p) = app.transform_preparing.take() else { return true };
    let (made, (document, layer)) = (p.made, p.layer);
    let prepared = if matches!(e.outcome, photocraft_engine::jobs::JobOutcome::Done(_)) { p.out.lock().ok().and_then(|mut o| o.take()) } else { None };
    let opened = match prepared.map(|prepared| (p.finish)(app, prepared)) {
        Some(Ok(())) => true,
        Some(Err(err)) => {
            crate::notices::error(app, err);
            false
        }
        None => false,
    };
    // As `mark_made` would have done at once, had the box opened inline.
    if let Some(made) = made {
        if opened && let Some(t) = app.ui.transform.as_mut() {
            t.made = Some(made);
        } else {
            take_back_made(app, document, layer);
        }
    }
    true
}

/// Mark the box `begin` opened, or the one it is still preparing, as made for `made`.
fn mark_made(app: &mut PhotocraftApp, made: MadeLayer) {
    if let Some(t) = app.ui.transform.as_mut() {
        t.made = Some(made);
    } else if let Some(p) = app.transform_preparing.as_mut() {
        p.made = Some(made);
    }
}

/// Free Transform of the selected layers `ids` together (#6501): the box frames them all, and the
/// preview moves their composite, drawn over the layers they cover. `active` stays the session's
/// `layer`, so picking another layer still applies the box. The selected pixels of each pixel
/// layer move when there is a selection; type, shapes, smart objects and groups move whole.
fn begin_several(app: &mut PhotocraftApp, ctx: &egui::Context, doc: Arc<Document>, active: LayerId, ids: Vec<LayerId>, entry: Entry) -> Result<(), String> {
    use photocraft_engine::transform_cmds as tc;
    // The Background among them refuses the same way, rather than being left out (#11101).
    if tc::background_among(&doc, &ids).is_some() || ids.iter().any(|id| tc::locked_for_transform(&doc, *id)) {
        crate::dialogs::alerts::alert(app, tl!(LOCKED));
        return Err(LOCKED.into());
    }
    let b = tc::transform_frame_of(&doc, &ids);
    let top = *ids.last().ok_or("no layer")?;
    if b.is_empty() {
        return Err("Could not transform: the layers are empty".into());
    }
    warn_smart_filters(app, ctx, &doc, &ids);
    crate::type_tool::commit(app);
    let rect = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    let session = app.ui.alloc_id();
    let typed = ids.iter().any(|id| doc.layer(*id).is_some_and(|l| matches!(l.content, LayerContent::Text(_))));
    // One box over several layers doesn't warp (#6501).
    let transform = FreeTransform {
        session: open_session(app, rect, type_allow(typed), false),
        id: session,
        layer: active.0,
        layers: ids.iter().map(|id| id.0).collect(),
        selection: false,
        target: None,
        path: None,
        made: None,
        content_aware: None,
        placed: None,
        free_transform_warp: false,
    };
    let max_side = texture_limit(app, ctx);
    let source = doc.clone();
    open_preview(app, ctx, entry, transform, doc, move |canceled| prepare_several(&source, ids, top, b, session, max_side, canceled))
}

/// The moving texture's texel at document point `p` as the box opened (full resolution), and
/// where the texture's corners are drawn now: what a test of a box over several layers sees.
#[cfg(test)]
pub(crate) fn moving_texel(app: &PhotocraftApp, p: [i32; 2]) -> (Option<Color32>, [[f64; 2]; 4]) {
    let (Some(t), Some(pv)) = (&app.ui.transform, &app.transform_preview) else { return (None, [[0.0; 2]; 4]) };
    let a = t.rect_array();
    let r = pv.several.as_ref().map_or(photocraft_geom::Rect::new(a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32), |sv| sv.rect);
    let texel = pv.textures.level_image(0).and_then(|(image, _)| {
        let (x, y) = (usize::try_from(p[0] - r.x0).ok()?, usize::try_from(p[1] - r.y0).ok()?);
        (x < image.size[0] && y < image.size[1]).then(|| image.pixels[y * image.size[0] + x])
    });
    (texel, texture_quad(t, pv).map(|p| [p.x, p.y]))
}

/// The Layers panel's selection, sorted, as a layer's box records it when it opens (#11101).
pub(super) fn selected_now(app: &PhotocraftApp) -> Option<Vec<LayerId>> {
    let mut ids = app.session.active()?.selected_layers().to_vec();
    ids.sort_unstable();
    Some(ids)
}

/// The layers the box moves: every layer of a several-layer session (#6501), else its one layer.
pub(crate) fn moving_layers(t: &FreeTransform) -> Vec<LayerId> {
    if t.layers.is_empty() { vec![LayerId(t.layer)] } else { t.layers.iter().copied().map(LayerId).collect() }
}

/// Is any of the layers the box moves of this kind?
pub(super) fn moves_kind(app: &PhotocraftApp, t: &FreeTransform, kind: fn(&LayerContent) -> bool) -> bool {
    app.session.active().is_some_and(|st| moving_layers(t).iter().any(|id| st.doc.layer(*id).is_some_and(|l| kind(&l.content))))
}

/// Does the box move a group as one layer (not its mask, a path or a selection outline)?
pub(super) fn moves_group(app: &PhotocraftApp, t: &FreeTransform) -> bool {
    t.layers.is_empty() && !t.selection && t.target.is_none() && t.path.is_none() && moves_kind(app, t, |c| matches!(c, LayerContent::Group(_)))
}

/// Why Warp refuses with several layers selected.
pub const WARP_ONE_LAYER: &str = "Warp works on one layer at a time: select a single layer";

/// Why Warp refuses on a group (#16731).
pub const WARP_GROUP: &str = "Warp doesn't work on a group";

/// Why the open box can't warp: several layers (#6501) or a group (#16731).
fn warp_refusal(app: &PhotocraftApp) -> Option<&'static str> {
    let t = app.ui.transform.as_ref()?;
    if !t.layers.is_empty() { Some(WARP_ONE_LAYER) } else { moves_group(app, t).then_some(WARP_GROUP) }
}

/// Would [`begin`] box the active group as one layer? Asked before it runs: a large layer's box
/// opens only when its preparing job lands, too late for [`warp_refusal`].
fn opens_group_box(app: &PhotocraftApp) -> bool {
    if crate::vector_ui::free_transform_path(app).is_some() {
        return false;
    }
    let target = crate::canvas::paint_target(app);
    let Some(st) = app.session.active() else { return false };
    let Some(id) = st.active_layer else { return false };
    let targets = photocraft_engine::transform_cmds::box_targets(&st.doc, &photocraft_engine::transform_cmds::selection_targets(st));
    targets == [id]
        && photocraft_engine::transform_cmds::lone_target(&st.doc, Some(id), &json!({ "target": target })).is_ok_and(|t| t.is_none())
        && st.doc.layer(id).is_some_and(|l| matches!(l.content, LayerContent::Group(_)))
}

/// Free Transform on a copy (⌥⌘T, no menu item): duplicates the active layer (with a selection,
/// its selected pixels, as Layer via Copy) and transforms the copy (#352).
pub fn begin_copy(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    let selection = app.session.active().is_some_and(|d| d.doc.selection.is_some());
    // A linked layer without a selection: the reference application makes no copy and frames the
    // whole link group, as Free Transform does (measured, #11217). Unlinked layers get the copy,
    // and so does a targeted mask (a lone target).
    let target = crate::canvas::paint_target(app);
    let linked = !selection
        && app.session.active().is_some_and(|st| {
            let lone = photocraft_engine::transform_cmds::lone_target(&st.doc, st.active_layer, &json!({ "target": target }));
            let targets = photocraft_engine::transform_cmds::selection_targets(st);
            matches!(lone, Ok(None)) && photocraft_engine::transform_cmds::box_targets(&st.doc, &targets) != targets
        });
    if linked {
        return begin(app, ctx);
    }
    let params = if selection { json!({}) } else { json!({"inPlace": true}) };
    app.run(if selection { "layer.new.layerViaCopy" } else { "layer.duplicate" }, params)?;
    let made = app.session.active().and_then(|st| st.active_layer.map(|layer| (st.doc.id, layer)));
    if let Err(e) = begin(app, ctx) {
        if let Some((document, layer)) = made {
            take_back_made(app, document, layer);
        }
        return Err(e);
    }
    mark_made(app, MadeLayer::Copy);
    Ok(())
}

/// Free Transform on the layer a file dropped on the canvas just placed, like the reference app's
/// Place: Esc takes the place back, ↩ makes the place and the transform one Place Embedded step.
/// With Preferences ▸ General ▸ Skip Transform when Placing on, the place stands as it is.
pub fn begin_placed(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    if app.session.prefs().general.skip_transform_when_placing {
        return Ok(());
    }
    begin(app, ctx)?;
    mark_made(app, MadeLayer::Place);
    Ok(())
}

/// Edit › Content-Aware Scale (#3096): a scale-only box over `region` of the active pixel layer
/// (the selection's bounds, else the layer's content), cleared under the box as the command
/// clears it. OK runs `edit.contentAwareScale` (cas_transform.rs) instead of `edit.transform`.
/// The box's right-click menu is the Free Transform list with every entry greyed
/// ([`cas_transform::context_menu`](crate::cas_transform::context_menu), #16733).
pub(crate) fn begin_content_aware(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    region: photocraft_geom::Rect,
    live: crate::cas_transform::Live,
) -> Result<(), String> {
    let st = app.session.active().ok_or("no document")?;
    let (doc, revision) = (st.doc.clone(), st.revision);
    let id = st.active_layer.ok_or("no active layer")?;
    let layer = doc.layer(id).ok_or("no layer")?;
    let surf = layer.surface().ok_or("Content-Aware Scale needs a pixel layer")?;
    if region.is_empty() {
        return Err("Could not scale: the layer is empty".into());
    }
    crate::type_tool::commit(app);
    let rect = [region.x0 as f64, region.y0 as f64, region.x1 as f64, region.y1 as f64];
    let session = app.ui.alloc_id();
    // The command vacates the area before writing the result, as Delete does: transparent, or on
    // the Background the background colour (a layer without transparency otherwise keeps it).
    let background = doc.is_background(id).then_some(app.session.tools.background);
    let mut pd = (*doc).clone();
    if let Some(s) = pd.layer_mut(id).and_then(|l| l.surface_mut()).filter(|s| background.is_some() || s.format().alpha) {
        let fmt = s.format();
        let mut fill = vec![0.0; fmt.channels()];
        if let Some([r, g, b, _]) = background {
            let mut enc = [0.0f32; 8];
            let n = photocraft_raster::from_rgba_into(&fmt, [r, g, b, 1.0], &mut enc);
            if let (Some(dst), Some(src)) = (fill.get_mut(..n), enc.get(..n)) {
                dst.copy_from_slice(src);
            }
        }
        s.fill_rect(region, &fill);
        s.prune();
    }
    let max_side = ctx.input(|i| i.max_texture_side).max(app.gpu.as_ref().map_or(1, |g| g.max_texture_side()));
    let above = Above::new(&doc, id, max_side);
    above.hide_in(&mut pd.layers);
    let textures = PreviewTextures::new(&mut app.texture_serials, format!("transform-{session}"), super::preview::read_surface(surf, region, max_side));
    app.transform_preview = Some(OpenPreview {
        opacity: layer.opacity * layer.fill_opacity,
        above: Some(above),
        follow: Some(Follow { revision, hidden: Vec::new(), selected: None }),
        content_aware: Some(live),
        ..OpenPreview::new(session, Arc::new(pd), textures, app.ui.tool)
    });
    // Content-Aware Scale only scales: no rotating, skewing, distorting or warping.
    app.ui.transform = Some(FreeTransform {
        session: open_session(app, rect, BoxAllow::new(false, false, false), false),
        id: session,
        layer: id.0,
        layers: Vec::new(),
        selection: false,
        target: None,
        path: None,
        made: None,
        content_aware: Some(Default::default()),
        placed: None,
        free_transform_warp: false,
    });
    Ok(())
}

/// Undoes the layer a cancelled or failed session made (⌥⌘T's copy, a placed file), leaving
/// nothing to redo.
pub(super) fn take_back_made(app: &mut PhotocraftApp, document: DocId, layer: LayerId) {
    // Tabs can move or close while transforming. Only undo the creation in its own document,
    // and only while it is still the latest step (it may already have been undone).
    let Some(index) = app.session.documents().iter().position(|st| {
        st.doc.id == document
            && st.doc.layer(layer).is_some()
            && st
                .history
                .recorded_before()
                .or_else(|| st.history.past_len().checked_sub(1).and_then(|i| st.history.state(i)))
                .is_some_and(|before| before.layer(layer).is_none())
    }) else {
        return;
    };
    let active = app.session.active_index();
    app.session.set_active(index);
    // Exactly, also in non-linear history (where an undo would land on a later state).
    app.session.rollback();
    if let Some(active) = active {
        app.session.set_active(active);
    }
    app.sync_views();
}

/// After the transform: the step that made the layer and the transform become one history step,
/// the transform's for a copy and Place Embedded for a placed file.
pub(super) fn fold_made(app: &mut PhotocraftApp, document: DocId, layer: LayerId, made: MadeLayer) {
    // A background commit lands in its own document, which need not be the active one by then.
    let Some(index) = app.session.documents().iter().position(|st| st.doc.id == document) else { return };
    let active = app.session.active_index();
    app.session.set_active(index);
    // Only when the step before the transform made the layer: a step taken while the box was
    // open (New Layer, which also ends the box, #5667) stays its own, as does the made layer's.
    if let Some(st) = app.session.active_mut()
        && st.history.past_len().checked_sub(2).and_then(|i| st.history.state(i)).is_some_and(|before| before.layer(layer).is_none())
    {
        st.history.purge_last();
        if made == MadeLayer::Place {
            st.history.set_current_label(photocraft_engine::file_cmds::PLACE_EMBEDDED);
        }
    }
    if let Some(active) = active {
        app.session.set_active(active);
    }
}

/// Free Transform of a targeted unlinked layer mask, alpha channel or Quick Mask by itself: the
/// box frames its content (or the selection) and previews the moving values in grey over the
/// document with them vacated.
fn begin_lone(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    doc: Arc<Document>,
    surf: photocraft_raster::Surface,
    target: serde_json::Value,
    entry: Entry,
) -> Result<(), String> {
    use photocraft_engine::transform_cmds as tc;
    let b = tc::target_frame(&doc, &surf);
    if b.is_empty() {
        return Err("Could not transform: nothing is selected".into());
    }
    if surf.format().alpha || surf.channels() != 1 {
        return Err("this channel can't be transformed".into());
    }
    crate::type_tool::commit(app);
    let layer = app.session.active().and_then(|st| st.active_layer).map_or(0, |l| l.0);
    let rect = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    let session = app.ui.alloc_id();
    // A lone mask or channel keeps the box: it does not warp.
    let transform = FreeTransform {
        session: open_session(app, rect, BoxAllow::default(), false),
        id: session,
        layer,
        layers: Vec::new(),
        selection: false,
        target: Some(target.clone()),
        path: None,
        made: None,
        content_aware: None,
        placed: None,
        free_transform_warp: false,
    };
    let max_side = texture_limit(app, ctx);
    let source = doc.clone();
    open_preview(app, ctx, entry, transform, doc, move |canceled| prepare_lone(&source, &surf, &target, LayerId(layer), b, max_side, canceled))
}

/// Edit › Free Transform Path: the box frames the path's anchors and handles and draws the
/// path through it; OK commits one `path.transform` step.
///
/// Free Transform Points (#13209): the params can name anchors, in which case the box frames those
/// anchors and OK transforms only them.
fn begin_path(app: &mut PhotocraftApp, params: serde_json::Value, path: photocraft_doc::vector::Path) -> Result<(), String> {
    let (x0, y0, x1, y1) =
        crate::vector_ui::free_transform_point_bounds(&params, &path).or_else(|| path.control_bounds()).ok_or("the path has no points to transform")?;
    // A straight horizontal or vertical path still gets a box to turn.
    let rect = [x0, y0, x1.max(x0 + 1.0), y1.max(y0 + 1.0)];
    open_path_box(app, params, path, rect, true)
}

/// Transform Symmetry (#17381): the Free Transform box over the painting symmetry, framing and
/// drawing [`box_path`](photocraft_engine::symmetry_cmds::box_path) (a straight symmetry's axes, or
/// a path symmetry's source path); OK commits one `paint.transformSymmetry` step. A straight
/// symmetry can't warp, so its box has no Warp.
pub fn begin_symmetry(app: &mut PhotocraftApp) -> Result<(), String> {
    let st = app.session.active().ok_or("no document")?;
    let straight = st.symmetry.as_ref().and_then(|s| s.preset()).is_some();
    let path = photocraft_engine::symmetry_cmds::box_path(&app.session).ok_or("no painting symmetry on the canvas to transform")?;
    let (x0, y0, x1, y1) = path.control_bounds().ok_or("no painting symmetry on the canvas to transform")?;
    // A straight axis gets a box one unit across, centred on it, so the box turns it about its own line.
    let widen = |lo: f64, hi: f64| if hi - lo < 1.0 { ((lo + hi) / 2.0 - 0.5, (lo + hi) / 2.0 + 0.5) } else { (lo, hi) };
    let ((x0, x1), (y0, y1)) = (widen(x0, x1), widen(y0, y1));
    open_path_box(app, json!({ "symmetry": true }), path, [x0, y0, x1, y1], !straight)
}

/// The Free Transform box over `rect` drawing `path` through it, for Free Transform Path (`params`
/// is `path.transform`'s target) or Transform Symmetry (`{"symmetry": true}`).
fn open_path_box(app: &mut PhotocraftApp, params: serde_json::Value, path: photocraft_doc::vector::Path, rect: [f64; 4], warp_ok: bool) -> Result<(), String> {
    let st = app.session.active().ok_or("no document")?;
    let doc = st.doc.clone();
    let layer = st.active_layer.or_else(|| doc.layers.first().map(|l| l.id)).ok_or("no layer")?;
    crate::type_tool::commit(app);
    let session = app.ui.alloc_id();
    let textures = PreviewTextures::new(
        &mut app.texture_serials,
        format!("transform-{session}"),
        PreviewPixels::new(egui::ColorImage::new([1, 1], vec![Color32::TRANSPARENT]), [1.0, 1.0]),
    );
    app.transform_preview = Some(OpenPreview {
        path: Some(path),
        path_points: crate::vector_ui::free_transform_point_anchors(&params),
        ..OpenPreview::new(session, doc, textures, app.ui.tool)
    });
    app.ui.transform = Some(FreeTransform {
        session: open_session(app, rect, BoxAllow::default(), warp_ok),
        id: session,
        layer: layer.0,
        layers: Vec::new(),
        selection: false,
        target: None,
        path: Some(params),
        made: None,
        content_aware: None,
        placed: None,
        free_transform_warp: false,
    });
    Ok(())
}

/// The affine map taking `rect`'s corners to `quad`'s; `None` when the box was distorted out of a
/// parallelogram (Distort, Perspective): the path then goes as a `quad`.
pub(super) fn rect_to_quad_affine(r: [f64; 4], q: [[f64; 2]; 4]) -> Option<photocraft_geom::Affine> {
    let (w, h) = (r[2] - r[0], r[3] - r[1]);
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let tol = 1e-3 * (1.0 + w.max(h));
    if (q[0][0] + q[2][0] - q[1][0] - q[3][0]).abs() > tol || (q[0][1] + q[2][1] - q[1][1] - q[3][1]).abs() > tol {
        return None;
    }
    let (a, b) = ((q[1][0] - q[0][0]) / w, (q[1][1] - q[0][1]) / w);
    let (c, d) = ((q[3][0] - q[0][0]) / h, (q[3][1] - q[0][1]) / h);
    let m = [a, b, c, d, q[0][0] - a * r[0] - c * r[1], q[0][1] - b * r[0] - d * r[1]];
    m.iter().all(|v| v.is_finite()).then_some(photocraft_geom::Affine { m })
}

/// Start Select › Transform Selection: the same box over the selection's bounds, previewing the
/// selection mask (the marching ants are hidden meanwhile); commits `select.transformSelection`.
pub fn begin_selection(app: &mut PhotocraftApp, _ctx: &egui::Context) -> Result<(), String> {
    let st = app.session.active().ok_or("no document")?;
    let doc = st.doc.clone();
    let sel = doc.selection.clone().ok_or("no selection")?;
    let b = sel.content_bounds();
    if b.is_empty() {
        return Err("no selection".into());
    }
    let layer = st.active_layer.or_else(|| doc.layers.first().map(|l| l.id)).ok_or("no layer")?;
    crate::type_tool::commit(app);
    let rect = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    let session = app.ui.alloc_id();
    let (w, h) = (b.width() as usize, b.height() as usize);
    let k = w.max(h).div_ceil(2048).max(1);
    let (tw, th) = (w.div_ceil(k), h.div_ceil(k));
    let mut px = vec![Color32::TRANSPARENT; tw * th];
    for ty in 0..th {
        for tx in 0..tw {
            let m = sel.sample_channel(b.x0 + (tx * k) as i32, b.y0 + (ty * k) as i32, 0).clamp(0.0, 1.0);
            px[ty * tw + tx] = Color32::from_rgba_unmultiplied(120, 170, 255, (m * 110.0) as u8);
        }
    }
    let uv = [w as f32 / (tw * k) as f32, h as f32 / (th * k) as f32];
    let textures = PreviewTextures::new(&mut app.texture_serials, format!("transform-{session}"), PreviewPixels::new(egui::ColorImage::new([tw, th], px), uv));
    let mut pd = (*doc).clone();
    pd.selection = None;
    app.transform_preview = Some(OpenPreview::new(session, Arc::new(pd), textures, app.ui.tool));
    app.ui.transform = Some(FreeTransform {
        session: open_session(app, rect, BoxAllow::default(), true),
        id: session,
        layer: layer.0,
        layers: Vec::new(),
        selection: true,
        target: None,
        path: None,
        made: None,
        content_aware: None,
        placed: None,
        free_transform_warp: false,
    });
    Ok(())
}

/// Reports `warp` to the open session: it enters the Warp phase as one undo step with the box. The session reads
/// `now` only for a box nudge, so the app's latest frame time is the one clock.
fn report_warp(app: &mut PhotocraftApp, warp: Warp, on_type: bool, stored: bool) {
    let now = app.nudge_bundle.now;
    if let Some(t) = app.ui.transform.as_mut() {
        let warp = SessionWarp::new(warp, on_type);
        t.session.apply(TransformEdit::Warp(if stored { warp.stored() } else { warp }), now);
    }
}

/// Start (or switch an active Free Transform into) Warp mode.
pub fn begin_warp(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    if app.ui.transform.as_ref().is_some_and(|t| t.content_aware.is_some()) {
        return Err(CAS_ONLY_SCALES.into());
    }
    if let Some(why) = warp_refusal(app) {
        return Err(why.into());
    }
    if app.ui.transform.is_none() {
        if opens_group_box(app) {
            return Err(WARP_GROUP.into());
        }
        begin(app, ctx)?;
        if let Some(why) = warp_refusal(app) {
            cancel(app);
            return Err(why.into());
        }
    }
    enter_warp(app, ctx);
    // Edit › Transform › Warp commits as "Warp", also when it switches an open box into Warp mode.
    if let Some(t) = app.ui.transform.as_mut() {
        t.free_transform_warp = false;
    }
    Ok(())
}

/// Switch to Warp mode: a smart object's existing warp (when the box is untouched), else a
/// custom mesh following the current box (so a transform made first carries over; a smart object's
/// box over its source gives the mesh what it did in document space). Editable type
/// gets its own Warp Text style instead ([`enter_type_warp`]). This answers
/// `TransformRequest::NeedWarp` of the session's `WarpRequested`.
pub fn enter_warp(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(t) = app.ui.transform.as_ref() else { return };
    // Warp moves layers and paths (#3027): a lone mask or channel keeps the box, and so do
    // several layers (#6501) and Content-Aware Scale; their content allows no warp.
    if !t.session.allows().warp || t.session.warp().is_some() {
        return;
    }
    let (layer, untouched) = (t.layer, t.untouched() && !t.selection && t.path.is_none());
    if warps_type(app) {
        return enter_type_warp(app, ctx);
    }
    let existing = app.session.active().and_then(|d| d.doc.layer(LayerId(layer)).and_then(photocraft_engine::warp_cmds::smart_warp_doc_space));
    if untouched && existing.is_some() {
        finish_preview(app, ctx, true);
    }
    // Back into Warp mode after leaving it: the texels it showed are kept.
    if untouched
        && let Some(w) = &existing
        && app.transform_preview.as_ref().is_some_and(|pv| pv.other_texels.is_some())
    {
        if let Some(pv) = app.transform_preview.as_mut() {
            swap_mode_texels(pv);
        }
        report_warp(app, w.clone(), false, true);
        return;
    }
    // The stored warp is edited only when the source can be previewed without it: the texels
    // the box opened with have the warp in them, and the mesh would warp them again.
    if untouched
        && let Some(w) = existing
        && preview_without_smart_warp(app, ctx, w.bounds)
    {
        report_warp(app, w, false, true);
        return;
    }
    let Some(t) = app.ui.transform.as_ref() else { return };
    // A smart object's box is over its source, Warp over document space: its mesh goes from the preview
    // texture's rect to where the box carried that rect, and the session takes the rect as its frame
    // (as for a stored warp), which Undo and leaving Warp give back.
    let (rect, quad, over_source) = match t.placed {
        None => (t.rect_array(), t.quad_array(), false),
        Some(p) => {
            let corners = BoxState::from_rect(p.frame).quad;
            // An untouched box is exactly those corners, not those through a map that only rounds to them.
            let moved = if t.untouched() { Some(corners) } else { t.doc_map().map(|m| corners.map(|c| m.apply(c))) };
            let Some(moved) = moved else {
                app.ui.status = DEGENERATE_BOX.into();
                app.ui.status_error = true;
                return;
            };
            ([p.frame.x0, p.frame.y0, p.frame.x1, p.frame.y1], moved.map(|c| [c.x, c.y]), true)
        }
    };
    let h = Homography::rect_to_quad(rect, quad).unwrap_or(Homography::IDENTITY);
    let mesh = BezierMesh::identity(rect, 1, 1).map_points(|p| {
        let (x, y) = h.apply(p[0], p[1]);
        [x, y]
    });
    report_warp(app, Warp::custom(mesh, rect), false, over_source);
    // The warp toggle of an untouched Free Transform box: the commit is a Free Transform step
    // (#17579). Edit › Transform › Warp clears it again ([`begin_warp`]).
    if let Some(t) = app.ui.transform.as_mut() {
        t.free_transform_warp = untouched;
    }
}

/// Whether the active layer is warped: a Warp box is open on it, or it is a smart object with a
/// stored warp, which Edit › Transform › Warp then opens for editing (its menu item is checked).
pub fn warps_active_layer(app: &PhotocraftApp) -> bool {
    if app.ui.transform.as_ref().is_some_and(|t| t.session.warp().is_some()) {
        return true;
    }
    let Some(st) = app.session.active() else { return false };
    st.active_layer
        .and_then(|id| st.doc.layer(id))
        .is_some_and(|l| matches!(&l.content, LayerContent::Smart(sm) if sm.warp.as_ref().is_some_and(|w| !w.is_identity())))
}

/// The preview texels for editing a smart object's stored warp: its source placed without the
/// warp, over the warp box `r`, so the box's mesh warps it once. The texels read when the box
/// opened are the layer's render, which already has the warp: warping that again drew the
/// picture well inside the grid (#9798). Those texels are kept as the other mode's
/// ([`OtherTexels`]), for leaving Warp mode. False when the source can't be re-rendered (a
/// missing linked file): the texels keep the warp, so the caller must not adopt it.
fn preview_without_smart_warp(app: &mut PhotocraftApp, ctx: &egui::Context, r: [f64; 4]) -> bool {
    let (Some(t), Some(st)) = (app.ui.transform.as_ref(), app.session.active()) else { return false };
    let (id, session) = (LayerId(t.layer), t.id);
    let doc = st.doc.clone();
    let Some(LayerContent::Smart(sm)) = doc.layer(id).map(|l| &l.content) else { return false };
    let mut flat = sm.clone();
    flat.warp = None;
    let Ok(Some(surface)) = photocraft_engine::smart_cmds::render(&doc, &flat) else { return false };
    flat.cache = Some(surface);
    let mut plain = (*doc).clone();
    if let Some(l) = plain.layer_mut(id) {
        l.content = LayerContent::Smart(flat);
    }
    let b = photocraft_geom::Rect::new(r[0].round() as i32, r[1].round() as i32, r[2].round() as i32, r[3].round() as i32);
    if b.is_empty() {
        return false;
    }
    let max_side = ctx.input(|i| i.max_texture_side).max(app.gpu.as_ref().map_or(1, |g| g.max_texture_side()));
    let Some(pv) = app.transform_preview.as_mut() else { return false };
    let (image, uv) = preview_image(&plain, id, None, b, max_side, pv.styled.is_some());
    let unwarped = PreviewTextures::new(&mut app.texture_serials, format!("transform-{session}-unwarped"), PreviewPixels::new(image, uv));
    pv.other_texels = Some(OtherTexels { texture: std::mem::replace(&mut pv.textures, unwarped) });
    true
}

/// The open transform moves an editable type layer as a whole (not a lone mask, channel, path or
/// the selection). Its Warp is Warp Text: only the styles, and the type stays editable (#3004).
pub fn warps_type(app: &PhotocraftApp) -> bool {
    let Some(t) = &app.ui.transform else { return false };
    if t.selection || t.target.is_some() || t.path.is_some() {
        return false;
    }
    app.session.active().and_then(|st| st.doc.layer(LayerId(t.layer))).is_some_and(|l| matches!(l.content, LayerContent::Text(_)))
}

/// Warp on editable type, as in Photoshop: no rasterizing, no mesh to drag, just the warp styles
/// of the options bar (Warp Text's). A box scaled or rotated first is applied first (that keeps
/// type editable). The preview shows the type without its current Warp Text, under that style.
fn enter_type_warp(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if app.ui.transform.as_ref().is_some_and(|t| !t.untouched()) {
        commit(app);
        if app.ui.transform.is_some() {
            return; // refused: the box stays as it was
        }
        if let Err(e) = begin(app, ctx) {
            app.ui.status = e;
            return;
        }
    } else {
        // An untouched box reuses its preview. An edited one applies and opens a new box.
        finish_preview(app, ctx, true);
    }
    let (Some(t), Some(st)) = (app.ui.transform.as_ref(), app.session.active()) else { return };
    let (id, session) = (LayerId(t.layer), t.id);
    let doc = st.doc.clone();
    let Some(LayerContent::Text(text)) = doc.layer(id).map(|l| &l.content) else { return };
    let current = text.warp.clone();
    let mut plain = (*doc).clone();
    if let Some(LayerContent::Text(tt)) = plain.layer_mut(id).map(|l| &mut l.content)
        && current.is_some()
    {
        tt.warp = None;
        photocraft_engine::type_cmds::refresh(&doc, tt);
    }
    let Some(b) = plain.layer(id).map(|l| photocraft_engine::transform_cmds::transform_bounds(&plain, l)).filter(|b| !b.is_empty()) else { return };
    let rect = [b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64];
    if current.is_some()
        && let Some(pv) = app.transform_preview.as_mut()
    {
        let max_side = ctx.input(|i| i.max_texture_side).max(app.gpu.as_ref().map_or(1, |g| g.max_texture_side()));
        // Read as the session's texels were: without the style when the box draws it itself.
        let (image, uv) = preview_image(&plain, id, None, b, max_side, pv.styled.is_some());
        pv.textures = PreviewTextures::new(&mut app.texture_serials, format!("transform-{session}"), PreviewPixels::new(image, uv));
    }
    // Unwarped type opens as Arc at Bend 0, H 0, V 0, as the reference does (#12499).
    let unwarped = Warp { style: WarpStyle::Arc, ..Warp::none(rect) };
    let warp = current.as_ref().and_then(|w| WarpStyle::parse(&w.style).filter(|s| s.is_preset()).map(|s| (w, s))).map_or(unwarped, |(w, style)| Warp {
        style,
        bend: f64::from(w.value),
        h_distort: f64::from(w.horizontal_distortion),
        v_distort: f64::from(w.vertical_distortion),
        vertical: !w.horizontal,
        ..Warp::none(rect)
    });
    // PLAN: the session's frame stays the box's; the warp's bounds carry the frame without the old Warp Text, and
    // the preview and the commit read `warp.bounds`.
    report_warp(app, warp, true, false);
}

/// Leave Warp mode (back to the box; warp edits are dropped, like Photoshop's mode toggle on an
/// untouched warp).
pub fn leave_warp(app: &mut PhotocraftApp) {
    let now = app.nudge_bundle.now;
    if let Some(t) = app.ui.transform.as_mut()
        && t.session.warp().is_some()
    {
        t.session.apply(TransformEdit::LeaveWarp, now);
        // A stored warp's edit showed the source without it: the box shows the render with it.
        if let Some(pv) = app.transform_preview.as_mut() {
            swap_mode_texels(pv);
        }
    }
    if let Some(pv) = app.transform_preview.as_mut() {
        pv.split = None;
    }
}

#[cfg(test)]
#[path = "warp_smart_style_tests.rs"]
mod warp_smart_style_tests;
