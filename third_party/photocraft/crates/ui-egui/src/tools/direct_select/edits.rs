//! From the overlay's reports to engine commands. `vector_ui::show_paths` shows the one
//! `BezierOverlay` of the path tools and hands its output here: each edit that ends (a `Commit`
//! or a `Set`) becomes at most one command, as does the Insert key, and a delete becomes one
//! `path.deleteAnchor` per anchor. Edits to the Pen path being drawn change the pen draft instead.
//!
//! A pass applies only its own output, so a second pass of a frame applies nothing twice.

use craft::behavior::EditEvent;
use craft::behavior::kurbo::{Point, Vec2};
use craft::behavior::{CanvasView, PointerButton};
use craft::draw::ui::pen::{BezierHit, BezierOutput, EditPath, HandleSide, KnotRef, PathEdit, PathSelection};
use craft::keymap::Mods;
use egui::Pos2;
use serde_json::{Value, json};

use super::{DirectSelection, Owner, PathRef, keep_after_command};
use crate::PhotocraftApp;
use crate::nudge_bundle::Seen;
use crate::state::Tool;

/// The pointer of one overlay pass in document pixels: where a primary press of the pass went
/// down on this canvas, and where the pass's release went up (the latest position without one).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PassPointer {
    pub(crate) press: Option<Point>,
    pub(crate) release: Option<Point>,
}

impl PassPointer {
    /// The pointer of `frame` on the canvas of `view`; a press elsewhere is none of this canvas's.
    pub(crate) fn of(frame: &craft::ui::runtime::pointer::PointerFrame, view: &CanvasView) -> Self {
        let press = frame.press.filter(|p| p.button == PointerButton::Primary && view.rect.contains(p.origin)).map(|p| view.to_doc(p.origin));
        Self { press, release: frame.pick_pos.map(|p| view.to_doc(p)) }
    }
}

/// Applies the reports of one overlay pass. `refs` are the refs of the `EditPath`s the pass showed
/// (`edit_paths`); a report names its path by key, and only a key of `refs` is applied.
pub(crate) fn apply(app: &mut PhotocraftApp, output: &BezierOutput, refs: &[PathRef], tool: Tool, mods: Mods, pointer: PassPointer) {
    if let Some(selection) = &output.select {
        select(app, selection);
    }
    if pointer.press.is_some() {
        app.ui.direct_selection.press_at = pointer.press;
    }
    let mut commit = false;
    let mut dragged = false;
    let mut named_mods = mods;
    for event in &output.edit.events {
        match event {
            EditEvent::Begin { .. } => {
                app.ui.direct_selection.editing = Owner::current(app);
                app.ui.direct_selection.editing_mods = mods;
                app.ui.direct_selection.editing_overlay = Some(output.edit.response.id);
            }
            // A gesture runs only on the document, revision and target it began on, with the modifiers it began with.
            EditEvent::Commit { .. } => {
                let began = app.ui.direct_selection.editing.take();
                commit = began.is_some() && began == Owner::current(app);
                dragged = true;
                named_mods = std::mem::take(&mut app.ui.direct_selection.editing_mods);
            }
            EditEvent::Cancel { .. } => app.ui.direct_selection.editing = None,
            EditEvent::Set { .. } => {
                commit = true;
                // An arrow-key nudge: the clock its run of nudges is measured by (`nudge`).
                app.nudge_bundle.now = output.edit.response.ctx.input(|i| i.time);
            }
            _ => {}
        }
    }
    if commit && let Some(change) = &output.change {
        let pointer_move = app.ui.direct_selection.press_at.zip(pointer.release).map(|(press, release)| release - press);
        change_path(app, change, refs, tool, named_mods, dragged, Release { shift: mods.shift, pointer_move });
    }
    if let Some(delete) = &output.delete
        && let Some(r) = known(delete.path, refs)
    {
        let anchors: Vec<[usize; 2]> = delete.anchors.iter().map(|k| [k.subpath, k.knot]).collect();
        delete_anchors(app, r, &anchors, delete.segments);
    }
    if let Some((key, knot, t)) = output.insert
        && let Some(r) = known(key, refs)
    {
        insert(app, r, knot, t);
    }
    if let Some((hit, at)) = &output.context {
        context(app, hit, *at, tool, mods);
    }
    // With ⌘ the press is Direct Selection's marquee, which hides nothing.
    if output.pressed_empty && tool == Tool::DeleteAnchorPoint && !mods.cmd {
        hide_anchors(app);
    }
    if output.pressed_empty && mods.cmd && app.ui.pen.is_some() {
        // A ⌘-press off the path being drawn ends it, which becomes editable, as in Photoshop; a
        // refused commit keeps the draft and says why.
        crate::vector_ui::pen_commit(app, false);
    }
}

/// A pass that shows no editing overlay: a gesture it began has nobody to end it.
pub(crate) fn not_shown(app: &mut PhotocraftApp) {
    app.ui.direct_selection.editing = None;
}

/// Deletes anchors `[subpath, knot]` of `path`, highest index first so the lower ones stay valid.
/// A live shape asks first (`live_shape_prompt`); the selection then keeps only the path.
pub(crate) fn delete_anchors(app: &mut PhotocraftApp, path: PathRef, anchors: &[[usize; 2]], segments: bool) {
    let mut order = anchors.to_vec();
    order.sort_unstable_by(|a, b| b.cmp(a));
    if order.is_empty() {
        return;
    }
    if path == PathRef::Pen {
        edit_draft(app, false, |draft| {
            let Some(sub) = draft.subpaths.get_mut(0) else { return false };
            order.iter().filter(|[s, _]| *s == 0).fold(false, |changed, [_, k]| sub.remove_knot(*k) || changed)
        });
        app.ui.direct_selection = DirectSelection { target: Some(path), ..Default::default() };
        return;
    }
    // PLAN: the prompt's confirm runs one `path.deleteAnchor`, so a live shape with several anchors selected loses only the first one asked about (dialogs-w21)
    let first = anchor_params(app, path, segments, &order[0]);
    if crate::dialogs::live_shape_prompt::ask(app, path, &first) {
        return;
    }
    let key = (order.len() > 1).then(|| format!("delete-anchor-{}", app.ui.alloc_id()));
    // A Delete Anchor click on a saved path selects the anchor that followed the deleted one and shows only its
    // subpath's anchors (#12769).
    let follower = (app.ui.tool == Tool::DeleteAnchorPoint && matches!(path, PathRef::Saved(_)) && order.len() == 1)
        .then(|| super::path_of(app, &path).map(|before| before.subpaths.len()))
        .flatten();
    let mut deleted = false;
    for anchor in &order {
        let mut params = anchor_params(app, path, segments, anchor);
        if let Some(key) = &key {
            params["coalesce"] = json!(key);
        }
        match app.run("path.deleteAnchor", params) {
            Ok(_) => deleted = true,
            Err(e) => {
                fail(app, e);
                break;
            }
        }
    }
    // The anchors shift: a selection on this path would point at the wrong ones.
    if deleted {
        let after = follower.and_then(|before| {
            let [subpath, knot] = order[0];
            let current = super::path_of(app, &path)?;
            let edit = crate::vector_ui::edit_path(&current, path.key());
            Some(PathSelection::after_delete(&edit, KnotRef::new(subpath, knot), before))
        });
        app.ui.direct_selection = match after {
            Some(selection) => DirectSelection {
                target: Some(path),
                anchors: selection.anchors.iter().map(|k| [k.subpath, k.knot]).collect(),
                shown: selection.shown,
                owner: Owner::current(app),
                ..Default::default()
            },
            None => DirectSelection { target: Some(path), ..Default::default() },
        };
    }
}

/// A Delete Anchor click on empty canvas hides the anchors of the selected saved path: its outline stays and it
/// stays targeted (#12769).
fn hide_anchors(app: &mut PhotocraftApp) {
    if let Some((index, _)) = crate::vector_ui::selected_saved_path_index(app) {
        let owner = Owner::current(app);
        app.ui.direct_selection = DirectSelection { target: Some(PathRef::Saved(index)), shown: Some(Vec::new()), owner, ..Default::default() };
    }
}

/// The path of `key` when this pass showed it.
fn known(key: u64, refs: &[PathRef]) -> Option<PathRef> {
    PathRef::from_key(key).filter(|r| refs.contains(r))
}

/// The overlay's selection replaces this one and its owner; a running gesture stays.
fn select(app: &mut PhotocraftApp, selection: &PathSelection) {
    let owner = Owner::current(app);
    let target = selection.path.and_then(PathRef::from_key);
    let anchors = ids(&selection.anchors);
    // Other anchors selected end a run of nudges (`nudge`), also when the first ones come back.
    if app.ui.direct_selection.target != target || app.ui.direct_selection.anchors != anchors {
        app.nudge_bundle.reset();
    }
    let ds = &mut app.ui.direct_selection;
    let editing = ds.editing.take();
    let editing_mods = ds.editing_mods;
    let editing_overlay = ds.editing_overlay;
    let press_at = ds.press_at;
    *ds = DirectSelection {
        target,
        anchors,
        segment: selection.segment.map(|k| [k.subpath, k.knot]),
        shown: selection.shown.clone(),
        owner,
        editing,
        editing_mods,
        editing_overlay,
        press_at,
        ..Default::default()
    };
}

fn side_name(side: HandleSide) -> &'static str {
    match side {
        HandleSide::In => "in",
        _ => "out",
    }
}

fn ids(anchors: &[KnotRef]) -> Vec<[usize; 2]> {
    anchors.iter().map(|k| [k.subpath, k.knot]).collect()
}

/// Did a drag move at all? A click moves nothing and commits nothing.
fn moved(x: f64, y: f64) -> bool {
    x != 0.0 || y != 0.0
}

/// The knot `knot` of `r` as the document has it: before the edit being committed.
fn doc_knot(app: &PhotocraftApp, r: PathRef, knot: KnotRef) -> Option<photocraft_doc::Knot> {
    super::path_of(app, &r).and_then(|path| path.subpaths.get(knot.subpath)?.knots.get(knot.knot).copied())
}

/// The ⇧ Convert Point lock (#12739): the point `p` of `knot` on `r` moved onto a 45° step about
/// the anchor; `step` is the rule of the gesture measured — a handle-END drag takes the nearest
/// band ([`crate::stroke_constraint::handle_step_nearest_band`], whose (+60,+25) gives
/// (+60,+60)), a drag from the ANCHOR the step keeping the x component
/// ([`crate::stroke_constraint::handle_step_keep_x`], whose (+60,+25) gives (+60,0)). `None` when
/// the helper declines the lock (the unmeasured vertical band, a zero or non-finite offset) and
/// when the path, subpath or anchor is gone.
fn shift_lock(app: &PhotocraftApp, r: PathRef, knot: KnotRef, p: Point, step: fn(f64, f64) -> Option<[f64; 2]>) -> Option<Point> {
    let anchor = doc_knot(app, r, knot)?.anchor;
    let [dx, dy] = step(p.x - anchor.x, p.y - anchor.y)?;
    Some(Point::new(anchor.x + dx, anchor.y + dy))
}

/// Where the Convert Point tool's ⇧ handle-end drag lands (#12739). The overlay has already
/// turned `turned` to its own nearest 45° (craft-libs: on a diagonal the SHORTER offset on both
/// axes), which loses the pointer's x component the measured rows keep, so the lock starts again
/// from the handle as the pointer itself moved it: the handle's start plus `pointer_move`. Without
/// that move, or where the measured rule declines, the overlay's turn stands.
fn convert_handle_lock(app: &PhotocraftApp, r: PathRef, knot: KnotRef, side: HandleSide, turned: Point, pointer_move: Option<Vec2>) -> Point {
    let raw = pointer_move.and_then(|by| {
        let k = doc_knot(app, r, knot)?;
        let from = if matches!(side, HandleSide::In) { k.in_ctrl } else { k.out_ctrl };
        Some(Point::new(from.x + by.x, from.y + by.y))
    });
    raw.and_then(|raw| shift_lock(app, r, knot, raw, crate::stroke_constraint::handle_step_nearest_band)).unwrap_or(turned)
}

/// How the pass that ends an edit left the pointer, for the Convert Point ⇧ lock (#12739).
#[derive(Clone, Copy)]
struct Release {
    /// ⇧ held at the gesture's end.
    shift: bool,
    /// The pointer's own move of the gesture, press to release, in document pixels, when both
    /// ends are known.
    pointer_move: Option<Vec2>,
}

/// Runs the command a finished edit stands for. `dragged` is whether a pointer gesture made it:
/// an arrow-key nudge (`Set`) keeps the command's own step name, or is Direct Selection's
/// "Nudge Path" (`nudge`), and takes no ⇧ handle lock. With ⇧ held at the gesture's end
/// (`release`) the Convert Point tool's drags take its handle lock (#12739); every other edit is
/// committed as it came.
fn change_path(app: &mut PhotocraftApp, change: &PathEdit, refs: &[PathRef], tool: Tool, mods: Mods, dragged: bool, release: Release) {
    let Some(r) = known(change.path(), refs) else { return };
    if r == PathRef::Pen {
        // A drag of an anchor of the path being drawn (⌘/Ctrl with a pen tool, or the Direct Selection tool): the
        // anchor moves with its handles and the Curvature Pen takes the draft as the gesture left it, instead of
        // solving the curve again under the move (#12757). An arrow-key nudge of the draft, which is no pointer
        // gesture, and every other edit of it keep today's solve.
        let dragged_move = dragged && matches!(change, PathEdit::MoveAnchors { .. });
        edit_draft(app, dragged_move, |path| change.apply(path));
        return;
    }
    // The Convert Point tool names its steps as the reference does; the Pen's ⌥ and Direct
    // Selection (Convert Point with ⌘ too) keep the commands' own names. The same flag gates
    // the ⇧ handle lock: only the tool's own gestures take it, the ⌥/⌘-modifier versions of
    // those gestures were not measured and stay as they are (#12739).
    let convert_tool = tool == Tool::ConvertPoint && !mods.cmd;
    // The lock is a rule of the pointer gesture, so it needs `dragged`: an arrow-key nudge of a
    // handle reaches here as a `Set` with ⇧ held, and ⇧ there only picks the larger step
    // (craft-libs `NUDGE_FAR`). Locking that would cancel the nudge and still record a step.
    let lock = convert_tool && release.shift && dragged;
    match change {
        PathEdit::MoveAnchors { anchors, by, .. } if moved(by.x, by.y) => {
            let mut params = json!({"anchors": ids(anchors), "move": [by.x, by.y]});
            if convert_tool {
                params["stepName"] = json!("Drag Path");
            } else if dragged && anchors.len() == 1 {
                // One anchor is "Drag Anchor Point" in History, two or more the command's
                // default "Drag Anchor Points", as in Photoshop (#13205).
                params["stepName"] = json!("Drag Anchor Point");
            } else if !dragged && tool == Tool::DirectSelection {
                nudge(app, r, tool, anchors, params);
                return;
            }
            command_ask(app, r, tool, "path.moveAnchors", params);
        }
        // Direct Selection's ⌥ drag on a segment: a copy of the subpath moves, the source stays (#13211).
        PathEdit::DuplicateSubpath { subpath, by, .. } if moved(by.x, by.y) => {
            let knots = super::path_of(app, &r).and_then(|path| path.subpaths.get(*subpath).map(|sub| sub.knots.len())).unwrap_or(0);
            let anchors: Vec<[usize; 2]> = (0..knots).map(|k| [*subpath, k]).collect();
            command_ask(app, r, tool, "path.moveAnchors", json!({"anchors": anchors, "move": [by.x, by.y], "duplicate": true, "stepName": "Drag Path"}));
        }
        PathEdit::MoveCurvature { anchors, by, .. } if moved(by.x, by.y) => {
            command(app, r, "path.moveAnchors", json!({"anchors": ids(anchors), "move": [by.x, by.y], "curvature": true}));
        }
        PathEdit::MoveHandle { knot, side, to, alone, .. } => {
            let to = if lock { convert_handle_lock(app, r, *knot, *side, *to, release.pointer_move) } else { *to };
            let mut params = json!({"subpath": knot.subpath, "knot": knot.knot, "handle": side_name(*side), "to": [to.x, to.y], "independent": alone});
            if convert_tool && *alone {
                params["stepName"] = json!("Corner Drag");
            }
            command_ask(app, r, tool, "path.moveHandle", params);
        }
        PathEdit::BendSegment { segment, t, by, .. } if moved(by.x, by.y) => {
            command_ask(app, r, tool, "path.bendSegment", json!({"subpath": segment.subpath, "knot": segment.knot, "t": t, "move": [by.x, by.y]}));
        }
        PathEdit::Convert { knot, out, .. } => {
            let mut params = json!({"subpath": knot.subpath, "knot": knot.knot});
            if let Some(out) = out {
                let out = if lock { shift_lock(app, r, *knot, *out, crate::stroke_constraint::handle_step_keep_x).unwrap_or(*out) } else { *out };
                params["out"] = json!([out.x, out.y]);
            }
            if convert_tool {
                params["stepName"] = json!("Change Anchor Point");
            }
            command(app, r, "path.convertPoint", params);
        }
        PathEdit::ToggleCurvature { knot, .. } => {
            command(app, r, "path.convertPoint", json!({"subpath": knot.subpath, "knot": knot.knot, "curvature": true}));
        }
        PathEdit::InsertCurvature { segment, t, by, .. } => {
            add_and_move(app, r, "curvature-add", *segment, t.clamp(0.01, 0.99), [by.x, by.y], true);
        }
        // A hit right at a segment's end is an anchor (anchors win the hit test), so `t` is inside.
        PathEdit::InsertAnchor { segment, t, by, .. } => add_and_move(app, r, "add-anchor", *segment, *t, [by.x, by.y], false),
        // Add Anchor Point's drag: the new smooth anchor with its handles pulled out, as the Pen does (#12707).
        PathEdit::PullAnchor { segment, t, out, in_ctrl, .. } => add_and_pull(app, r, *segment, *t, *out, *in_ctrl),
        _ => {}
    }
}

/// `path.addAnchor` on the segment leaving `segment`, then the out handle of the new anchor (`knot + 1`) at `out`
/// with the in handle opposite it (a smooth knot), or at `in_ctrl` once ⌥ broke the pair; one history step.
fn add_and_pull(
    app: &mut PhotocraftApp,
    r: PathRef,
    segment: KnotRef,
    t: f64,
    out: craft::behavior::kurbo::Point,
    in_ctrl: Option<craft::behavior::kurbo::Point>,
) {
    let key = format!("add-anchor-{}", app.ui.alloc_id());
    let add = json!({"subpath": segment.subpath, "knot": segment.knot, "t": t, "coalesce": key});
    if command(app, r, "path.addAnchor", add).is_none() {
        return;
    }
    let at = json!({"subpath": segment.subpath, "knot": segment.knot + 1});
    let mut convert = at.clone();
    convert["out"] = json!([out.x, out.y]);
    convert["coalesce"] = json!(key);
    if command(app, r, "path.convertPoint", convert).is_none() {
        return;
    }
    if let Some(to) = in_ctrl {
        let mut handle = at;
        handle["handle"] = json!("in");
        handle["to"] = json!([to.x, to.y]);
        handle["independent"] = json!(true);
        handle["coalesce"] = json!(key);
        command(app, r, "path.moveHandle", handle);
    }
}

/// `path.addAnchor` on the segment leaving `segment`, then the drag's move of the new anchor
/// (`knot + 1`); one history step when both run.
fn add_and_move(app: &mut PhotocraftApp, r: PathRef, prefix: &str, segment: KnotRef, t: f64, by: [f64; 2], curvature: bool) {
    let dragged = moved(by[0], by[1]);
    let key = dragged.then(|| format!("{prefix}-{}", app.ui.alloc_id()));
    let mut add = json!({"subpath": segment.subpath, "knot": segment.knot, "t": t});
    if let Some(key) = &key {
        add["coalesce"] = json!(key);
    }
    if command(app, r, "path.addAnchor", add).is_none() || !dragged {
        return;
    }
    let mut mv = json!({"anchors": [[segment.subpath, segment.knot + 1]], "move": by, "coalesce": key});
    if curvature {
        mv["curvature"] = json!(true);
    }
    command(app, r, "path.moveAnchors", mv);
}

/// The Insert key: an anchor in the middle of the segment leaving `knot`.
fn insert(app: &mut PhotocraftApp, r: PathRef, knot: KnotRef, t: f64) {
    if r == PathRef::Pen {
        edit_draft(app, false, |path| path.subpaths.get_mut(knot.subpath).and_then(|sub| sub.insert_at(knot.knot, t)).is_some());
        return;
    }
    command(app, r, "path.addAnchor", json!({"subpath": knot.subpath, "knot": knot.knot, "t": t}));
}

/// A secondary click on a path part opens the canvas tool menu with that part as its point entry.
fn context(app: &mut PhotocraftApp, hit: &BezierHit, at: Pos2, tool: Tool, mods: Mods) {
    let Some(r) = PathRef::from_key(hit.path()) else { return };
    let Some(doc) = crate::canvas::document_display::doc_point_at(app, at) else { return };
    crate::canvas_tool_menu::open_at(app, tool, mods, at, [doc.x, doc.y], Some((r, *hit)));
}

/// The `path.deleteAnchor` parameters for one anchor of `path`.
fn anchor_params(app: &PhotocraftApp, path: PathRef, segments: bool, &[s, k]: &[usize; 2]) -> Value {
    let mut params = json!({"subpath": s, "knot": k});
    if segments {
        params["segments"] = json!(true);
    }
    with_target(app, path, params)
}

fn with_target(app: &PhotocraftApp, r: PathRef, mut params: Value) -> Value {
    if let (Some(p), Some(t)) = (params.as_object_mut(), r.params(app).as_object()) {
        p.extend(t.clone());
    }
    params
}

fn fail(app: &mut PhotocraftApp, error: String) {
    app.ui.status = error;
    app.ui.status_error = true;
}

/// `command`, but a Direct Selection edit of a live shape asks first (#13216): while the live-shape
/// question waits, nothing runs; its Yes runs this command with these params
/// (`dialogs::live_shape_prompt`).
fn command_ask(app: &mut PhotocraftApp, r: PathRef, tool: Tool, id: &'static str, params: Value) -> Option<Value> {
    if tool == Tool::DirectSelection && crate::dialogs::live_shape_prompt::ask_edit(app, r, id, &params) {
        return None;
    }
    command(app, r, id, params)
}

/// Direct Selection's arrow-key nudge of `anchors` (#13204): a "Nudge Path" step, and a run of
/// nudges of the same anchors is that one step, as the Move tool's nudges are (`nudge_bundle`).
/// A pause, another anchor selection or any other edit in between starts a new step.
fn nudge(app: &mut PhotocraftApp, r: PathRef, tool: Tool, anchors: &[KnotRef], mut params: Value) {
    params["stepName"] = json!("Nudge Path");
    let (Some(pause), Some(st)) = (crate::nudge_bundle::pause(app), app.session.active()) else {
        app.nudge_bundle.reset();
        command_ask(app, r, tool, "path.moveAnchors", params);
        return;
    };
    let what = format!("anchors:{r:?}:{:?}", ids(anchors));
    let run = app.nudge_bundle.join(&what, Seen::of(st), pause);
    params["coalesce"] = json!(format!("nudge:{run}"));
    let done = command_ask(app, r, tool, "path.moveAnchors", params).is_some();
    match app.session.active().filter(|_| done) {
        Some(st) => app.nudge_bundle.record(run, &what, Seen::of(st)),
        None => app.nudge_bundle.reset(),
    }
}

/// Runs `id` on `r`. The selection stays off the live UI while its own command runs (`sync_views`
/// checks ownership then) and is bound to the revision the command made.
pub(crate) fn command(app: &mut PhotocraftApp, r: PathRef, id: &str, params: Value) -> Option<Value> {
    let params = with_target(app, r, params);
    let selection = std::mem::take(&mut app.ui.direct_selection);
    match app.run(id, params) {
        Ok(v) => {
            keep_after_command(app, selection);
            Some(v)
        }
        Err(e) => {
            if selection.owner.as_ref().is_some_and(|owner| owner.valid(app)) {
                app.ui.direct_selection = selection;
            }
            fail(app, e);
            None
        }
    }
}

/// Edits the pen draft as a path of its own key and hands the result back to the pen. `moved` is the ⌘/Ctrl-drag
/// of an anchor: the Pen takes the draft as the gesture left it, and a Curvature Pen draft is not solved again
/// under it (#12757). Every other edit of the draft keeps the solve.
fn edit_draft(app: &mut PhotocraftApp, moved: bool, edit: impl FnOnce(&mut EditPath) -> bool) {
    let Some(draft) = app.ui.pen.as_ref().map(|pen| pen.draft.clone()) else { return };
    let mut path = EditPath::new(PathRef::Pen.key(), vec![draft]).copies(false);
    if !edit(&mut path) {
        return;
    }
    if let Some(draft) = path.subpaths.into_iter().next() {
        if moved {
            crate::vector_ui::replace_draft_as_moved(app, &draft);
        } else {
            crate::vector_ui::replace_draft(app, &draft);
        }
    }
}

#[cfg(test)]
#[path = "../anchor_tools/add_anchor_alt_tests.rs"]
mod add_anchor_alt_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_delete_key_tests.rs"]
mod add_anchor_delete_key_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_drag_tests.rs"]
mod add_anchor_drag_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_escape_tests.rs"]
mod add_anchor_escape_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_lock_tests.rs"]
mod add_anchor_lock_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_select_tests.rs"]
mod add_anchor_select_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_targeted_path_tests.rs"]
mod add_anchor_targeted_path_tests;
#[cfg(test)]
#[path = "../anchor_tools/add_anchor_tolerance_tests.rs"]
mod add_anchor_tolerance_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_alt_tests.rs"]
mod delete_anchor_alt_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_delete_key_tests.rs"]
mod delete_anchor_delete_key_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_drag_segment_tests.rs"]
mod delete_anchor_drag_segment_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_escape_tests.rs"]
mod delete_anchor_escape_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_live_shape_tests.rs"]
mod delete_anchor_live_shape_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_lock_tests.rs"]
mod delete_anchor_lock_tests;
#[cfg(test)]
#[path = "../anchor_tools/delete_anchor_targeted_path_tests.rs"]
pub(crate) mod delete_anchor_targeted_path_tests;
#[cfg(test)]
#[path = "../anchor_tools/tests.rs"]
mod tests;
