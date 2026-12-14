//! Per-document painting symmetry: straight presets or a sampled Bézier path.
//! Path samples reflect across their nearest segment, including curved paths.

use photocraft_doc::{
    Document, LayerContent, LayerId, NamedPath, PathSymmetry,
    vector::{Path, Subpath},
};
use photocraft_paint::{
    StrokePoint,
    symmetry::{self, MAX_COORDINATE, PresetSymmetry, SymmetryMode},
};
use serde_json::{Value, json};

use crate::{DocState, EngineError, Result, Session, commands::CommandSpec};

// Keep nearest-segment searches bounded for long interactive brush strokes.
const MAX_SEGMENTS: usize = 1024;
const SAMPLES_PER_CURVE: usize = 12;

#[derive(Clone, Debug, PartialEq, craft_ui_macros::PlainData)]
pub struct SymmetryAxis {
    pub source: String,
    /// For a `"layer"` source, the layer it was taken from: the symmetry stays on that layer when
    /// another one becomes active.
    pub layer: Option<LayerId>,
    pub segments: Vec<[[f64; 2]; 2]>,
}

/// Per-document painting tool state, never stored in the document's paths or pixels.
#[derive(Clone, Debug, PartialEq, craft_ui_macros::PlainData)]
pub enum PaintingSymmetry {
    Path(SymmetryAxis),
    /// A straight symmetry, and the name of the saved symmetry path it stands for (`None`: a tool
    /// setting, which no path stands for even when one draws the same axes).
    Preset(PresetSymmetry, Option<String>),
}

impl PaintingSymmetry {
    pub fn preset(&self) -> Option<PresetSymmetry> {
        match self {
            Self::Preset(p, _) => Some(*p),
            Self::Path(_) => None,
        }
    }
    /// The saved symmetry path a straight symmetry stands for.
    pub fn bound_path(&self) -> Option<&str> {
        match self {
            Self::Preset(_, bound) => bound.as_deref(),
            Self::Path(_) => None,
        }
    }
    pub fn path_source(&self) -> Option<&str> {
        match self {
            Self::Path(p) => Some(&p.source),
            Self::Preset(..) => None,
        }
    }
    pub fn mirror_count(&self) -> usize {
        match self {
            Self::Path(_) => 1,
            Self::Preset(p, _) => p.mirror_count(),
        }
    }
    pub fn reflected_passes(&self, points: &[StrokePoint]) -> Vec<Vec<StrokePoint>> {
        match self {
            Self::Path(axis) => vec![axis.reflect_points(points)],
            Self::Preset(p, _) => p.reflected_passes(points),
        }
    }
    pub fn inspect(&self) -> Value {
        match self {
            Self::Path(axis) => json!({"mode":"path", "source":axis.source, "segments":axis.segments.len()}),
            Self::Preset(p, bound) if p.has_axes() => json!({"mode":p.mode.id(), "center":p.center, "rotation":p.rotation, "axes":p.axes, "path":bound}),
            Self::Preset(p, bound) => json!({"mode":p.mode.id(), "center":p.center, "rotation":p.rotation, "path":bound}),
        }
    }
    /// The symmetry after a canvas edit (crop, Canvas Size, Image Size, rotation) moved the pixels
    /// through `a`, so the axis stays on the same image content. `None` when it lands beyond the
    /// coordinate limits.
    pub fn transform(&self, a: &photocraft_geom::Affine) -> Option<Self> {
        let map = |[x, y]: [f64; 2]| {
            let q = a.apply(photocraft_geom::Point::new(x, y));
            [q.x, q.y].into_iter().all(|v| v.is_finite() && v.abs() <= MAX_COORDINATE).then_some([q.x, q.y])
        };
        match self {
            Self::Path(axis) => {
                let segments = axis.segments.iter().map(|&[p, q]| Some([map(p)?, map(q)?])).collect::<Option<_>>()?;
                Some(Self::Path(SymmetryAxis { segments, ..axis.clone() }))
            }
            Self::Preset(p, bound) => {
                // The first axis' direction through the map's linear part gives the new angle; a
                // flip mirrors it.
                let directions = p.directions();
                let [dx, dy] = *directions.first()?;
                let [m0, m1, m2, m3, _, _] = a.m;
                let mapped = |[dx, dy]: [f64; 2]| (m1 * dx + m3 * dy).atan2(m0 * dx + m2 * dy);
                let mut axis = mapped([dx, dy]);
                // A non-uniform Image Size leaves a turned dual preset's two axes non-perpendicular,
                // which it can't represent: the new axes split the difference, each turned off its
                // mapped axis by the same angle. Maps that keep right angles give no difference.
                // Radial's and Mandala's further axes are not perpendicular: they follow the first.
                if p.mode == SymmetryMode::Dual
                    && let Some(&second) = directions.get(1)
                {
                    let off = (mapped(second) - axis - std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::PI);
                    let off = if off > std::f64::consts::FRAC_PI_2 { off - std::f64::consts::PI } else { off };
                    axis += off / 2.0;
                }
                let turn = axis - dy.atan2(dx);
                let rotation = (p.rotation + turn.to_degrees()).rem_euclid(360.0);
                if !rotation.is_finite() {
                    return None;
                }
                Some(Self::Preset(PresetSymmetry { center: map(p.center)?, rotation, ..*p }, bound.clone()))
            }
        }
    }
}

fn set_preset(s: &mut Session, p: &Value) -> Result<Value> {
    let fail = || {
        EngineError::Other(format!(
            "symmetry requires a valid mode, a finite [x,y] centre, a finite rotation, and {}..={} radial or {}..={} mandala segments",
            symmetry::RADIAL_SEGMENTS.start(),
            symmetry::RADIAL_SEGMENTS.end(),
            symmetry::MANDALA_AXES.start(),
            symmetry::MANDALA_AXES.end()
        ))
    };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let mode = p.get("mode").and_then(Value::as_str).and_then(SymmetryMode::from_id).ok_or_else(fail)?;
    let center = match p.get("center") {
        None => [f64::from(st.doc.size.width) / 2.0, f64::from(st.doc.size.height) / 2.0],
        Some(v) => {
            let values = v.as_array().filter(|v| v.len() == 2).ok_or_else(fail)?;
            [values.first().and_then(Value::as_f64).ok_or_else(fail)?, values.get(1).and_then(Value::as_f64).ok_or_else(fail)?]
        }
    };
    let rotation_given = p.get("rotation").is_some();
    let rotation = match p.get("rotation") {
        None => 0.0,
        Some(v) => v.as_f64().ok_or_else(fail)?,
    };
    // Only an unturned preset starts on the canvas diagonal: that is the start the issue measured.
    // A caller that names a turn — Transform Symmetry sends its preview back through here — keeps
    // the turn it was given, so the canvas angle is never added a second time.
    let mut preset = match rotation_given {
        true => PresetSymmetry::new(mode, center, rotation).ok_or_else(fail)?,
        false => PresetSymmetry::for_canvas(mode, center, 0.0, [st.doc.size.width, st.doc.size.height]).ok_or_else(fail)?,
    };
    if preset.has_axes() {
        // Re-picking Radial or Mandala without a count keeps the document's current one.
        let current = st.symmetry.as_ref().and_then(PaintingSymmetry::preset).filter(|c| c.mode == mode).map(|c| c.axes);
        let axes = match p.get("axes") {
            None => current.unwrap_or(preset.axes),
            Some(v) => v.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or_else(fail)?,
        };
        preset = preset.with_axes(axes).ok_or_else(fail)?;
    }
    // The symmetry menu places a new symmetry as its own history state, as the reference does (#17381),
    // and as a new path "<Type> Symmetry N" in the Paths panel that becomes the active one (#17376).
    if p.get("history").and_then(Value::as_bool) == Some(true) {
        let before = st.symmetry.clone();
        let path =
            preset_path(&preset, [st.doc.size.width, st.doc.size.height]).ok_or_else(|| EngineError::Other("the symmetry's axes miss the canvas".into()))?;
        let name = new_path_name(&st.doc, mode);
        let symmetry = PaintingSymmetry::Preset(preset, Some(name.clone()));
        let result = symmetry.inspect();
        symmetry_step(s, NEW_SYMMETRY_PATH, before, Some(symmetry), |doc| {
            deactivate(doc);
            doc.paths.push(NamedPath { name, path, psd_raw: None, symmetry: Some(PathSymmetry { preset: Some(mode.id().to_owned()), active: true }) });
            Ok(())
        })?;
        Ok(result)
    } else {
        let symmetry = PaintingSymmetry::Preset(preset, None);
        let result = symmetry.inspect();
        set_here(s, Some(symmetry))?;
        Ok(result)
    }
}

/// The history state choosing a symmetry type from the symmetry menu adds.
pub const NEW_SYMMETRY_PATH: &str = "New Symmetry Path";
/// The history state committing a moved symmetry box adds.
pub const TRANSFORM_PATH: &str = "Transform Path";

/// The painting symmetry a history state has: the state's id and the symmetry in force there.
/// Kept for the states a step that changed the symmetry started from or made.
pub type StateSymmetry = (u64, Option<PaintingSymmetry>);

/// The history state Symmetry Off and Make Symmetry Path add.
pub const SYMMETRY_PATH: &str = "Symmetry Path";

/// The type's word in a symmetry path's name ("Dual Axis Symmetry 1").
fn type_name(mode: SymmetryMode) -> &'static str {
    match mode {
        SymmetryMode::Vertical => "Vertical",
        SymmetryMode::Horizontal => "Horizontal",
        SymmetryMode::Dual => "Dual Axis",
        SymmetryMode::Diagonal => "Diagonal",
        SymmetryMode::Radial => "Radial",
        SymmetryMode::Mandala => "Mandala",
    }
}

/// The name a new symmetry path of `mode` gets: "<Type> Symmetry N", N one past the highest of that
/// type's paths, so a second Vertical is "Vertical Symmetry 2".
fn new_path_name(doc: &Document, mode: SymmetryMode) -> String {
    let prefix = format!("{} Symmetry ", type_name(mode));
    let highest = doc.paths.iter().filter_map(|p| p.name.strip_prefix(&prefix)?.parse::<u64>().ok()).max().unwrap_or(0);
    format!("{prefix}{}", highest.saturating_add(1))
}

/// The path a straight symmetry is drawn as: each axis through the centre, clipped to a box 75 % of
/// the canvas' width and height centred on the symmetry's centre (on 800x600, Vertical is
/// (400,75)-(400,525) and Diagonal (100,75)-(700,525)). Strokes still mirror across the whole lines.
/// `None` when no axis crosses the box.
pub fn preset_path(preset: &PresetSymmetry, canvas: [u32; 2]) -> Option<Path> {
    let size = [f64::from(canvas[0]) * 0.75, f64::from(canvas[1]) * 0.75];
    let origin = [preset.center[0] - size[0] / 2.0, preset.center[1] - size[1] / 2.0];
    let local = PresetSymmetry { center: [size[0] / 2.0, size[1] / 2.0], ..*preset };
    let subpaths: Vec<_> = local
        .segments(size)
        .into_iter()
        .map(|[a, b]| Subpath::polyline(&[(a[0] + origin[0], a[1] + origin[1]), (b[0] + origin[0], b[1] + origin[1])]))
        .collect();
    (!subpaths.is_empty()).then(|| Path::new(subpaths))
}

/// The symmetry a path drawn by [`preset_path`] stands for: its first axis gives the centre (the
/// axis' middle; a Radial ray's start) and the turn, and Radial's and Mandala's segment count is
/// the path's axis count. `None` for a path with no nonzero first axis or a count out of range.
fn preset_of_path(mode: SymmetryMode, path: &Path) -> Option<PresetSymmetry> {
    let knots = &path.subpaths.first()?.knots;
    let (a, b) = (knots.first()?.anchor, knots.last()?.anchor);
    if a == b {
        return None;
    }
    let initial = match mode {
        SymmetryMode::Horizontal => 0.0,
        SymmetryMode::Diagonal => 45.0,
        SymmetryMode::Radial => 270.0,
        SymmetryMode::Vertical | SymmetryMode::Dual | SymmetryMode::Mandala => 90.0,
    };
    let center = if mode == SymmetryMode::Radial { [a.x, a.y] } else { [(a.x + b.x) / 2.0, (a.y + b.y) / 2.0] };
    let preset = PresetSymmetry::new(mode, center, (b.y - a.y).atan2(b.x - a.x).to_degrees() - initial)?;
    match preset.has_axes() {
        true => preset.with_axes(u8::try_from(path.subpaths.len()).ok()?),
        false => Some(preset),
    }
}

/// The painting symmetry the saved path `named` gives: a type's path mirrors across its whole axes,
/// any other path across itself.
fn symmetry_of_path(named: &NamedPath) -> Result<PaintingSymmetry> {
    let mode = named.symmetry.as_ref().and_then(|sym| sym.preset.as_deref()).and_then(SymmetryMode::from_id);
    match mode.and_then(|mode| preset_of_path(mode, &named.path)) {
        Some(preset) => Ok(PaintingSymmetry::Preset(preset, Some(named.name.clone()))),
        None => Ok(PaintingSymmetry::Path(SymmetryAxis::from_path(named.name.clone(), &named.path)?)),
    }
}

/// Whether the saved path `named` is the painting symmetry in force: the active symmetry path the
/// symmetry was taken from. A symmetry set as a tool setting (`paint.setSymmetry` without
/// `history`) leaves the paths as they were, so the path marked active then is not the symmetry.
pub fn is_symmetry_of(symmetry: Option<&PaintingSymmetry>, named: &NamedPath) -> bool {
    if !named.symmetry.as_ref().is_some_and(|sym| sym.active) {
        return false;
    }
    match symmetry {
        Some(PaintingSymmetry::Path(axis)) => axis.source == named.name,
        Some(PaintingSymmetry::Preset(_, bound)) => bound.as_deref() == Some(named.name.as_str()),
        None => false,
    }
}

/// Whether the saved path `named` draws the axes of `preset`: reopening the document gives the same
/// symmetry back.
pub(crate) fn draws(preset: &PresetSymmetry, named: &NamedPath) -> bool {
    let Ok(PaintingSymmetry::Preset(drawn, _)) = symmetry_of_path(named) else { return false };
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0);
    // The axes are lines: a turn of half a circle draws the same ones. Radial's rays need a whole one.
    let period = if preset.mode == SymmetryMode::Radial { 360.0 } else { 180.0 };
    let turn = (preset.rotation - drawn.rotation).rem_euclid(period);
    preset.mode == drawn.mode
        && preset.axes == drawn.axes
        && close(preset.center[0], drawn.center[0])
        && close(preset.center[1], drawn.center[1])
        && (turn < 1e-6 || period - turn < 1e-6)
        && draws_every_axis(preset, &named.path, period)
}

/// Whether the subpaths of `path` run along the axes of `preset`, in any order (a reflection keeps
/// the axes and reverses their order): a non-uniform scale moves Dual's second axis and Radial's and
/// Mandala's further spokes off the even spacing the symmetry keeps, while the first axis and the
/// count still match.
fn draws_every_axis(preset: &PresetSymmetry, path: &Path, period: f64) -> bool {
    let along = |angle: f64, [dx, dy]: [f64; 2]| {
        let off = (angle - dy.atan2(dx).to_degrees()).rem_euclid(period);
        off < 1e-6 || period - off < 1e-6
    };
    let drawn: Option<Vec<f64>> = path
        .subpaths
        .iter()
        .map(|subpath| {
            let (a, b) = (subpath.knots.first()?.anchor, subpath.knots.last()?.anchor);
            Some((b.y - a.y).atan2(b.x - a.x).to_degrees())
        })
        .collect();
    let (Some(drawn), directions) = (drawn, preset.directions()) else { return false };
    drawn.len() == directions.len()
        && drawn.iter().all(|&angle| directions.iter().any(|&d| along(angle, d)))
        && directions.iter().all(|&d| drawn.iter().any(|&angle| along(angle, d)))
}

/// Whether the saved path `named` still gives a symmetry to mirror across.
pub(crate) fn gives_symmetry(named: &NamedPath) -> bool {
    symmetry_of_path(named).is_ok()
}

/// After a canvas edit moved the symmetry with the pixels: the saved path it stands for, moved by
/// the same edit, is drawn anew when the symmetry had to square its axes up again (an uneven Image
/// Size of turned axes), so the path keeps drawing the symmetry in force.
pub(crate) fn redraw_bound_path(st: &mut DocState) {
    let Some(PaintingSymmetry::Preset(preset, Some(name))) = st.symmetry.clone() else { return };
    let Some(i) = st.doc.paths.iter().position(|named| named.name == name) else { return };
    if draws(&preset, &st.doc.paths[i]) {
        return;
    }
    let Some(path) = preset_path(&preset, [st.doc.size.width, st.doc.size.height]) else { return };
    if let Some(named) = std::sync::Arc::make_mut(st.doc_mut()).paths.get_mut(i) {
        named.path = path;
    }
}

/// The painting symmetry a document opens with: its active symmetry path's, if it has one.
pub(crate) fn active_in(doc: &Document) -> Option<PaintingSymmetry> {
    doc.paths.iter().find(|p| p.symmetry.as_ref().is_some_and(|sym| sym.active)).and_then(|p| symmetry_of_path(p).ok())
}

/// No path of `doc` is the active symmetry any more; they stay symmetry paths.
pub(crate) fn deactivate(doc: &mut Document) {
    for sym in doc.paths.iter_mut().filter_map(|p| p.symmetry.as_mut()) {
        sym.active = false;
    }
}

/// Before an edit of the path `name` (`"work"`, or a saved path's name): whether that path is the
/// painting symmetry in force, which the edited path then gives ([`follow_path_edit`]).
pub(crate) fn follows_path(s: &Session, name: &str) -> bool {
    let Some(st) = s.active() else { return false };
    let symmetry = st.symmetry.as_ref();
    if name == "work" {
        return symmetry.and_then(PaintingSymmetry::path_source) == Some("work");
    }
    st.doc.paths.iter().any(|named| named.name == name && is_symmetry_of(symmetry, named))
}

/// After an edit of the path `name` that was the painting symmetry: the symmetry follows the edited
/// path, or ends when the path no longer gives one. The state the edit made keeps it, so Undo puts
/// the old axis back.
pub(crate) fn follow_path_edit(s: &mut Session, name: &str) {
    let Some(st) = s.active_mut() else { return };
    let symmetry = match name {
        "work" => st.doc.work_path.as_ref().and_then(|path| SymmetryAxis::from_path("work".into(), path).ok()).map(PaintingSymmetry::Path),
        _ => st.doc.paths.iter().find(|named| named.name == name).and_then(|named| symmetry_of_path(named).ok()),
    };
    let before = std::mem::replace(&mut st.symmetry, symmetry);
    edit_moved(st, before);
}

/// After a step brought a whole earlier document back (a snapshot): a symmetry taken from the
/// document's paths is the one the paths it brought back give, as when the document is opened, or
/// none. A symmetry set as a tool setting, or taken from a layer's path, stays. The state the step
/// made keeps it, so Undo puts the one before back.
pub(crate) fn follow_restored_document(st: &mut DocState) {
    let taken_from_paths = match &st.symmetry {
        Some(PaintingSymmetry::Preset(_, bound)) => bound.is_some(),
        Some(PaintingSymmetry::Path(axis)) => axis.layer.is_none() && axis.source != "layer",
        None => true,
    };
    if !taken_from_paths {
        return;
    }
    let symmetry = match st.symmetry.as_ref().and_then(PaintingSymmetry::path_source) {
        // With no work path, the active symmetry path is the one, as on opening; a work path that
        // gives no axis leaves symmetry off.
        Some("work") => {
            st.doc.work_path.as_ref().map_or_else(|| active_in(&st.doc), |path| SymmetryAxis::from_path("work".into(), path).ok().map(PaintingSymmetry::Path))
        }
        _ => active_in(&st.doc),
    };
    let before = std::mem::replace(&mut st.symmetry, symmetry);
    edit_moved(st, before);
}

/// After the path symmetry's source `from` was renamed (or the work path saved) as `to`: the
/// symmetry names its source by the new name. The state the rename made keeps it.
pub(crate) fn rename_source(s: &mut Session, from: &str, to: &str) {
    let Some(st) = s.active_mut() else { return };
    let renamed = match &st.symmetry {
        Some(PaintingSymmetry::Path(axis)) if axis.source == from => PaintingSymmetry::Path(SymmetryAxis { source: to.to_owned(), ..axis.clone() }),
        Some(PaintingSymmetry::Preset(preset, Some(bound))) if bound == from => PaintingSymmetry::Preset(*preset, Some(to.to_owned())),
        _ => return,
    };
    let before = st.symmetry.replace(renamed);
    edit_moved(st, before);
}

/// Records `label` as a history state that changes the symmetry from `before` to `after` and the
/// document's paths by `change` (which path is the symmetry, a new symmetry path, a moved one).
fn symmetry_step(
    s: &mut Session,
    label: &str,
    before: Option<PaintingSymmetry>,
    after: Option<PaintingSymmetry>,
    change: impl FnOnce(&mut Document) -> Result<()>,
) -> Result<()> {
    let from = s.active().and_then(|st| st.history.row_id(st.history.past_len()));
    s.edit(label, |doc, _| change(doc))?;
    crate::action_history::note_symmetry_step(s);
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    st.symmetry = after.clone();
    remember_step(st, from, before, after);
    Ok(())
}

/// A step from the state `from` to the current one changed the symmetry from `before` to `after`:
/// each of the two states keeps its symmetry, which any move through the history to it brings back
/// ([`restore_state_symmetry`]). A coalesced step (`from` is the current state) keeps the
/// symmetry the state it merged into started from. The entries of states that can't come back
/// any more are dropped; a state a rollback or Undo of Clear History can still bring back keeps its.
pub(crate) fn remember_step(st: &mut DocState, from: Option<u64>, before: Option<PaintingSymmetry>, after: Option<PaintingSymmetry>) {
    let held: std::collections::HashSet<u64> = st.history.kept_ids().collect();
    st.state_symmetry.retain(|(id, _)| held.contains(id));
    let to = st.history.row_id(st.history.past_len());
    for (id, symmetry) in [(from, before), (to, after)] {
        let Some(id) = id else { continue };
        match st.state_symmetry.iter_mut().find(|(kept, _)| *kept == id) {
            Some(entry) => entry.1 = symmetry,
            None => st.state_symmetry.push((id, symmetry)),
        }
    }
}

/// Sets the symmetry without a history step (a tool setting, not an edit): the current state
/// keeps it, so stepping back to that state doesn't bring an older one back and stepping forward
/// to it again brings this one back. A playing action captures the document's history and
/// symmetry first, as before an edit, so its single state starts from the symmetry before it.
fn set_here(s: &mut Session, symmetry: Option<PaintingSymmetry>) -> Result<()> {
    crate::actions_cmds::before_action_edit(s);
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    remember_step(st, None, None, symmetry.clone());
    st.symmetry = symmetry;
    Ok(())
}

/// Every history state keeps the symmetry in force when it was made, even one no symmetry step
/// made: in non-linear history Undo can land on a state the new one was not made from, so Redo
/// back to the new one must bring its own symmetry back. A step from the state `from`, which kept
/// `before`, just made the current state (or merged into it, or made none): call right after each
/// recorded step.
pub(crate) fn state_made(st: &mut DocState, from: Option<u64>, before: Option<PaintingSymmetry>) {
    let after = st.symmetry.clone();
    remember_step(st, from, before, after);
}

/// A document's history saved to be put back whole (a compound step, on success and on failure;
/// an action's single history state), with the symmetry its states keep: the steps run after the
/// save can evict or discard states, dropping their symmetry, and the states that come back must
/// bring theirs back with them. History is saved and put back whole only through this.
#[derive(Clone, Debug)]
pub(crate) struct SavedHistory {
    pub(crate) history: photocraft_ops::History,
    state_symmetry: Vec<StateSymmetry>,
}

impl SavedHistory {
    pub(crate) fn of(st: &DocState) -> Self {
        Self { history: st.history.clone(), state_symmetry: st.state_symmetry.clone() }
    }

    /// Puts the saved history back, and the symmetry its states keep.
    pub(crate) fn restore(self, st: &mut DocState) {
        st.history = self.history;
        st.state_symmetry = self.state_symmetry;
    }

    /// Puts `history`, rebuilt from the saved one (an action's steps folded into one state), back
    /// with the symmetry the saved states keep.
    pub(crate) fn restore_rebuilt(&self, st: &mut DocState, history: photocraft_ops::History) {
        st.history = history;
        st.state_symmetry = self.state_symmetry.clone();
    }
}

/// After an edit moved the symmetry from `before` to the one in force (an artboard that shifted
/// the document, [`DocState::edit_from`]): the state the edit started from keeps `before` and the
/// state it made keeps the moved one, so Undo puts the symmetry back and Redo moves it again.
pub(crate) fn edit_moved(st: &mut DocState, before: Option<PaintingSymmetry>) {
    if before != st.symmetry {
        let after = st.symmetry.clone();
        remember_step(st, st.edit_from, before, after);
    }
}

/// The history just moved one state (Undo, Redo, a step of a History panel jump, a rollback): a
/// state that keeps a symmetry brings it back. Any other state keeps the symmetry in force, as no
/// step between it and its neighbour changed it.
pub(crate) fn restore_state_symmetry(st: &mut DocState) {
    let Some(current) = st.history.row_id(st.history.past_len()) else { return };
    if let Some((_, symmetry)) = st.state_symmetry.iter().find(|(id, _)| *id == current) {
        st.symmetry = symmetry.clone();
    }
}

/// The affine map a symmetry box gives a straight symmetry: `matrix` as it is, or for a Distort or
/// Perspective box (`rect` and `quad`) the box's map as it acts right at the symmetry's centre, so
/// the centre goes where the box puts it and the axes turn as the box turns them there.
fn preset_map(p: &Value, center: [f64; 2]) -> Result<photocraft_geom::Affine> {
    const CMD: &str = "paint.transformSymmetry";
    let bad = |why: &str| EngineError::Other(format!("{CMD}: {why}"));
    let numbers = |key: &str, n: usize| -> Result<Option<Vec<f64>>> {
        let Some(v) = p.get(key) else { return Ok(None) };
        let flat: Vec<f64> = match v.as_array() {
            Some(items) if items.iter().all(Value::is_array) => {
                items.iter().flat_map(|i| i.as_array().into_iter().flatten()).filter_map(Value::as_f64).collect()
            }
            Some(items) => items.iter().filter_map(Value::as_f64).collect(),
            None => Vec::new(),
        };
        if flat.len() != n || !flat.iter().all(|x| x.is_finite() && x.abs() <= MAX_COORDINATE) {
            return Err(bad(&format!("`{key}` must hold {n} finite numbers with magnitude at most 1000000")));
        }
        Ok(Some(flat))
    };
    if ["warp", "style", "mesh"].iter().any(|key| p.get(*key).is_some()) {
        return Err(bad("a straight symmetry cannot be warped"));
    }
    if let Some(m) = numbers("matrix", 6)? {
        return Ok(photocraft_geom::Affine { m: [m[0], m[1], m[2], m[3], m[4], m[5]] });
    }
    let (Some(r), Some(q)) = (numbers("rect", 4)?, numbers("quad", 8)?) else {
        return Err(bad("pass `matrix`, or `rect` and `quad`"));
    };
    let quad = [[q[0], q[1]], [q[2], q[3]], [q[4], q[5]], [q[6], q[7]]];
    let h = photocraft_algo::transform::Homography::rect_to_quad([r[0], r[1], r[2], r[3]], quad)
        .filter(|h| h.0.iter().all(|v| v.is_finite()) && h.inverse().is_some())
        .ok_or_else(|| bad("degenerate quad"))?;
    let [cx, cy] = center;
    let (ox, oy) = h.apply(cx, cy);
    // The linear part is the box map's Jacobian at the centre: a projective map bends unit steps,
    // but a line through the centre leaves it along the Jacobian's image of its direction.
    let [h0, h1, _, h3, h4, _, h6, h7, h8] = h.0;
    let w = h6 * cx + h7 * cy + h8;
    let m = [(h0 - ox * h6) / w, (h3 - oy * h6) / w, (h1 - ox * h7) / w, (h4 - oy * h7) / w];
    let m = [m[0], m[1], m[2], m[3], ox - m[0] * cx - m[2] * cy, oy - m[1] * cx - m[3] * cy];
    m.iter().all(|v| v.is_finite()).then_some(photocraft_geom::Affine { m }).ok_or_else(|| bad("degenerate quad"))
}

/// Transform Symmetry's commit: the painting symmetry moved by the box, one Transform Path state. A
/// straight symmetry maps its centre and axes; a path symmetry transforms its source path (the same
/// parameters as `path.transform`) and mirrors across the moved path.
fn transform(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let before = st.symmetry.clone().ok_or_else(|| EngineError::Other("no active painting symmetry".into()))?;
    match &before {
        PaintingSymmetry::Preset(preset, _) => {
            let map = preset_map(p, preset.center)?;
            // An axis the map takes to a point has no direction left to mirror across.
            let [m0, m1, m2, m3, _, _] = map.m;
            if preset.directions().iter().any(|&[dx, dy]| (m0 * dx + m2 * dy).hypot(m1 * dx + m3 * dy) <= 1e-9) {
                return Err(EngineError::Other("the transform would collapse the symmetry's axes".into()));
            }
            let after = before.transform(&map).ok_or_else(|| EngineError::Other("the symmetry would leave the coordinate limits".into()))?;
            let moved = after.preset().ok_or_else(|| EngineError::Other("the symmetry would leave the coordinate limits".into()))?;
            let result = after.inspect();
            // The symmetry path that is this symmetry moves with it, so the Paths panel shows where
            // the axes went. A path marked active that a tool setting replaced stays where it is.
            // When the map leaves the drawn axes off the symmetry's (a shear or uneven stretch of
            // two axes, which the symmetry fits square again), the path is drawn anew from it.
            let st = s.active().ok_or(EngineError::NoDocument)?;
            let canvas = [st.doc.size.width, st.doc.size.height];
            let path = match st.doc.paths.iter().position(|named| is_symmetry_of(Some(&before), named)) {
                Some(i) => {
                    let mut named = st.doc.paths[i].clone();
                    named.path = named.path.transform(&map);
                    if !draws(&moved, &named) {
                        named.path = preset_path(&moved, canvas).ok_or_else(|| EngineError::Other("the symmetry's axes would miss the canvas".into()))?;
                    }
                    Some((i, named.path))
                }
                None => None,
            };
            symmetry_step(s, TRANSFORM_PATH, Some(before), Some(after), |doc| {
                if let Some((i, path)) = path
                    && let Some(named) = doc.paths.get_mut(i)
                {
                    named.path = path;
                }
                Ok(())
            })?;
            Ok(result)
        }
        PaintingSymmetry::Path(axis) => {
            let source = axis.source.clone();
            let from = s.active().and_then(|st| st.history.row_id(st.history.past_len()));
            let mut q = p.clone();
            let fields = q.as_object_mut().ok_or_else(|| EngineError::Other("paint.transformSymmetry: params must be an object".into()))?;
            for key in ["name", "layer", "vectorMask", "anchors"] {
                fields.remove(key);
            }
            fields.insert("name".into(), json!(source));
            // A layer's path moves on the layer the symmetry was taken from, whichever is active.
            let layer = match source.as_str() {
                "layer" => Some(source_layer(s, axis.layer)?),
                _ => None,
            };
            if let Some(id) = layer {
                let st = s.active().ok_or(EngineError::NoDocument)?;
                let shape = st.doc.layer(id).is_some_and(|l| matches!(l.content, LayerContent::Shape(_)));
                fields.insert("layer".into(), json!(id.0));
                fields.insert("vectorMask".into(), json!(!shape));
            }
            // A move that leaves no axis to sample is taken back whole: the document, its history
            // (a move coalesced into the step before keeps that step) and the journal entry.
            // A move `path.transform` refuses changed nothing and has nothing to take back.
            let checkpoint = crate::analysis_cmds::Checkpoint::of(s)?;
            s.execute("path.transform", q)?;
            let sampled = source_path(s, &source, layer).and_then(|path| SymmetryAxis::from_path(source.clone(), &path));
            let axis = match sampled.map(|axis| SymmetryAxis { layer, ..axis }) {
                Ok(axis) => axis,
                Err(e) => {
                    checkpoint.restore(s)?;
                    return Err(e);
                }
            };
            let after = PaintingSymmetry::Path(axis);
            let result = after.inspect();
            let st = s.active_mut().ok_or(EngineError::NoDocument)?;
            st.symmetry = Some(after.clone());
            remember_step(st, from, Some(before), Some(after));
            Ok(result)
        }
    }
}

/// The path a symmetry box frames and draws: a straight symmetry's axes across the canvas, or a path
/// symmetry's source path. A straight symmetry moved off the canvas gets axes as long as the
/// canvas' larger side, centred on its centre. `None` with no symmetry.
pub fn box_path(s: &Session) -> Option<Path> {
    let st = s.active()?;
    match st.symmetry.as_ref()? {
        PaintingSymmetry::Preset(p, _) => {
            let size = [f64::from(st.doc.size.width), f64::from(st.doc.size.height)];
            let mut segments = p.segments(size);
            if segments.is_empty() {
                let half = size[0].max(size[1]).max(1.0) / 2.0;
                let [cx, cy] = p.center;
                segments = p.directions().into_iter().map(|[dx, dy]| [[cx - dx * half, cy - dy * half], [cx + dx * half, cy + dy * half]]).collect();
            }
            let subpaths: Vec<_> = segments.into_iter().map(|[a, b]| photocraft_doc::vector::Subpath::polyline(&[(a[0], a[1]), (b[0], b[1])])).collect();
            (!subpaths.is_empty()).then(|| Path::new(subpaths))
        }
        PaintingSymmetry::Path(axis) => source_path(s, &axis.source, axis.layer).ok(),
    }
}

impl SymmetryAxis {
    pub fn from_path(source: String, path: &Path) -> Result<Self> {
        let mut segments = Vec::new();
        for subpath in &path.subpaths {
            for [a, b, c, d] in subpath.segments() {
                let samples = if a == b && c == d { 1 } else { SAMPLES_PER_CURVE };
                let mut previous = [a.x, a.y];
                for step in 1..=samples {
                    if segments.len() >= MAX_SEGMENTS {
                        return Err(EngineError::Other("symmetry path is too complex".into()));
                    }
                    let t = step as f64 / samples as f64;
                    let u = 1.0 - t;
                    let next = [
                        u * u * u * a.x + 3.0 * u * u * t * b.x + 3.0 * u * t * t * c.x + t * t * t * d.x,
                        u * u * u * a.y + 3.0 * u * u * t * b.y + 3.0 * u * t * t * c.y + t * t * t * d.y,
                    ];
                    if !previous.iter().chain(next.iter()).all(|v| v.is_finite() && v.abs() <= 1_000_000.0) {
                        return Err(EngineError::Other("symmetry path coordinates must be finite and within canvas limits".into()));
                    }
                    if previous != next {
                        segments.push([previous, next]);
                    }
                    previous = next;
                }
            }
        }
        if segments.is_empty() {
            return Err(EngineError::Other("symmetry path needs at least one nonzero segment".into()));
        }
        Ok(Self { source, layer: None, segments })
    }

    pub fn reflect(&self, point: StrokePoint) -> StrokePoint {
        let mut best = None::<(f64, [f64; 2], [f64; 2])>;
        for &[a, b] in &self.segments {
            let vx = b[0] - a[0];
            let vy = b[1] - a[1];
            let len2 = vx * vx + vy * vy;
            if len2 <= f64::EPSILON {
                continue;
            }
            let t = (((point.x - a[0]) * vx + (point.y - a[1]) * vy) / len2).clamp(0.0, 1.0);
            let q = [a[0] + vx * t, a[1] + vy * t];
            let dist2 = (point.x - q[0]).powi(2) + (point.y - q[1]).powi(2);
            if best.is_none_or(|(distance, _, _)| dist2 < distance) {
                best = Some((dist2, q, [vx, vy]));
            }
        }
        let Some((_, q, tangent)) = best else { return point };
        let len2 = tangent[0] * tangent[0] + tangent[1] * tangent[1];
        let dx = point.x - q[0];
        let dy = point.y - q[1];
        let along = (dx * tangent[0] + dy * tangent[1]) / len2;
        let mut mirrored = point;
        mirrored.x = q[0] + 2.0 * along * tangent[0] - dx;
        mirrored.y = q[1] + 2.0 * along * tangent[1] - dy;
        mirrored
    }

    pub fn reflect_points(&self, points: &[StrokePoint]) -> Vec<StrokePoint> {
        points.iter().copied().map(|p| self.reflect(p)).collect()
    }

    /// A stroke lying exactly on the symmetry path needs only one render pass. Rendering its
    /// reflected copy would compound semi-transparent paint along the axis.
    pub fn has_distinct_mirror(points: &[StrokePoint], reflected: &[StrokePoint]) -> bool {
        points.iter().zip(reflected).any(|(a, b)| (a.x - b.x).abs() > 1.0e-6 || (a.y - b.y).abs() > 1.0e-6)
    }
}

/// The layer a `"layer"` symmetry was taken from (`bound`), or the active layer for one that
/// names none.
fn source_layer(s: &Session, bound: Option<LayerId>) -> Result<LayerId> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = bound.or(st.active_layer).ok_or_else(|| EngineError::Other("no active layer".into()))?;
    st.doc.layer(id).map(|_| id).ok_or(EngineError::NoLayer(id))
}

/// The path a symmetry named `name` is taken from; for `"layer"`, the path of `layer` (the active
/// layer when `None`).
fn source_path(s: &Session, name: &str, layer: Option<LayerId>) -> Result<Path> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    if name == "work" {
        return st.doc.work_path.clone().ok_or_else(|| EngineError::Other("no work path".into()));
    }
    if name == "layer" {
        let id = source_layer(s, layer)?;
        let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        return match &layer.content {
            LayerContent::Shape(shape) => Ok(shape.path.clone()),
            _ => layer.vector_mask.as_ref().map(|mask| mask.path.clone()).ok_or_else(|| EngineError::Other("the layer has no vector path".into())),
        };
    }
    st.doc.paths.iter().find(|path| path.name == name).map(|path| path.path.clone()).ok_or_else(|| EngineError::Other(format!("no path named `{name}`")))
}

/// Make Symmetry Path: the path `name` becomes the active symmetry, one Symmetry Path state. A saved
/// path keeps its name and becomes a symmetry path; a type's path made active again mirrors across
/// its whole axes as when it was chosen.
fn enable(s: &mut Session, p: &Value) -> Result<Value> {
    let name = p.get("name").and_then(Value::as_str).unwrap_or("work");
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let saved = st.doc.paths.iter().find(|path| name != "work" && name != "layer" && path.name == name);
    let symmetry = match saved {
        Some(named) => symmetry_of_path(named)?,
        None => {
            let layer = if name == "layer" { Some(source_layer(s, None)?) } else { None };
            PaintingSymmetry::Path(SymmetryAxis { layer, ..SymmetryAxis::from_path(name.to_owned(), &source_path(s, name, layer)?)? })
        }
    };
    let segments = match &symmetry {
        PaintingSymmetry::Path(axis) => axis.segments.len(),
        PaintingSymmetry::Preset(preset, _) => preset.directions().len(),
    };
    let saved = saved.is_some();
    let before = st.symmetry.clone();
    symmetry_step(s, SYMMETRY_PATH, before, Some(symmetry), |doc| {
        deactivate(doc);
        if let Some(named) = doc.paths.iter_mut().find(|path| saved && path.name == name) {
            let preset = named.symmetry.take().and_then(|sym| sym.preset);
            named.symmetry = Some(PathSymmetry { preset, active: true });
        }
        Ok(())
    })?;
    Ok(json!({"enabled": true, "source": name, "segments": segments}))
}

/// Symmetry Off: no symmetry, one Symmetry Path state. The symmetry paths stay, as plain rows.
fn disable(s: &mut Session) -> Result<Value> {
    let before = s.active().and_then(|st| st.symmetry.clone());
    symmetry_step(s, SYMMETRY_PATH, before.clone(), None, |doc| {
        deactivate(doc);
        Ok(())
    })?;
    // Last Used Symmetry brings this one back where it was (#17379).
    if let (Some(symmetry), Some(st)) = (before, s.active_mut()) {
        st.last_symmetry = Some(symmetry);
    }
    Ok(json!({"enabled": false}))
}

/// The symmetry Last Used Symmetry would bring back: the one Symmetry Off last turned off, while
/// none is on. One taken from a path mirrors across that path as it is now, as Make Symmetry Path
/// does; a path that is gone, or gives no axis any more, has nothing to come back to.
fn last_used(s: &Session) -> std::result::Result<PaintingSymmetry, String> {
    let st = s.active().ok_or("no document open")?;
    if st.symmetry.is_some() {
        return Err("a painting symmetry is already on".into());
    }
    let last = st.last_symmetry.as_ref().ok_or("no last used painting symmetry")?;
    let gone = |name: &str| format!("the symmetry path `{name}` is gone");
    let saved = |name: &str| st.doc.paths.iter().find(|named| named.name == name).and_then(|named| symmetry_of_path(named).ok()).ok_or_else(|| gone(name));
    match last {
        PaintingSymmetry::Preset(_, None) => Ok(last.clone()),
        PaintingSymmetry::Preset(_, Some(bound)) => saved(bound),
        // `"work"` and `"layer"` name the work path and the path of the layer the axis was taken
        // from, never a saved path of that name.
        PaintingSymmetry::Path(axis) if axis.source == "work" || axis.source == "layer" => {
            let path = source_path(s, &axis.source, axis.layer).map_err(|_| gone(&axis.source))?;
            let sampled = SymmetryAxis::from_path(axis.source.clone(), &path).map_err(|_| gone(&axis.source))?;
            Ok(PaintingSymmetry::Path(SymmetryAxis { layer: axis.layer, ..sampled }))
        }
        PaintingSymmetry::Path(axis) => saved(&axis.source),
    }
}

/// Last Used Symmetry: the symmetry Symmetry Off last turned off is on again, without a transform
/// box, one Symmetry Path state; the saved path it came from is the active symmetry path again.
fn restore_last_used(s: &mut Session) -> Result<Value> {
    let symmetry = last_used(s).map_err(EngineError::Other)?;
    let result = symmetry.inspect();
    let path = match &symmetry {
        PaintingSymmetry::Path(axis) if axis.source != "work" && axis.source != "layer" => Some(axis.source.clone()),
        _ => symmetry.bound_path().map(str::to_owned),
    };
    symmetry_step(s, SYMMETRY_PATH, None, Some(symmetry), |doc| {
        deactivate(doc);
        if let Some(named) = doc.paths.iter_mut().find(|named| path.as_deref() == Some(named.name.as_str())) {
            let preset = named.symmetry.take().and_then(|sym| sym.preset);
            named.symmetry = Some(PathSymmetry { preset, active: true });
        }
        Ok(())
    })?;
    // Last Used Symmetry shows the axis again (#17380).
    if let Some(st) = s.active_mut() {
        st.symmetry_hidden = false;
    }
    Ok(result)
}

/// Hide Symmetry / Show Symmetry: `hidden` sets it, no value toggles. Only the axis on the canvas
/// goes; strokes still mirror, and no history state is added (#17380).
fn hide(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    if st.symmetry.is_none() {
        return Err(EngineError::Other("no active painting symmetry".into()));
    }
    let hidden = match p.get("hidden") {
        None | Some(Value::Null) => !st.symmetry_hidden,
        Some(v) => v.as_bool().ok_or_else(|| EngineError::Other("`hidden` must be true or false".into()))?,
    };
    st.symmetry_hidden = hidden;
    Ok(json!({"hidden": hidden}))
}

/// Rename Path or Save Path gave the path `from` ("work" for the Work Path) the name `to`: the
/// symmetry remembered for Last Used Symmetry follows it ([`rename_source`] moves the one in
/// force). `"layer"` names the active layer's path, not a saved path of that name, so a rename
/// from or to it leaves the remembered source alone.
pub(crate) fn rename_last_used(st: &mut DocState, from: &str, to: &str) {
    if from == "layer" || to == "layer" {
        return;
    }
    match st.last_symmetry.as_mut() {
        Some(PaintingSymmetry::Path(axis)) if axis.source == from => axis.source = to.to_owned(),
        Some(PaintingSymmetry::Preset(_, Some(bound))) if bound == from => *bound = to.to_owned(),
        _ => {}
    }
}

/// Before Delete Path: the history state it starts from and the symmetry in force, when the path
/// being deleted is the one path symmetry mirrors across. Deleting it leaves symmetry off (#17384).
pub(crate) fn symmetry_before_path_delete(s: &Session, path: &str) -> Option<(u64, PaintingSymmetry)> {
    let st = s.active()?;
    let symmetry = st.symmetry.clone()?;
    // A type's path is the symmetry too while it is the active one, though strokes mirror across
    // its whole axes rather than the path (#17376).
    let active_path = st.doc.paths.iter().any(|p| p.name == path && is_symmetry_of(Some(&symmetry), p));
    if symmetry.path_source() != Some(path) && !active_path {
        return None;
    }
    Some((st.history.row_id(st.history.past_len())?, symmetry))
}

/// After Delete Path removed the path `before` was taken from: symmetry is off, and undoing that
/// step puts the one it was back.
pub(crate) fn path_deleted(s: &mut Session, before: Option<(u64, PaintingSymmetry)>) {
    let Some(st) = s.active_mut() else { return };
    let Some((from, symmetry)) = before else { return };
    st.symmetry = None;
    remember_step(st, Some(from), Some(symmetry), None);
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "paint.setSymmetry",
            label: "Set Painting Symmetry",
            menu: &[],
            shortcut: None,
            params: r#"{"mode":"vertical|horizontal|dual|diagonal|radial|mandala","center":[x,y]?,"rotation":degrees?,"axes":segments?,"history":bool?} (history: true records a New Symmetry Path state and adds the path "<Type> Symmetry N" as the active symmetry path, as the symmetry menu does; without it the symmetry is a tool setting with no state and no path. With no rotation, Diagonal uses an axis through the chosen center, parallel to the canvas diagonal. For Diagonal, an explicit rotation is an offset from the fixed 45° axis, so 0 gives 45°. axes is the Segment Count: radial 2..=12 (default 5) paints that many turned copies, mandala 3..=10 (default 3) twice as many, each turn also mirrored.)"#,
            enabled: |s| s.active().map(|_| ()).ok_or_else(|| "no document open".into()),
            run: set_preset,
            journal: true,
        },
        CommandSpec {
            id: "paint.transformSymmetry",
            label: "Transform Symmetry",
            menu: &[],
            shortcut: None,
            params: r##"{"matrix":[a,b,c,d,e,f]?,"rect":[x0,y0,x1,y1]?,"quad":[[x,y]×4]?,"style"|"mesh"|"warp":…?,"translateX":px?,"translateY":px?,"scaleX":factor?,"scaleY":factor?,"angle":degrees?} — moves the painting symmetry, one Transform Path state. A straight symmetry takes `matrix`, or `rect` and `quad` (Distort/Perspective); a path symmetry takes these as path.transform does, Warp included"##,
            enabled: |s| s.active().filter(|st| st.symmetry.is_some()).map(|_| ()).ok_or_else(|| "no active painting symmetry".into()),
            run: transform,
            journal: true,
        },
        CommandSpec {
            id: "paint.symmetryFromPath",
            label: "Make Symmetry Path",
            menu: &[],
            shortcut: None,
            params: r##"{"name":"work"|"layer"|savedPathName="work"} — mirror Brush, Pencil and Eraser strokes across the path; a saved path becomes the active symmetry path. One Symmetry Path history state"##,
            enabled: |s| s.active().map(|_| ()).ok_or_else(|| "no document open".into()),
            run: enable,
            journal: true,
        },
        CommandSpec {
            id: "paint.symmetryDisable",
            label: "Disable Painting Symmetry",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: |s| s.active().filter(|st| st.symmetry.is_some()).map(|_| ()).ok_or_else(|| "no active painting symmetry".into()),
            run: |s, _| disable(s),
            journal: true,
        },
        CommandSpec {
            id: "paint.symmetryLastUsed",
            label: "Last Used Symmetry",
            menu: &[],
            shortcut: None,
            params: "{} — turn back on the symmetry Disable Painting Symmetry last turned off, where it was",
            enabled: |s| last_used(s).map(drop),
            run: |s, _| restore_last_used(s),
            journal: true,
        },
        CommandSpec {
            id: "paint.symmetryHide",
            label: "Hide Symmetry",
            menu: &[],
            shortcut: None,
            params: "{\"hidden\":bool?} — hide (true) or show (false) the painting symmetry's axis on the canvas; strokes still mirror. No value toggles",
            enabled: |s| s.active().filter(|st| st.symmetry.is_some()).map(|_| ()).ok_or_else(|| "no active painting symmetry".into()),
            run: hide,
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::vector::Subpath;
    use photocraft_paint::symmetry::diagonal_start_angle;

    #[test]
    fn curved_axis_reflects_near_local_segment() {
        let mut subpath = Subpath::polyline(&[(10.0, 0.0), (10.0, 20.0)]);
        subpath.knots[0].out_ctrl = photocraft_geom::Point::new(20.0, 0.0);
        subpath.knots[1].in_ctrl = photocraft_geom::Point::new(20.0, 20.0);
        let axis = SymmetryAxis::from_path("work".into(), &Path::new(vec![subpath])).unwrap();
        assert!(axis.segments.len() > 1);
        let reflected = axis.reflect(StrokePoint::new(20.0, 10.0, 1.0));
        assert!(reflected.x > 10.0 && reflected.x < 18.0, "curve at mid-height is near x=17.5: {reflected:?}");
    }

    #[test]
    fn invalid_and_empty_path_fail_gracefully() {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        assert!(s.execute("paint.symmetryFromPath", json!({"name": "missing"})).is_err());
        assert!(s.execute("paint.symmetryFromPath", json!({"name": "work"})).is_err());
        assert!(s.execute("paint.symmetryDisable", json!({})).is_err());
        let long = Subpath::polyline(&(0..=MAX_SEGMENTS + 1).map(|x| (x as f64, 0.0)).collect::<Vec<_>>());
        assert!(SymmetryAxis::from_path("long".into(), &Path::new(vec![long])).is_err(), "path complexity remains bounded");
    }

    #[test]
    fn canvas_edits_move_the_symmetry_with_the_pixels() {
        let preset = |s: &Session| s.active().unwrap().symmetry.as_ref().unwrap().preset().unwrap();
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
        s.execute("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
        s.execute("image.crop", json!({"x": 40, "y": 0, "width": 60, "height": 100})).unwrap();
        assert_eq!(preset(&s).center, [10.0, 50.0], "the axis stays on the pixels it was on");
        s.execute("image.imageSize", json!({"width": 120, "height": 200})).unwrap();
        assert_eq!(preset(&s).center, [20.0, 100.0]);
        s.execute("paint.setSymmetry", json!({"mode": "diagonal", "center": [30, 40]})).unwrap();
        s.execute("image.imageRotation.flipCanvasHorizontal", json!({})).unwrap();
        let p = preset(&s);
        assert_eq!(p.center, [90.0, 40.0], "edge coordinates mirror about the canvas width, not the last pixel");
        // The 120×200 canvas' own diagonal (59.04°) mirrors to 120.96° on a horizontal flip; the
        // stored turn is that angle over the 45° line `directions` still starts from.
        let mirrored = (diagonal_start_angle([120, 200]).unwrap() - 45.0).rem_euclid(360.0) + (180.0 - 2.0 * diagonal_start_angle([120, 200]).unwrap());
        assert!((p.rotation - mirrored).abs() < 1e-9, "the canvas-diagonal axis mirrors to its flipped angle: {} vs {mirrored}", p.rotation);
        // A turned dual preset under a non-uniform Image Size: its axes (135° and 45°) map to
        // 153.4° and 26.6°, no longer perpendicular; the preset splits the difference.
        s.execute("paint.setSymmetry", json!({"mode": "dual", "center": [30, 40], "rotation": 45})).unwrap();
        s.execute("image.imageSize", json!({"width": 240, "height": 200})).unwrap();
        let p = preset(&s);
        assert_eq!(p.center, [60.0, 40.0]);
        assert!((p.rotation - 45.0).abs() < 1e-9, "both axes 18.4° off, not one 0° and one 36.9°: {}", p.rotation);
        s.execute("image.imageRotation.flipCanvasHorizontal", json!({})).unwrap();
        assert!((preset(&s).rotation - 315.0).abs() < 1e-9, "a flip keeps right angles (axes at 45° and 135° again): {}", preset(&s).rotation);

        // A path axis keeps lying on its (moved) source path.
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
        s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"closed": false, "knots": [[40, 0], [60, 100]]}]}})).unwrap();
        s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
        s.execute("image.crop", json!({"x": 30, "y": 10, "width": 50, "height": 80})).unwrap();
        let st = s.active().unwrap();
        let moved = SymmetryAxis::from_path("work".into(), st.doc.work_path.as_ref().unwrap()).unwrap();
        assert_eq!(st.symmetry, Some(PaintingSymmetry::Path(moved)));
    }
}

#[cfg(test)]
mod preset_tests;

#[cfg(test)]
mod history_tests;

#[cfg(test)]
#[path = "symmetry_last_used_tests.rs"]
mod last_used_tests;
