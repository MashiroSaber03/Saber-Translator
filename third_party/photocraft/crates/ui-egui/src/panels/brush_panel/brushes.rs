//! The Brushes panel (`brushes` registry body) on the framework's `BrushesPanel`, and the rows
//! and the event mapping the Brush Preset picker shares: rows in the engine's panel order, and one
//! mapping from preset events to `brush.presets.*` and `tools.setBrush`.

use std::hash::Hash;
use std::sync::Arc;

use craft::behavior::{EditEvent, EditEvents, GesturePhase};
use craft::draw::ui::brush_presets::{BrushCardParts, BrushPick, BrushRowPaint, BrushesPanel, brush_row};
use craft::keymap::Mods;
use craft::ui::contract::{Bind, MemoProps, MemoView, Outbox, PlainData, ReorderMove, Tracked, bind_tracked};
use craft::ui::dialog::Alert;
use craft::ui::patterns::presets::{PresetEvent, PresetFns, PresetRow, PresetSource, PresetState, PresetView};
use craft::ui::primitives::textures::TextureCache;
use craft::ui::primitives::{ContentPainterCx, FacePaint};
use craft::ui::runtime::access::{Politeness, announce};
use craft::ui::runtime::env::Env;
use craft::ui::text::RangeAlert;
use craft::ui::value_drag::SliderScale;
use egui::{ColorImage, Pos2, Rect, pos2};
use photocraft_engine::BrushSettings;
use photocraft_engine::brush_key_cmds::panel_layout;
use photocraft_engine::brush_preset_cmds::MAX_FOLDER_DEPTH;
use photocraft_engine::paint::{BrushPreset, MAX_BRUSH_SIZE, TipShape};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{UNGROUPED, commit_keyed};
use crate::PhotocraftApp;
use crate::brush_preview;
use crate::theme::Tokens;

/// What a row of the brush lists is: a preset, or a group (`folder` empty) or a folder of a group.
/// One type serves all three because their names can be equal. `group` is the group's name as the
/// engine stores it on its presets (empty for the ungrouped).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, MemoProps, PlainData)]
pub(crate) enum BrushKey {
    /// A preset, by name.
    Preset(String),
    /// A group or a folder inside one.
    Folder {
        /// The group.
        group: String,
        /// The folder path inside it; empty for the group itself.
        folder: Vec<String>,
    },
}

fn group_label(p: &BrushPreset) -> &str {
    if p.group.is_empty() { UNGROUPED } else { &p.group }
}

/// The folder path of `p`, cut at the depth the engine keeps.
fn path_of(p: &BrushPreset) -> &[String] {
    &p.folder[..p.folder.len().min(MAX_FOLDER_DEPTH)]
}

/// The group's name as its first preset stores it: presets saved without a group and presets
/// grouped under [`UNGROUPED`] share one group.
fn group_raw<'a>(presets: &'a [BrushPreset], p: &BrushPreset) -> &'a str {
    let label = group_label(p);
    presets.iter().find(|q| group_label(q) == label).map_or("", |q| q.group.as_str())
}

/// The group or folder that holds the preset `name`.
fn parent_of(presets: &[BrushPreset], name: &str) -> Option<BrushKey> {
    let p = presets.iter().find(|p| p.name == name)?;
    Some(BrushKey::Folder { group: group_raw(presets, p).to_string(), folder: path_of(p).to_vec() })
}

/// The parts the Brushes panel's rows show: a list shows tip, size, stroke and name; a grid the tips
/// with their sizes.
pub(crate) fn parts_of(view: PresetView) -> BrushCardParts {
    match view {
        PresetView::List => BrushCardParts::default(),
        _ => {
            let mut parts = BrushCardParts::default();
            parts.name = false;
            parts.stroke = false;
            parts.tip = true;
            parts
        }
    }
}

fn picture(cx: &ContentPainterCx, rect: Rect, key: impl Hash + 'static, image: impl FnOnce() -> ColorImage) {
    let texture = TextureCache::texture(cx.painter.ctx(), key, image);
    cx.picture(texture, rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), 0.0);
}

/// How one preset paints its tip and its stroke; the framework texture store caches both by signature. Both
/// signatures are taken here, once per build of the rows, so a paint only reads them.
fn paint_of(b: &BrushSettings) -> BrushRowPaint {
    let brush = b.clone();
    let stroke_sig = brush_preview::preview_sig(b);
    let stroke = FacePaint::new(stroke_sig, move |cx, rect| {
        let color = Tokens::get(cx.painter.ctx()).text;
        let size = [rect.width().round().clamp(1.0, 1024.0) as usize, rect.height().round().clamp(1.0, 1024.0) as usize];
        picture(cx, rect, ("brushes-stroke", stroke_sig, size, color), || brush_preview::stroke_image(&brush, size, color));
    });
    BrushRowPaint::new(tip_paint(&b.tip, (b.hardness, b.angle, b.roundness)), stroke)
}

/// How the engine draws `tip` with the falloff, angle and roundness `shape` (a sampled tip's shape) in the theme's text
/// colour: a preset's thumbnail and the Brush Preset chip's current tip.
pub(crate) fn tip_paint(tip: &TipShape, shape: (f32, f32, f32)) -> FacePaint {
    let tip = tip.clone();
    let tip_key = brush_preview::tip_sig(&tip, shape.0, shape.1, shape.2, (false, false));
    FacePaint::new(tip_key, move |cx, rect| {
        let color = Tokens::get(cx.painter.ctx()).text;
        picture(cx, rect, ("brushes-tip", tip_key, color), || brush_preview::tip_image(&tip, shape, 36, color));
    })
}

/// The presets of the brush lists: every preset of `presets` in the engine's panel order, each row showing the card
/// `parts`. The rows are built once per presets revision and parts.
pub(crate) fn brush_source(presets: &Tracked<Arc<Vec<BrushPreset>>>, parts: BrushCardParts) -> PresetSource<'_, BrushKey> {
    PresetSource::new((presets, parts), PresetFns::new(brush_rows))
}

/// The rows of [`brush_source`].
fn brush_rows(input: &(&Tracked<Arc<Vec<BrushPreset>>>, BrushCardParts), env: &Env) -> Vec<PresetRow<BrushKey>> {
    preset_rows(input.0.as_slice(), env, input.1)
}

/// The rows of every preset in the engine's panel order (the order `,` and `.` step through): a
/// group row before the first preset of each group and each folder, with its count.
pub(crate) fn preset_rows(presets: &[BrushPreset], env: &Env, parts: BrushCardParts) -> Vec<PresetRow<BrushKey>> {
    let mut counts: std::collections::HashMap<(&str, &[String]), usize> = std::collections::HashMap::new();
    for p in presets {
        let path = path_of(p);
        for k in 0..=path.len() {
            *counts.entry((group_label(p), &path[..k])).or_default() += 1;
        }
    }
    let mut rows = Vec::with_capacity(presets.len());
    let mut group: Option<&str> = None;
    let mut raw = "";
    let mut open: Vec<&String> = Vec::new();
    for p in panel_layout(presets).into_iter().filter_map(|i| presets.get(i)) {
        let label = group_label(p);
        if group != Some(label) {
            group = Some(label);
            raw = group_raw(presets, p);
            open.clear();
            let count = counts.get(&(label, &[][..])).copied().unwrap_or(0);
            rows.push(PresetRow::group(BrushKey::Folder { group: raw.to_string(), folder: Vec::new() }, label, 0).count(count));
        }
        let path = path_of(p);
        let common = open.iter().zip(path).take_while(|(a, b)| ***a == **b).count();
        open.truncate(common);
        for (k, name) in path.iter().enumerate().skip(common) {
            open.push(name);
            let count = counts.get(&(label, &path[..=k])).copied().unwrap_or(0);
            rows.push(PresetRow::group(BrushKey::Folder { group: raw.to_string(), folder: path[..=k].to_vec() }, name.as_str(), k + 1).count(count));
        }
        rows.push(brush_row(BrushKey::Preset(p.name.clone()), p.name.clone(), path.len() + 1, f64::from(p.brush.size), parts, env, &paint_of(&p.brush)));
    }
    rows
}

/// The current preset's row: only while a preset of that name exists, so a deleted preset does not stay picked.
pub(crate) fn current_key(tools: &photocraft_engine::ToolState) -> Option<BrushKey> {
    let name = tools.current_preset.as_deref()?;
    tools.presets.iter().find(|p| p.name.eq_ignore_ascii_case(name)).map(|p| BrushKey::Preset(p.name.clone()))
}

/// Every input of the Brushes panel's view: the presets and the brush size it shows, and its own list state.
#[derive(MemoProps)]
struct BrushesProps<'a> {
    presets: &'a Tracked<Arc<Vec<BrushPreset>>>,
    current: Option<BrushKey>,
    diameter: f64,
    /// The current tool has a brush size; without one the Size row is greyed and empty.
    sized: bool,
    state: &'a mut Tracked<PresetState<BrushKey>>,
    out: Outbox<'a, BrushesEvent>,
}

/// What a run of the Brushes panel's view reports.
enum BrushesEvent {
    /// The Size field's edits.
    Size(EditEvents<f64>),
    /// The picks, with every row's key in list order (a reorder is placed by them).
    Picks(Vec<BrushPick<BrushKey>>, Vec<BrushKey>),
    /// A size typed past 1..5000 and clamped: the range alert.
    OutOfRange(RangeAlert),
    /// Size text that is not a number, refused on Enter: the invalid-number alert.
    NotANumber,
}

/// The `brushes` registry body: the Size field over the presets, in a list or a grid. A memoized view: it runs when the
/// presets, the current preset, the size or its list state change, or when input reaches it.
pub(crate) fn panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let mut sent = Vec::new();
    let props = BrushesProps {
        presets: &app.session.tools.presets,
        current: current_key(&app.session.tools),
        diameter: f64::from(app.session.tools.brush.size),
        sized: crate::paint_mouse::has_brush_picker(app.ui.tool),
        state: &mut app.ui.brushes_panel,
        out: Outbox::new(&mut sent),
    };
    let _ = MemoView::new("brushes", props, show_panel).show(ui);
    for event in sent {
        match event {
            BrushesEvent::Size(events) => {
                for event in &events {
                    set_size(app, event);
                }
            }
            BrushesEvent::Picks(picks, keys) => run_picks(app, picks, &keys),
            BrushesEvent::OutOfRange(alert) => crate::tools::option_cells::range_alert(app, ui, &alert),
            BrushesEvent::NotANumber => {
                let _ = crate::dialogs::alerts::show(app, Alert::new(tl!("PhotoCraft"), tl!("The value entered is not a valid number.")));
            }
        }
    }
}

/// The Brushes panel's view. As in the reference application, Delete and Backspace leave the presets alone and go on to
/// the document (#17650): presets are deleted only through the row menu. A double click on a preset's or a group's
/// name renames it in place (#17655).
fn show_panel(props: &mut BrushesProps<'_>, ui: &mut egui::Ui) {
    let source = brush_source(props.presets, parts_of(props.state.view));
    let mut panel = BrushesPanel::new(tl!("Brushes"), &source, bind_tracked!(props.state), Bind::bound(&mut props.diameter), f64::from(MAX_BRUSH_SIZE))
        .import(true)
        .delete_keys(false)
        .label_double_click_rename(true)
        .size_available(props.sized)
        .size_scale(SliderScale::custom(size_track_position, size_at_track))
        .settings(true);

    if let Some(current) = props.current.clone() {
        panel = panel.selected(current);
    }
    let out = panel.show(ui);
    props.out.send(BrushesEvent::Size(out.diameter.events));
    if let Some(alert) = out.size_out_of_range {
        props.out.send(BrushesEvent::OutOfRange(alert));
    }
    if out.size_rejected {
        props.out.send(BrushesEvent::NotANumber);
    }
    if !out.picks.is_empty() {
        let keys = source.rows(ui.ctx(), &Env::of(ui)).iter().map(|row| row.key.clone()).collect();
        props.out.send(BrushesEvent::Picks(out.picks, keys));
    }
}

/// The Size slider's track as the reference application measures it: (track fraction, pixels), close to linear up to
/// about 200 px at three quarters and steep only in the last quarter (#17651).
const SIZE_TRACK: [(f64, f64); 6] = [(0.0, 1.0), (0.25, 51.0), (0.5, 100.0), (0.75, 197.0), (0.875, 437.0), (1.0, 5000.0)];

/// Whether the measured track fits `min..=max`; another range keeps a log track.
fn measured_track(min: f64, max: f64) -> bool {
    min == SIZE_TRACK[0].1 && max == SIZE_TRACK[SIZE_TRACK.len() - 1].1
}

/// The size at `t` along the measured track: linear between its points, and evenly growing ratios in the last span so
/// its steep end does not jump by hundreds of pixels per step.
fn size_at_track(t: f64, min: f64, max: f64) -> f64 {
    if !measured_track(min, max) {
        return min * (max / min).powf(t);
    }
    let t = t.clamp(0.0, 1.0);
    for (n, pair) in SIZE_TRACK.windows(2).enumerate() {
        let ((t0, v0), (t1, v1)) = (pair[0], pair[1]);
        if t <= t1 {
            let f = (t - t0) / (t1 - t0);
            return if n == SIZE_TRACK.len() - 2 { v0 * (v1 / v0).powf(f) } else { v0 + f * (v1 - v0) };
        }
    }
    max
}

/// Where `size` sits along the measured track: the inverse of [`size_at_track`].
fn size_track_position(size: f64, min: f64, max: f64) -> f64 {
    if !measured_track(min, max) {
        return (size / min).ln() / (max / min).ln();
    }
    let size = size.clamp(min, max);
    for (n, pair) in SIZE_TRACK.windows(2).enumerate() {
        let ((t0, v0), (t1, v1)) = (pair[0], pair[1]);
        if size <= v1 {
            let f = if n == SIZE_TRACK.len() - 2 { (size / v0).ln() / (v1 / v0).ln() } else { (size - v0) / (v1 - v0) };
            return t0 + f * (t1 - t0);
        }
    }
    1.0
}

/// One edit event of the Size field as a `tools.setBrush`: a gesture's events share a journal key,
/// a `Set` is a step of its own, `Begin` changes nothing.
fn set_size(app: &mut PhotocraftApp, event: &EditEvent<f64>) {
    let Some(&size) = event.landed() else { return };
    let before = (*app.session.tools.brush).clone();
    let mut after = before.clone();
    after.size = size as f32;
    commit_keyed(app, &before, &after, crate::history_keys::coalesce("brush", event));
}

/// The one mapping from the framework's picks to commands, for the Brushes panel and the Brush
/// Preset picker. `OpenSettings` is the picker's own.
pub(crate) fn run_picks(app: &mut PhotocraftApp, picks: Vec<BrushPick<BrushKey>>, rows: &[BrushKey]) {
    for pick in picks {
        match pick {
            BrushPick::Select(key) => apply_events(app, vec![PresetEvent::select(key, Mods::default())], rows),
            BrushPick::Activate(key) => apply_events(app, vec![PresetEvent::activate(key, Mods::default())], rows),
            BrushPick::List(event) => apply_events(app, vec![event], rows),
            BrushPick::NewPreset => {
                let _ = crate::brush_preset_dialog::open(app, None);
            }
            BrushPick::Import => {
                let _ = crate::preset_files_ui::import_brushes(app);
            }
            BrushPick::OpenSettings => {
                let ctx = app.ctx().clone();
                if let Err(e) = crate::menus::invoke(app, &ctx, "window.panel.brushSettings", serde_json::json!({"show": true})) {
                    app.ui.status = e;
                    app.ui.status_error = true;
                }
            }
            _ => {}
        }
    }
}

/// The one mapping from preset events to commands. `rows` are the keys shown, in order, which a
/// reorder's position counts in. Errors go to the status line.
pub(crate) fn apply_events(app: &mut PhotocraftApp, events: Vec<PresetEvent<BrushKey>>, rows: &[BrushKey]) {
    for event in events {
        if let Some((id, params)) = command_of(app, event, rows) {
            if id == "tools.setBrush"
                && let Some(name) = params.get("preset").and_then(Value::as_str)
            {
                brush_tool_for_pick(app, name);
            }
            let moved = (id == "brush.presets.move").then(|| params["name"].as_str().map(str::to_string)).flatten();
            match app.run(id, params) {
                Ok(_) => {
                    if let Some(name) = moved {
                        announce_move(app, &name);
                    }
                }
                Err(e) => app.ui.status = e,
            }
        }
    }
}

/// Says where a moved preset now is, in its group and place, through the live region: a drag or a stacking key moves
/// a row the focus may not follow, and a move into another group can take it out of view.
fn announce_move(app: &PhotocraftApp, name: &str) {
    let presets = app.session.tools.presets.as_slice();
    let Some(parent) = parent_of(presets, name) else { return };
    let BrushKey::Folder { group, folder } = &parent else { return };
    let position = panel_layout(presets)
        .into_iter()
        .filter_map(|i| presets.get(i))
        .filter(|p| parent_of(presets, &p.name).as_ref() == Some(&parent))
        .position(|p| p.name == name);
    let Some(position) = position else { return };
    let place = folder.last().map_or_else(|| if group.is_empty() { UNGROUPED } else { group.as_str() }, String::as_str);
    let position = (position + 1).to_string();
    announce(
        app.ctx(),
        crate::i18n::fmt(tl!("{name} moved to {group}, position {position}."), &[("name", name), ("group", place), ("position", &position)]),
        Politeness::Polite,
    );
}

/// Picking a preset with a tool that has no brush (#17653) makes the Brush tool current first, so
/// the preset lands in a tool that can paint with it, as the reference application does. A tool that
/// already has the options-bar brush chip keeps it and takes the preset as before. The switch adds no
/// History state: it changes no document, and the pick stays the one journaled command.
///
/// Two picks do not switch: one naming a preset that is not in the list, because `tools.setBrush`
/// refuses it and promises a failed pick leaves the brush state intact, and one with no Brush slot on
/// the toolbar - a Brush hidden in Extra Tools is not there to switch to, as in #18237. It reads
/// `app.ui.tool` and not `tool_memory::selected`: only the panel and the picker call this, both from
/// a click in the Brushes panel or its picker, where no spring-loaded or pen-eraser tool is held.
fn brush_tool_for_pick(app: &mut PhotocraftApp, name: &str) {
    if crate::paint_mouse::has_brush_picker(app.ui.tool)
        || !app.session.tools.presets.iter().any(|p| p.name.eq_ignore_ascii_case(name))
        || !app.session.prefs().toolbar.layout().toolbar.iter().flatten().any(|n| n == "Brush")
    {
        return;
    }
    crate::tool_memory::select(app, crate::state::Tool::Brush);
    crate::paint_mouse::sync_tool_brush(app);
}

fn command_of(app: &PhotocraftApp, event: PresetEvent<BrushKey>, rows: &[BrushKey]) -> Option<(&'static str, Value)> {
    let presets = app.session.tools.presets.as_ref();
    match event {
        PresetEvent::Select { key: BrushKey::Preset(name), .. } => Some(("tools.setBrush", json!({ "preset": name }))),
        // The double click's first click already picked it.
        PresetEvent::Activate { key: BrushKey::Preset(name), .. } => {
            let current = app.session.tools.current_preset.as_deref().is_some_and(|c| c.eq_ignore_ascii_case(&name));
            (!current).then(|| ("tools.setBrush", json!({ "preset": name })))
        }
        PresetEvent::Rename { key, text, .. } => {
            let text = text.trim().to_string();
            match key {
                BrushKey::Preset(name) => (!text.is_empty() && text != name).then(|| ("brush.presets.rename", json!({ "name": name, "newName": text }))),
                BrushKey::Folder { group, folder } => {
                    let old = folder.last().unwrap_or(&group);
                    if text.is_empty() || text == *old {
                        return None;
                    }
                    let mut p = json!({ "group": group, "newName": text });
                    if !folder.is_empty() {
                        p["folder"] = json!(folder);
                    }
                    Some(("brush.presets.renameGroup", p))
                }
            }
        }
        PresetEvent::Delete(BrushKey::Preset(name)) => Some(("brush.presets.delete", json!({ "name": name }))),
        PresetEvent::Delete(BrushKey::Folder { group, folder }) => {
            let mut p = json!({ "group": group });
            if !folder.is_empty() {
                p["folder"] = json!(folder);
            }
            Some(("brush.presets.deleteGroup", p))
        }
        PresetEvent::MoveTo { key: BrushKey::Preset(name), group: BrushKey::Folder { group, folder }, .. } => {
            Some(("brush.presets.move", json!({ "name": name, "group": group, "folder": folder })))
        }
        // A drag is applied once, on its commit (or as a single `Set`).
        // Only the Brushes panel reorders (the picker has no drag), so its closed groups are the ones hiding rows. A
        // search opens every group.
        PresetEvent::Reorder(edit) if matches!(edit.phase(), Some(GesturePhase::Commit) | None) => {
            let state = &app.ui.brushes_panel;
            let closed: Vec<BrushKey> = if state.filtering() { Vec::new() } else { state.toggled.iter().cloned().collect() };
            reorder_command(presets, edit.value()?, rows, state.view == PresetView::Grid, &closed)
        }
        _ => None,
    }
}

/// Whether `k` is `root` or lies inside it.
fn inside(presets: &[BrushPreset], k: &BrushKey, root: &BrushKey) -> bool {
    let BrushKey::Folder { group: g, folder: f } = root else { return false };
    let at = match k {
        BrushKey::Folder { .. } => Some(k.clone()),
        BrushKey::Preset(name) => parent_of(presets, name),
    };
    matches!(at, Some(BrushKey::Folder { group, folder }) if group == *g && folder.starts_with(f))
}

/// Where the preset `name`, dropped at `to` among the `remaining` rows (every row in panel order, the moved ones out),
/// lands: the folder, and the index `brush.presets.move` takes, which counts the presets of the whole group in the
/// engine's order (`None`: the folder's end). `parent` is the folder the list names; the `grid` names none (#17658),
/// and a list drop without one (a top-level gap between groups) moves nothing, as before. The rows inside a `closed`
/// group are hidden, and the browser places a drop after them.
///
/// The row shown before the drop decides: after a group or folder header (open or closed) the preset goes first in it;
/// after a preset it goes after that preset, or before the preset shown next when that one is in an outer folder, so a
/// drop on a tile lands beside that tile and not in the folder above it. With no parent and no preset next, it goes
/// to the end of the folder of the preset before it.
pub(super) fn drop_place(
    presets: &[BrushPreset],
    name: &str,
    remaining: &[&BrushKey],
    to: usize,
    parent: Option<&BrushKey>,
    grid: bool,
    closed: &[BrushKey],
) -> Option<(BrushKey, Option<usize>)> {
    if parent.is_none() && !grid {
        return None;
    }
    let hidden = |k: &BrushKey| closed.iter().any(|c| c != k && inside(presets, k, c));
    let to = to.min(remaining.len());
    let shown_before = remaining[..to].iter().rposition(|k| !hidden(k))?;
    let next = remaining[to..].iter().find(|k| !hidden(k));
    let dest = match (parent, remaining[shown_before], next) {
        (Some(parent), _, _) => parent.clone(),
        (None, folder @ BrushKey::Folder { .. }, _) => folder.clone(),
        (None, BrushKey::Preset(_), Some(BrushKey::Preset(after))) => parent_of(presets, after)?,
        (None, BrushKey::Preset(before), _) => parent_of(presets, before)?,
    };
    let header = remaining[..to].iter().rposition(|k| **k == dest)?;
    // Right after the destination's own header the preset goes first, even past the hidden rows of a closed one.
    let from = if header == shown_before { header + 1 } else { to };
    let anchor = remaining[from..].iter().take_while(|k| inside(presets, k, &dest)).find_map(|k| match k {
        BrushKey::Preset(n) => Some(n),
        BrushKey::Folder { .. } => None,
    });
    // One header can show two stored groups (presets saved without a group and in "My Brushes"), and the engine counts
    // the index in one of them: the anchor's, which the moved preset joins. An append joins the group of the folder's
    // last preset in the engine's order, subfolders included (the panel can show a subfolder above a preset stored after
    // its first one), so it lands after that one.
    let stored = |n: &str| presets.iter().find(|p| p.name == n).map(|p| &p.group);
    let BrushKey::Folder { group: header_group, folder } = &dest else { return None };
    let Some(anchor) = anchor else {
        let last = presets.iter().rev().find(|p| p.name != name && inside(presets, &BrushKey::Preset(p.name.clone()), &dest)).map(|p| &p.group);
        return Some((BrushKey::Folder { group: last.unwrap_or(header_group).clone(), folder: folder.clone() }, None));
    };
    let group = stored(anchor)?;
    let index = presets.iter().filter(|p| p.name != name && p.group == *group).position(|p| p.name == *anchor)?;
    Some((BrushKey::Folder { group: group.clone(), folder: folder.clone() }, Some(index)))
}

/// The command of a reorder. `to` counts the rows left once the moved ones (a moved folder with
/// its presets) are taken out; the rows inside a `closed` group are hidden. The `grid` gives no parent.
fn reorder_command(presets: &[BrushPreset], mv: &ReorderMove<BrushKey>, rows: &[BrushKey], grid: bool, closed: &[BrushKey]) -> Option<(&'static str, Value)> {
    let remaining: Vec<&BrushKey> = rows.iter().filter(|k| !mv.keys.iter().any(|m| *k == m || inside(presets, k, m))).collect();
    let to = mv.to.min(remaining.len());
    match &mv.key {
        BrushKey::Preset(name) => {
            let (BrushKey::Folder { group, folder }, index) = drop_place(presets, name, &remaining, to, mv.parent.as_ref(), grid, closed)? else {
                return None;
            };
            let mut p = json!({ "name": name, "group": group, "folder": folder });
            if let Some(index) = index {
                p["index"] = json!(index);
            }
            Some(("brush.presets.move", p))
        }
        BrushKey::Folder { group, folder } => {
            let tail = &remaining[to..];
            let mut p = json!({ "group": group });
            if !folder.is_empty() {
                p["folder"] = json!(folder);
            }
            let held_by = folder.split_last().map(|(_, up)| BrushKey::Folder { group: group.clone(), folder: up.to_vec() });
            match mv.parent.as_ref() {
                None => {
                    let before = tail.iter().find_map(|k| match k {
                        BrushKey::Folder { group, folder } if folder.is_empty() => Some(group.clone()),
                        _ => None,
                    });
                    if folder.is_empty() {
                        p["before"] = json!(before);
                    } else {
                        // A nested folder goes out to the top level.
                        p["into"] = json!({});
                        if let Some(before) = before {
                            p["before"] = json!(before);
                        }
                    }
                }
                Some(parent @ BrushKey::Folder { group: pg, folder: pf }) => {
                    let before = tail.iter().find_map(|k| match k {
                        BrushKey::Folder { group, folder } if group == pg && folder.len() == pf.len() + 1 && folder.starts_with(pf) => folder.last().cloned(),
                        _ => None,
                    });
                    if held_by.as_ref() == Some(parent) {
                        p["before"] = json!(before);
                    } else {
                        p["into"] = json!({ "group": pg, "folder": pf });
                        if let Some(before) = before {
                            p["before"] = json!(before);
                        }
                    }
                }
                Some(BrushKey::Preset(_)) => return None,
            }
            Some(("brush.presets.moveGroup", p))
        }
    }
}

#[cfg(test)]
#[path = "brushes_settings_tab_tests.rs"]
mod brushes_settings_tab_tests;
#[cfg(test)]
#[path = "brushes_size_alert_tests.rs"]
mod brushes_size_alert_tests;
#[cfg(test)]
#[path = "brushes_size_curve_tests.rs"]
mod brushes_size_curve_tests;
#[cfg(test)]
#[path = "brushes_size_disabled_tests.rs"]
mod brushes_size_disabled_tests;
