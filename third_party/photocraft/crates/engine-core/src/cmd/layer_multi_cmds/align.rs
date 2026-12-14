use photocraft_doc::Layer;

use super::moves::{move_layers, with_links};
use super::selection::{selected, top_level};
use super::{Document, EngineError, LayerId, Rect, Result, Session, Value, bad, json};
use crate::damage::align_bounds;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Edge {
    Top,
    VCenter,
    Bottom,
    Left,
    HCenter,
    Right,
}

impl Edge {
    fn parse(k: &str) -> Option<Edge> {
        Some(match k {
            "topEdges" => Edge::Top,
            "verticalCenters" => Edge::VCenter,
            "bottomEdges" => Edge::Bottom,
            "leftEdges" => Edge::Left,
            "horizontalCenters" => Edge::HCenter,
            "rightEdges" => Edge::Right,
            _ => return None,
        })
    }
    fn vertical(self) -> bool {
        matches!(self, Edge::Top | Edge::VCenter | Edge::Bottom)
    }
    /// The edge's coordinate, doubled so centres stay integral.
    fn value2(self, r: &Rect) -> i64 {
        let (a, b) = if self.vertical() { (r.y0, r.y1) } else { (r.x0, r.x1) };
        match self {
            Edge::Top | Edge::Left => 2 * a as i64,
            Edge::Bottom | Edge::Right => 2 * b as i64,
            Edge::VCenter | Edge::HCenter => a as i64 + b as i64,
        }
    }
    fn delta(self, d: i32) -> (i32, i32) {
        if self.vertical() { (0, d) } else { (d, 0) }
    }
}

/// Keep layers that have content bounds, in the given order.
fn bounded_layers(doc: &Document, layers: Vec<LayerId>) -> Vec<(LayerId, Rect)> {
    layers.into_iter().filter_map(|id| Some((id, align_bounds(doc.layer(id)?, doc.bounds(), doc.pixel_format().sample)?))).collect()
}

/// The refusal for a selected layer whose position is locked, naming it (#18443). `lock_all` counts Lock All as well:
/// the command refuses it, while its menu state was not measured. The Background is locked in place by construction
/// and still takes part. A locked layer together with a pixel selection was not measured either: there only
/// `move_layers` refuses, when the layer would have to move.
pub(super) fn position_locked(doc: &Document, sel: &[LayerId], lock_all: bool) -> Option<String> {
    let held = sel.iter().filter_map(|id| doc.layer(*id)).find(|l| {
        let locks = doc.effective_locks(l.id);
        (locks.position || (lock_all && locks.all)) && !doc.is_background(l.id)
    })?;
    let pixel_selection = doc.selection.as_ref().is_some_and(|m| !m.content_bounds().is_empty());
    (!pixel_selection).then(|| format!("layer \"{}\" is position-locked", held.name))
}

pub(super) fn align(s: &mut Session, p: &Value, kind: &str) -> Result<Value> {
    let cmd = format!("layer.align.{kind}");
    let edge = Edge::parse(kind).ok_or_else(|| bad(&cmd, "unknown edge"))?;
    let sel = selected(s);
    let to = p.get("to").and_then(Value::as_str).unwrap_or("auto").to_string();
    let before = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    // Refused before anything moves, also when the locked layer would stay where it is.
    if let Some(refusal) = position_locked(&before, &sel, true) {
        return Err(EngineError::Other(refusal));
    }
    // The History state is named after the entry (#18283).
    let name = match edge {
        Edge::Top => "Align Top Edges",
        Edge::VCenter => "Align Vertical Centers",
        Edge::Bottom => "Align Bottom Edges",
        Edge::Left => "Align Left Edges",
        Edge::HCenter => "Align Horizontal Centers",
        Edge::Right => "Align Right Edges",
    };
    let moved = s.edit(name, |doc, _| {
        let roots = top_level(doc, &sel);
        if roots.len() != sel.len() {
            return Err(EngineError::Other("a group cannot be aligned together with one of its own descendants".into()));
        }
        let items = bounded_layers(doc, roots);
        if items.is_empty() {
            return Err(EngineError::Other("the selected layers have no content to align".into()));
        }
        // The selection, when the layers align to it.
        let mut reference = None;
        let target = match to.as_str() {
            "canvas" => doc.bounds(),
            "selection" => {
                reference = doc.selection.as_ref();
                reference.map(|m| m.content_bounds()).ok_or_else(|| EngineError::Other("there is no selection to align to".into()))?
            }
            "auto" | "layers" => match (&doc.selection, sel.len()) {
                // Photoshop: with an active selection, the layers align to its bounds (Layer › Align
                // Layers to Selection), however many are selected.
                (Some(m), _) if to == "auto" && !m.content_bounds().is_empty() => {
                    reference = Some(m);
                    m.content_bounds()
                }
                // One layer with no selection aligns to the canvas (otherwise it would align to
                // itself), or to the artboard it sits in, as in Photoshop (#7945).
                (None, 1) if to == "auto" => items.first().map_or_else(|| doc.bounds(), |(id, _)| board_or_canvas(doc, *id)),
                _ => items.iter().fold(Rect::EMPTY, |a, (_, b)| a.union(b)),
            },
            other => return Err(bad(&cmd, format!("`to` must be auto|layers|selection|canvas, not `{other}`"))),
        };
        if target.is_empty() {
            return Err(EngineError::Other("nothing to align to".into()));
        }
        if matches!(edge, Edge::Left | Edge::Right) && sel.iter().filter_map(|id| doc.layer(*id)).any(has_position_locked_descendant) {
            // Left and Right Edges still record their History step when a group cannot move.
            return Ok(0);
        }
        let t2 = edge.value2(&target);
        // A centre can fall on a half pixel, which rounds towards +x / +y (#18282). A selection that is not a plain
        // rectangle was not measured as the reference and keeps rounding the other way.
        let half_pixel = items.iter().any(|(_, r)| (t2 - edge.value2(r)) % 2 != 0);
        let round_up = !(half_pixel && reference.is_some_and(|m| !plain_rectangle(m, target)));
        let moves: Vec<(LayerId, i32, i32)> = items
            .iter()
            .flat_map(|(id, r)| {
                let d = (t2 - edge.value2(r) + i64::from(round_up)).div_euclid(2) as i32;
                let (dx, dy) = edge.delta(d);
                // Linked layers travel with the layer they are linked to.
                with_links(doc, &[*id]).into_iter().map(move |l| (l, dx, dy))
            })
            .collect();
        let moves = dedup_moves(doc, moves);
        move_layers(doc, &before, &moves)?;
        Ok(moves.iter().filter(|m| m.1 != 0 || m.2 != 0).count())
    })?;
    Ok(json!({"moved": moved}))
}

fn has_position_locked_descendant(layer: &Layer) -> bool {
    layer.children().is_some_and(|children| children.iter().any(|child| child.locks.position || child.locks.all || has_position_locked_descendant(child)))
}

/// Whether a selection selects every pixel of its bounds fully: a rectangle with hard edges.
fn plain_rectangle(mask: &photocraft_raster::Surface, bounds: Rect) -> bool {
    let mut row = vec![0.0; bounds.width() as usize];
    (bounds.y0..bounds.y1).all(|y| {
        mask.sample_row_strided(y, bounds.x0, 1, 0, &mut row);
        row.iter().all(|v| *v >= 1.0)
    })
}

/// The bounds a lone layer aligns to: the artboard holding it, else the canvas. An artboard
/// itself aligns to the canvas.
fn board_or_canvas(doc: &Document, id: LayerId) -> Rect {
    doc.artboard_of(id).filter(|board| *board != id).and_then(|board| doc.layer(board)?.artboard().map(|a| a.rect)).unwrap_or_else(|| doc.bounds())
}

/// One move per layer (first wins), skipping layers nested in another moved layer.
fn dedup_moves(doc: &Document, moves: Vec<(LayerId, i32, i32)>) -> Vec<(LayerId, i32, i32)> {
    let mut out: Vec<(LayerId, i32, i32)> = Vec::new();
    for m in moves {
        if !out.iter().any(|o| o.0 == m.0) {
            out.push(m);
        }
    }
    let ids: Vec<LayerId> = out.iter().map(|m| m.0).collect();
    let keep = top_level(doc, &ids);
    out.retain(|m| keep.contains(&m.0));
    out
}

pub(super) fn distribute(s: &mut Session, kind: &str) -> Result<Value> {
    let sel = selected(s);
    let kind = kind.to_string();
    let before = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let moved = s.edit("Distribute", |doc, _| {
        let mut items = bounded_layers(doc, top_level(doc, &sel));
        if items.len() < 3 {
            return Err(EngineError::Other("distributing needs three or more layers with content".into()));
        }
        let n = items.len();
        let mut moves = Vec::new();
        match kind.as_str() {
            "horizontally" | "vertically" => {
                // Equal gaps between neighbours; the outermost layers stay put.
                let v = kind == "vertically";
                let lo = |r: &Rect| if v { r.y0 } else { r.x0 } as i64;
                let hi = |r: &Rect| if v { r.y1 } else { r.x1 } as i64;
                items.sort_by_key(|(_, r)| (lo(r) + hi(r), lo(r)));
                let span = hi(&items[n - 1].1) - lo(&items[0].1);
                let total: i64 = items.iter().map(|(_, r)| hi(r) - lo(r)).sum();
                let gap = (span - total) as f64 / (n - 1) as f64;
                let mut cursor = lo(&items[0].1) as f64;
                for (id, r) in &items {
                    let want = cursor.round() as i64;
                    let d = (want - lo(r)) as i32;
                    moves.push(if v { (*id, 0, d) } else { (*id, d, 0) });
                    cursor += (hi(r) - lo(r)) as f64 + gap;
                }
            }
            k => {
                let edge = Edge::parse(k).ok_or_else(|| bad("layer.distribute", format!("unknown kind `{k}`")))?;
                items.sort_by_key(|(_, r)| edge.value2(r));
                let (first, last) = (edge.value2(&items[0].1) as f64, edge.value2(&items[n - 1].1) as f64);
                for (i, (id, r)) in items.iter().enumerate() {
                    let want2 = first + (last - first) * i as f64 / (n - 1) as f64;
                    let d = ((want2 - edge.value2(r) as f64) / 2.0).round() as i32;
                    let (dx, dy) = edge.delta(d);
                    moves.push((*id, dx, dy));
                }
            }
        }
        let moves: Vec<_> = moves.into_iter().flat_map(|(id, dx, dy)| with_links(doc, &[id]).into_iter().map(move |l| (l, dx, dy))).collect();
        let moves = dedup_moves(doc, moves);
        move_layers(doc, &before, &moves)?;
        Ok(moves.iter().filter(|m| m.1 != 0 || m.2 != 0).count())
    })?;
    Ok(json!({"moved": moved}))
}

#[cfg(test)]
#[path = "align_group_own_child_tests.rs"]
mod align_group_own_child_tests;

#[cfg(test)]
#[path = "align_history_names_tests.rs"]
mod align_history_names_tests;

#[cfg(test)]
#[path = "align_group_locked_child_tests.rs"]
mod align_group_locked_child_tests;

#[cfg(test)]
#[path = "align_half_pixel_tests.rs"]
mod align_half_pixel_tests;

#[cfg(test)]
#[path = "align_position_lock_enabled_tests.rs"]
mod align_position_lock_enabled_tests;
