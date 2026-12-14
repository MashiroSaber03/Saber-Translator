//! Layers panel disclosure state: expanding and collapsing layer groups (#126).
//!
//! A group's open/closed state is document data ([`photocraft_doc::Group::expanded`], the PSD
//! section divider's open/closed folder type, saved in `.pcraft` too) but, as in Photoshop,
//! toggling it is a view change: no history step, and a clean document stays clean. The panel's
//! Collapse All Groups is the one exception: it adds a single `Collapse All Groups` history step
//! (#17363), so one undo reopens the groups that were open.

use std::sync::Arc;

use photocraft_doc::{Layer, LayerContent, LayerId};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const ID: &str = "layer.setExpanded";

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: ID.into(), msg: msg.into() }
}

fn has_group(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    // Groups hold every nested group, so a document with any group has one at the top level.
    if d.doc.layers.iter().any(|l| l.is_group()) { Ok(()) } else { Err("the document has no layer groups".into()) }
}

fn opt_bool(p: &Value, key: &str) -> Result<Option<bool>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_bool().map(Some).ok_or_else(|| bad(format!("`{key}` must be true or false"))),
    }
}

fn set_all(layers: &mut [Layer], expanded: bool) -> usize {
    let mut n = 0;
    for l in layers {
        if let LayerContent::Group(g) = &mut l.content {
            g.expanded = expanded;
            n += 1 + set_all(&mut g.children, expanded);
        }
    }
    n
}

/// Whether any group but `skip`, at any depth, is closed: the arrow menu then offers Open Other Groups.
/// Frames are one row that stays closed, so they are not counted.
fn other_closed(layers: &[Layer], skip: LayerId) -> bool {
    layers.iter().any(|l| match &l.content {
        LayerContent::Group(_) if l.frame.is_some() => false,
        LayerContent::Group(g) => (l.id != skip && !g.expanded) || other_closed(&g.children, skip),
        _ => false,
    })
}

/// Sets every group but `skip` to `expanded`, nested ones too (also those inside `skip`); `skip` keeps its state.
/// Frames are left alone: the panel shows a frame as one row, and an open frame would let its hidden child take
/// the selection ([`crate::layer_multi_cmds::deletion_neighbours`]).
fn set_others(layers: &mut [Layer], skip: LayerId, expanded: bool) -> usize {
    let mut n = 0;
    for l in layers {
        let id = l.id;
        if l.frame.is_some() {
            continue;
        }
        if let LayerContent::Group(g) = &mut l.content {
            if id != skip {
                g.expanded = expanded;
                n += 1;
            }
            n += set_others(&mut g.children, skip, expanded);
        }
    }
    n
}

/// `{"layer":id?,"expanded":bool?,"all":bool?}`: open or close a group (no `expanded`: toggle).
/// With `all`, every group in the document takes the new state (Photoshop's ⌥-click on a
/// disclosure triangle); without a layer, `all` toggles from "any group open". Without a layer,
/// closing every group is the panel's Collapse All Groups: one `Collapse All Groups` history
/// step (#17363); the row-addressed form and a single toggle stay view changes. With `others`,
/// every group but the layer takes the new state, the arrow menu's Open Other Groups / Close All
/// Other Groups (#17358); without `expanded` they open when any of them is closed. A view change.
fn set_expanded(s: &mut Session, p: &Value) -> Result<Value> {
    let want = opt_bool(p, "expanded")?;
    let all = opt_bool(p, "all")?.unwrap_or(false);
    let others = opt_bool(p, "others")?.unwrap_or(false);
    if all && others {
        return Err(bad("`all` and `others` cannot be combined"));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let layer = match p.get("layer") {
        None | Some(Value::Null) if all => None,
        None | Some(Value::Null) => Some(st.active_layer.ok_or_else(|| bad("no layer given and no active layer"))?),
        Some(v) => Some(LayerId(v.as_u64().ok_or_else(|| bad("`layer` must be a layer id"))?)),
    };
    let current = match layer {
        Some(id) => match &st.doc.layer(id).ok_or(EngineError::NoLayer(id))?.content {
            LayerContent::Group(g) => g.expanded,
            _ => return Err(bad(format!("layer {} is not a group", id.0))),
        },
        None => st.doc.walk().iter().any(|(_, _, l)| matches!(&l.content, LayerContent::Group(g) if g.expanded)),
    };
    if others {
        let id = layer.ok_or_else(|| bad("no layer"))?;
        let expanded = want.unwrap_or_else(|| other_closed(&st.doc.layers, id));
        let st = s.active_mut().ok_or(EngineError::NoDocument)?;
        let changed = set_others(&mut Arc::make_mut(st.doc_mut()).layers, id, expanded);
        return Ok(json!({"expanded": expanded, "groups": changed}));
    }
    let expanded = want.unwrap_or(!current);
    if all && layer.is_none() && !expanded && current {
        // The panel's Collapse All Groups, unlike any other use of this command: one history
        // step named like the menu entry, so one undo reopens the groups that were open.
        // `current` here means "some group is open"; over an already-closed tree the command
        // stays the no-op view change it is today and records no empty step.
        let changed = s.edit("Collapse All Groups", |doc, _| Ok(set_all(&mut doc.layers, false)))?;
        return Ok(json!({"expanded": expanded, "groups": changed}));
    }
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    // Copy-on-write: history snapshots keep their own state (layers share tiles, so this is cheap).
    let doc = Arc::make_mut(st.doc_mut());
    let changed = if all {
        set_all(&mut doc.layers, expanded)
    } else {
        let id = layer.ok_or_else(|| bad("no layer"))?;
        match doc.layer_mut(id).map(|l| &mut l.content) {
            Some(LayerContent::Group(g)) => {
                g.expanded = expanded;
                1
            }
            _ => return Err(EngineError::NoLayer(id)),
        }
    };
    if current
        && !expanded
        && !all
        && let Some(group) = layer
    {
        let index = st.doc.layers.index();
        if let Some(path) = index.path(group) {
            let is_descendant = |id| id != group && index.path(id).is_some_and(|candidate| candidate.starts_with(path));
            let selected = st.selected_layers();
            // For the measured mixed selection, keep the selected layers outside the group
            // and replace the hidden descendants with the group's row.
            if selected.iter().copied().any(is_descendant) && selected.iter().copied().any(|id| id != group && !is_descendant(id)) {
                let mut selection = st.selection().to_vec();
                selection.retain(|&id| !is_descendant(id));
                if !selection.contains(&group) {
                    selection.push(group);
                }
                let visible = |id| if is_descendant(id) { group } else { id };
                let active = st.active_layer.map(visible);
                let anchor = st.layer_anchor.map(visible);
                s.restore_layer_selection(active, &selection, anchor)?;
            }
        }
    }
    Ok(json!({"expanded": expanded, "groups": changed}))
}

#[cfg(test)]
#[path = "group_collapse_selection_tests.rs"]
mod group_collapse_selection_tests;

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: ID,
        label: "Expand/Collapse Group",
        menu: &[],
        shortcut: None,
        params: r##"{"layer":id?,"expanded":bool?,"all":bool?,"others":bool?} (no expanded: toggle; all: every group; others: every group but the layer, no expanded: open when one of them is closed; the layer-less close-all is the panel's Collapse All Groups, one undo step; a single or row-addressed toggle is not)"##,
        enabled: has_group,
        run: set_expanded,
        journal: false,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> (Session, u64, u64) {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("layer.new.layer", json!({"name": "deep"})).unwrap();
        let inner = s.execute("layer.groupLayers", json!({"name": "inner"})).unwrap()["layer"].as_u64().unwrap();
        let outer = s.execute("layer.groupLayers", json!({"layer": inner, "name": "outer"})).unwrap()["layer"].as_u64().unwrap();
        // The tests start from both open.
        s.execute(ID, json!({"all": true, "expanded": true})).unwrap();
        (s, inner, outer)
    }

    fn expanded(s: &Session, id: u64) -> bool {
        matches!(&s.active().unwrap().doc.layer(LayerId(id)).unwrap().content, LayerContent::Group(g) if g.expanded)
    }

    #[test]
    fn toggles_one_group_without_history_or_dirtying() {
        let (mut s, inner, outer) = session();
        let st = s.active_mut().unwrap();
        st.saved_revision = st.revision;
        let undo_steps = s.active().unwrap().history.entries().len();
        assert!(expanded(&s, inner) && expanded(&s, outer));
        let (revision, view) = s.active_tracked().map(|st| (st.revision, st.revision())).unwrap();
        assert_eq!(s.execute(ID, json!({"layer": inner})).unwrap()["expanded"], false);
        let st = s.active_tracked().unwrap();
        assert!(st.revision == revision && st.revision() != view, "the tracked revision only: the Layers panel's rows follow it");
        assert!(!expanded(&s, inner) && expanded(&s, outer));
        assert_eq!(s.active().unwrap().history.entries().len(), undo_steps, "no history step");
        assert_eq!(s.active().unwrap().saved_revision, s.active().unwrap().revision, "still clean");
        s.execute(ID, json!({"layer": inner, "expanded": true})).unwrap();
        assert!(expanded(&s, inner));
        // The inspect JSON reports it.
        s.execute(ID, json!({"layer": outer, "expanded": false})).unwrap();
        assert_eq!(s.execute("document.inspect", json!({})).unwrap()["layers"][0]["expanded"], false);
    }

    #[test]
    fn all_sets_every_group() {
        let (mut s, inner, outer) = session();
        s.execute(ID, json!({"layer": outer, "all": true})).unwrap();
        assert!(!expanded(&s, inner) && !expanded(&s, outer));
        assert_eq!(s.execute(ID, json!({"all": true})).unwrap()["groups"], 2);
        assert!(expanded(&s, inner) && expanded(&s, outer));
    }

    #[test]
    fn others_leaves_frames_closed() {
        let (mut s, inner, outer) = session();
        let pixels = s.execute("layer.new.layer", json!({"name": "framed"})).unwrap()["layer"].as_u64().unwrap();
        // A frame takes a layer with ink: an empty one has nothing to crop its smart object to.
        s.edit("ink", |doc, _| {
            let fmt = doc.pixel_format();
            let surface = doc.layer_mut(LayerId(pixels)).and_then(Layer::surface_mut).ok_or(EngineError::NoLayer(LayerId(pixels)))?;
            surface.fill_rect(photocraft_geom::Rect::new(0, 0, 8, 8), &photocraft_raster::from_rgba(&fmt, [0.2, 0.4, 0.8, 1.0]));
            Ok(())
        })
        .unwrap();
        let frame = s.execute("layer.new.frame", json!({"x": 0, "y": 0, "width": 8, "height": 8, "layer": pixels})).unwrap()["layer"].as_u64().unwrap();
        assert!(!expanded(&s, frame), "a frame starts as one closed row");
        s.execute(ID, json!({"layer": inner, "others": true, "expanded": true})).unwrap();
        assert!(expanded(&s, outer) && !expanded(&s, frame), "Open Other Groups opens groups, not frames");
        // With every real group open, the closed frame does not make the toggle open again.
        assert_eq!(s.execute(ID, json!({"layer": outer, "others": true})).unwrap()["expanded"], false);
        assert!(!expanded(&s, inner) && !expanded(&s, frame));
    }

    #[test]
    fn bad_params_fail_gracefully() {
        let (mut s, _, _) = session();
        let bg = s.active().unwrap().doc.layers[0].id.0;
        for p in [
            json!({"layer": bg}),
            json!({"layer": u64::MAX}),
            json!({"layer": "x"}),
            json!({"layer": -1}),
            json!({"expanded": "yes", "all": true}),
            json!({"all": 3}),
            json!({"layer": bg, "others": true}),
            json!({"others": 1}),
            json!({"all": true, "others": true}),
        ] {
            assert!(s.execute(ID, p.clone()).is_err(), "{p}");
        }
        let mut empty = crate::session();
        assert!(empty.execute(ID, json!({})).is_err());
        empty.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        assert!(empty.execute(ID, json!({"all": true})).is_err(), "no groups: disabled");
    }
}
