use std::collections::HashMap;

use photocraft_doc::Locks;

use super::selection::{reselect, selected, top_level};
use super::{Document, EngineError, Layer, LayerContent, LayerId, PixelFormat, Result, Session, Value, bad, json};

// ---------- structural commands ----------

/// Set an explicit link state idempotently, or toggle when omitted, with singleton cleanup and Undo.
pub(super) fn link_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let requested = match p.get("linked") {
        None => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(_) => return Err(bad("layer.linkLayers", "`linked` must be true or false")),
    };
    let sel = selected(s);
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let groups = sel.iter().map(|id| doc.layer(*id).map(|l| l.link_group).ok_or(EngineError::NoLayer(*id))).collect::<Result<Vec<_>>>()?;
    let first = groups.first().copied().flatten();
    let same_group = first.is_some() && groups.iter().all(|group| *group == first);
    // A recorded Link/Unlink is an operation, not the UI's state-dependent toggle.
    // An explicit repeat must neither allocate a group nor add an undo entry.
    let linked_group = same_group && doc.walk().iter().filter(|(_, _, layer)| layer.link_group == first).take(2).count() == 2;
    if requested == Some(true) && linked_group || requested == Some(false) && groups.iter().all(Option::is_none) {
        return Ok(json!({"linked": requested == Some(true)}));
    }
    let label = if requested == Some(false) { "Unlink Layers" } else { "Link Layers" };
    let linked = s.edit(label, |doc, _| {
        // Already one link group (or a single linked layer): unlink, like Photoshop's toggle.
        let unlink = requested.map_or(same_group, |linked| !linked) || sel.len() < 2;
        // A loaded file can store any id up to u64::MAX, so the new id must not be a bare
        // max + 1 (#961). Unlinking needs no new id at all.
        let next = if unlink { None } else { Some(doc.unused_link_group().ok_or_else(|| bad("layer.linkLayers", "no free link group id is left"))?) };
        for id in &sel {
            let l = doc.layer_mut(*id).ok_or(EngineError::NoLayer(*id))?;
            l.link_group = next;
        }
        // A group left with a single member is no longer a link.
        let mut counts = std::collections::HashMap::<u64, usize>::new();
        for (_, _, l) in doc.walk() {
            if let Some(g) = l.link_group {
                *counts.entry(g).or_default() += 1;
            }
        }
        let lonely: Vec<LayerId> =
            doc.walk().iter().filter(|(_, _, l)| l.link_group.is_some_and(|g| counts.get(&g).is_some_and(|&c| c < 2))).map(|(_, _, l)| l.id).collect();
        for id in lonely {
            if let Some(l) = doc.layer_mut(id) {
                l.link_group = None;
            }
        }
        Ok(!unlink)
    })?;
    Ok(json!({"linked": linked}))
}

pub(super) fn lock_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let sel = selected(s);
    let keys = ["transparency", "pixels", "position", "artboard", "all"];
    let given: Vec<(&str, bool)> = keys.iter().filter_map(|k| Some((*k, p.get(*k)?.as_bool()?))).collect();
    s.edit("Lock Layers", |doc, _| {
        // No explicit locks: toggle "lock all" (on unless every selected layer is already locked).
        let all_locked = sel.iter().all(|id| doc.layer(*id).is_some_and(|l| l.locks.all));
        let given: Vec<(&str, bool)> = if given.is_empty() { vec![("all", !all_locked)] } else { given.clone() };
        for id in &sel {
            let l = doc.layer_mut(*id).ok_or(EngineError::NoLayer(*id))?;
            for (k, v) in &given {
                l.locks.set(k, *v);
            }
        }
        Ok(())
    })?;
    Ok(json!({"layers": sel.len()}))
}

pub(super) fn rename_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let name = p.get("name").and_then(Value::as_str).filter(|n| !n.trim().is_empty()).ok_or_else(|| bad("layer.renameLayer", "missing `name`"))?.to_string();
    let id = crate::commands::layer_param(s, p)?;
    s.edit("Name Change", |doc, _| {
        doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?.name.clone_from(&name);
        Ok(())
    })?;
    crate::type_cmds::note_typed_name(s, id, &name);
    Ok(Value::Null)
}

pub(super) fn reverse(s: &mut Session) -> Result<Value> {
    let sel = selected(s);
    s.edit("Reverse", |doc, _| {
        let background = crate::background_cmds::background_id(doc);
        let ids = top_level(doc, &sel);
        if ids.len() < 2 {
            return Err(EngineError::Other("select two or more layers to reverse".into()));
        }
        let paths: Vec<Vec<usize>> = ids.iter().map(|id| doc.path_of(*id).ok_or(EngineError::NoLayer(*id))).collect::<Result<_>>()?;
        let layers: Vec<Layer> = ids.iter().map(|id| doc.layer(*id).cloned().ok_or(EngineError::NoLayer(*id))).collect::<Result<_>>()?;
        // Slots are disjoint (no layer is nested in another), so writing whole layers back to the
        // same paths never shifts another slot.
        for (path, l) in paths.iter().zip(layers.into_iter().rev()) {
            *doc.layer_at_mut(path).ok_or_else(|| EngineError::Other("layer tree changed".into()))? = l;
        }
        crate::background_cmds::keep_background_at_bottom(background, doc)
    })?;
    Ok(Value::Null)
}

/// Refuses an edit that left `doc` nested deeper than [`photocraft_doc::MAX_GROUP_DEPTH`]
/// groups. Called at the end of a `Session::edit` closure, so an `Err` leaves the document and
/// history untouched.
pub(crate) fn check_group_depth(doc: &Document, what: &str) -> Result<()> {
    if doc.max_group_depth() > photocraft_doc::MAX_GROUP_DEPTH {
        return Err(EngineError::Other(format!("{what} would nest layers deeper than {} groups", photocraft_doc::MAX_GROUP_DEPTH)));
    }
    Ok(())
}

/// Grouping is unavailable in an Indexed Color document, whose one layer can't go into a group
/// (#20028). Bitmap and Multichannel were not measured and keep today's behaviour.
fn not_indexed(s: &Session) -> std::result::Result<(), String> {
    match s.active().ok_or("no document open")?.doc.mode {
        photocraft_color::ColorMode::Indexed => Err("not available in Indexed Color mode".into()),
        _ => Ok(()),
    }
}

/// Group Layers (⌘G) needs a layer and refuses an Indexed Color document (#20028).
pub(crate) fn can_group_layers(s: &Session) -> std::result::Result<(), String> {
    super::has_layer(s)?;
    not_indexed(s)
}

/// Group from Layers is greyed while the Background or an artboard is among the selected layers,
/// as in the menus (#14709, #18190), and in an Indexed Color document (#20028).
pub(super) fn can_group_from_layers(s: &Session) -> std::result::Result<(), String> {
    can_group_layers(s)?;
    let d = s.active().ok_or("no document open")?;
    if d.selected_layers().iter().any(|id| d.doc.is_background(*id)) {
        return Err("the Background layer can't go into a group".into());
    }
    if d.selected_layers().iter().any(|id| d.doc.layer(*id).is_some_and(|l| l.artboard().is_some())) {
        return Err("artboards can't go into a group".into());
    }
    Ok(())
}

/// Group from Layers opens a group made from one target and refuses to group the Background (#14709).
pub(super) fn group_from_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let ids = match crate::commands::explicit_layer(s, p)? {
        Some(id) => vec![id],
        None => selected(s),
    };
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    if ids.iter().any(|id| doc.is_background(*id)) {
        return Err(EngineError::Other("the Background layer can't go into a group".into()));
    }
    group_layers_with(s, p, &ids, true)
}

/// Group Layers (⌘G) moves the explicit layer or the selection into a new group: open when it
/// holds one layer or group, collapsed for a multi-selection (#18492).
pub fn group_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let ids = match crate::commands::explicit_layer(s, p)? {
        Some(id) => vec![id],
        None => selected(s),
    };
    group_layers_with(s, p, &ids, false)
}

/// Creates the group at the topmost target, preserving layer order and applying the dialog's
/// options in the same history step.
fn group_layers_with(s: &mut Session, p: &Value, ids: &[LayerId], from_layers: bool) -> Result<Value> {
    if ids.is_empty() {
        return Err(EngineError::Other("no layer selected".into()));
    }
    let opts = crate::group_options::GroupOptions::parse("layer.groupLayers", p)?;
    // Both commands open the group when it holds one layer or group (#18492).
    let expanded = ids.len() == 1;
    let history_label = if from_layers { "Create Group from Layers" } else { "Group Layers" };
    let gid = s.edit(history_label, |doc, active| {
        // A base takes the layers clipped to it into the group, still clipped, whether they were
        // selected or not; a clipped layer that goes in without its base is released, as in the
        // reference application (#14713).
        let selected_roots = top_level(doc, ids);
        let mut ids = selected_roots.clone();
        for &id in &selected_roots {
            ids.extend(crate::clip_group::clipped_to(doc, id));
        }
        let ids = top_level(doc, &ids);
        let release: Vec<LayerId> = ids
            .iter()
            .copied()
            .filter(|&id| doc.layer(id).is_some_and(|l| l.clipped) && crate::clip_group::base_of(doc, id).is_none_or(|base| !ids.contains(&base)))
            .collect();
        // Artboards stay at the top level: inside a group they would stop being boards.
        if ids.iter().any(|id| doc.layer(*id).is_some_and(|l| l.artboard().is_some())) {
            return Err(EngineError::Other("artboards can't go into a group".into()));
        }
        let top = *ids.last().ok_or(EngineError::NoLayer(LayerId(0)))?;
        let mut carried_locks = HashMap::new();
        if from_layers {
            // Only ancestors the selected layer leaves become own locks. Shared ancestors still
            // supply their inherited locks, including when the new group is nested below them.
            let insertion_path = doc.insertion_path(top).ok_or(EngineError::NoLayer(top))?;
            let (_, destination) = insertion_path.split_last().ok_or(EngineError::NoLayer(top))?;
            for id in selected_roots {
                let path = doc.path_of(id).ok_or(EngineError::NoLayer(id))?;
                let (_, parents) = path.split_last().ok_or(EngineError::NoLayer(id))?;
                let shared = parents.iter().zip(destination).take_while(|(old, new)| old == new).count();
                let locks = (shared + 1..=parents.len())
                    .filter_map(|depth| doc.layer_at(&parents[..depth]))
                    .fold(Locks::default(), |locks, layer| locks.union(layer.locks));
                if locks.any() {
                    carried_locks.insert(id, locks);
                }
            }
        }
        let name = opts.name.clone().unwrap_or_else(|| doc.next_layer_name("Group"));
        let mut group = Layer::group(name, vec![]);
        if let LayerContent::Group(g) = &mut group.content {
            g.expanded = expanded;
        }
        let gid = doc.insert_above(Some(top), group);
        let mut children = Vec::with_capacity(ids.len());
        for id in &ids {
            let mut child = doc.remove(*id).ok_or(EngineError::NoLayer(*id))?;
            if let Some(&locks) = carried_locks.get(id) {
                child.locks = child.locks.union(locks);
            }
            children.push(child);
        }
        for child in children.iter_mut().filter(|l| release.contains(&l.id)) {
            child.clipped = false;
        }
        let group = doc.layer_mut(gid).ok_or(EngineError::NoLayer(gid))?;
        *group.children_mut().ok_or(EngineError::NoLayer(gid))? = children;
        opts.apply(group, !from_layers);
        check_group_depth(doc, "Group Layers")?;
        *active = Some(gid);
        Ok(gid)
    })?;
    reselect(s, vec![gid], Some(gid));
    Ok(json!({ "layer": gid.0 }))
}

pub(super) fn merge_layers(s: &mut Session) -> Result<Value> {
    let sel = selected(s);
    if sel.len() < 2 {
        // ⌘E on a lone clip base is Merge Clipping Mask (#18481); on a lone group, Photoshop's Merge Group (#3832); on a
        // layer, Merge Down.
        if let Some(&id) = sel.first()
            && s.active().is_some_and(|d| merges_clipping_mask(&d.doc, id))
        {
            return merge_clipping_mask(s, id);
        }
        if let Some(&id) = sel.first()
            && s.active().and_then(|d| d.doc.layer(id)).is_some_and(|l| matches!(l.content, LayerContent::Group(_)))
        {
            return s.execute("layer.mergeGroup", json!({ "layer": id.0 }));
        }
        return s.execute("layer.mergeDown", json!({}));
    }
    let mid = s.edit("Merge Layers", |doc, active| {
        let ids = top_level(doc, &sel);
        let lowest_id = *ids.first().ok_or_else(|| EngineError::Other("Merge Layers needs two or more layers".into()))?;
        let is_background = doc.is_background(lowest_id);

        let mut solo = doc.clone();
        solo.layers = ids.iter().filter_map(|id| doc.layer(*id)).filter(|l| l.visible).cloned().collect();
        if solo.layers.is_empty() {
            return Err(EngineError::Other("the selected layers are all hidden".into()));
        }

        if is_background {
            let base = doc.layer(lowest_id).ok_or(EngineError::NoLayer(lowest_id))?.clone();
            let fmt = doc.pixel_format();
            let mut merged = Layer::raster(base.name.clone(), fmt);
            merged.locks = base.locks;
            merged.label = base.label;
            merged.id = lowest_id;
            merged.blend = base.blend;
            merged.opacity = 1.0;
            *crate::pixels_mut(&mut merged)? = crate::pixels::composite_layers(&solo, fmt, None);
            for id in &ids[1..] {
                doc.remove(*id);
            }
            *doc.layer_mut(lowest_id).ok_or(EngineError::NoLayer(lowest_id))? = merged;
            *active = Some(lowest_id);
            Ok(lowest_id)
        } else {
            let top_id = *ids.last().ok_or_else(|| EngineError::Other("Merge Layers needs two or more layers".into()))?;
            let top = doc.layer(top_id).ok_or(EngineError::NoLayer(top_id))?.clone();
            let fmt = doc.pixel_format();
            let fmt = PixelFormat::new(fmt.mode, fmt.sample, true);
            let mut merged = Layer::raster(top.name.clone(), fmt);
            merged.locks = top.locks;
            merged.label = top.label;
            // Clipped layers of one chain merge into a layer still clipped to their base. Clipped
            // layers of different chains don't: the result, at the top one's slot, would clip the
            // lower chain's pixels to the upper chain's base.
            let base = crate::clip_group::base_of(doc, top_id);
            merged.clipped = base.is_some() && solo.layers.iter().all(|l| l.clipped && crate::clip_group::base_of(doc, l.id) == base);
            *crate::pixels_mut(&mut merged)? = crate::pixels::composite_layers_uncropped(&solo, fmt);
            // The result keeps the top layer's identity, as the reference does, so the History
            // Brush and Fill › History match it to the top layer in older states (#17802). Merges
            // with a hidden, clipped or group layer were not measured and keep a fresh id.
            let plain = ids.iter().filter_map(|id| doc.layer(*id)).all(|l| l.visible && !l.clipped && !matches!(l.content, LayerContent::Group(_)));
            if plain {
                merged.id = top_id;
            }
            let mid = merged.id;
            // Hidden selected layers are discarded, as in Photoshop.
            for id in &ids[..ids.len() - 1] {
                doc.remove(*id);
            }
            *doc.layer_mut(top_id).ok_or(EngineError::NoLayer(top_id))? = merged;
            *active = Some(mid);
            Ok(mid)
        }
    })?;
    reselect(s, vec![mid], Some(mid));
    Ok(json!({ "layer": mid.0 }))
}

/// `⌘E` on `id` alone is Merge Clipping Mask: a visible pixel-bearing top-level layer with layers clipped to it. A base
/// inside a group, with a layer or vector mask or effects, a group or an adjustment layer as the base, and a hidden base
/// were not measured (#18481) and keep Merge Down or Merge Group. So does a base whose Fill, Blend If, Advanced Blending
/// or excluded channels the merged layer could not carry without changing the composite (review of #18858).
pub fn merges_clipping_mask(doc: &Document, id: LayerId) -> bool {
    let Some(l) = doc.layer(id) else { return false };
    doc.path_of(id).is_some_and(|p| p.len() == 1)
        && l.visible
        && l.mask.is_none()
        && l.vector_mask.is_none()
        && l.effects.items.is_empty()
        && l.fill_opacity >= 1.0
        && l.blend_if.is_default()
        && l.advanced.is_default()
        && l.excluded_channels == 0
        && !matches!(l.content, LayerContent::Group(_) | LayerContent::Adjustment(_))
        && !crate::clip_group::clipped_to(doc, id).is_empty()
}

/// Merge Clipping Mask: the base and the layers clipped to it become one layer with the base's id, name, place, blend mode,
/// opacity, locks, colour label and link. Clipped pixels are blended inside the base's pixels and dropped outside it, so
/// the composite does not change; hidden clipped layers are discarded, as Merge Layers does.
fn merge_clipping_mask(s: &mut Session, base_id: LayerId) -> Result<Value> {
    s.edit("Merge Clipping Mask", |doc, active| {
        let clipped = crate::clip_group::clipped_to(doc, base_id);
        let base = doc.layer(base_id).ok_or(EngineError::NoLayer(base_id))?.clone();
        let format = doc.pixel_format();
        // The group alone, the base drawn plainly: its blend mode and opacity stay on the result.
        let mut plain = base.clone();
        plain.blend = photocraft_doc::BlendMode::Normal;
        plain.opacity = 1.0;
        let mut solo = Document::new("merge", doc.size, format.mode, format.sample);
        solo.icc_profile = doc.icc_profile.clone();
        let mut stack = vec![plain];
        stack.extend(clipped.iter().filter_map(|id| doc.layer(*id)).filter(|l| l.visible).cloned());
        solo.layers = stack.into();
        // A Background stays canvas-sized and opaque; any other layer keeps its pixels outside the canvas.
        let pixels = if doc.is_background(base_id) {
            crate::pixels::composite_layers(&solo, format, None)
        } else {
            crate::pixels::composite_layers_uncropped(&solo, PixelFormat::new(format.mode, format.sample, true))
        };
        let mut merged = Layer::new(base.name.clone(), LayerContent::Raster(pixels));
        merged.id = base_id;
        merged.blend = base.blend;
        merged.opacity = base.opacity;
        merged.locks = base.locks;
        merged.label = base.label;
        merged.link_group = base.link_group;
        for id in &clipped {
            doc.remove(*id);
        }
        *doc.layer_mut(base_id).ok_or(EngineError::NoLayer(base_id))? = merged;
        *active = Some(base_id);
        Ok(())
    })?;
    reselect(s, vec![base_id], Some(base_id));
    Ok(json!({ "layer": base_id.0 }))
}

/// Next visible layer row below the deleted target, then rows above in reverse order.
/// Group headers precede their children in the UI, unlike Document::walk's storage order.
pub fn deletion_neighbours(doc: &Document, target: LayerId) -> Vec<LayerId> {
    let rows = |expand_all: bool| {
        let mut stack: Vec<&Layer> = doc.layers.iter().collect();
        let mut order = Vec::new();
        while let Some(layer) = stack.pop() {
            order.push(layer.id);
            if let LayerContent::Group(group) = &layer.content
                && (expand_all || group.expanded)
            {
                stack.extend(group.children.iter());
            }
        }
        order
    };
    let mut order = rows(false);
    if !order.contains(&target) {
        order = rows(true);
    }
    let Some(index) = order.iter().position(|id| *id == target) else {
        return Vec::new();
    };
    order.iter().skip(index + 1).chain(order.iter().take(index).rev()).copied().collect()
}

/// Delete Layer with several layers selected.
pub fn delete_selected(s: &mut Session) -> Result<Value> {
    let sel = selected(s);
    s.edit("Delete Layers", |doc, active| {
        let ids = top_level(doc, &sel);
        let neighbours = active.map(|id| deletion_neighbours(doc, id)).unwrap_or_default();
        let before = crate::clip_group::Before::read(doc, &ids);
        for id in &ids {
            doc.remove(*id).ok_or(EngineError::NoLayer(*id))?;
        }
        crate::clip_group::settle(doc, &[], &before, false);
        if doc.layers.is_empty() {
            return Err(EngineError::Other("a document must keep at least one layer".into()));
        }
        *active = neighbours.into_iter().find(|candidate| doc.layer(*candidate).is_some());
        Ok(())
    })?;
    Ok(json!({"deleted": sel.len()}))
}

/// Duplicate Layer with several layers selected: the copies form one block above the topmost
/// selected original, in the originals' order, as the reference application does (#11915), also
/// for a selection spanning groups and for a clipped layer copied without its base (#14631). The
/// copies become the selection. Artboard copies go beside their boards unless `in_place`
/// ([`crate::artboard_cmds::place_copy`]). `label` names the history step (Layer via Copy reuses
/// this path, #2777).
pub fn duplicate_selected(s: &mut Session, in_place: bool, label: &str) -> Result<Value> {
    let sel = selected(s);
    duplicate_layers(s, sel, in_place, None, label, false)
}

/// [`duplicate_selected`] that also copies every layer linked to a selected one, as the Move
/// tool's ⌥-drag does in the reference application (#18137): the copies stay linked among
/// themselves as a set (a copy alone from its link group is unlinked), never with the originals,
/// so moving the copies leaves every original where it was. `name` names the copy when there is
/// exactly one, as `layer.duplicate`'s `name` does for one layer.
pub fn duplicate_selected_with_links(s: &mut Session, in_place: bool, name: Option<&str>, label: &str) -> Result<Value> {
    let sel = selected(s);
    let sel = s.active().map(|d| super::move_targets(&d.doc, &sel)).unwrap_or(sel);
    duplicate_layers(s, sel, in_place, name, label, true)
}

/// Copies `sel` as one block ([`duplicate_selected`]); `as_set` links the copies only among
/// themselves, also a lone copy ([`relink_copy_set`]). `name` renames a lone copy.
fn duplicate_layers(s: &mut Session, sel: Vec<LayerId>, in_place: bool, name: Option<&str>, label: &str, as_set: bool) -> Result<Value> {
    let old_active = s.active().and_then(|d| d.active_layer);
    let add_copy = crate::commands::layer_panel_option(s, "addCopyToCopiedLayersAndGroups", true);
    let mut shift = (0i32, 0i32);
    // The name typed for a lone copy, when it differs from the one Duplicate gives it (#9023).
    let mut typed = None;
    let (copies, active) = s.edit(label, |doc, active| {
        let ids = top_level(doc, &sel);
        // The copies go above the topmost selected original as one block, keeping their
        // originals' order, as the reference application does (#11915, measured in #14631). That
        // holds across groups too: the copy of a layer from another group leaves it and joins the
        // block in the topmost original's parent. A clipped copy whose base is not copied keeps
        // its clipping flag and clips to what the block puts below it. Only artboard copies are
        // placed beside their boards one by one (below).
        let block = !ids.iter().any(|id| doc.layer(*id).is_some_and(|l| l.artboard().is_some()));
        let mut above = ids.last().copied();
        let mut copies = Vec::new();
        let mut new_active = None;
        for id in ids {
            // Match the single-layer duplicate path: Background copies become
            // ordinary layers, while normal copies retain their original locks.
            let dup = crate::commands::layer_copy(doc, id, add_copy)?;
            let nid = if block { doc.insert_above(above, dup) } else { doc.insert_above(Some(id), dup) };
            if block {
                above = Some(nid);
            }
            if !in_place {
                // Each copy's shift moved the whole document, so they add up.
                let (dx, dy) = crate::artboard_cmds::place_copy(doc, nid)?;
                shift = (shift.0.saturating_add(dx), shift.1.saturating_add(dy));
            }
            if Some(id) == old_active {
                new_active = Some(nid);
            }
            copies.push(nid);
        }
        if let (Some(name), [only]) = (name.filter(|n| !n.is_empty()), copies.as_slice())
            && let Some(copy) = doc.layer_mut(*only)
            && copy.name != name
        {
            copy.name = name.to_string();
            typed = Some((*only, copy.name.clone()));
        }
        let relink = if as_set { relink_copy_set } else { relink_copies };
        relink(doc, &copies)?;
        // The block can put a group's copy deeper than the group itself.
        let depth_label = if label == "Duplicate Layer" { "Duplicate Layers" } else { label };
        check_group_depth(doc, depth_label)?;
        let a = new_active.or(copies.last().copied());
        *active = a;
        Ok((copies, a))
    })?;
    crate::artboard_cmds::follow_shift(s, shift);
    if let Some((id, name)) = typed {
        crate::type_cmds::note_typed_name(s, id, &name);
    }
    let out = copies.iter().map(|l| l.0).collect::<Vec<_>>();
    reselect(s, copies, active);
    Ok(json!({"layers": out, "layer": active.map(|l| l.0)}))
}

/// Link groups of fresh copies, as the reference application does (measured, #11217): a copy of
/// one layer alone (Duplicate, Layer via Copy) joins its original's link group. With several
/// layers copied, the copies of several layers of one link group are linked to each other under a
/// group of their own, as `layer_copy_cmds::adapt_copies` remaps copies landing in another
/// document, and a copy that is the only one from its link group is unlinked. `copies` are the
/// copies just inserted in `doc` (the layers in copied groups are remapped with them); the
/// originals keep their groups.
pub(crate) fn relink_copies(doc: &mut Document, copies: &[LayerId]) -> Result<()> {
    // One layer copied on its own keeps the link group it was copied with.
    if let [only] = copies
        && doc.layer(*only).is_some_and(|l| !matches!(l.content, LayerContent::Group(_)))
    {
        return Ok(());
    }
    relink_copy_set(doc, copies)
}

/// [`relink_copies`] for copies taken as one set whatever their number: copies of several layers
/// of one link group are linked to each other under a group of their own, a copy that is the only
/// one from its link group is unlinked.
fn relink_copy_set(doc: &mut Document, copies: &[LayerId]) -> Result<()> {
    // Every copied layer with the link group it was copied with. An explicit stack rather than
    // recursion: documents can nest deeply.
    let mut linked: Vec<(LayerId, u64)> = Vec::new();
    let mut stack: Vec<&Layer> = copies.iter().filter_map(|id| doc.layer(*id)).collect();
    while let Some(l) = stack.pop() {
        if let Some(group) = l.link_group {
            linked.push((l.id, group));
        }
        if let LayerContent::Group(g) = &l.content {
            stack.extend(g.children.iter());
        }
    }
    let mut groups: Vec<u64> = linked.iter().map(|(_, group)| *group).collect();
    groups.sort_unstable();
    groups.dedup();
    for group in groups {
        let members: Vec<LayerId> = linked.iter().filter(|(_, g)| *g == group).map(|(id, _)| *id).collect();
        // The id is picked after the previous group's copies took theirs, so no two share one.
        let fresh =
            if members.len() < 2 { None } else { Some(doc.unused_link_group().ok_or_else(|| EngineError::Other("no free link group id is left".into()))?) };
        for id in members {
            if let Some(l) = doc.layer_mut(id) {
                l.link_group = fresh;
            }
        }
    }
    Ok(())
}

/// Show/hide every selected layer in one step.
pub fn set_visible_selected(s: &mut Session, visible: bool) -> Result<Value> {
    let sel = selected(s);
    s.edit_visibility(if visible { "Show Layers" } else { "Hide Layers" }, |doc, _| {
        for id in &sel {
            doc.layer_mut(*id).ok_or(EngineError::NoLayer(*id))?.visible = visible;
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

#[cfg(test)]
#[path = "group_from_layers_keeps_layer_tags_tests.rs"]
mod group_from_layers_keeps_layer_tags_tests;

#[cfg(test)]
#[path = "group_from_layers_lock_carry_tests.rs"]
mod group_from_layers_lock_carry_tests;

#[cfg(test)]
#[path = "group_from_layers_artboard_tests.rs"]
mod group_from_layers_artboard_tests;
