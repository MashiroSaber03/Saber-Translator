use super::documents::fix_active;
use super::{Arc, DocState, Document, LayerId, LayerTarget, Session, channel_cmds};

impl Session {
    /// Undo a document step or restore Clear History's rows and source without editing pixels.
    pub fn undo(&mut self) -> bool {
        let before = self.active_layer_stamp();
        let taken = self.undo_step();
        self.note_layer_change(before);
        self.sync_mask_overlays_after(taken);
        taken
    }

    /// A history step taken outside `dispatch` brings back the Layer Mask Display Options the state
    /// had; the live ones go back into the document, so a direct save keeps them (no history step).
    fn sync_mask_overlays_after(&mut self, taken: bool) {
        if taken {
            self.sync_mask_overlays();
        }
    }

    fn undo_step(&mut self) -> bool {
        // A background job is computing from the current state: it must not move under it.
        if self.active_job().is_some() {
            return false;
        }
        // Undo Clear History only restores metadata. It must not establish the new document
        // baseline that an actual edit after Clear History would create.
        if !self.active().is_some_and(|st| st.history.is_cleared()) {
            crate::actions_cmds::before_action_edit(self);
        }
        let keep_visibility = !self.visibility_undoable();
        let Some(st) = self.active_mut() else { return false };
        st.coalesce = None;
        // The step being undone: the layers whose visibility it changed get it back.
        let changed = st.history.current_visibility().to_vec();
        let left = st.history.row_id(st.history.past_len());
        let doc = st.doc.clone();
        match st.history.undo(doc) {
            // Undo Clear History: the list comes back, the document is the same one. Not an
            // edit: keep a clean document clean (the revision still moves for the panels).
            Some((d, layers)) if Arc::ptr_eq(&d, &st.doc) => {
                restore_target(st, layers);
                let clean = !st.is_dirty();
                st.revision += 1;
                st.record_unknown_damage();
                if clean {
                    st.saved_revision = st.revision;
                }
                st.last_damage = Some(photocraft_geom::Rect::EMPTY);
                st.record_damage();
                true
            }
            Some((mut d, layers)) => {
                // Save As changes file identity outside history, just like the saved path.
                if d.name != st.doc.name {
                    Arc::make_mut(&mut d).name.clone_from(&st.doc.name);
                }
                if keep_visibility {
                    carry_visibility(&st.doc, &mut d, &changed);
                }
                // Pixels this step can have touched, so the canvas recomposites only that
                // (it recomposited everything before).
                let damage = crate::damage::step_damage(&d, &st.doc);
                let before = std::mem::replace(st.doc_mut(), d);
                let keep_clean = st.keeps_clean(&before);
                restore_target(st, layers);
                channel_cmds::restore_view_after_undo(st, left);
                crate::symmetry_cmds::restore_state_symmetry(st);
                st.bump_revision(keep_clean);
                st.last_damage = damage;
                st.record_damage();
                true
            }
            None => false,
        }
    }

    /// Restore the next document state and its selection/visibility bookkeeping through the ordinary history path.
    pub fn redo(&mut self) -> bool {
        let before = self.active_layer_stamp();
        let taken = self.redo_step();
        self.note_layer_change(before);
        self.sync_mask_overlays_after(taken);
        taken
    }

    fn redo_step(&mut self) -> bool {
        if self.active_job().is_some() {
            return false;
        }
        crate::actions_cmds::before_action_edit(self);
        let keep_visibility = !self.visibility_undoable();
        let Some(st) = self.active_mut() else { return false };
        st.coalesce = None;
        let left = st.history.row_id(st.history.past_len());
        let doc = st.doc.clone();
        match st.history.redo(doc) {
            Some((mut d, layers)) => {
                if d.name != st.doc.name {
                    Arc::make_mut(&mut d).name.clone_from(&st.doc.name);
                }
                if keep_visibility {
                    // The step being redone sets the visibility it changed again.
                    let changed = st.history.current_visibility().to_vec();
                    carry_visibility(&st.doc, &mut d, &changed);
                }
                let damage = crate::damage::step_damage(&st.doc, &d);
                let before = std::mem::replace(st.doc_mut(), d);
                let keep_clean = st.keeps_clean(&before);
                restore_target(st, layers);
                channel_cmds::restore_view_after_redo(st, left);
                crate::symmetry_cmds::restore_state_symmetry(st);
                st.bump_revision(keep_clean);
                st.last_damage = damage;
                st.record_damage();
                true
            }
            None => false,
        }
    }
}

impl Session {
    /// Take back the step a compound command just recorded, after its later part failed: the
    /// document before the command is current again, nothing is left to redo, and in non-linear
    /// history the later states that step moved stay where they were (an undo would land on the
    /// last of them). Falls back to Undo plus forgetting the redo states when the history
    /// changed since that step. Returns whether a step was taken back.
    pub fn rollback(&mut self) -> bool {
        let before = self.active_layer_stamp();
        let taken = self.rollback_step();
        self.note_layer_change(before);
        self.sync_mask_overlays_after(taken);
        taken
    }

    fn rollback_step(&mut self) -> bool {
        if self.active_job().is_some() {
            return false;
        }
        let keep_visibility = !self.visibility_undoable();
        let Some(st) = self.active_mut() else { return false };
        st.coalesce = None;
        // The step taken back (and the later states it moved, in non-linear history): the layers
        // whose visibility it changed get it back, the unrecorded changes stay, as for Undo.
        let changed = st.history.current_visibility().to_vec();
        let Some((mut d, layers)) = st.history.rollback() else {
            let undone = self.undo();
            if undone && let Some(st) = self.active_mut() {
                st.history.clear_redo();
            }
            return undone;
        };
        if d.name != st.doc.name {
            Arc::make_mut(&mut d).name.clone_from(&st.doc.name);
        }
        if keep_visibility {
            carry_visibility(&st.doc, &mut d, &changed);
        }
        let damage = crate::damage::step_damage(&d, &st.doc);
        let before = std::mem::replace(st.doc_mut(), d);
        // Taking back a selection-only step keeps a clean document clean, as Undo does (#6865).
        let keep_clean = st.keeps_clean(&before);
        restore_target(st, layers);
        crate::symmetry_cmds::restore_state_symmetry(st);
        st.bump_revision(keep_clean);
        st.last_damage = damage;
        st.record_damage();
        true
    }
}

/// History Options › Make Layer Visibility Changes Undoable off: showing or hiding a layer is not
/// a history state, so stepping through history must not bring the old visibility back either
/// (history states hold whole documents). Gives every layer of `to` that `from` also has the
/// visibility it has in `from`, except the `stepped` layers: a recorded step between the two
/// states changed their visibility (Apply Layer Comp, a snapshot, a visibility change recorded
/// while the option was on), so they keep the visibility `to` holds. Layers only one of them has
/// keep theirs. Copies `to` only when something differs.
pub(crate) fn carry_visibility(from: &Document, to: &mut Arc<Document>, stepped: &[LayerId]) {
    let visible: std::collections::HashMap<LayerId, bool> = from.walk().into_iter().map(|(_, _, l)| (l.id, l.visible)).collect();
    let changes: Vec<(LayerId, bool)> = to
        .walk()
        .into_iter()
        .filter(|(_, _, l)| !stepped.contains(&l.id))
        .filter_map(|(_, _, l)| visible.get(&l.id).filter(|v| **v != l.visible).map(|v| (l.id, *v)))
        .collect();
    if changes.is_empty() {
        return;
    }
    let d = Arc::make_mut(to);
    for (id, v) in changes {
        if let Some(l) = d.layer_mut(id) {
            l.visible = v;
        }
    }
}

/// The layers (in both documents) whose visibility differs between `before` and `after`: what a
/// recorded step changed, for [`photocraft_ops::History::add_current_visibility`].
pub(crate) fn visibility_changes(before: &Document, after: &Document) -> Vec<LayerId> {
    let visible: std::collections::HashMap<LayerId, bool> = before.walk().into_iter().map(|(_, _, l)| (l.id, l.visible)).collect();
    after.walk().into_iter().filter(|(_, _, l)| visible.get(&l.id).is_some_and(|v| *v != l.visible)).map(|(_, _, l)| l.id).collect()
}

/// Undo / redo: target the layers the restored state targeted, as far as they still exist.
pub(crate) fn restore_target(st: &mut DocState, layers: LayerTarget) {
    // Deselect Layers is a valid history target, not a missing layer to replace with the top
    // layer. An edit after deselection must undo back to no active or selected layers (#3042).
    if layers.active.is_none() && layers.selected.is_empty() {
        st.set_active_layer(None);
        st.selection_mut().clear();
        st.layer_anchor = None;
        channel_cmds::fix_view(st);
        return;
    }
    if layers.active.is_some_and(|id| st.doc.layer(id).is_some()) {
        st.set_active_layer(layers.active);
        *st.selection_mut() = layers.selected;
    }
    fix_active(st);
}

/// Keep the layer selection valid after the document or the active layer changed: drop deleted
/// layers, and collapse to the active layer when a command made a non-member active.
pub fn fix_selection(st: &mut DocState) {
    let Some(active) = st.active_layer else {
        st.selection_mut().clear();
        return;
    };
    if !st.selected_layers.contains(&active) {
        *st.selection_mut() = vec![active];
    } else {
        let live: std::collections::HashSet<LayerId> = st.doc.walk().into_iter().map(|(_, _, l)| l.id).collect();
        st.selection_mut().retain(|id| live.contains(id));
        let mut seen = std::collections::HashSet::new();
        st.selection_mut().retain(|id| seen.insert(*id));
    }
    if st.layer_anchor.is_some_and(|a| !st.selected_layers.contains(&a)) {
        st.layer_anchor = Some(active);
    }
}

#[cfg(test)]
mod held_selection_tests {
    use super::{DocState, LayerTarget, restore_target};
    use photocraft_doc::{ColorMode, Document, Layer, PixelFormat, SampleType, Size};

    #[test]
    fn history_target_restoration_invalidates_held_selection() {
        let mut doc = Document::new("history", Size::new(4, 4), ColorMode::Rgb, SampleType::U8);
        let a = Layer::raster("a", PixelFormat::RGBA8);
        let b = Layer::raster("b", PixelFormat::RGBA8);
        let (a_id, b_id) = (a.id, b.id);
        doc.layers = vec![a, b].into();
        let (a, b) = (a_id, b_id);
        let mut st = DocState::new(doc, None);
        assert_eq!(st.selected_layers(), &[b]);
        restore_target(&mut st, LayerTarget { active: Some(a), selected: vec![b, a, b] });
        assert_eq!(st.selected_layers(), &[a, b]);
        restore_target(&mut st, LayerTarget::default());
        assert!(st.selected_layers().is_empty());
    }
}
