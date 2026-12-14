use super::{
    DocId, PhotocraftApp, Value, actions, canvas, delete_layer_prompt, gpu_canvas, jobs_ui, json, mask_trash_prompt, notices, panel_docking, smart_svg_ui,
    state, transform_tool, type_transform, vector_ui,
};

impl PhotocraftApp {
    /// Run an engine command, reporting errors in the status bar.
    pub fn run(&mut self, id: &str, params: Value) -> Result<Value, String> {
        let params = if id == "select.findLayers" { crate::layer_filter_ui::find::params_for_run(self, params) } else { params };
        let library_change = matches!(id, "actions.clearAll" | "actions.reset" | "actions.replace" | "actions.undoLibrary");
        if library_change && let Err(error) = actions::library::idle(self, id) {
            self.ui.status = error.clone();
            self.ui.status_error = true;
            return Err(error);
        }
        // The Selection Brush paints with its round tip whatever sampled tip a preset left in its brush, so
        // ⇧[ / ⇧] step its hardness there too (#20341); the painting tools keep the no-op for sampled tips.
        if matches!(id, "tools.decreaseBrushHardness" | "tools.increaseBrushHardness")
            && self.ui.tool == state::Tool::SelectionBrush
            && self.session.tools.brush.tip.bitmap().is_some()
        {
            let next = photocraft_engine::brush_key_cmds::hardness_step(self.session.tools.brush.hardness, id == "tools.increaseBrushHardness");
            return self.run_command("tools.setBrush", json!({"hardness": next}));
        }
        if let Some(result) = crate::delete_group_alert::intercept(self, id, &params) {
            return result;
        }
        if let Some(result) = delete_layer_prompt::intercept(self, id, &params) {
            return result;
        }
        if let Some(result) = mask_trash_prompt::intercept(self, id, &params) {
            return result;
        }
        if let Some(result) = crate::dialogs::raw_options_ui::intercept(self, id, &params) {
            return result;
        }
        // Automation input also gates every step a command runs on its behalf (`actions.play`).
        let gate = if self.automation_input && self.session.authorize.is_none() { self.services.automation_authorize } else { None };
        if gate.is_some() {
            self.session.authorize = gate;
        }
        let hint = crate::smart_objects_edit_contents_hint::before(self, id);
        let result = self.run_command(id, params);
        if let (Some(documents), Ok(reply)) = (hint, &result) {
            crate::smart_objects_edit_contents_hint::after(self, documents, reply);
        }
        if gate.is_some() {
            self.session.authorize = None;
        }
        if library_change && result.is_ok() {
            actions::library_changed(self);
        }
        if id == "layer.smartObjects.convertToEmbedded"
            && let Ok(reply) = &result
        {
            notices::io_result_warnings(self, reply, tl!("Embedded the linked Smart Object"));
        }
        // An explicit channel target (⌘2, ⌘\, ⌘3…) decides what the Layers panel targets too:
        // ⌘2 after the mask was targeted goes back to the layer's pixels.
        if result.is_ok() && id.starts_with("channel.target") {
            if let Some(t) = self.session.active().map(|st| st.channel_view.target) {
                use photocraft_engine::channel_cmds::ChannelTarget;
                self.ui.mask_target = t == ChannelTarget::LayerMask;
                self.ui.vector_mask_target = t == ChannelTarget::VectorMask;
            }
            self.sync_mask_targets();
        }
        // Find Layers sets the Layers panel's Name filter however it runs: the menu, the shortcut,
        // `engine.execute` or an action step (#10884).
        if id == "select.findLayers"
            && let Ok(reply) = &result
        {
            crate::layer_filter_ui::find::apply(self, reply);
        }
        // A Gradient Map whose method isn't known draws Classic; the reply says so and so does the window.
        if matches!(id, "image.adjustments.gradientMap" | "layer.newAdjustmentLayer.gradientMap" | "layer.setAdjustment")
            && let Ok(reply) = &result
        {
            notices::io_result_warnings(self, reply, tl!("Gradient Map"));
        }
        if id == "file.automate.batch"
            && let Ok(reply) = &result
        {
            crate::dialogs::batch_result(self, reply);
        }
        result
    }

    pub(crate) fn run_command(&mut self, id: &str, params: Value) -> Result<Value, String> {
        self.check_page_command(id, &params)?;
        let selected = crate::tool_feedback::has_selection(self);
        self.run_depth += 1;
        let r = self.run_command_at_depth(id, params);
        self.run_depth -= 1;
        // A new symmetry ends the sessions that frame the one it replaced, so their move can't land
        // on it: the handles and a Transform Symmetry box. A command that fails keeps them.
        if r.is_ok() && matches!(id, "paint.setSymmetry" | "paint.symmetryFromPath" | "paint.symmetryDisable" | "paint.symmetryLastUsed") {
            self.ui.symmetry_transform = None;
            if crate::symmetry_ui::in_box(self) {
                transform_tool::cancel(self);
            }
        }
        // A command that took the selection away puts the Selection Brush's bar back on Add at once, so a later
        // step of the same action that selects again doesn't find Subtract left on (#16848).
        if selected && !crate::tool_feedback::has_selection(self) {
            crate::retouch_ui::settle_selection_brush_mode(self);
        }
        r
    }

    fn run_command_at_depth(&mut self, id: &str, params: Value) -> Result<Value, String> {
        self.sync_document_snap();
        // Commands never see Apply Data Set's Preview: it is not the document (a Save would write
        // it). The dialog shows it again on the next frame.
        crate::panels::apply_data_set_ui::end_preview(self);
        if !vector_ui::cancel_stale(self) {
            return Err(self.ui.status.clone());
        }
        let clip_read = std::mem::take(&mut self.clip_read_for_paste);
        if self.automation_input
            && let Some(authorize) = self.services.automation_command.as_ref()
        {
            authorize(id, &params)?;
        }
        // A new layer while Free Transform is open applies the transform first, as Photoshop does
        // (#5667): History reads the transform (or Place Embedded), then New Layer. Only for a
        // command that can run; a transform refused or still being applied keeps the box open and
        // the command doesn't run.
        if photocraft_engine::PRECHECKED.contains(&id) && self.ui.transform.is_some() {
            // Bad params or a command that can't run leave the box as it is.
            self.session.precheck(id, &params).map_err(|e| e.to_string())?;
            transform_tool::commit(self);
            if transform_tool::committing(self).is_some() {
                // A click stays a click: it runs when the commit lands (#9974). Only a click in the
                // committing document, one at a time: a script, a control request or an action step
                // needs its answer now, and a click in another tab wasn't meant for this one.
                let committing_here = self.transform_preview.as_ref().is_some_and(|pv| self.session.active().is_some_and(|st| st.doc.id == pv.doc.id));
                let click = !self.automation_input && self.session.authorize.is_none() && self.run_depth == 1;
                if !click || !committing_here || self.after_transform_commit.is_some() {
                    return Err(tl!("Free Transform is still being applied; try again when it has finished.").into());
                }
                self.after_transform_commit = Some((id.to_string(), params));
                return Ok(Value::Null);
            }
            if self.ui.transform.is_some() {
                return Err(if self.ui.status.is_empty() { tl!("The transform couldn't be applied.").into() } else { self.ui.status.clone() });
            }
        }
        actions::suspended_guard(self, id)?;
        if let Some(result) = panel_docking::command(self, id, &params) {
            return result;
        }
        if let Some(result) = smart_svg_ui::intercept(self, id, &params) {
            return result;
        }
        // Document exports read committed pixels, not the pending Free Transform preview.
        // Check on execution (also dialog OK and automation), leaving Folder processing usable.
        if id == crate::dialogs::image_processor_ui::COMMAND
            && crate::dialogs::image_processor_ui::waits_for_transform(self, params.get("source").and_then(Value::as_str))
        {
            return Err(tl!("Commit or cancel the transform first").into());
        }
        if let Some(r) = transform_tool::intercept(self, id) {
            return r;
        }
        if let Some(r) = crate::crop_ui::intercept(self, id) {
            return r;
        }
        if id == "edit.undo" && actions::library::edit_undo_label(self).is_some() {
            return actions::library::undo(self);
        }
        let t0 = gpu_canvas::now_ms();
        // Reject an ordinary Paste with no target before reading the operating system clipboard.
        if id == "edit.paste" && self.session.active().is_none() {
            return Err(photocraft_engine::EngineError::NoDocument.to_string());
        }
        // The OS clipboard is read only on an explicit paste, never in the background (privacy, CPU).
        if matches!(id, "edit.paste" | "edit.pasteSpecial.pasteInPlace" | "file.newFromClipboard") {
            let paste_as = if id == "edit.paste" {
                match params.get("as") {
                    None => None,
                    Some(value) => match value.as_str() {
                        Some(mode @ ("pixels" | "path" | "shape")) => Some(mode),
                        _ => return Err("`as` must be pixels, path or shape".into()),
                    },
                }
            } else {
                None
            };
            if let Some(mode) = paste_as {
                // Pixels can come from the bitmap when the SVG can't be read; vectors can't.
                let (imported, svg_error) = match self.import_os_svg_clipboard() {
                    Ok(imported) => (imported, None),
                    Err(error) if mode == "pixels" => (false, Some(error)),
                    Err(error) => return Err(error),
                };
                if mode == "pixels"
                    && !imported
                    && !clip_read
                    && let Err(error) = self.import_os_clipboard()
                {
                    return Err(svg_error.unwrap_or(error));
                }
                if let Some(error) = svg_error {
                    if self.session.clipboard.is_none() {
                        return Err(error);
                    }
                    self.ui.status.clear();
                    self.ui.status_error = false;
                }
            } else if !clip_read {
                self.import_os_clipboard()?;
            }
            if paste_as.is_none() && self.session.clipboard.is_none() && self.services.clipboard_get_image.is_some() {
                if self.services.clipboard_unreadable.as_ref().is_some_and(|unreadable| unreadable()) {
                    // The clipboard may well hold an image that can't be reached: say why.
                    notices::clipboard_unreadable(self);
                    return Ok(serde_json::json!({"pasted": false}));
                }
                // Enabled on the strength of the OS clipboard, which held no image: a quiet no-op.
                let message = "Nothing to paste: the clipboard holds no image";
                self.ui.status = tl!(message).into();
                self.ui.status_error = false;
                return Ok(serde_json::json!({"pasted": false}));
            }
        }
        let suppress_events = self.automation_input && self.session.prefs().script_events.enabled;
        if suppress_events {
            self.session.edit_prefs(|prefs| prefs.script_events.enabled = false);
        }
        // Long commands become background jobs when enabled (`jobs_ui`); the rest run inline.
        let params = self.with_mask_target(id, params);
        let params = vector_ui::with_active_path(self, id, params);
        let path_mask = vector_ui::takes_path_mask(id) && params.get("path").is_some_and(|v| !v.is_null());
        let on_active_layer = self
            .session
            .active()
            .is_some_and(|st| st.active_layer.is_some_and(|layer| params.get("layer").and_then(Value::as_u64).is_none_or(|target| target == layer.0)));
        let creates_active_mask =
            matches!(id, "layer.layerMask.revealAll" | "layer.layerMask.hideAll" | "layer.layerMask.revealSelection" | "layer.layerMask.hideSelection")
                && on_active_layer;
        let creates_active_vector_mask = matches!(
            id,
            "layer.vectorMask.add" | "layer.vectorMask.fromPath" | "layer.vectorMask.revealAll" | "layer.vectorMask.hideAll" | "layer.vectorMask.currentPath"
        ) && on_active_layer;
        // A close commits the displayed bucket mode only after the active Background-only
        // document really leaves the session. Closing an inactive document keeps the stored mode.
        let bucket_background = if matches!(id, "file.close" | "file.closeAll" | "file.closeOthers") {
            // Consume only this close's origin, so a nested action/close qualifies at its own execution.
            let original_active = self.close_request_active.take().unwrap_or_else(|| self.session.active().map(|state| state.doc.id));
            original_active
                .and_then(|origin| self.session.documents().iter().find(|st| st.doc.id == origin))
                .filter(|st| {
                    self.ui.tool == state::Tool::PaintBucket
                        && st.doc.layers.len() == 1
                        && crate::panels::options_bar::fill::bucket_background_normal_for_document(self, st)
                })
                .map(|st| st.doc.id)
        } else {
            None
        };
        let r = if id == "actions.play" {
            actions::play(self, &params)
        } else if photocraft_engine::actions_cmds::shell_view_command(id) {
            actions::runner::run_view(self, id, params)
        } else {
            jobs_ui::run(self, id, params)
        };
        if r.is_ok() && bucket_background.is_some_and(|closed| self.session.documents().iter().all(|st| st.doc.id != closed)) {
            self.ui.tool_options.set_bucket_normal();
        }
        let creates_adjustment_or_fill = id.starts_with("layer.newAdjustmentLayer.") || id.starts_with("layer.newFillLayer.");
        self.sync_command_side_effects(id, &r, creates_active_mask, creates_active_vector_mask, creates_adjustment_or_fill, path_mask);
        self.perf.last_command = id.to_string();
        self.perf.command_ms = gpu_canvas::now_ms() - t0;
        if self.run_depth == 1 {
            self.perf.stage.command(id, self.perf.command_ms);
        }
        match &r {
            Ok(_) => {
                if self.ui.status_error {
                    self.ui.status.clear();
                    self.ui.status_error = false;
                }
                self.sync_views();
                let removed = self.session.take_samplers_removed();
                if removed > 0 && !self.ui.status_error {
                    // A canvas-size change (crop, Canvas Size, Image Size, rotation) dropped Color
                    // Sampler points that fell outside the new canvas (#1046).
                    self.ui.status = crate::i18n::trn(crate::i18n::current(), removed as u64, "{n} sample point removed", "{n} sample points removed");
                    self.ui.status_error = false;
                }
            }
            Err(e) => {
                if id == "file.scripts.imageProcessor" && e == "There were no source files that could be opened by PhotoCraft." {
                    crate::dialogs::alerts::alert(self, e.clone());
                }
                let quick_mask_refusal = photocraft_engine::channel_cmds::BITMAP_QUICK_MASK_REFUSAL;
                if id == crate::panels::QUICK_MASK && e == quick_mask_refusal {
                    crate::dialogs::alerts::alert(self, tl!(quick_mask_refusal));
                }
                self.ui.status = refusal_status(e);
                self.ui.status_error = true;
                // The reference application refuses a locked type layer (#14499) and a missing
                // replacement file (#14500) with an alert; the alert names no layer or file.
                let alert = [photocraft_engine::DATA_SET_LAYER_LOCKED, photocraft_engine::DATA_SET_FILE_MISSING]
                    .into_iter()
                    .find(|a| e == *a || e.strip_prefix(a).is_some_and(|rest| rest.starts_with(" (")));
                if id == "image.applyDataSet"
                    && let Some(alert) = alert
                {
                    let _ = crate::dialogs::alerts::alert(self, tl!(alert));
                }
            }
        }
        if suppress_events {
            self.session.edit_prefs(|prefs| prefs.script_events.enabled = true);
        }
        r
    }

    /// Keep one view per document, in tab order: a view and its windows stay with their document
    /// when tabs move (`document.move`) or close.
    /// Selects the newly attached type path on composite channel target so the path becomes immediately editable.
    fn select_attached_type_path(&mut self, command: &str, result: &Result<Value, String>) {
        if command != "type.attachToPath" {
            return;
        }
        let attached = result.as_ref().ok().and_then(|value| value.get("layer")).and_then(Value::as_u64);
        let active = self.session.active().and_then(|state| state.active_layer).map(|layer| layer.0);
        if attached.is_some() && attached == active {
            // New path text becomes the editable target; its source work path stays intact.
            let _ = self.session.execute("channel.target.composite", json!({}));
            self.ui.selected_path = Some("layer".into());
            self.ui.vector_mask_target = false;
            self.ui.mask_target = false;
        }
    }

    /// Updates secondary UI state following command execution.
    fn sync_command_side_effects(
        &mut self,
        id: &str,
        result: &Result<Value, String>,
        creates_active_mask: bool,
        creates_active_vector_mask: bool,
        creates_adjustment_or_fill: bool,
        path_mask: bool,
    ) {
        if result.is_ok() && ADDS_LAYER_MASK.contains(&id) {
            // Adding an explicit mask targets it, as in Photoshop (#2166).
            self.ui.mask_target = true;
            self.ui.vector_mask_target = false;
            self.ui.properties_layer = None;
        } else if result.is_ok() && creates_adjustment_or_fill {
            // Panel Options may suppress a fill layer's default mask. Never target a
            // nonexistent mask; an active path creates a vector mask instead.
            let masks = self
                .session
                .active()
                .and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id)))
                .map(|layer| (layer.mask.is_some(), layer.vector_mask.is_some()))
                .unwrap_or((false, false));
            self.ui.mask_target = masks.0;
            self.ui.vector_mask_target = !masks.0 && masks.1;
            // Keep Properties on the new layer contents, as on main (#3369).
            self.ui.properties_layer = self.session.active().and_then(|st| st.active_layer).map(|l| l.0);
        }
        if result.is_ok() && creates_adjustment_or_fill {
            // Properties comes to the front, shown and expanded, so the new layer's settings can
            // be edited at once, as in Photoshop (#4028). The layer is made whatever happens here.
            let _ = panel_docking::show_panel(self, "properties", Some(true));
        }
        // Showing an overlay from View › Show turns Extras back on.
        if id == photocraft_engine::artboard_cmds::SHOW_NAMES_COMMAND && matches!(result, Ok(Value::Bool(true))) {
            self.ui.view.extras = true;
        }
        // Making a new selection reveals its outline after View > Extras was hidden (#5597).
        // These interactive selection commands complete inline; a failed command, deselection,
        // or painting inside an existing selection must leave the user's view choice alone.
        if result.as_ref().is_ok_and(|v| v.get("changed") != Some(&Value::Bool(false)) && v.get("pending") != Some(&Value::Bool(true)))
            && matches!(
                id,
                "select.rect"
                    | "select.lasso"
                    | "select.magneticLasso"
                    | "select.magicWand"
                    | "select.quick"
                    | "select.brush"
                    | "select.object"
                    | "select.loadSelection"
                    | "select.loadLuminosity"
                    | "path.toSelection"
                    | "path.addToSelection"
                    | "path.subtractFromSelection"
                    | "path.intersectWithSelection"
            )
            && self.session.active().is_some_and(|st| st.doc.selection.is_some())
        {
            self.ui.view.extras = true;
        }
        self.select_attached_type_path(id, result);
        if result.is_ok() && id == "select.toWorkPath" {
            // Make Work Path selects the new work path in the Paths panel, as in Photoshop.
            self.ui.selected_path = Some("work".into());
        }
        if result.is_ok() && path_mask {
            // The new layer's vector mask becomes the active path, as in Photoshop: the path it
            // was made from is no longer selected, so the next fill layer isn't masked by it too.
            self.ui.selected_path = Some("layer".into());
        }
        if result.is_ok() && creates_active_mask {
            // Adding a mask selects its thumbnail: the next brush or footer Delete targets it.
            self.ui.mask_target = true;
            self.ui.vector_mask_target = false;
            self.target_mask_over_colour_rows();
        }
        if result.is_ok() && creates_active_vector_mask {
            // Likewise a new vector mask (#4728): Properties shows its Density and Feather, and a
            // mask made from a path becomes the active path.
            self.ui.vector_mask_target = true;
            self.ui.mask_target = false;
            if matches!(id, "layer.vectorMask.currentPath" | "layer.vectorMask.fromPath") {
                self.ui.selected_path = Some("layer".into());
            }
        }
        // A copy that runs as a background job is mirrored when it lands (`jobs_ui`).
        if result.as_ref().is_ok_and(|v| v.get("pending") != Some(&Value::Bool(true))) && matches!(id, "edit.copy" | "edit.cut" | "edit.copyMerged") {
            self.clip_external = false;
            self.export_os_clipboard();
        }
    }

    /// Reconciles the active Snap flag and initialises newly attached documents.
    pub(crate) fn sync_document_snap(&mut self) {
        let active = self.session.active().map(|st| st.doc.id);
        let generation = self.session.documents_generation();
        let snap = &mut self.ui.document_snap;
        if snap.active == active && snap.generation == generation {
            return;
        }
        let inherited = self.ui.extras.snap;
        if let Some(previous) = snap.active {
            snap.values.insert(previous, self.ui.extras.snap);
        }
        let docs = self.session.documents();
        snap.values.retain(|id, _| docs.iter().any(|st| st.doc.id == *id));
        for st in docs {
            snap.values.entry(st.doc.id).or_insert(inherited);
        }
        self.ui.extras.snap = active.and_then(|id| snap.values.get(&id).copied()).unwrap_or(snap.last_toggle);
        snap.active = active;
        snap.generation = generation;
    }

    pub(crate) fn document_snap(&self, document: Option<DocId>) -> bool {
        let snap = &self.ui.document_snap;
        let inherited = self.ui.extras.snap;
        match document {
            Some(id) if snap.active == Some(id) => self.ui.extras.snap,
            Some(id) => snap.values.get(&id).copied().unwrap_or(inherited),
            None => snap.last_toggle,
        }
    }

    pub(crate) fn active_snap(&self) -> bool {
        self.document_snap(self.session.active().map(|st| st.doc.id))
    }

    pub(crate) fn set_snap(&mut self, on: bool) {
        self.sync_document_snap();
        if self.active_snap() != on {
            self.ui.extras.snap = on;
            self.ui.document_snap.last_toggle = on;
        }
    }

    /// Reconciles canvas view state with open documents in the session.
    pub fn sync_views(&mut self) {
        self.sync_document_snap();
        // The Paths panel selection and canvas context menu belong to the active document.
        // Ordinary edits replace the snapshot and advance its revision; a replaced snapshot
        // without a newer revision is a reopened document, even with the same ID.
        let document = self.session.active().map(|st| (st.doc.id, st.revision, std::sync::Arc::downgrade(&st.doc)));
        // The document that was active before this sync, which a new document opens next to (#19797).
        let previous = self.path_document.as_ref().map(|(id, ..)| *id);
        // Crop's Fill goes back to its default entry when another document that was already open
        // becomes active (a tab switch, or closing the active one), as in the reference
        // application. A new or opened document isn't in `view_docs` yet, so it keeps the setting,
        // as do tool switches, commits and cancels, which leave the active document alone (#10894).
        if let (Some((id, ..)), Some((old_id, ..))) = (&document, &self.path_document)
            && id != old_id
            && self.view_docs.contains(id)
        {
            self.ui.tool_options.crop.fill = craft::draw::ui::crop::CropFill::Background;
        }
        // So does Content-Aware Fill once a layer that can't use it is active (a smart object, a type layer, the
        // Background among other layers); it stays on the default after a pixel layer is active again (#17687).
        if self.ui.tool_options.crop.fill == craft::draw::ui::crop::CropFill::ContentAware && crate::crop_ui::content_aware_fill_greyed(self) {
            self.ui.tool_options.crop.fill = craft::draw::ui::crop::CropFill::Background;
        }
        let same_document = match (&self.path_document, &document) {
            (Some((old_id, old_revision, old_source)), Some((id, revision, source))) => old_id == id && (revision > old_revision || old_source.ptr_eq(source)),
            (None, None) => true,
            _ => false,
        };
        if !same_document {
            self.ui.selected_path = None;
            self.ui.canvas_tool_menu = None;
        }
        self.path_document = document;
        vector_ui::cancel_stale_pen(self);
        crate::direct_select::cancel_stale(self);
        type_transform::cancel_stale(self);
        crate::cam_transform::cancel_stale(self);
        crate::distort_ui::cancel_stale(self);
        // A pen path under construction belongs to the document it was started on too.
        vector_ui::cancel_stale(self);
        // Object Selection's analysis put aside by an Adjustment Brush hover goes with its document (#17619).
        crate::object_finder::drop_stale_kept(self);
        let ids: Vec<DocId> = self.session.documents().iter().map(|d| d.doc.id).collect();
        crate::menus::retain_transform_modes(self);
        // Where the document of view `i` is now. Views not tracked yet keep their index.
        let now = |i: usize| match self.view_docs.get(i) {
            Some(id) => ids.iter().position(|d| d == id),
            None => (i < ids.len()).then_some(i),
        };
        let mut views: Vec<Option<state::View>> = ids.iter().map(|_| None).collect();
        for (i, v) in std::mem::take(&mut self.ui.views).into_iter().enumerate() {
            if let Some(slot) = now(i).and_then(|to| views.get_mut(to)) {
                *slot = Some(v);
            }
        }
        self.ui.views = views.into_iter().map(Option::unwrap_or_default).collect();
        canvas::document_windows::sync_documents(self, &ids);
        if self.session.prefs().workspace.open_documents_as_tabs
            && let Some(previous) = previous
        {
            let new_docs: Vec<DocId> = ids.iter().filter(|id| !self.view_docs.contains(id)).copied().collect();
            canvas::document_windows::join_active_window(self, previous, &new_docs);
        }
        if !self.session.prefs().workspace.open_documents_as_tabs {
            let new_docs: Vec<DocId> = ids.iter().filter(|id| !self.view_docs.contains(id)).copied().collect();
            let ctx = self.ctx().clone();
            for id in new_docs {
                // A document already in a floating window keeps it.
                if !crate::view_cmds::document_is_floating(self, id) {
                    crate::view_cmds::invoke(self, &ctx, "window.arrange.floatInWindow", &json!({"document": id.0}));
                }
            }
        }
        // A new document opens on a zoom stop below its fit only in a docked tab (#17927); one that opens in a floating
        // window keeps the exact fit it had.
        for (i, id) in ids.iter().enumerate() {
            if !self.view_docs.contains(id)
                && crate::view_cmds::document_is_floating(self, *id)
                && self.ui.views[i].pending == [craft::ui::canvas::ViewRequest::Open]
            {
                self.ui.views[i].clear_pending();
                self.ui.views[i].place(craft::ui::canvas::ViewCommands::FitOnScreen);
            }
        }
        self.canvases.retain(|(doc, _), _| ids.contains(doc));
        self.raster_logs.retain(|(doc, _), _| ids.contains(doc));
        self.navigator_textures.retain(|doc, _| ids.contains(doc));
        // Closing a document cancels its page work; its GPU pages go with `retain_gpu_documents`.
        self.streams.retain(|doc, _| ids.contains(doc));
        // A parameter dialog holds a target in a document that has left the session: it closes with it.
        let closed: Vec<DocId> = self.view_docs.iter().filter(|d| !ids.contains(d)).cloned().collect();
        if !closed.is_empty() {
            let ctx = self.ctx().clone();
            crate::dialogs::cancel_for_closed(self, &ctx, &closed);
        }
        self.view_docs = ids;
        self.sync_mask_targets();
        // With no document left, no canvas paints the Levels clipping display to drop its cache.
        if self.session.documents().is_empty() {
            self.levels_clipping = None;
        }
        // Commands may close and reopen a preserved-ID document before the next repaint.
        canvas::retain_gpu_documents(self);
    }
}

/// Layer › Layer Mask commands that add a layer mask: Photoshop targets the new mask (#2166).
const ADDS_LAYER_MASK: [&str; 5] = [
    "layer.layerMask.revealAll",
    "layer.layerMask.hideAll",
    "layer.layerMask.revealSelection",
    "layer.layerMask.hideSelection",
    "layer.layerMask.fromTransparency",
];

/// The status line of a failed command run: the refusal in the interface language (see [`translated_refusal`], which
/// leaves out the engine's wrapper), and any other error as the engine gave it.
pub(crate) fn refusal_status(error: &str) -> String {
    translated_refusal(error).unwrap_or_else(|| error.to_string())
}

/// `before` (the text ahead of a refusal) without the engine's "command `id` is not available right now: " wrapper
/// that directly precedes the refusal: the status names the reason, not the command id, and the wrapper is English.
/// Outer text such as "action `X` step N failed: " stays.
fn without_wrapper(before: &str) -> &str {
    before.strip_suffix("` is not available right now: ").and_then(|head| head.rfind("command `")).and_then(|at| before.get(..at)).unwrap_or(before)
}

/// The engine refusal in `error` that the status bar shows in the interface language: Brightness/
/// Contrast's hidden and empty layer alerts (#14359), Global Light's Background-only reason (#14681), a
/// filter greyed on a locked layer, Content-Aware Fill's output into a locked layer (#20560), an edit
/// refused by a locked group around the layer (#20890), Convert to Smart Object refused while a smart object's contents are
/// open for editing,
/// alone or at the end of a longer message after a `: ` (a greyed command's reason, a failed action
/// step, a batch's first failure). What comes before the refusal is kept as it was, except the engine's
/// "command `id` is not available right now: " wrapper; only the refusal is translated. The command's own error keeps the English text for automation. Global Light's and the
/// locked layer's reasons are spelled out so `cargo xtask i18n-coverage` lists them; the Brightness/Contrast alerts are the engine's
/// constants and are looked up as they are.
pub(crate) fn translated_refusal(error: &str) -> Option<String> {
    use crate::shortcut_dispatch::LAYER_LOCKED;
    use photocraft_engine::adjust_cmds::{BRIGHTNESS_CONTRAST_EMPTY, BRIGHTNESS_CONTRAST_UNAVAILABLE};
    use photocraft_engine::commands::GROUP_LOCKED;
    use photocraft_engine::edit_menu_cmds::{CAF_LOCKED_GROUP, CAF_LOCKED_OUTPUT};
    use photocraft_engine::layer_menu_cmds::GLOBAL_LIGHT_BACKGROUND_ONLY;
    use photocraft_engine::smart_cmds::SMART_CONTENTS_OPEN;
    [
        BRIGHTNESS_CONTRAST_UNAVAILABLE,
        BRIGHTNESS_CONTRAST_EMPTY,
        GLOBAL_LIGHT_BACKGROUND_ONLY,
        LAYER_LOCKED,
        CAF_LOCKED_OUTPUT,
        CAF_LOCKED_GROUP,
        GROUP_LOCKED,
        SMART_CONTENTS_OPEN,
    ]
    .into_iter()
    .find_map(|reason| {
        let before = error.strip_suffix(reason).filter(|before| before.is_empty() || before.ends_with(": "))?;
        let text = match reason {
            GLOBAL_LIGHT_BACKGROUND_ONLY => tl!("the document has only the Background layer"),
            LAYER_LOCKED => tl!("the layer is locked"),
            CAF_LOCKED_OUTPUT => tl!("the layer is locked, so Content-Aware Fill cannot fill it"),
            CAF_LOCKED_GROUP => tl!("the layer's group is locked, so Content-Aware Fill cannot add a layer to it"),
            GROUP_LOCKED => tl!("Could not complete your request because its group is locked"),
            SMART_CONTENTS_OPEN => {
                tl!("a smart object's contents are open for editing; close the contents document (save it first to keep its edits) before converting it")
            }
            _ => tl!(reason),
        };
        Some(format!("{}{text}", without_wrapper(before)))
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod image_processor_empty_source_tests {
    use super::*;

    #[test]
    fn confirming_image_processor_with_no_source_replaces_the_form_with_an_alert() {
        let input = tempfile::tempdir().unwrap();
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let ctx = app.ctx().clone();
        crate::menus::invoke(&mut app, &ctx, "file.scripts.imageProcessor", json!({})).unwrap();
        let id = app.framework.dialogs.stack().top().unwrap();
        let output = input.path().join("processed");
        app.framework.dialogs.set_json_field(&ctx, id, "input", json!(input.path())).unwrap();
        app.framework.dialogs.set_json_field(&ctx, id, "output", json!(output)).unwrap();

        crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
        assert!(app.framework.dialogs.get_dyn(id).is_none());
        assert_eq!(crate::dialogs::alerts::alerts(&app).len(), 1);
        assert_eq!(app.ui.status, "There were no source files that could be opened by PhotoCraft.");
        assert!(!output.exists());
    }
}
