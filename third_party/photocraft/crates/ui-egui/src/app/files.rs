use craft::behavior::PixelSize;
use craft::ui::patterns::form_dialogs::DocumentOptions;
use photocraft_engine::color_cmds::ColorExt;

use super::{
    DocId, ExportSettings, FormatChoices, PhotocraftApp, SAVE_OPTIONS_OPEN, SaveKind, Value, file_open, jobs_ui, json, notices, open_prompt, plain_raster,
    preset_files_ui, saved_revision_after_write,
};
use crate::{camera_raw_ui, dds_options_ui, jpeg_options_ui, targa_options_ui, tiff_options_ui};

impl PhotocraftApp {
    /// Record `path` as the most-recently-opened file (File › Open Recent): de-duplicated, newest
    /// first, capped at Preferences › File Handling › Recent File List Contains. The list lives in
    /// the preferences (`fileHandling.recentFiles`), so it survives a restart; `ui.recent_files`
    /// mirrors it for the menus and the Home screen.
    pub fn push_recent(&mut self, path: &str) {
        let cap = self.recent_cap();
        let mut r = self.session.prefs().file_handling.recent_files.clone();
        r.retain(|p| p != path);
        r.insert(0, path.to_string());
        let evicted: Vec<String> = if r.len() > cap { r[cap..].to_vec() } else { Vec::new() };
        r.truncate(cap);
        *self.ui.recent_files = r.clone();
        self.session.prefs.edit(|p| p.file_handling.recent_files = r);
        let mut cache = self.thumbnail_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.invalidate(path);
        for evicted_path in evicted {
            cache.invalidate(&evicted_path);
        }
    }

    /// File › Open Recent › Clear Recent File List.
    pub fn clear_recent(&mut self) {
        self.ui.recent_files.clear();
        self.session.prefs.edit(|p| p.file_handling.recent_files.clear());
        self.thumbnail_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// Take one file off the recent list (the Home screen's × or Remove from Recent, #2691). The
    /// file stays on disk, and opening it again lists it again.
    pub fn remove_recent(&mut self, path: &str) {
        self.ui.recent_files.retain(|p| p != path);
        self.session.prefs.edit(|p| p.file_handling.recent_files.retain(|r| r != path));
        self.thumbnail_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).invalidate(path);
    }

    /// How many recent files to remember ("Recent File List Contains", 0–100).
    pub fn recent_cap(&self) -> usize {
        self.session.prefs().file_handling.recent_file_count.min(100) as usize
    }

    /// Mirror the stored recent-file list into the UI state (after loading the preferences, or
    /// when the Preferences dialog or an agent changes the list or its length). Cheap enough to
    /// run every frame: a slice comparison of at most 100 paths, no allocation unless it changed.
    pub fn sync_recent(&mut self) {
        let cap = self.recent_cap();
        let stored = &self.session.prefs().file_handling.recent_files;
        let want = stored.get(..cap.min(stored.len())).unwrap_or_default();
        if self.ui.recent_files.as_slice() != want {
            *self.ui.recent_files = want.to_vec();
        }
    }

    /// Open a file's bytes as a new document named `name`; returns the import warnings (also
    /// shown to the user). Files from disk go through [`open_file`](Self::open_file), which also
    /// remembers the path. Brush and gradient files go to the preset libraries instead.
    pub fn open_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<Vec<String>, String> {
        self.open_bytes_from(name, bytes, None)
    }

    /// [`Self::open_bytes`] for a file read from `path` (File › Save writes back there; it goes
    /// to Open Recent), when known.
    pub(crate) fn open_bytes_from(&mut self, name: &str, bytes: &[u8], path: Option<&str>) -> Result<Vec<String>, String> {
        self.open_bytes_placed(name, bytes, path, None, None)
    }

    /// [`Self::open_bytes_from`] for a file dropped on a tab slot (`slot`) or opened as one of a
    /// set (`order`): both survive the inline decode, a memory prompt and the final placement.
    pub(crate) fn open_bytes_placed(
        &mut self,
        name: &str,
        bytes: &[u8],
        path: Option<&str>,
        slot: Option<usize>,
        order: Option<crate::jobs_ui::OpenOrder>,
    ) -> Result<Vec<String>, String> {
        if self.hosted() {
            return self.place_bytes(name, bytes.to_vec(), None).map(|_| Vec::new());
        }
        if let Some(r) = preset_files_ui::open(self, name, bytes) {
            return r.map(|()| Vec::new());
        }
        // Decoded on a worker: a tab with progress appears now, the document when it's ready
        // (warnings are shown then).
        if self.background_jobs {
            jobs_ui::start_open(self, name, path.map(str::to_string), jobs_ui::bytes(bytes), slot, order)?;
            return Ok(Vec::new());
        }
        let import = self.services.import.as_ref().ok_or("no importer configured")?;
        let opts = photocraft_io::ImportOptions {
            keep_raw: self.session.prefs().raw_defaults.open_in_camera_raw,
            ..photocraft_engine::jobs::import_options(self.session.prefs())
        };
        // A PSD and a magic-detected TIFF both go through the typed IO path: only it carries
        // `PsdApprovalRequired` (and, for a PSD, the structured damaged flag), so a layered
        // TIFF's high-memory decision can raise its prompt instead of becoming a terminal
        // string. Every other format keeps the shell's import service. `detect` gets no name:
        // given one it falls back to the extension, and a `.tif` name alone is no TIFF.
        let typed_open = photocraft_io::is_psd(bytes) || photocraft_formats::detect("", bytes) == Some(photocraft_formats::Format::Tiff);
        let (mut doc, warnings, damaged) = if typed_open {
            // Read PSD damage as structured information in the same decode, not by
            // retrying an error or matching the text of a compatibility warning. A TIFF never
            // sets it: its layered import has no damaged-content confirmation.
            let (r, damaged) = match photocraft_io::import_for_open(name, bytes, &opts) {
                Ok(result) => result,
                Err(photocraft_io::IoError::PsdApprovalRequired { .. }) => {
                    jobs_ui::start_open(self, name, path.map(str::to_string), jobs_ui::bytes(bytes), slot, order)?;
                    return Ok(Vec::new());
                }
                Err(error) => return Err(error.to_string()),
            };
            (r.document, r.warnings, damaged)
        } else {
            let (doc, warnings) = import(name, bytes, &opts)?;
            (doc, warnings, false)
        };
        // Decode under the source name; only a successfully opened template becomes untitled.
        let opened_name = self.open_name(name);
        if opened_name != name {
            doc.name = opened_name.clone();
        }
        let name = &opened_name;
        // Preferences › Raw Defaults › Resolution, as the engine's open applies it.
        photocraft_engine::file_cmds::raw_defaults(&self.session, &warnings, &mut doc);
        // Edit › Color Settings policies apply on open; Ask When Opening holds the file back
        // until its prompt is answered, and later files wait behind it (`open_prompt`).
        // Missing fonts are read from the document itself: it may not be open yet (#4559).
        let warnings = file_open::with_missing_fonts_of(&doc, warnings);
        // A developed raw has no embedded profile to ask about.
        let developed = warnings.iter().any(|w| w.contains(photocraft_io::raw::DEVELOPED_NOTE));
        let question = self.session.color().open_question(&doc).filter(|_| !developed);
        let wants_raw = camera_raw_ui::wants_open_dialog(self, &warnings);
        open_prompt::arrive(
            self,
            open_prompt::Held {
                doc,
                read_only: photocraft_io::affinity::is_affinity(bytes) || photocraft_io::is_tx_texture(name, bytes),
                damage_pending: damaged,
                name: name.to_string(),
                path: path.map(str::to_string),
                warnings: warnings.clone(),
                bytes: (wants_raw && path.is_none()).then(|| std::sync::Arc::new(bytes.to_vec())),
                slot,
                order,
                question,
                policy_applied: false,
                smart_object: false,
            },
        );
        Ok(warnings)
    }

    /// Open bytes supplied by an authenticated automation client without
    /// invoking user-configured script-event paths outside the granted root.
    /// Returns the import warnings (also shown to the user). Brush and gradient
    /// files go to the preset libraries, as for interactive opens.
    pub fn open_automation_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<Vec<String>, String> {
        self.open_automation_bytes_with_approval(name, bytes, false)
    }

    /// [`Self::open_automation_bytes`] with the caller's high-memory approval for the imported bytes.
    pub fn open_automation_bytes_with_approval(&mut self, name: &str, bytes: &[u8], approved: bool) -> Result<Vec<String>, String> {
        let events_enabled = self.session.prefs().script_events.enabled;
        if events_enabled {
            self.session.edit_prefs(|prefs| prefs.script_events.enabled = false);
        }
        let result = match preset_files_ui::open(self, name, bytes) {
            Some(r) => r.map(|()| Vec::new()),
            None => self.import_automation_document(name, bytes, approved),
        };
        if events_enabled {
            self.session.edit_prefs(|prefs| prefs.script_events.enabled = true);
        }
        result
    }

    /// The document half of [`open_automation_bytes`](Self::open_automation_bytes): no script
    /// events and no Color Settings policy (which may read user-configured profile paths).
    fn import_automation_document(&mut self, name: &str, bytes: &[u8], approved: bool) -> Result<Vec<String>, String> {
        self.sync_document_snap();
        let import = self.services.import.as_ref().ok_or("no importer configured")?;
        let mut opts = photocraft_engine::jobs::import_options(self.session.prefs());
        opts.psd_high_memory_approved = approved;
        let (mut doc, warnings) = import(name, bytes, &opts)?;
        photocraft_engine::file_cmds::raw_defaults(&self.session, &warnings, &mut doc);
        // The caller records the path it read from.
        self.session.add_document(doc, None);
        if let Some(st) = self.session.active_mut() {
            st.source_read_only = photocraft_io::affinity::is_affinity(bytes) || photocraft_io::is_tx_texture(name, bytes);
        }
        self.sync_views();
        self.ui.status = crate::i18n::fmt(tl!("Opened {name}"), &[("name", name)]);
        self.ui.status_error = false;
        notices::io_warnings(self, &crate::i18n::fmt(tl!("Opened {name}"), &[("name", name)]), &warnings);
        Ok(warnings)
    }

    /// Save the active document to `path`, or to a path chosen in the save dialog (which
    /// continues on a later frame, see `file_dialog`). Returns `{"path", "warnings"}` (the export
    /// warnings are also shown to the user).
    pub fn save_as(&mut self, path: Option<String>) -> Result<Value, String> {
        self.save_as_with(path, FormatChoices::default())
    }

    /// [`Self::save_as`] with the format choices already made, which skip their prompts:
    /// `file.save` and `file.saveAs` with `tgaBits` (no Targa Options), `ddsCompression` or
    /// `ddsMipmaps` (no DDS Options), or `quality` or `jpegFormat` (no JPEG Options).
    pub fn save_as_with(&mut self, path: Option<String>, choices: FormatChoices) -> Result<Value, String> {
        self.save_dialog_flow(path, choices, false)
    }

    /// [`Self::save_as_with`]. `plain_save` marks File › Save that had to ask for a file name
    /// (a flat file): confirming the document's own file is recorded as a `file.save` step,
    /// which writes whichever file the action is played on, not as a Save As to a fixed path.
    pub(crate) fn save_dialog_flow(&mut self, path: Option<String>, choices: FormatChoices, plain_save: bool) -> Result<Value, String> {
        if self.smart_svg.modal_open() {
            return Err("Answer Edit SVG Contents before starting a save".into());
        }
        if self.save_options_open() {
            return Err(SAVE_OPTIONS_OPEN.into());
        }
        // Edit Contents documents save back into their smart object.
        if path.is_none() && self.session.is_enabled("layer.smartObjects.saveContents") {
            self.run("layer.smartObjects.saveContents", serde_json::json!({}))?;
            return Ok(serde_json::json!({"path": "smart object", "warnings": []}));
        }
        if let Some(path) = path {
            return self.save_to(path, choices);
        }
        let st = self.session.active().ok_or("no document")?;
        // PDN imports default to our native format, which preserves Paint.NET's blend modes;
        // Krita imports to OpenRaster, which Krita opens with its layers.
        // Other files keep their format only when it can retain their layers. A plain raster
        // (including an unlocked transparent PNG) can keep its flat format; editable contents,
        // masks and layer appearance settings need a layered format even with just one layer.
        let flat = plain_raster(&st.doc).is_some();
        let ext = st.path.as_deref().and_then(|p| std::path::Path::new(p).extension()).map(|e| e.to_string_lossy().to_ascii_lowercase());
        // An OpenRaster file only when it holds the whole document (#3806): else PSD is offered.
        let holds_ora = st.path.as_deref().is_some_and(|p| photocraft_engine::file_cmds::holds_at(&st.doc, p));
        // A JPEG whose lone layer has transparency it can't keep is offered as a PNG, as
        // Photoshop's Save does once pixels are deleted (#2223).
        let transparent_jpeg = ext.as_deref().and_then(photocraft_formats::from_extension) == Some(photocraft_formats::Format::Jpeg)
            && plain_raster(&st.doc).is_some_and(|l| !crate::opaque_layer(&st.doc, l));
        let writable = ext.is_some_and(|e| {
            matches!(e.as_str(), photocraft_format::EXTENSION | "psd" | "psb" | "tif" | "tiff")
                || (e == "ora" && holds_ora)
                || (flat && photocraft_formats::from_extension(&e).is_some_and(|f| f.capabilities().write == photocraft_formats::Availability::Available))
        });
        let suggested = match &st.path {
            Some(p) if transparent_jpeg => std::path::Path::new(p).with_extension("png").to_string_lossy().into_owned(),
            Some(p) if writable => p.clone(),
            p => {
                let source = p.as_deref().unwrap_or(&st.doc.name);
                let ext = match photocraft_engine::file_cmds::extension(source).as_deref() {
                    Some("pdn") => "pcraft",
                    Some("kra" | "krz") => "ora",
                    _ => "psd",
                };
                std::path::Path::new(source).with_extension(ext).to_string_lossy().into_owned()
            }
        };
        let doc = st.doc.id;
        self.pick_save(&suggested, move |app, path| {
            app.with_document(doc, |app| {
                let own = app.session.active().and_then(|st| st.path.clone());
                // Confirming the document's own file: ask first if another app changed it (#6596).
                if plain_save
                    && own.as_deref() == Some(path.as_str())
                    && let Some(r) = crate::disk_change_prompt::intercept(app, doc, &path, true, choices)
                {
                    return r;
                }
                let from = app.session.journal.len();
                let r = app.save_to(path.clone(), choices)?;
                if plain_save && own.as_deref() == Some(path.as_str()) {
                    app.journal_as_plain_save(&path, from);
                }
                Ok(r)
            })
        })
    }

    /// [`Self::save_as_with`] once the path is known.
    pub(crate) fn save_to(&mut self, path: String, choices: FormatChoices) -> Result<Value, String> {
        if self.smart_svg.modal_open() {
            return Err("Answer Edit SVG Contents before starting a save".into());
        }
        // An RGB Targa asks for its bits per pixel, a DDS texture for its compression, and a JPEG
        // for its quality and format, unless the caller chose them; the save continues from the
        // prompt (still a copy when it would be one without the prompt), which records the step
        // once answered.
        if choices.tga_bits.is_none() && targa_options_ui::wants_prompt(self, &path) {
            let copy = self.saves_copy(&path, None)?;
            targa_options_ui::park(self, path.clone(), copy, "file.saveAs")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        if choices.dds.is_none() && dds_options_ui::wants_prompt(&path) {
            let copy = self.saves_copy(&path, None)?;
            dds_options_ui::park(self, path.clone(), copy, "file.saveAs")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        if choices.jpeg.is_none() && jpeg_options_ui::wants_prompt(self, &path) {
            let copy = self.saves_copy(&path, None)?;
            jpeg_options_ui::park(self, path.clone(), copy, "file.saveAs")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        // A TIFF asks for TIFF Options (compression, pyramid, transparency, layers); the save
        // continues from the prompt, which records the step once answered.
        if choices.tiff.is_none() && tiff_options_ui::wants_prompt(self, &path) {
            tiff_options_ui::park(self, path.clone(), false, "file.saveAs")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        let tiff_layers = choices.tiff.and_then(|t| t.layers);
        self.save_as_step(path, tiff_layers, choices)
    }

    /// File › Save back to the document's own file, recorded as a `file.save` step with the
    /// Targa, DDS or JPEG answer in `choices` (a replayed or scripted Save of a flat file brings
    /// its own).
    pub(crate) fn save_in_place(&mut self, path: String, choices: FormatChoices) -> Result<Value, String> {
        if self.save_options_open() {
            return Err(SAVE_OPTIONS_OPEN.into());
        }
        let r = self.write_save(path, None, choices)?;
        // JPEG Options are recorded only where they change something
        // ([`jpeg_options_ui::plain_save_step`]); the Targa and DDS answers as given.
        let mut step = jpeg_options_ui::plain_save_step(choices.jpeg);
        FormatChoices { jpeg: None, ..choices }.record(&mut step);
        photocraft_engine::actions_cmds::note_automation_step(&mut self.session, "file.save", &step);
        self.session.journal.push(("file.save".into(), step));
        Ok(r)
    }

    /// File › Save over the flat file the document came from, which still holds it
    /// ([`crate::saves_flat_in_place`]): a JPEG asks JPEG Options first, as Photoshop does
    /// (#2223), a TIFF its TIFF Options, and an RGB Targa or a DDS texture its Targa or DDS
    /// Options, unless `choices` answer them; the answer writes the file and is recorded as a
    /// plain `file.save` (#3531). Anything else is written straight back.
    pub(crate) fn save_flat_in_place(&mut self, path: String, choices: FormatChoices) -> Result<Value, String> {
        if self.save_options_open() {
            return Err(SAVE_OPTIONS_OPEN.into());
        }
        if choices.tga_bits.is_none() && targa_options_ui::wants_prompt(self, &path) {
            let copy = self.saves_copy(&path, None)?;
            targa_options_ui::park(self, path.clone(), copy, "file.save")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        if choices.dds.is_none() && dds_options_ui::wants_prompt(&path) {
            let copy = self.saves_copy(&path, None)?;
            dds_options_ui::park(self, path.clone(), copy, "file.save")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        if choices.jpeg.is_none() && jpeg_options_ui::wants_prompt(self, &path) {
            let copy = self.saves_copy(&path, None)?;
            jpeg_options_ui::park(self, path.clone(), copy, "file.save")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        // A TIFF asks TIFF Options over its own file too, as Save As does.
        if choices.tiff.is_none() && tiff_options_ui::wants_prompt(self, &path) {
            tiff_options_ui::park(self, path.clone(), false, "file.save")?;
            return Ok(serde_json::json!({"path": path, "warnings": []}));
        }
        self.save_in_place(path, choices)
    }

    /// Writes the Save As and journals it as a `file.saveAs` step with its path (and TIFF,
    /// Targa, DDS or JPEG answer), so an action being recorded keeps it (#2032).
    fn save_as_step(&mut self, path: String, tiff_layers: Option<bool>, choices: FormatChoices) -> Result<Value, String> {
        let mut step = self.save_as_record(&path);
        let r = self.write_save(path, tiff_layers, choices)?;
        if let Some(layers) = tiff_layers {
            step["tiffLayers"] = layers.into();
        }
        choices.record(&mut step);
        photocraft_engine::actions_cmds::note_automation_step(&mut self.session, "file.saveAs", &step);
        self.session.journal.push(("file.saveAs".into(), step));
        Ok(r)
    }

    /// The `file.saveAs` step that records a Save As of the active document to `path`, taken
    /// before the save renames the document. With the document's own name kept (the name Save
    /// As suggests), only the folder and the extension are recorded, so the action saves each
    /// document it is played on under that document's name, as in Photoshop (#5305); a name
    /// typed in is recorded as it is.
    pub(crate) fn save_as_record(&self, path: &str) -> Value {
        let file = std::path::Path::new(path);
        let kept = self.own_file_stem().is_some_and(|own| file.file_stem().is_some_and(|s| s.to_string_lossy() == own));
        match (kept, file.extension()) {
            (true, Some(ext)) => {
                let folder = file.parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
                serde_json::json!({"folder": folder, "extension": ext.to_string_lossy()})
            }
            _ => serde_json::json!({"path": path}),
        }
    }

    /// `step` (a save answered in a format prompt, recorded with its `path`) as
    /// [`Self::save_as_record`] records it when it is a Save As of the active document.
    pub(crate) fn record_answered_save_as(&self, record: &str, step: &mut Value) {
        if record != "file.saveAs" {
            return;
        }
        let Some(path) = step.get("path").and_then(Value::as_str).map(str::to_owned) else { return };
        if let (Some(s), Value::Object(r)) = (step.as_object_mut(), self.save_as_record(&path)) {
            s.remove("path");
            s.extend(r);
        }
    }

    /// The name Save As suggests for the active document, without its extension: its file's,
    /// or its own for a document never saved ("Untitled" for one with no name).
    fn own_file_stem(&self) -> Option<String> {
        let st = self.session.active()?;
        let source = st.path.as_deref().unwrap_or(&st.doc.name);
        let stem = std::path::Path::new(source).file_stem().map(|s| s.to_string_lossy().into_owned()).filter(|s| !s.is_empty());
        Some(stem.unwrap_or_else(|| "Untitled".into()))
    }

    /// The file a recorded `file.saveAs` step writes: its `path`, or for a step recorded with
    /// the document's own name, that folder and extension with the active document's name.
    fn recorded_save_path(&self, params: &Value) -> Result<String, String> {
        if let Some(path) = params.get("path").and_then(Value::as_str).filter(|p| !p.is_empty()) {
            return Ok(path.to_string());
        }
        let (Some(folder), Some(ext)) =
            (params.get("folder").and_then(Value::as_str), params.get("extension").and_then(Value::as_str).filter(|e| !e.is_empty()))
        else {
            return Err("Save As needs a `path`, or a `folder` and an `extension`".into());
        };
        let stem = self.own_file_stem().ok_or("no document")?;
        let name = format!("{stem}.{ext}");
        Ok(if folder.is_empty() { name } else { std::path::Path::new(folder).join(name).to_string_lossy().into_owned() })
    }

    /// Re-label the Save As just journaled for `path` as File › Save (see [`Self::save_dialog_flow`]),
    /// keeping its Targa, DDS, JPEG or TIFF answer so playback writes the file the same way. A save
    /// parked behind Targa, DDS, JPEG or TIFF Options hasn't been journaled yet: it is recorded as
    /// File › Save once answered. Only a step journaled at index `from` or later (by this save)
    /// is re-labeled.
    pub(crate) fn journal_as_plain_save(&mut self, path: &str, from: usize) {
        if let Some(parked) = self.parked_save.as_mut().filter(|p| p.path.as_str() == path && p.record == "file.saveAs") {
            parked.record = "file.save";
            return;
        }
        // Only the path goes: a script's format answer stays, so a replay writes the file it is
        // played on the same way. Any other answer (TIFF layers) keeps the Save As.
        // A Save As that kept the document's own name was recorded as its folder (#5305); the
        // document now has that file, so it resolves back to `path`.
        let journal = &self.session.journal;
        let recorded = journal.last().filter(|last| last.0 == "file.saveAs" && journal.len() > from).and_then(|last| self.recorded_save_path(&last.1).ok());
        if recorded.is_some_and(|r| std::path::Path::new(&r) == std::path::Path::new(path))
            && let Some(last) = self.session.journal.last_mut()
            && let Some(step) = last.1.as_object()
            && step.keys().all(|k| {
                matches!(
                    k.as_str(),
                    "path"
                        | "folder"
                        | "extension"
                        | "tgaBits"
                        | "ddsCompression"
                        | "ddsMipmaps"
                        | "quality"
                        | "jpegFormat"
                        | "tiffCompression"
                        | "tiffTransparency"
                        | "tiffPyramid"
                )
            })
        {
            let mut step = step.clone();
            for k in ["path", "folder", "extension"] {
                step.remove(k);
            }
            *last = ("file.save".into(), Value::Object(step));
        }
    }

    /// Replays a recorded `file.save` / `file.saveAs` / `file.saveACopy` / `file.export.exportAs`
    /// step: no dialog or prompt, and the recorded TIFF, Targa, DDS or JPEG answer (if any) stands
    /// in for its prompt.
    pub(crate) fn replay_save(&mut self, id: &str, params: &Value) -> Result<Value, String> {
        if self.save_options_open() {
            return Err(SAVE_OPTIONS_OPEN.into());
        }
        if id == "file.save" {
            // The file the action is played on: one that holds the whole document, or a flat
            // file a recorded Save confirmed in the dialog while the document is still a plain
            // raster, so it is never flattened over (#3531, #3806), and only while that file held
            // just this one image (#5733). A flat file's recorded Targa, DDS or JPEG answer writes
            // the same way, without asking (#2223).
            let choices = FormatChoices::from_step(params, id)?;
            let st = self.session.active().ok_or("no document")?;
            let flat_own = |p: &str| {
                !photocraft_engine::file_cmds::saves_in_place(p)
                    && plain_raster(&st.doc).is_some()
                    && st.doc.file_encoding.source_images.is_none()
                    && photocraft_engine::file_cmds::extension(p).is_some_and(|e| {
                        photocraft_formats::from_extension(&e).is_some_and(|f| f.capabilities().write == photocraft_formats::Availability::Available)
                    })
            };
            let path = st.path.clone().filter(|p| photocraft_engine::file_cmds::holds_at(&st.doc, p) || flat_own(p)).ok_or(
                "Save writes back only to the document's own PSD, PSB, .pcraft or OpenRaster file (OpenRaster only when it holds everything), or to its own flat file while the document is a single plain layer and the file held only that image",
            )?;
            return self.save_in_place(path, choices);
        }
        if id == crate::export_dialog::COMMAND {
            // Export As has its own settings, its TGA bits included (#7207).
            return crate::export_dialog::replay(self, params);
        }
        let choices = FormatChoices::from_step(params, id)?;
        if id == "file.saveACopy" {
            let path = params.get("path").and_then(Value::as_str).filter(|p| !p.is_empty()).ok_or("Save a Copy needs a `path`")?;
            // A copy: the document keeps its own file and unsaved state, as when recorded (#4373).
            let doc = self.session.active().ok_or("no document")?.doc.clone();
            return crate::view_cmds::write_copy(self, &doc, path, choices);
        }
        let path = self.recorded_save_path(params)?;
        self.save_as_step(path, params.get("tiffLayers").and_then(Value::as_bool), choices)
    }

    /// What a save writes by default under the preferences: File Handling › Image Previews
    /// decides whether a PSD/PSB gets its thumbnail, and Maximize PSD and PSB File Compatibility
    /// whether it gets its real merged image. Ask When Saving has no dialog here yet, so it saves
    /// both, as Photoshop's checkboxes start on. Save Full-Size Composite in .pcraft Files decides
    /// whether a `.pcraft` save also writes `composite/full.png`. A JPEG or WebP is written the way the active
    /// document's file was (its JPEG quality, a WebP lossy at its quality or lossless), as
    /// Photoshop's Save and Save As options start there.
    pub(crate) fn save_settings(&self) -> ExportSettings {
        let file_handling = &self.session.prefs().file_handling;
        let previews = file_handling.image_previews != photocraft_engine::prefs::Ask::Never;
        let maximize = file_handling.maximize_psd_compatibility != photocraft_engine::prefs::Ask::Never;
        let mut settings = ExportSettings {
            image_previews: previews,
            psd_maximize_compatibility: maximize,
            pcraft_full_composite: file_handling.pcraft_full_composite,
            ..ExportSettings::default()
        };
        if let Some(st) = self.session.active() {
            let e = &st.doc.file_encoding;
            settings.jpeg_quality = e.jpeg_quality.map(|q| q.clamp(1, 100));
            settings.webp_lossless = e.webp_lossless.unwrap_or(settings.webp_lossless);
            settings.webp_quality = e.webp_quality.map(|q| q.min(100));
            settings.document_path = st.path.as_deref().map(std::path::PathBuf::from);
            settings.pcraft_cache = self.session.pcraft_cache(st.doc.id).cloned();
        }
        settings
    }

    /// Whether saving the active document to `path` writes a copy. `tiff_layers` is the TIFF
    /// Options answer: `Some(false)` discards the layers and saves a copy.
    fn saves_copy(&self, path: &str, tiff_layers: Option<bool>) -> Result<bool, String> {
        // A flat file that can't hold the document (its layers, or the layered file it lives in)
        // is written as a copy, as in Photoshop: the document keeps its file, so Save still
        // writes the layered original and the edits stay unsaved (#2550).
        // An OpenRaster file that can't hold everything (adjustment layers, styles…) is a copy too,
        // so the editable document isn't marked saved after losing them (#3806).
        let st = self.session.active().ok_or("no document")?;
        let tiff = |p: &str| matches!(photocraft_engine::file_cmds::extension(p).as_deref(), Some("tif" | "tiff"));
        let holds = photocraft_engine::file_cmds::holds_at(&st.doc, path) || tiff(path);
        let lives_layered = st.path.as_deref().is_some_and(|p| photocraft_engine::file_cmds::saves_in_place(p) || tiff(p));
        Ok(tiff_layers == Some(false) || (!holds && (plain_raster(&st.doc).is_none() || lives_layered)))
    }

    /// Writes the active document to a known path. `tiff_layers` is the TIFF Options answer:
    /// `Some(false)` discards the layers and saves a copy. `choices` are the Targa bits per pixel
    /// (`None`: 32 with an alpha channel or transparency, else 24), the DDS options and the JPEG
    /// Options.
    fn write_save(&mut self, path: String, tiff_layers: Option<bool>, choices: FormatChoices) -> Result<Value, String> {
        let copy = self.saves_copy(&path, tiff_layers)?;
        let settings = choices.apply(ExportSettings { tiff_layers: tiff_layers.unwrap_or(ExportSettings::default().tiff_layers), ..self.save_settings() });
        match self.write_document(path.clone(), &settings, copy)? {
            Some((path, warnings)) => Ok(serde_json::json!({"path": path, "warnings": warnings})),
            None => Ok(serde_json::json!({"path": path, "warnings": [], "pending": true, "job": self.jobs.last_started.map(|j| j.0)})),
        }
    }

    /// Encodes the active document with `settings` and writes it to `path`, which becomes the
    /// document's path unless saving a copy. A copy leaves the original's path and unsaved
    /// changes intact. Returns the path and the export warnings (also shown to the user), or
    /// `None` when the save went to a background job (#2017), which finishes it in
    /// [`jobs_ui::tick`].
    pub(crate) fn write_document(&mut self, path: String, settings: &ExportSettings, copy: bool) -> Result<Option<(String, Vec<String>)>, String> {
        if self.background_jobs
            && let Some(save) = self.services.save_file.clone()
        {
            // `start_save` checks the memory itself: other callers reach it directly.
            return jobs_ui::start_save(self, path, settings.clone(), copy, save, false);
        }
        // The file keeps the Layer Mask Display Options the document shows, also inherited ones.
        if let Some(index) = self.session.active_index() {
            self.session.own_mask_overlay(index);
        }
        let st = self.session.active().ok_or("no document")?;
        ensure_memory_to_save(&st.doc, &path)?;
        let (doc, written, previous) = (st.doc.id, st.revision, st.saved_revision);
        let export = self.services.export.as_ref().ok_or("no exporter configured")?;
        let (bytes, warnings) = export(&st.doc, &path, settings)?;
        let write = self.services.write.as_mut().ok_or("no writer configured")?;
        write(&path, &bytes)?;
        let revision = saved_revision_after_write(!self.services.write_unconfirmed, written, previous);
        self.saved(doc, revision, &path, &warnings, copy);
        Ok(Some((path, warnings)))
    }

    /// After `saver` was written to `path`, any other open document bound to that file no longer
    /// matches it: it loses the file and is marked unsaved, so it can't stay "saved" while its file
    /// holds something else, closing it asks first, and its own Save asks for a name instead of
    /// writing over the new file (#6597). Paths are compared as files, so another letter case on a
    /// case-insensitive volume or a hard link counts. A notice names the documents affected.
    pub(crate) fn detach_others_from_file(&mut self, path: &str, saver: DocId) {
        let others: Vec<(DocId, String)> = self
            .session
            .documents()
            .iter()
            .filter(|st| st.doc.id != saver && st.path.as_deref().is_some_and(|p| photocraft_engine::file_cmds::same_file(p, path)))
            .map(|st| (st.doc.id, st.doc.name.clone()))
            .collect();
        let mut detached = Vec::new();
        for (id, name) in others {
            let done = self.with_document(id, |app| {
                let st = app.session.active_mut().ok_or("no document")?;
                st.path = None;
                // No revision ever equals this, so the document reads as unsaved until saved again.
                st.saved_revision = u64::MAX;
                Ok(())
            });
            if done.is_ok() {
                detached.push(name);
            }
        }
        if detached.is_empty() {
            return;
        }
        let name = file_open::display_name(path);
        let title = {
            let template = "{name} was saved over from another tab";
            crate::i18n::fmt(tl!(template), &[("name", name.as_str())])
        };
        let lines = detached
            .iter()
            .map(|doc| {
                let template = "\"{doc}\" no longer has a file and is marked unsaved: save it under a new name to keep it";
                crate::i18n::fmt(tl!(template), &[("doc", doc.as_str())])
            })
            .collect();
        notices::post(self, title, lines, craft::theme::variant::Tone::Neutral, None);
    }

    /// Record a written save of document `doc` as it was at `revision`: its name, path and saved
    /// state (unless a copy), the status, script events and the warnings.
    pub(crate) fn saved(&mut self, doc: DocId, revision: u64, path: &str, warnings: &[String], copy: bool) {
        self.saved_inner(doc, revision, path, warnings, copy, SaveKind::User);
    }

    /// [`Self::saved`] for automation saves: no user-configured hooks (docs/control-protocol.md).
    pub(crate) fn saved_automation(&mut self, doc: DocId, revision: u64, path: &str, warnings: &[String], copy: bool) {
        self.saved_inner(doc, revision, path, warnings, copy, SaveKind::Automation);
    }

    fn saved_inner(&mut self, doc: DocId, revision: u64, path: &str, warnings: &[String], copy: bool, kind: SaveKind) {
        // Per-output Image Assets failures from the after-save hook, reported with this save (#11117).
        let mut asset_errors: Vec<String> = Vec::new();
        // The successful outputs and their folder, kept for the partial-failure status line.
        let mut asset_ok = 0usize;
        let mut asset_dir = String::new();
        // Automation: only a layered save becomes the document's file; a flat one is a
        // copy, as in the headless server (#2579).
        let (hooks, arm) = match kind {
            SaveKind::User => (true, true),
            SaveKind::Automation => {
                let holds = self.session.documents().iter().find(|st| st.doc.id == doc).is_some_and(|st| photocraft_engine::file_cmds::holds_at(&st.doc, path));
                (false, holds)
            }
        };
        self.ui.status = crate::i18n::fmt(tl!("Saved {name}"), &[("name", path)]);
        // The file was written, copy or not: another tab bound to it no longer matches it.
        self.detach_others_from_file(path, doc);
        if !copy {
            // A background save may finish while another document is active (or after its
            // document was closed, when there is nothing left to record).
            let _ = self.with_document(doc, |app| {
                if arm && app.session.active().is_some() {
                    app.session.saved_to(path.to_string());
                    // The job locked the document, but record the revision that was written.
                    if let Some(st) = app.session.active_mut() {
                        st.saved_revision = revision;
                    }
                    app.remember_stamp(doc, path);
                    // History Options › Automatically Create New Snapshot When Saving (#2966).
                    photocraft_engine::history_options_cmds::snapshot_on_save(&mut app.session);
                }
                // "Save Document" script events and File › Generate › Image Assets.
                if hooks && let Some(r) = photocraft_engine::automate_cmds::document_saved(&mut app.session, doc) {
                    let files = r["files"].as_array().map_or(0, Vec::len);
                    asset_ok = files;
                    asset_dir = r["dir"].as_str().unwrap_or("").to_string();
                    let n = files.to_string();
                    let dir = r["dir"].as_str().unwrap_or("");
                    asset_errors = r["errors"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|e| format!("{}: {}", e["asset"].as_str().unwrap_or("an asset"), e["error"].as_str().unwrap_or("the export failed")))
                        .collect();
                    let template = if asset_errors.is_empty() {
                        "Saved {path}; image assets: {n} in {dir}"
                    } else {
                        "Saved {path}; image assets: {n} in {dir} ({e} failed)"
                    };
                    let e = asset_errors.len().to_string();
                    app.ui.status = crate::i18n::fmt(tl!(template), &[("path", path), ("n", &n), ("dir", dir), ("e", &e)]);
                }
                Ok(())
            });
            // The file the document now lives in goes to the top of Open Recent and the Home
            // screen, as opening it does (#4400). Automation saves don't touch the user's list.
            if hooks {
                self.push_recent(path);
            }
        } else if self.disk_stamps.get(&doc).is_some_and(|(own, _)| own == path) {
            // A copy written over the document's own file is this app's change too.
            self.remember_stamp(doc, path);
        }
        self.thumbnail_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).invalidate(path);
        self.ui.status_error = false;
        let what = crate::i18n::fmt(tl!("Saved {name}"), &[("name", file_open::display_name(path).as_str())]);
        notices::io_warnings(self, &what, warnings);
        // #11117: a successful save whose Image Assets partially failed must say which outputs
        // did not land, and of which document: the status keeps the full saved path (same-named
        // documents only differ by their folder) and what did go out, the notice lists every failure.
        if !asset_errors.is_empty() {
            let e = asset_errors.len();
            let full = crate::i18n::fmt(tl!("Saved {name}"), &[("name", path)]);
            let title = crate::i18n::fmt(
                &crate::i18n::trn(crate::i18n::current(), e as u64, "{what}: {n} Image Assets output failed", "{what}: {n} Image Assets outputs failed"),
                &[("what", &full), ("n", &e.to_string())],
            );
            let written = crate::i18n::fmt(tl!("{ok} written to {dir}"), &[("ok", &asset_ok.to_string()), ("dir", &asset_dir)]);
            self.ui.status = format!("{title} ({written}): {}", asset_errors[0]);
            self.ui.status_error = true;
            notices::post(self, title, asset_errors, craft::theme::variant::Tone::Bad, None);
        }
        self.sync_views();
    }

    /// Note how `doc`'s own file at `path` looks now that the document read or wrote it.
    pub(crate) fn remember_stamp(&mut self, doc: photocraft_doc::DocId, path: &str) {
        match self.services.file_stamp.as_ref().and_then(|stamp| stamp(path)) {
            Some(now) => self.disk_stamps.insert(doc, (path.to_string(), now)),
            None => self.disk_stamps.remove(&doc),
        };
    }

    /// Another app changed `doc`'s own file at `path` since the document was opened from it or
    /// last saved to it. A file that is gone, or one never stamped, counts as unchanged.
    pub(crate) fn changed_on_disk(&self, doc: photocraft_doc::DocId, path: &str) -> bool {
        let Some((own, then)) = self.disk_stamps.get(&doc) else { return false };
        own == path && self.services.file_stamp.as_ref().and_then(|stamp| stamp(path)).is_some_and(|now| now != *then)
    }

    /// TIFF, Targa, DDS or JPEG Options is waiting on an answer before a save is written.
    pub(crate) fn save_options_open(&self) -> bool {
        self.parked_save.is_some()
    }

    /// Writes a save that waited on a format prompt (Targa, DDS, JPEG or TIFF Options) once answered:
    /// journals `step` as its command (`file.saveAs` for Save As, `file.saveACopy` for Save a
    /// Copy, `file.save` for a plain Save), so an action being recorded keeps it with this answer
    /// (#2032, #4373), reports a failure in the status bar, and releases a close prompt waiting on
    /// the save.
    pub(crate) fn write_answered_save(&mut self, ctx: &egui::Context, doc: DocId, path: String, settings: &ExportSettings, copy: bool, step: (&str, Value)) {
        let (record, mut step) = step;
        let written = self.with_document(doc, |app| {
            // Before the save renames the document: a Save As that keeps its own name records
            // only the folder (#5305).
            app.record_answered_save_as(record, &mut step);
            app.write_document(path, settings, copy)
        });
        if written.is_ok() {
            photocraft_engine::actions_cmds::note_automation_step(&mut self.session, record, &step);
            self.session.journal.push((record.into(), step));
        }
        match written {
            Err(e) => {
                self.ui.status = crate::i18n::fmt(tl!("Save failed: {error}"), &[("error", &e)]);
                self.ui.status_error = true;
            }
            Ok(Some(_)) if !copy => crate::discard_ui::saved_document(self, ctx, doc),
            // A background save releases the close prompt when it finishes (`jobs_ui`).
            Ok(_) => {}
        }
    }

    /// A print worker may still be handing a job to the system queue.
    pub(crate) fn printing(&self) -> bool {
        self.session.jobs().iter().any(|j| matches!(j.command.as_str(), "file.print" | "file.printOneCopy"))
    }

    /// A save is running in the background.
    pub(crate) fn saving(&self) -> bool {
        !self.jobs.saves.is_empty()
    }

    /// Save through the control session's capability-scoped writer. No file
    /// picker or ambient writer is reachable from this path. Returns the path
    /// written and the export warnings (also shown to the user).
    pub fn save_automation(&mut self, path: Option<String>) -> Result<Value, String> {
        self.save_automation_with(path, FormatChoices::default())
    }

    /// [`Self::save_automation`] writing with the format `choices` given (a Targa's `None`: 32
    /// with an alpha channel or transparency, else 24; a DDS texture's: uncompressed without
    /// mipmaps; a JPEG's: the file's own quality, Baseline). Automation saves never prompt.
    pub fn save_automation_with(&mut self, path: Option<String>, choices: FormatChoices) -> Result<Value, String> {
        let target = {
            let state = self.session.active().ok_or("no document")?;
            // As File › Save: without `path` only a layered file is written back (#416).
            path.or_else(|| state.path.clone().filter(|p| photocraft_engine::file_cmds::holds_at(&state.doc, p))).ok_or(
                "pass `path`: a save without one writes back only to the document's own PSD, PSB, .pcraft or OpenRaster file, and to OpenRaster only when it holds everything (adjustment layers, styles and masks don't fit)",
            )?
        };
        let reply = |path: &str, warnings: &[String]| json!({"path": path, "warnings": warnings});
        // Only the target is granted: a linked smart object's stored path is document data, so
        // PSD export writes that layer as pixels instead of embedding the file.
        let settings = ExportSettings { read_linked_files: false, ..choices.apply(self.save_settings()) };
        // #2017: the File › Save worker path, so the encode doesn't block the frame loop.
        if self.background_jobs
            && let Some(save) = self.services.automation_save.clone()
        {
            return match jobs_ui::start_save(self, target.clone(), settings, false, save, true)? {
                Some((path, warnings)) => Ok(reply(&path, &warnings)),
                None => {
                    let job = self.jobs.last_started;
                    Ok(json!({"path": target, "job": job, "pending": true, "warnings": []}))
                }
            };
        }
        let state = self.session.active().ok_or("no document")?;
        ensure_memory_to_save(&state.doc, &target)?;
        let (doc, revision) = (state.doc.id, state.revision);
        let export = self.services.export.as_ref().ok_or("no exporter configured")?;
        let (bytes, warnings) = export(&state.doc, &target, &settings)?;
        let write = self.services.automation_write.as_mut().ok_or("automation write authority is not configured")?;
        write(&target, &bytes)?;
        self.saved_automation(doc, revision, &target, &warnings, false);
        Ok(reply(&target, &warnings))
    }
}

/// The name a new document starts with.
const UNTITLED: &str = "Untitled-1";

impl PhotocraftApp {
    /// File › New's settings: those of the last document made with the dialog (Photoshop starts from
    /// them, #1810), else PhotoCraft's defaults. The name is always the default one. A stored value
    /// the dialog cannot show is ignored.
    #[allow(clippy::field_reassign_with_default)] // `DocumentOptions` is `#[non_exhaustive]`: it cannot be built with a struct expression here.
    pub(crate) fn new_document_options(&mut self) -> DocumentOptions {
        let last =
            craft::ui::runtime::memory::saved_value::<Option<DocumentOptions>>(self.ctx(), &crate::new_doc_ui::LAST_CREATED).filter(DocumentOptions::fits);
        let mut options = last.unwrap_or_else(|| {
            let mut defaults = DocumentOptions::default();
            defaults.size = PixelSize::new(1920, 1080);
            defaults.pixels_per_inch = 72.0;
            defaults
        });
        options.name = UNTITLED.to_owned();
        options
    }

    /// The size of the image on the clipboard, which File › New offers as its Clipboard preset.
    /// Opening the dialog is an explicit request, so the OS clipboard is read here, as for a paste.
    pub(crate) fn new_document_clipboard(&mut self) -> Option<PixelSize> {
        self.import_os_clipboard().ok()?;
        self.session.clipboard.as_ref().filter(|c| !c.bounds.is_empty()).map(|c| PixelSize::new(c.bounds.width(), c.bounds.height()))
    }
}

/// Refuses a save that won't fit in memory, before any encoding starts (#10024): on the web a
/// failed allocation aborts the module and the unsaved document is lost with it. The document
/// stays open and unchanged, and the message says how to free memory.
pub(crate) fn ensure_memory_to_save(doc: &photocraft_engine::doc::Document, path: &str) -> Result<(), String> {
    let name = file_open::display_name(path);
    photocraft_engine::memory_gate::ensure_for_save(&format!("save \u{201c}{name}\u{201d}"), photocraft_io::estimate_export_bytes(doc, path))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #11117: when Image Assets partially failed after a successful user save, the failures
    /// were dropped with the hook result and the status only counted the assets that worked.
    #[test]
    fn a_user_save_reports_image_assets_outputs_that_failed() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let root = std::env::temp_dir().join(format!("photocraft-11117-{}-{unique}", std::process::id()));
        let assets = root.join("probe-assets");
        std::fs::create_dir_all(&assets).unwrap();
        // `blocked` is a regular file, so the `blocked/fail.png` asset cannot create its folder;
        // `good.png` stays writable. No permissions or artificial results are involved.
        std::fs::write(assets.join("blocked"), "not a folder").unwrap();
        let path = root.join("probe.psd").to_string_lossy().into_owned();

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        // A save script closes this earlier tab, shifting the saved document's index.
        app.session.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        app.session.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        let doc = app.session.active().unwrap().doc.id;
        for name in ["good.png", "blocked/fail.png"] {
            let id = app.session.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
            // A layer with no pixels is "the layer is empty" before its path is even looked at,
            // so both layers carry a painted pixel and only the blocked folder can fail.
            app.session.execute("edit.fill", json!({"contents": "color", "color": "#808080"})).unwrap();
            app.session.execute("layer.renameLayer", json!({"layer": id, "name": name})).unwrap();
        }
        app.session.prefs.edit(|p| p.plug_ins.generator_enabled = true);
        app.session.file_menu.image_assets.push(doc);
        app.session
            .execute("file.scripts.scriptEventsManager", json!({"enabled": true, "add": {"event": "saveDocument", "steps": [["file.close", {"document": 0}]]}}))
            .unwrap();

        let revision = app.session.active().unwrap().revision;
        app.saved(doc, revision, &path, &[], false);

        assert_eq!(app.session.documents().len(), 1);
        assert_eq!(app.session.active().unwrap().doc.id, doc);

        assert_eq!(app.session.active().unwrap().path.as_deref(), Some(path.as_str()), "the document save itself succeeded");
        assert!(assets.join("good.png").is_file(), "the good asset was exported");
        let notice =
            app.ui.notices.iter().find(|notice| notice.tone == craft::theme::variant::Tone::Bad).expect("the failed asset is reported as an error notice");
        assert_eq!(notice.title, format!("Saved {path}: 1 Image Assets output failed"), "the failure names the saved document by its full path");
        assert_eq!(notice.lines.len(), 1, "{:?}", notice.lines);
        assert!(notice.lines[0].starts_with("blocked/fail.png: asset path"), "{:?}", notice.lines[0]);
        assert!(app.ui.status_error, "the status line carries the failure");
        assert!(app.ui.status.starts_with(&notice.title), "{}", app.ui.status);
        assert!(
            app.ui.status.contains("1 written to") && app.ui.status.contains("blocked/fail.png"),
            "the status keeps the success count, folder and first failure: {}",
            app.ui.status
        );
        // A clean generation afterwards reports the success line with no error notice (#11079 control).
        app.ui.notices.clear();
        app.session.execute("file.scripts.scriptEventsManager", json!({"enabled": false})).unwrap();
        std::fs::remove_file(assets.join("blocked")).unwrap();
        let revision = app.session.active().unwrap().revision;
        app.saved(doc, revision, &path, &[], false);
        assert!(app.ui.notices.iter().all(|notice| notice.tone != craft::theme::variant::Tone::Bad), "no notice when every asset went out");
        assert!(!app.ui.status_error);
        assert!(app.ui.status.contains("image assets: 2 in"), "{}", app.ui.status);
        let _ = std::fs::remove_dir_all(&root);
    }
}
