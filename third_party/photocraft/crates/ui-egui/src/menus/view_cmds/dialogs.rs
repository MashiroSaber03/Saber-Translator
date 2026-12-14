use super::dispatch::no_params;
use super::{PhotocraftApp, Value, json};
use crate::dialogs::image_processor_ui;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, Outcome as _, Props as _, Show as _};
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::{Label, UnitKind};
use craft::ui::runtime::requests::PathKind;
use craft::ui::value_drag::SliderScale;

#[path = "artboard_export_options.rs"]
mod artboard_export_options;
pub(crate) use artboard_export_options::nest as nest_artboard_export_options;
#[path = "artboard_name_options.rs"]
mod artboard_name_options;
pub(crate) use artboard_name_options::strip as strip_artboard_name_options;

// ---------- dialogs and pickers in front of engine commands ----------

/// The command ids whose dialog is a hosted parameter form built by [`params_for`] (Open EXR Parts included).
/// The dialogs area's `PARAM_FAMILIES` row owns exactly these.
const FORM_COMMANDS: [&str; 20] = [
    "file.openExrParts",
    "layer.videoLayers.interpretFootage",
    "file.automate.fitImage",
    "file.automate.conditionalModeChange",
    "file.export.layersToFiles",
    "file.export.layerCompsToFiles",
    "file.export.artboardsToFiles",
    "file.export.artboardsToPdf",
    "file.export.dataSetsAsFiles",
    "layer.new.artboard",
    "file.export.colorLookupTables",
    "file.automate.photomerge",
    "file.automate.mergeToHdrPro",
    "file.automate.lensCorrection",
    "file.scripts.imageProcessor",
    "file.automate.batch",
    "select.saveSelection",
    "select.loadSelection",
    "image.applyImage",
    "image.calculations",
];

/// Whether `key` is the command id of a form this file opens.
pub(crate) fn is_form(key: &str) -> bool {
    FORM_COMMANDS.contains(&key)
}

/// The reply of a command that opened a dialog.
fn opened(id: DialogId) -> Value {
    json!({"dialog": id.value().to_string()})
}

/// Opens the hosted parameter form of command `id`. `fixed` holds values the command needs that no row edits.
fn open_form(app: &mut PhotocraftApp, id: &str, title: &str, params: Vec<Param>, fields: DialogFields, fixed: Value) -> DialogId {
    let title = if id == DATA_SETS { Label::from(tl!("Export Data Sets as Files")) } else { crate::dialogs::filter_dialog::title_of(title) };
    open_form_label(app, id, title, params, fields, fixed)
}

/// [`open_form`] with its title already built (File Info's document name, #13824).
fn open_form_label(app: &mut PhotocraftApp, id: &str, title: Label, params: Vec<Param>, fields: DialogFields, fixed: Value) -> DialogId {
    if id == crate::dialogs::lens_batch_ui::COMMAND {
        crate::dialogs::lens_batch_ui::opened(app.ctx());
    }
    let key = id.to_owned();
    let image_processor = id == image_processor_ui::COMMAND;
    let calculations = id == crate::dialogs::calculations_ui::COMMAND;
    if image_processor {
        image_processor_ui::settings_opened(app.ctx());
    }
    crate::dialogs::params::open_param(app, id, fields, fixed, move |fields: &mut DialogFields| {
        derive(&key, fields);
        // Data Sets export starts without a destination, so Enter must not write into the working directory.
        let ready = key != DATA_SETS || fields.text("dir").is_some_and(|dir| !dir.trim().is_empty());
        let dialog = ParamDialog::command(key.clone(), title.clone(), params.clone()).ok_enabled(ready).values(Bind::bound(fields));
        if image_processor {
            image_processor_ui::settings_footer(dialog)
        } else if calculations {
            dialog.previews(true)
        } else if key == "file.export.artboardsToPdf" {
            dialog.ok_label(Label::from(tl!("Run")))
        } else {
            dialog
        }
    })
}

/// Brings a form's shell keys up to date with the values they follow, before each pass, OK and automation write (the
/// form's builder runs at each): a row takes one `visible_when` condition, so a row shown by two values is shown by a
/// shell key that combines them.
fn derive(id: &str, fields: &mut DialogFields) {
    if id == artboard_export_options::COMMAND {
        artboard_export_options::derive(fields);
    }
    if id == artboard_name_options::COMMAND {
        artboard_name_options::derive(fields);
    }
    if id == "image.applyImage" {
        apply_image_additive_derive(fields);
        apply_image_source_derive(fields);
        apply_image_mask_derive(fields);
    }
}

/// Choice options from `(id, label)` pairs whose labels are `tl!` literals at the call site.
fn opts(list: &[(&'static str, &'static str)]) -> Vec<(String, Label)> {
    list.iter().map(|(id, label)| ((*id).to_owned(), Label::from(*label))).collect()
}

/// Options named by the user's own text (action and set names): shown as they are.
fn named(list: &[String]) -> Vec<(String, Label)> {
    list.iter().map(|n| (n.clone(), Label::from(n.clone()))).collect()
}

/// Channel and layer options: the engine's fixed ids read as English words, every other name is data.
fn channels(list: &[String]) -> Vec<(String, Label)> {
    let special = |id: &str| -> Option<Label> {
        Some(Label::from(match id {
            "new" => tl!("New"),
            "none" => tl!("None"),
            "merged" => tl!("Merged"),
            "transparency" => tl!("Transparency"),
            "mask" => tl!("Mask"),
            "selection" => tl!("Selection"),
            _ => return None,
        }))
    };
    list.iter().map(|n| (n.clone(), special(n).unwrap_or_else(|| Label::from(n.clone())))).collect()
}

/// A choice row with `default` selected.
fn choice(key: &str, label: &'static str, options: Vec<(String, Label)>, default: &str) -> Param {
    Param::new(key, label, ParamKind::choice(options, Some(default.to_owned())))
}

/// The file formats the exports to files write.
fn export_formats() -> Vec<(String, Label)> {
    opts(&[("png", tl!("PNG")), ("jpg", tl!("JPEG")), ("psd", tl!("PSD")), ("tiff", tl!("TIFF")), ("webp", tl!("WebP")), ("bmp", tl!("BMP"))])
}

/// The reference application's File Type list of Artboards to Files and of Layer Comps to Files, in its order (#13635, #13947). Format names, not
/// translated.
fn artboard_formats() -> Vec<(String, Label)> {
    opts(&[("bmp", "BMP"), ("jpg", "JPEG"), ("pdf", "PDF"), ("psd", "PSD"), ("tga", "Targa"), ("tiff", "TIFF"), ("png8", "PNG-8"), ("png24", "PNG-24")])
}

/// The blending modes of the channel dialogs.
fn blend_modes() -> Vec<(String, Label)> {
    opts(&[
        ("multiply", tl!("Multiply")),
        ("screen", tl!("Screen")),
        ("normal", tl!("Normal")),
        ("overlay", tl!("Overlay")),
        ("softLight", tl!("Soft Light")),
        ("hardLight", tl!("Hard Light")),
        ("darken", tl!("Darken")),
        ("lighten", tl!("Lighten")),
        ("colorDodge", tl!("Color Dodge")),
        ("colorBurn", tl!("Color Burn")),
        ("linearBurn", tl!("Linear Burn")),
        ("linearDodge", tl!("Linear Dodge (Add)")),
        ("difference", tl!("Difference")),
        ("exclusion", tl!("Exclusion")),
        ("add", tl!("Add")),
        ("subtract", tl!("Subtract")),
    ])
}

/// A choice id read as words ("colorDodge" is "Color dodge"), translated when the catalog has the sentence.
pub(crate) fn label_of(key: &str) -> String {
    // A name that already reads as text ("iPhone 14 Pro Max", "Web 1920") is not camelCase.
    if key.contains(' ') {
        return tl!(key).to_owned();
    }
    let mut out = String::new();
    for (i, c) in key.chars().enumerate() {
        if i == 0 {
            out.extend(c.to_uppercase());
        } else if c.is_uppercase() {
            out.push(' ');
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    tl!(&out).to_owned()
}

/// A folder field with its Browse button.
fn folder(key: &str, label: &'static str, default: impl Into<String>) -> Param {
    Param::new(key, label, ParamKind::text(default)).browse(PathKind::Folder)
}

/// The JPEG quality of the exports to files: sent only for a JPEG with the Custom check box on, so an untouched
/// export writes what the command writes with no quality (a quality would also make a WebP lossy).
fn export_quality() -> Param {
    Param::new("quality", tl!("Quality"), ParamKind::optional_number(0.0, 12.0, None, 10.0, 0)).enabled_when("format", "jpg")
}

/// The boards Export Selected Artboards exports: the selected top-level artboards while an artboard is the active
/// layer, else none (the checkbox is greyed and every board is exported).
fn selected_artboards(app: &PhotocraftApp) -> Vec<u64> {
    let Some(st) = app.session.active() else { return Vec::new() };
    let is_board = |id: &photocraft_doc::LayerId| st.doc.layers.iter().any(|l| l.id == *id && l.artboard().is_some());
    if !st.active_layer.as_ref().is_some_and(is_board) {
        return Vec::new();
    }
    st.selected_layers().iter().copied().filter(is_board).map(|id| id.0).collect()
}

/// Artboards to Files' Export Selected Artboards boards (#13632): [`selected_artboards`], unless a hidden board is
/// among them. That case was not measured, so it keeps the export of every board (the checkbox greyed).
fn selected_visible_artboards(app: &PhotocraftApp) -> Vec<u64> {
    let selected = selected_artboards(app);
    let Some(st) = app.session.active() else { return Vec::new() };
    let hidden = |id: &u64| st.doc.layers.iter().any(|l| l.id.0 == *id && !l.visible);
    if selected.iter().any(hidden) { Vec::new() } else { selected }
}

/// Artboards to PDF's Export Selected Artboards (#13647): a checkbox over the command's own `artboards`, the ids of
/// `selected`. It opens ticked when there are any, else greyed and unticked, and it is set from the selection at every
/// open (a host-drawn row remembers nothing). Unticked, `artboards` is null and the command exports every board.
fn export_selected_artboards(selected: Vec<u64>) -> Param {
    let label = Label::from(tl!("Export Selected Artboards"));
    let ids = Value::from(selected.clone());
    let any = !selected.is_empty();
    let opening = ids.clone();
    let row = Param::custom("artboards", Label::Empty, move |ui, fields, _| {
        let ticked = any && matches!(fields.get("artboards"), Some(FieldValue::Json(Value::Array(_))));
        let out = Checkbox::new(Bind::given(ticked)).label(label.clone()).enabled(any).show(ui);
        match out.value().copied() {
            Some(true) if any => fields.set("artboards", FieldValue::Json(ids.clone())),
            // Kept as null, not removed: a missing key opens ticked again. The command takes null as every board.
            Some(false) => fields.set("artboards", FieldValue::Json(Value::Null)),
            _ => {}
        }
        out.response().clone()
    })
    // Without a row label, so the checkbox names itself, as a check box row does.
    .full_width();
    if any { row.opens_with(FieldValue::Json(opening)) } else { row }
}

/// A document's name without its extension.
fn stem(name: &str) -> String {
    name.rsplit_once('.').map_or(name, |(a, _)| a).to_owned()
}

/// File › Open EXR Parts…: with `{path}` in the parameters the picker is skipped; without, an EXR is picked first. Then
/// the parts and channel groups that become the layers of one document (a Maya/Arnold render writes one part per AOV).
fn open_exr_parts_dialog(app: &mut PhotocraftApp, params: &Value) -> Option<Result<Value, String>> {
    if let Some(path) = params.get("path").and_then(Value::as_str) {
        return Some(open_exr_parts(app, path));
    }
    Some(app.pick_file_bytes_filtered(&["exr"], |app, name, _bytes| open_exr_parts(app, &name)))
}

/// Reads the parts of the EXR at `path` and opens their form.
fn open_exr_parts(app: &mut PhotocraftApp, path: &str) -> Result<Value, String> {
    let info = app.run("file.exrParts", json!({"path": path})).map_err(|e| e.to_string())?;
    let entries = info.as_array().cloned().unwrap_or_default();
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path).to_owned();
    let mut rows = vec![
        Param::read_only_text("path", tl!("File"), file),
        choice("view", tl!("View"), opts(&[("both", tl!("Both")), ("left", tl!("Left")), ("right", tl!("Right"))]), "both"),
        Param::new("precomp", tl!("Add beauty precomp from the AOVs"), ParamKind::bool(false)),
    ];
    let mut any = false;
    for e in &entries {
        let kind = e["kind"].as_str().unwrap_or_default();
        let name = e["name"].as_str().unwrap_or_default();
        let channel_count = e["channels"].as_u64().unwrap_or(0);
        let key = format!("{kind}/{name}");
        match kind {
            "part" => {
                let on = !any && channel_count >= 3;
                any |= on;
                let label = format!("{name} ({}×{}, {channel_count} ch)", e["width"].as_u64().unwrap_or(0), e["height"].as_u64().unwrap_or(0));
                rows.push(Param::new(key, label, ParamKind::bool(on)));
            }
            "group" => rows.push(Param::new(key, format!("{name} ({channel_count} ch)"), ParamKind::bool(false))),
            _ => {}
        }
    }
    // Cryptomatte layers are information here (the picker comes separately); they ride along for the control channel.
    let crypto: Vec<Value> = entries.iter().filter(|e| e["kind"] == "cryptomatte").cloned().collect();
    let mut fixed = json!({"path": path});
    if !crypto.is_empty() {
        fixed["cryptomatte"] = Value::Array(crypto);
    }
    let id = open_form(app, "file.openExrParts", "Open EXR Parts…", rows, DialogFields::new(), fixed);
    Ok(opened(id))
}

/// The rows, and the opening values that are not row defaults, of command `id`'s form. `None` when `id` has no form or
/// its precondition (a document, a layer) is missing; the engine command then reports it.
pub(super) fn params_for(app: &mut PhotocraftApp, id: &str) -> Option<(Vec<Param>, DialogFields)> {
    let doc = app.session.active().map(|d| (d.doc.size.width, d.doc.size.height, d.doc.name.clone()));
    let dir = crate::dialogs::file_forms::default_dir(app);
    let plain = |rows: Vec<Param>| Some((rows, DialogFields::new()));
    match id {
        "layer.videoLayers.interpretFootage" => {
            let st = app.session.active()?;
            let layer = st.active_layer?;
            let fps = st.doc.layer(layer).and_then(|l| l.video.as_ref()).map_or(30.0, |v| f64::from(v.fps));
            plain(vec![Param::new("fps", tl!("Frame Rate"), ParamKind::number(Some(0.01), Some(1000.0), fps, 1.0, 2))])
        }
        "file.automate.fitImage" => {
            let (w, h, _) = doc?;
            // The values Fit Image last ran with, else the document's size (#13853). A stored value that isn't a
            // usable size is ignored. The engine keeps them in the preferences, so the rows opt out of the
            // dialog's own remembered values.
            let kept = app.session.prefs().dialogs.get(photocraft_engine::file_cmds::FIT_IMAGE).cloned().unwrap_or_default();
            let size = |key: &str| kept.get(key).and_then(Value::as_u64).filter(|v| (1..=300_000).contains(v)).and_then(|v| i64::try_from(v).ok());
            let enlarge = kept.get("dontEnlarge").and_then(Value::as_bool).unwrap_or(false);
            plain(vec![
                Param::new("width", tl!("Width"), ParamKind::int(Some(1), Some(300_000), size("width").unwrap_or(i64::from(w)))).not_remembered(),
                Param::new("height", tl!("Height"), ParamKind::int(Some(1), Some(300_000), size("height").unwrap_or(i64::from(h)))).not_remembered(),
                Param::new("dontEnlarge", tl!("Don't Enlarge"), ParamKind::bool(enlarge)).not_remembered(),
            ])
        }
        crate::dialogs::conditional_mode_change_dialog::COMMAND => plain(crate::dialogs::conditional_mode_change_dialog::rows()),
        "file.export.layersToFiles" => {
            let (_, _, name) = doc?;
            plain(vec![
                folder("dir", tl!("Destination"), dir),
                Param::new("prefix", tl!("File Name Prefix"), ParamKind::text(stem(&name))),
                Param::new("visibleOnly", tl!("Visible Layers Only"), ParamKind::bool(true)),
                choice("format", tl!("File Type"), export_formats(), "png"),
                export_quality(),
                // Shown for every file type (#13973).
                Param::new("iccProfile", tl!("Include ICC Profile"), ParamKind::bool(true)),
                Param::new("trim", tl!("Trim Layers"), ParamKind::bool(false)),
            ])
        }
        "file.export.layerCompsToFiles" => {
            let (_, _, name) = doc?;
            plain(vec![
                folder("dir", tl!("Destination"), dir),
                Param::new("prefix", tl!("File Name Prefix"), ParamKind::text(stem(&name))),
                // Right of the prefix field in the reference application, with the same label although it controls the
                // running index; ticked by default (#13941).
                Param::new("index", tl!("File Name Prefix:"), ParamKind::bool(true)),
                Param::new("selectedOnly", tl!("Selected Layer Comp Only"), ParamKind::bool(false)),
                // The reference application's list, PSD chosen when the dialog opens (#13947); scripts still default to png.
                choice("format", tl!("File Type:"), artboard_formats(), "psd"),
                export_quality(),
            ])
        }
        "file.export.artboardsToFiles" => {
            let (_, _, name) = doc?;
            let mut rows = vec![
                folder("dir", tl!("Destination"), dir),
                Param::new("prefix", tl!("File Name Prefix"), ParamKind::text(stem(&name))),
                // Include Overlapping Areas / Artboard Content Only, right below the prefix, with no caption (#13629).
                Param::new(
                    "content",
                    "",
                    ParamKind::radio(
                        opts(&[("overlapping", tl!("Include Overlapping Areas")), ("artboard", tl!("Artboard Content Only"))]),
                        Some("overlapping".to_owned()),
                    ),
                ),
                // Export Selected Artboards, below the overlap radios (#13632): as Artboards to PDF's, ticked when an
                // artboard is the active layer, else greyed, and set from the selection at every open.
                export_selected_artboards(selected_visible_artboards(app)),
                // Include Background in Export, ticked, the last control before the file type (#13631). Unticked, each board's
                // white fill is left out of PNG, TIFF and WebP files.
                Param::new("includeBackground", tl!("Include Background in Export"), ParamKind::bool(true)),
                // The reference application's list, PSD chosen when the dialog opens (#13635).
                choice("format", tl!("File Type"), artboard_formats(), "psd"),
            ];
            // Export Options and each file type's settings (#13636; the JPEG quality is one of them), then Include Artboard
            // Name and its Name Options (#13637). A section's body runs to the next section and hides with it, so both
            // checkboxes come before the Options section: after it, Include Artboard Name would show only with Export Options.
            let mut export = artboard_export_options::rows().into_iter();
            let mut name = artboard_name_options::rows(&crate::type_tool::families()).into_iter();
            rows.extend(export.next());
            rows.extend(name.next());
            rows.extend(export);
            rows.extend(name);
            plain(rows)
        }
        "file.export.artboardsToPdf" => {
            let (_, _, name) = doc?;
            plain(vec![
                folder("dir", tl!("Destination"), "").not_remembered(),
                Param::new("prefix", tl!("File Name Prefix"), ParamKind::text(stem(&name))).not_remembered(),
                export_selected_artboards(selected_artboards(app)),
                // Include Overlapping Areas / Artboard Content Only, below Export Selected Artboards, with no caption (#13646).
                Param::new(
                    "content",
                    "",
                    ParamKind::radio(
                        opts(&[("overlapping", tl!("Include Overlapping Areas")), ("artboard", tl!("Artboard Content Only"))]),
                        Some("overlapping".to_owned()),
                    ),
                ),
                // Ticked on first open (#13648).
                Param::new("includeBackground", tl!("Include Background in Export"), ParamKind::bool(true)),
                Param::new("encoding", tl!("Encoding"), ParamKind::radio(opts(&[("zip", tl!("ZIP")), ("jpeg", tl!("JPEG"))]), Some("jpeg".to_owned()))),
                Param::new("quality", tl!("Quality"), ParamKind::int(Some(0), Some(12), 10)).enabled_when("encoding", "jpeg"),
                // The page mode, a radio pair with no caption, Multi-Page Document first and selected (#13649).
                Param::new(
                    "mode",
                    "",
                    ParamKind::radio(
                        opts(&[("multiPage", tl!("Multi-Page Document")), ("perArtboard", tl!("Document Per Artboard"))]),
                        Some("multiPage".to_owned()),
                    ),
                ),
                // Unticked on first open; the form remembers it as the last run left it (#13644).
                Param::new("reversePageOrder", tl!("Reverse Page Order"), ParamKind::bool(false)),
            ])
        }
        "file.export.dataSetsAsFiles" => {
            use craft::host::PickRequest;
            use craft::ui::patterns::form_dialogs::PathRow;

            doc?;
            let destination = Param::custom("dir", tl!("Destination"), |ui, fields, _| {
                let current = fields.text("dir").unwrap_or_default().to_owned();
                let shown = PathRow::new(tl!("Destination"), Bind::given(current)).button(tl!("Select Folder…")).pick(PickRequest::folder("dialog")).show(ui);
                if let Some(path) = shown.picked.or_else(|| shown.edit.value().cloned()) {
                    fields.set("dir", path);
                }
                shown.response
            })
            .opens_with("");
            plain(vec![
                destination,
                Param::new("naming", tl!("File Naming"), ParamKind::text("{name}")),
                choice("extension", tl!("File Extension"), opts(&[(".psd", ".psd"), (".PSD", ".PSD")]), ".psd"),
            ])
        }
        "layer.new.artboard" => {
            let (w, h, _) = doc?;
            let mut presets = vec![(String::new(), Label::from(tl!("Custom")))];
            presets.extend(photocraft_engine::artboard_cmds::PRESETS.iter().map(|p| (p.0.to_owned(), Label::from(crate::i18n::t(p.0).to_owned()))));
            plain(vec![
                Param::new("name", tl!("Name"), ParamKind::text("")),
                choice("preset", tl!("Preset"), presets, ""),
                Param::new("width", tl!("Width"), ParamKind::int(Some(1), None, i64::from(w))),
                Param::new("height", tl!("Height"), ParamKind::int(Some(1), None, i64::from(h))),
                choice(
                    "background",
                    tl!("Background Contents"),
                    opts(&[("white", tl!("White")), ("black", tl!("Black")), ("transparent", tl!("Transparent"))]),
                    "white",
                ),
            ])
        }
        "file.export.colorLookupTables" => {
            let (_, _, name) = doc?;
            let base = stem(&name);
            // A selected adjustment is a common use case, but existing no-selection exports
            // continue to bake the entire visible stack. The scope remains explicit in the UI.
            let selected_adjustments = app.session.active().is_some_and(|st| {
                let chosen = st.selected_layers();
                !chosen.is_empty()
                    && chosen.iter().all(|id| {
                        st.doc.layers.iter().any(|root| root.id == *id)
                            && st.doc.layer(*id).is_some_and(|layer| layer.visible && matches!(layer.content, photocraft_doc::LayerContent::Adjustment(_)))
                    })
            });
            let scope = if selected_adjustments { "selected" } else { "all" };
            plain(vec![
                Param::new("path", tl!("File"), ParamKind::text(format!("{dir}/{base}.cube"))),
                Param::new("size", tl!("Grid Size"), ParamKind::int(Some(2), Some(256), 33)),
                Param::new("title", tl!("Title"), ParamKind::text(base)),
                choice("scope", tl!("Scope"), opts(&[("all", tl!("All Visible Layers")), ("selected", tl!("Selected Adjustments"))]), scope),
            ])
        }
        // Photography automation (photo_cmds / lens_cmds): a folder (or the open documents).
        "file.automate.photomerge" => plain(vec![
            folder("paths", tl!("Source Folder"), dir),
            Param::new("useOpenDocuments", tl!("Use Open Documents"), ParamKind::bool(false)),
            choice(
                "layout",
                tl!("Layout"),
                opts(&[
                    ("auto", tl!("Auto")),
                    ("perspective", tl!("Perspective")),
                    ("cylindrical", tl!("Cylindrical")),
                    ("spherical", tl!("Spherical")),
                    ("collage", tl!("Collage")),
                    ("reposition", tl!("Reposition")),
                ]),
                "auto",
            ),
            Param::new("blend", tl!("Blend Images Together"), ParamKind::bool(true)),
            Param::new("vignetteRemoval", tl!("Vignette Removal"), ParamKind::bool(false)),
            Param::new("geometricCorrection", tl!("Geometric Distortion Correction"), ParamKind::bool(false)),
            Param::new("contentAwareFill", tl!("Content-Aware Fill Transparent Areas"), ParamKind::bool(false)),
        ]),
        "file.automate.mergeToHdrPro" => plain(vec![
            folder("paths", tl!("Source Folder"), dir),
            Param::new("useOpenDocuments", tl!("Use Open Documents"), ParamKind::bool(false)),
            Param::new("align", tl!("Attempt to Automatically Align Source Images"), ParamKind::bool(true)),
            Param::new("removeGhosts", tl!("Remove Ghosts"), ParamKind::bool(false)),
            choice("mode", tl!("Mode"), opts(&[("32", tl!("32 Bit")), ("16", tl!("16 Bit")), ("8", tl!("8 Bit"))]), "32"),
            choice(
                "method",
                tl!("Method"),
                opts(&[
                    ("localAdaptation", tl!("Local Adaptation")),
                    ("exposureGamma", tl!("Exposure and Gamma")),
                    ("highlightCompression", tl!("Highlight Compression")),
                    ("equalizeHistogram", tl!("Equalize Histogram")),
                ]),
                "localAdaptation",
            ),
            Param::new("radius", tl!("Radius"), ParamKind::number(Some(0.0), None, 7.0, 0.5, 1)),
            Param::new("strength", tl!("Strength"), ParamKind::number(Some(0.0), None, 0.52, 0.01, 2)),
            Param::new("gamma", tl!("Gamma"), ParamKind::number(Some(0.0), None, 1.0, 0.01, 2)),
            Param::new("exposure", tl!("Exposure"), ParamKind::number(None, None, 0.0, 0.1, 2)),
            Param::new("detail", tl!("Detail"), ParamKind::number(None, None, 30.0, 1.0, 0)),
            Param::new("saturation", tl!("Saturation"), ParamKind::number(None, None, 20.0, 1.0, 0)),
        ]),
        crate::dialogs::lens_batch_ui::COMMAND => plain(crate::dialogs::lens_batch_ui::rows(dir.clone())),
        "file.scripts.imageProcessor" => plain(vec![
            choice(
                "source",
                tl!("Source"),
                opts(&[("current", tl!("Current document")), ("open", tl!("All open documents")), ("folder", tl!("Folder"))]),
                if doc.is_some() { "current" } else { "folder" },
            ),
            folder("input", tl!("Input Folder"), dir.clone()).visible_when("source", "folder"),
            Param::new("includeSubfolders", tl!("Include All Subfolders"), ParamKind::bool(false)).visible_when("source", "folder"),
            folder("output", tl!("Output Folder"), format!("{dir}/processed")),
            Param::section(tl!("File Type")),
            // One section per format: the checkbox that enables it, then its own options and size.
            Param::new("jpeg/enabled", tl!("Save as JPEG"), ParamKind::bool(true)),
            Param::new("jpeg/quality", tl!("Quality"), ParamKind::number(Some(1.0), Some(12.0), 5.0, 1.0, 2)).enabled_when("jpeg/enabled", true),
            Param::new("jpeg/convertToSrgb", tl!("Convert Profile to sRGB"), ParamKind::bool(false)).enabled_when("jpeg/enabled", true),
            Param::new("jpeg/resize", tl!("Resize to Fit"), ParamKind::bool(false)).enabled_when("jpeg/enabled", true),
            Param::new("jpeg/width", tl!("W"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("jpeg/resize", true),
            Param::new("jpeg/height", tl!("H"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("jpeg/resize", true),
            Param::new("psd/enabled", tl!("Save as PSD"), ParamKind::bool(false)),
            Param::new("psd/maximizeCompatibility", tl!("Maximize Compatibility"), ParamKind::bool(true)).enabled_when("psd/enabled", true),
            Param::new("psd/resize", tl!("Resize to Fit"), ParamKind::bool(false)).enabled_when("psd/enabled", true),
            Param::new("psd/width", tl!("W"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("psd/resize", true),
            Param::new("psd/height", tl!("H"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("psd/resize", true),
            Param::new("tiff/enabled", tl!("Save as TIFF"), ParamKind::bool(false)),
            Param::new("tiff/lzw", tl!("LZW Compression"), ParamKind::bool(false)).enabled_when("tiff/enabled", true),
            Param::new("tiff/resize", tl!("Resize to Fit"), ParamKind::bool(false)).enabled_when("tiff/enabled", true),
            Param::new("tiff/width", tl!("W"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("tiff/resize", true),
            Param::new("tiff/height", tl!("H"), ParamKind::int(Some(1), Some(30_000), 1)).enabled_when("tiff/resize", true),
        ]),
        "file.automate.batch" => batch_form(app, &dir, None),
        "select.saveSelection" | "select.loadSelection" | "image.applyImage" | "image.calculations" => channel_form(app, id),
        _ => None,
    }
}

/// File › Automate › Batch…: the selected action and its set, and where the files come from and go.
///
/// A recorded step's editor passes its `recorded` values: it opens even with no action selected (the step names
/// its own), and carries the recorded keys that no row here owns through to confirmation.
fn batch_form(app: &PhotocraftApp, dir: &str, recorded: Option<&Value>) -> Option<(Vec<Param>, DialogFields)> {
    let (mut names, mut sets) = crate::actions::action_form_choices(app);
    // A recorded set can be unloaded while other sets still make the dropdown visible. Keep
    // that exact original choice representable; unrelated injected choices remain invalid.
    if !sets.is_empty()
        && let Some(saved) = recorded.and_then(|values| values.get("set")).and_then(Value::as_str)
        && !sets.iter().any(|set| set == saved)
    {
        sets.push(saved.to_owned());
    }
    let (name, set) = match (crate::actions::selected_action(app), recorded) {
        (Some(action), _) => (action.name.clone(), action.set.clone()),
        (None, Some(values)) => {
            let name = values.get("action").and_then(Value::as_str).unwrap_or_default().to_owned();
            if !name.is_empty() && !names.contains(&name) {
                names.push(name.clone());
            }
            (name, values.get("set").and_then(Value::as_str).map(str::to_owned))
        }
        (None, None) => return None,
    };
    // Recorded settings the form has no row for (a Save and Close destination, the open and naming options of an
    // imported step) are kept as they were recorded.
    let unowned: Vec<String> = recorded
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(key, _)| key.as_str())
        .filter(|key| !key.starts_with("__") && !matches!(*key, "errorLog" | "stopOnError" | "includeNonImages"))
        // Set owns its value only when its dropdown exists. An unloaded recorded set must not
        // silently become the same-named ungrouped action when this editor is confirmed.
        .filter(|key| !BATCH_FORM_KEYS.contains(key) || (*key == "set" && sets.is_empty()))
        .map(str::to_owned)
        .collect();
    let mut rows = Vec::new();
    // The Set dropdown picks between same-named actions; an action outside any set has none.
    if !sets.is_empty() {
        rows.push(Param::new("set", tl!("Set"), ParamKind::choice(named(&sets), set)));
    }
    rows.extend([
        choice("action", tl!("Action"), named(&names), &name),
        choice("source", tl!("Source"), opts(&[("folder", tl!("Folder")), ("open", tl!("Opened Files"))]), "folder"),
        folder("input", tl!("Input Folder"), dir),
        Param::new("includeSubfolders", tl!("Include All Subfolders"), ParamKind::bool(false)),
        folder("output", tl!("Output Folder"), format!("{dir}/batch")),
        choice(
            "format",
            tl!("File Type"),
            opts(&[
                ("same", tl!("Same as Source")),
                ("png", tl!("PNG")),
                ("jpg", tl!("JPEG")),
                ("psd", tl!("PSD")),
                ("tiff", tl!("TIFF")),
                ("webp", tl!("WebP")),
            ]),
            "same",
        ),
        Param::new("naming", tl!("File Naming"), ParamKind::text("")).hint("{name}").tooltip("{name} · {serial} · {date} (UTC)"),
        Param::new("startingSerial", tl!("Starting Serial Number"), ParamKind::int(Some(1), None, 1)),
        // Off sends no quality, which keeps the command's JPEG and lossless WebP defaults.
        Param::new("quality", tl!("Quality"), ParamKind::optional_number(0.0, 12.0, None, 8.0, 0)),
        batch_errors_row(&unowned),
    ]);
    Some((rows, DialogFields::new()))
}

/// The keys the Batch form's own rows hold.
const BATCH_FORM_KEYS: [&str; 10] = ["set", "action", "source", "input", "includeSubfolders", "output", "format", "naming", "startingSerial", "quality"];

const BATCH_ERRORS: &str = "__batchErrors";
const BATCH_LOG_PICK: &str = "batch.errorLog";
const BATCH_RECORDED_ERRORS: &str = "__batchRecordedErrors";

/// `carried` are recorded keys with no row of their own: this row holds them, untouched, beside its own.
fn batch_errors_row(carried: &[String]) -> Param {
    use craft::ui::buttons::Button;
    use craft::ui::contract::{Entry, clicked};
    use craft::ui::display::{Elide, Text};
    use craft::ui::pickers::Select;
    Param::custom(BATCH_ERRORS, tl!("Errors"), |ui, fields, requests| {
        let entries = [Entry::new("stop", tl!("Stop for Errors")), Entry::new("log", tl!("Log Errors to File"))];
        ui.vertical(|ui| {
            let response = ui.horizontal(|ui| {
                let selected = if fields.text(BATCH_ERRORS) == Some("log") { "log" } else { "stop" };
                let picked = Select::new(tl!("Errors"), Bind::given(selected), &entries).show(ui);
                if let Some(value) = picked.value().copied() {
                    fields.set(BATCH_ERRORS, FieldValue::Text(value.into()));
                }
                let logging = fields.text(BATCH_ERRORS) == Some("log");
                if clicked(&Button::new(tl!("Save As…")).enabled(logging).show(ui)) {
                    requests.request_action(BATCH_LOG_PICK);
                }
                picked.response().clone()
            });
            if let Some(path) = fields.text("errorLog").filter(|path| !path.is_empty()) {
                Text::new(Label::from(path.to_owned())).elide(Elide::Middle).show(ui);
            }
            response.response
        })
        .response
    })
    .opens_with(FieldValue::Text("stop".into()))
    .companions(["errorLog", "stopOnError", "includeNonImages", BATCH_RECORDED_ERRORS])
    .companions(carried.iter().cloned())
    .on_set(|fields, key, value| {
        if matches!(key, "stopOnError" | "includeNonImages") || key == BATCH_RECORDED_ERRORS {
            if !value.is_boolean() && !(key != BATCH_RECORDED_ERRORS && value.is_null()) {
                return Err(format!("{key} must be true or false"));
            }
            fields.set(key, FieldValue::Json(value.clone()));
            return Ok(());
        }
        if key == "errorLog" && value.is_null() {
            fields.set(key, FieldValue::Json(Value::Null));
            return Ok(());
        }
        if !matches!(key, "errorLog" | BATCH_ERRORS) {
            // A carried recorded key: the engine judges its value, as it does a recorded step's.
            fields.set(key, FieldValue::Json(value.clone()));
            return Ok(());
        }
        let value = value.as_str().ok_or_else(|| format!("{key} must be text"))?;
        if key == BATCH_ERRORS && !matches!(value, "stop" | "log") {
            return Err("Errors must be stop or log".into());
        }
        fields.set(key, FieldValue::Text(value.into()));
        Ok(())
    })
}

/// A custom row asks for an action; the hosted form's existing path handler owns the picker and answer.
pub(crate) fn batch_error_action(app: &mut PhotocraftApp, ctx: &egui::Context, id: DialogId, action: &str) {
    use craft::ui::dialog::StackDialog as _;
    use craft::ui::patterns::form_dialogs::HostedParamDialog;
    use craft::ui::runtime::requests::{PathFilter, PathRequest};
    let logging = app
        .framework
        .dialogs
        .get_by_id::<HostedParamDialog>(id)
        .is_some_and(|dialog| dialog.key() == Some("file.automate.batch") && dialog.fields().text(BATCH_ERRORS) == Some("log"));
    if action == BATCH_LOG_PICK && logging {
        crate::dialogs::params::start_pick(app, ctx, id, PathRequest::save("errorLog", "Untitled.txt", [PathFilter::new(tl!("Log (*.TXT)"), &["txt"])]));
    }
}

/// Batch's recorded step uses the same rows as its interactive form, not the engine schema; the recorded
/// settings that form has no row for ride along unchanged.
pub(crate) fn batch_recorded_editor(app: &mut PhotocraftApp, title: &str, values: &Value) -> Result<DialogId, String> {
    let dir = crate::dialogs::file_forms::default_dir(app);
    let (rows, fields) = batch_form(app, &dir, Some(values)).ok_or("No action is available for Batch.")?;
    Ok(open_form(app, "file.automate.batch", title, rows, fields, Value::Null))
}

/// Recorded editors keep the original policy, including omitted/default fields, until the
/// user changes Errors. This seed is never used for a fresh interactive Batch form.
pub(crate) fn batch_recorded_values(values: &mut Value) {
    let Some(values) = values.as_object_mut() else { return };
    let stop = values.get("stopOnError").and_then(Value::as_bool).unwrap_or(false);
    values.insert(BATCH_ERRORS.into(), json!(if stop { "stop" } else { "log" }));
    values.insert(BATCH_RECORDED_ERRORS.into(), json!(true));
}

/// Only the Batch form translates the Errors choice. Script defaults and recorded ATN policy stay engine-owned.
pub(crate) fn batch_error_params(map: &mut serde_json::Map<String, Value>) {
    let logging = map.remove(BATCH_ERRORS).and_then(|value| value.as_str().map(|s| s == "log")).unwrap_or(false);
    let recorded = map.remove(BATCH_RECORDED_ERRORS).and_then(|value| value.as_bool()).unwrap_or(false);
    let originally_logging = map.get("stopOnError").and_then(Value::as_bool) != Some(true);
    if recorded && map.get("destination").and_then(Value::as_str) == Some("saveAndClose") {
        // Save and Close writes each source over itself: the form's default Output Folder would refuse it.
        map.remove("output");
    }
    if recorded && logging == originally_logging {
        // The choice is unchanged: preserve all three recorded logging fields exactly. A
        // changed log path stays changed; only a changed Errors choice selects the new policy.
        return;
    }
    map.insert("stopOnError".into(), json!(!logging));
    map.insert("includeNonImages".into(), json!(logging));
    if !logging {
        // Switching back to Stop must never write the stale log path or process non-images.
        map.remove("errorLog");
    }
}

/// The channel workflow forms (see channels_panel.rs for the channel references): Save and Load Selection, Apply
/// Image and Calculations.
fn channel_form(app: &PhotocraftApp, id: &str) -> Option<(Vec<Param>, DialogFields)> {
    let st = app.session.active()?;
    let d = &st.doc;
    let mode = d.pixel_format().mode;
    let mut chans: Vec<String> = vec![photocraft_engine::channel_cmds::composite_name(mode).to_string()];
    if mode.color_channels() > 1 {
        chans.extend(photocraft_engine::channel_cmds::color_names(mode).iter().map(|n| n.to_string()));
    }
    chans.extend(d.channels.iter().map(|c| c.name.clone()));
    let alphas: Vec<String> = std::iter::once("new".to_string()).chain(d.channels.iter().map(|c| c.name.clone())).collect();
    // The active layer's transparency, and its mask only when it has one.
    let layer = st.active_layer.and_then(|l| d.layer(l));
    let mut load = chans.clone();
    if layer.is_some() {
        load.push("transparency".into());
    }
    if layer.is_some_and(|l| l.mask.is_some()) {
        load.push("mask".into());
    }
    load.push("selection".into());
    let operation = |with_replace: bool| {
        let mut list = vec![("new", tl!("New"))];
        if with_replace {
            list.push(("replace", tl!("Replace")));
        }
        list.extend([("add", tl!("Add")), ("subtract", tl!("Subtract")), ("intersect", tl!("Intersect"))]);
        opts(&list)
    };
    // The Calculations channel options, for dropping a remembered channel the document no longer lists.
    let mut calculations_ids: Vec<String> = Vec::new();
    let rows = match id {
        "select.saveSelection" => vec![
            choice("channel", tl!("Channel"), channels(&alphas), "new"),
            Param::new("name", tl!("Name"), ParamKind::text("")),
            choice("operation", tl!("Operation"), operation(true), "new"),
        ],
        "select.loadSelection" => {
            let first = d.channels.first().map_or_else(|| chans[0].clone(), |c| c.name.clone());
            vec![
                choice("channel", tl!("Channel"), channels(&load), &first),
                Param::new("invert", tl!("Invert"), ParamKind::bool(false)),
                choice("operation", tl!("Operation"), operation(false), "new"),
            ]
        }
        "image.applyImage" => {
            // The target's own Layer and Channel rows; another source document has its own pair (#14480).
            let (entries, layer) = apply_image_layer_entries(d);
            let layers: Vec<(String, Label)> = entries.iter().map(|(id, label, _)| (id.clone(), label.clone())).collect();
            let on_target = |row: Param| row.visible_when(SOURCE_IS_TARGET, true);
            let mut rows = apply_image_source_rows(app);
            rows.push(on_target(choice("sourceLayer", tl!("Layer"), layers, &layer)));
            // The Channel list follows the chosen source layer (#14484): the layer the dialog opens on keeps
            // `sourceChannel`, every other layer has a row of its own, and only the chosen layer's is shown.
            let alphas = apply_image_alpha_options(d);
            let shared = (apply_image_target_channels(&load, chans.len(), &alphas), chans[0].clone());
            for (id, _, source) in &entries {
                let (list, default) = apply_image_layer_channels(d, *source, &alphas, shared.clone());
                let (key, shown) = if *id == layer {
                    ("sourceChannel".to_string(), DEFAULT_CHANNEL_SHOWN.to_string())
                } else {
                    (target_channel_key(id), target_channel_shown_key(id))
                };
                rows.push(apply_image_source_channel_row(&key, list, &default, &alphas).visible_when(shown, true));
            }
            rows.extend(apply_image_other_source_rows(app));
            rows.extend([
                Param::new("sourceInvert", tl!("Invert"), ParamKind::bool(false)),
                Param::read_only_text("__target", tl!("Target"), d.name.clone()),
                choice("blending", tl!("Blending"), blend_modes(), "multiply"),
                // A whole percent with "%" and an arrow that opens a 0-100 slider (#14488).
                Param::new("opacity", tl!("Opacity"), ParamKind::range(0.0, 100.0, 100.0, SliderScale::Linear))
                    .decimals(0)
                    .unit(UnitKind::Percent)
                    .popup_slider(),
                // Scale and Offset only affect Add and Subtract, so only those show them; hidden, OK sends 1 and 0
                // (`apply_image_additive_derive`).
                Param::new("scale", tl!("Scale"), ParamKind::number(Some(0.001), Some(2.0), 1.0, 0.1, 3)).visible_when_in("blending", ADDITIVE),
                Param::new("offset", tl!("Offset"), ParamKind::int(Some(-255), Some(255), 0)).visible_when_in("blending", ADDITIVE),
                apply_image_preserve_row(app),
            ]);
            rows.extend(apply_image_mask_rows(app));
            rows
        }
        "image.calculations" => {
            // Image ▸ Calculations lists the channels of the source it reads (#14521), not the shared
            // list: the form sends no source layer yet, which is Merged, and a merged source has no
            // Layer Mask or Transparency of its own. Colour modes the issue marks not measured keep the
            // shared list, as they keep its default - and so does a Merged source on a document without
            // a Background, which the issue marks not measured as well (whether Transparency is listed
            // there).
            let alpha_names: Vec<String> = d.channels.iter().map(|c| c.name.clone()).collect();
            let (list, default) =
                calculations_channels(mode, None, d.background().is_some(), &alpha_names).unwrap_or_else(|| (channels(&load), chans[0].clone()));
            calculations_ids = list.iter().map(|(id, _)| id.clone()).collect();
            // Blending is remembered for every document; the other rows come back only on the document the last OK
            // ran on (#14531, `calculations_opened`).
            vec![
                choice("source1Channel", tl!("Source 1 Channel"), list.clone(), &default).not_remembered(),
                Param::new("source1Invert", tl!("Invert Source 1"), ParamKind::bool(false)).not_remembered(),
                choice("source2Channel", tl!("Source 2 Channel"), list, &default).not_remembered(),
                Param::new("source2Invert", tl!("Invert Source 2"), ParamKind::bool(false)).not_remembered(),
                choice("blending", tl!("Blending"), blend_modes(), "multiply"),
                Param::new("opacity", tl!("Opacity"), ParamKind::number(Some(0.0), Some(100.0), 100.0, 1.0, 0)).not_remembered(),
                choice(
                    "result",
                    tl!("Result"),
                    opts(&[("newChannel", tl!("New Channel")), ("newDocument", tl!("New Document")), ("selection", tl!("Selection"))]),
                    "newChannel",
                )
                .not_remembered(),
            ]
        }
        // `params_for` routes only the four ids above here, so this asks for a new arm instead of
        // letting a fifth channel command quietly take the Calculations rows.
        _ => return None,
    };
    let fields = if id == "image.calculations" { calculations_opened(app, d.id, &calculations_ids) } else { DialogFields::new() };
    Some((rows, fields))
}

/// Where the confirmed Calculations values of a document are kept for this session (#14531).
fn calculations_memory(doc: photocraft_doc::DocId) -> egui::Id {
    egui::Id::unique("photocraft.image.calculations").with(doc.0)
}

/// The values Calculations opens with on `doc`: those of the last OK on it, Blending aside (the dialog's own memory
/// keeps that for every document); a channel no longer in `channels` falls back to the default.
fn calculations_opened(app: &PhotocraftApp, doc: photocraft_doc::DocId, channels: &[String]) -> DialogFields {
    let mut fields: DialogFields = app.ctx().data(|d| d.get_temp(calculations_memory(doc))).unwrap_or_default();
    for key in ["source1Channel", "source2Channel"] {
        if fields.text(key).is_some_and(|name| !channels.iter().any(|c| c == name)) {
            fields.remove(key);
        }
    }
    fields
}

/// Layer Comps to Files with Selected Layer Comps Only on exports the comp the Layer Comps panel shows as selected (#13945):
/// the dialog adds it as `"comps": [id]`, which the command takes before the last applied comp. With no comp to target
/// (none selected and none applied) the run is refused, so it never falls back to every comp. Other commands and an
/// unticked box pass through.
pub(crate) fn add_selected_comp(app: &PhotocraftApp, command: &str, params: &mut Value) -> Result<(), String> {
    if command != "file.export.layerCompsToFiles" || params.get("selectedOnly").and_then(Value::as_bool) != Some(true) || params.get("comps").is_some() {
        return Ok(());
    }
    let Some(id) = crate::panels::comps_ui::target(app) else {
        return Err(tl!("No layer comp is selected or applied, so nothing was exported.").to_string());
    };
    params["comps"] = json!([id]);
    Ok(())
}

/// After a successful OK in Calculations opened on `doc`: keeps its values for the next opening on that document.
pub(crate) fn calculations_confirmed(app: &PhotocraftApp, doc: photocraft_doc::DocId, fields: &DialogFields) {
    let mut kept = fields.clone();
    // Blending is the dialog's own memory, and the Preview box (#14530) is not a value of the run.
    kept.remove("blending");
    kept.remove("preview");
    app.ctx().data_mut(|d| d.insert_temp(calculations_memory(doc), kept));
}

/// Apply Image's Source (#14480): the index of one of [`apply_image_documents`], the target by default.
const SOURCE_DOCUMENT: &str = "__sourceDocument";
/// Shows the target's own Layer and Channel rows (`sourceLayer`, `sourceChannel`): the target is the chosen Source.
const SOURCE_IS_TARGET: &str = "__sourceIsTarget";

/// The Layer row of source document `index` when it is not the target.
fn source_layer_key(index: usize) -> String {
    format!("__sourceLayer/{index}")
}

/// The Channel row of source document `index` when it is not the target.
fn source_channel_key(index: usize) -> String {
    format!("__sourceChannel/{index}")
}

/// Shows the Layer and Channel rows of source document `index`.
fn source_shown_key(index: usize) -> String {
    format!("__sourceShown/{index}")
}

/// Apply Image's Source row (#14480): the documents of [`apply_image_documents`], the target first chosen at every
/// opening (the row is not remembered).
fn apply_image_source_rows(app: &PhotocraftApp) -> Vec<Param> {
    let names: Vec<(String, Label)> = apply_image_documents(app).iter().map(|(i, d)| (i.to_string(), Label::from(d.name.clone()))).collect();
    let target = app.session.active_index().map(|i| i.to_string()).unwrap_or_default();
    vec![choice(SOURCE_DOCUMENT, tl!("Source"), names, &target).not_remembered()]
}

/// The target's own Channel options: `load` (the Load Selection list: its first `chans` entries the composite, the
/// colours and the alphas, then transparency, mask and selection) with the alpha channels as
/// [`apply_image_alpha_options`], so an alpha named as a built-in channel keeps its own option.
fn apply_image_target_channels(load: &[String], chans: usize, alphas: &[(String, Label)]) -> Vec<(String, Label)> {
    let builtins = chans.saturating_sub(alphas.len());
    let mut list = channels(load.get(..builtins).unwrap_or_default());
    list.extend_from_slice(alphas);
    list.extend(channels(load.get(chans..).unwrap_or_default()));
    list
}

/// Mark the first alpha option by ID so an alpha named like a built-in still gets its own divider.
fn apply_image_source_channel_row(key: &str, list: Vec<(String, Label)>, default: &str, alphas: &[(String, Label)]) -> Param {
    let alpha_start = alphas.first().and_then(|(alpha, _)| list.iter().position(|(id, _)| id == alpha));
    let row = choice(key, tl!("Channel"), list, default);
    if let Some(index) = alpha_start { row.separated_at(index) } else { row }
}

/// The Layer and Channel rows of each source document other than the target (#14480): its Layer list (as the
/// target's) and its channels (the composite, the colour channels of a colour document, the alpha channels).
fn apply_image_other_source_rows(app: &PhotocraftApp) -> Vec<Param> {
    let target = app.session.active_index();
    let mut rows = Vec::new();
    for (i, doc) in apply_image_documents(app).into_iter().filter(|(i, _)| Some(*i) != target) {
        let (layers, layer) = apply_image_layers(doc);
        let mode = doc.pixel_format().mode;
        let mut names = vec![photocraft_engine::channel_cmds::composite_name(mode).to_string()];
        if mode.color_channels() > 1 {
            names.extend(photocraft_engine::channel_cmds::color_names(mode).iter().map(|n| n.to_string()));
        }
        let composite = names.first().cloned().unwrap_or_default();
        let mut list = channels(&names);
        let alphas = apply_image_alpha_options(doc);
        list.extend_from_slice(&alphas);
        rows.push(choice(&source_layer_key(i), tl!("Layer"), layers, &layer).visible_when(source_shown_key(i), true));
        rows.push(apply_image_source_channel_row(&source_channel_key(i), list, &composite, &alphas).visible_when(source_shown_key(i), true));
    }
    rows
}

/// Brings the Source group's shell keys and the source parameter up to date: the target as Source shows its own
/// Layer and Channel rows, which send the flat `sourceLayer` / `sourceChannel` / `sourceInvert` as before; another
/// document shows its own pair and sends `source: {document, layer, channel, invert}`, which the command reads before
/// the flat keys.
fn apply_image_source_derive(fields: &mut DialogFields) {
    let chosen = fields.text(SOURCE_DOCUMENT).and_then(|s| s.parse::<usize>().ok());
    let others: Vec<usize> = fields.iter().filter_map(|(k, _)| k.strip_prefix("__sourceLayer/").and_then(|i| i.parse().ok())).collect();
    for &i in &others {
        fields.set(source_shown_key(i), chosen == Some(i));
    }
    fields.remove("source");
    let other = chosen.filter(|i| others.contains(i));
    fields.set(SOURCE_IS_TARGET, other.is_none());
    let invert = fields.bool("sourceInvert") == Some(true);
    // The target's Channel row of the chosen layer (#14484): the row of a layer other than the one the dialog opens on
    // has its own key; the chosen layer's is the only one shown.
    let chosen_layer = fields.text("sourceLayer").unwrap_or("merged").to_owned();
    let own: Vec<String> = fields.iter().filter_map(|(k, _)| k.strip_prefix("__sourceChannelOf/").map(str::to_owned)).collect();
    for layer in &own {
        fields.set(target_channel_shown_key(layer), other.is_none() && *layer == chosen_layer);
    }
    fields.set(DEFAULT_CHANNEL_SHOWN, other.is_none() && !own.contains(&chosen_layer));
    let Some(i) = other else {
        // The target's flat keys carry plain names; an alpha or layer the engine would read as something else by its
        // name goes as an explicit selector in `source`, which the command reads before them. A layer with a Channel
        // row of its own always goes there: the flat `sourceChannel` belongs to another layer's list.
        let layer = apply_image_layer_selector(&chosen_layer);
        let own_channel = fields.text(&target_channel_key(&chosen_layer)).map(str::to_owned);
        let channel = own_channel.as_deref().or_else(|| fields.text("sourceChannel")).map(apply_image_channel_selector);
        if own_channel.is_some() || !layer.is_string() || channel.as_ref().is_some_and(Value::is_object) {
            let mut source = json!({"layer": layer, "invert": invert});
            if let (Some(channel), Some(map)) = (channel, source.as_object_mut()) {
                map.insert("channel".into(), channel);
            }
            fields.set("source", FieldValue::Json(source));
        }
        return;
    };
    let (Some(layer), Some(channel)) =
        (fields.text(&source_layer_key(i)).map(apply_image_layer_selector), fields.text(&source_channel_key(i)).map(apply_image_channel_selector))
    else {
        return;
    };
    fields.set("source", FieldValue::Json(json!({"document": i, "layer": layer, "channel": channel, "invert": invert})));
}

#[cfg(test)]
#[path = "../../dialogs/apply_image_source_document_tests.rs"]
mod apply_image_source_document_tests;

#[cfg(test)]
#[path = "apply_image_channel_list_tests.rs"]
mod apply_image_channel_list_tests;

/// Apply Image's Mask... checkbox (#14489): off by default; ticked, it shows the mask group below it.
const MASK_ON: &str = "__mask";
/// The mask group's Source: the index of one of [`apply_image_documents`].
const MASK_SOURCE: &str = "__maskSource";
/// The mask group's Invert.
const MASK_INVERT: &str = "__maskInvert";

/// The mask Layer row of the source document `index`: each candidate document has its own Layer and Channel rows,
/// as their lists are that document's, and only the chosen document's pair is shown.
fn mask_layer_key(index: usize) -> String {
    format!("__maskLayer/{index}")
}

/// The mask Channel row of the source document `index`.
fn mask_channel_key(index: usize) -> String {
    format!("__maskChannel/{index}")
}

/// The shell key that shows the Layer and Channel rows of document `index`: the mask ticked and that document chosen
/// (a row takes one `visible_when` condition).
fn mask_shown_key(index: usize) -> String {
    format!("__maskShown/{index}")
}

/// The open documents Apply Image can read from (#14480, #14489): those with the target's pixel size and bit depth,
/// whatever their colour mode, in the order they were opened, as `(index, document)`. The target is among them.
pub(crate) fn apply_image_documents(app: &PhotocraftApp) -> Vec<(usize, &photocraft_doc::Document)> {
    let Some(target) = app.session.active() else { return Vec::new() };
    let (size, depth) = (target.doc.size, target.doc.depth);
    let mut documents: Vec<(usize, &photocraft_doc::Document)> =
        app.session.documents().iter().enumerate().filter(|(_, st)| st.doc.size == size && st.doc.depth == depth).map(|(i, st)| (i, &*st.doc)).collect();
    // Document ids are handed out as documents open, so they keep the opening order when tabs are dragged.
    documents.sort_by_key(|(_, d)| d.id.0);
    documents
}

/// The option id prefix of a layer the engine would not read by its plain name: one named "merged" (the composite) or
/// with no name, and so that no plain name is mistaken for one, any name with this prefix. The rest of the id is the
/// name, sent as `{"name": …}` ([`apply_image_layer_selector`]).
const LAYER_NAMED: &str = "layer#";
/// The option id prefix of a layer below another of the same name, which the engine would read as that upper layer by
/// name. The rest of the id is the layer's id, sent as the number itself ([`apply_image_layer_selector`]).
const LAYER_ID: &str = "layer@";
/// The option id prefix of an alpha channel the engine would not read by its plain name: one named as a built-in
/// channel ("Red", "RGB", "selection"…), a later one of a repeated name, one named as a channel value the source and
/// mask paths read as no channel ([`NO_CHANNEL`]), or one with this prefix. The rest of the id is its index, sent as
/// `{"alpha": index}` ([`apply_image_channel_selector`]).
const ALPHA_AT: &str = "alpha#";
/// Channel values the engine reads as no channel: a mask channel "none" is no mask, and an empty channel is dropped
/// from a flat source or mask (the source then reads the composite, the mask is off).
const NO_CHANNEL: [&str; 2] = ["", "none"];

/// The option id of the layer `name`: the name itself, unless the engine would read it as something else or the
/// dialog as one of its prefixed ids.
fn apply_image_layer_option(name: &str) -> String {
    if name.is_empty() || name == "merged" || name.starts_with(LAYER_NAMED) || name.starts_with(LAYER_ID) {
        format!("{LAYER_NAMED}{name}")
    } else {
        name.to_owned()
    }
}

/// The layer selector an Apply Image Layer option sends: `{"name": …}` for a [`LAYER_NAMED`] id, the layer id as a
/// number for a [`LAYER_ID`] id, else the id.
fn apply_image_layer_selector(id: &str) -> Value {
    if let Some(layer) = id.strip_prefix(LAYER_ID).and_then(|n| n.parse::<u64>().ok()) {
        return json!(layer);
    }
    id.strip_prefix(LAYER_NAMED).map_or_else(|| json!(id), |name| json!({"name": name}))
}

/// The channel selector an Apply Image Channel option sends: `{"alpha": index}` for an [`ALPHA_AT`] id, else the id.
fn apply_image_channel_selector(id: &str) -> Value {
    id.strip_prefix(ALPHA_AT).and_then(|i| i.parse::<u64>().ok()).map_or_else(|| json!(id), |i| json!({"alpha": i}))
}

/// A selector as a dialog field: a plain id as text, an explicit selector as JSON.
fn selector_field(selector: Value) -> FieldValue {
    match selector {
        Value::String(id) => FieldValue::Text(id),
        other => FieldValue::Json(other),
    }
}

/// The alpha channel options of a source document, labelled by name: an alpha whose name the engine reads as itself
/// keeps it as its id, any other is [`ALPHA_AT`] and its index, so no option shares an id with a built-in channel or
/// another alpha.
fn apply_image_alpha_options(doc: &photocraft_doc::Document) -> Vec<(String, Label)> {
    use photocraft_engine::channel_cmds::{ChanRef, parse_ref};
    doc.channels
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let plain = !c.name.starts_with(ALPHA_AT) && !NO_CHANNEL.contains(&c.name.as_str()) && parse_ref(&json!(c.name), doc) == Some(ChanRef::Alpha(i));
            (if plain { c.name.clone() } else { format!("{ALPHA_AT}{i}") }, Label::from(c.name.clone()))
        })
        .collect()
}

/// The Layer list of a source document and its default: Merged, then its pixel layers top to bottom, Merged first; a
/// single-layer document lists only that layer. A layer keeps its own option beside Merged whatever its name
/// ([`apply_image_layer_option`]); the engine reads a name as the topmost layer of that name, so a layer below another
/// of its name is offered by its id ([`LAYER_ID`]).
fn apply_image_layers(doc: &photocraft_doc::Document) -> (Vec<(String, Label)>, String) {
    let (entries, default) = apply_image_layer_entries(doc);
    (entries.into_iter().map(|(id, label, _)| (id, label)).collect(), default)
}

/// A Layer option: its id, its label and the layer it reads (`None` for Merged).
type LayerEntry<'a> = (String, Label, Option<&'a photocraft_doc::Layer>);

/// [`apply_image_layers`] with the layer each option reads (`None` for Merged), for the options that depend on it.
fn apply_image_layer_entries(doc: &photocraft_doc::Document) -> (Vec<LayerEntry<'_>>, String) {
    let all = doc.walk();
    if let [(_, _, only)] = all.as_slice() {
        let id = apply_image_layer_option(&only.name);
        return (vec![(id.clone(), Label::from(only.name.clone()), Some(*only))], id);
    }
    let mut names: Vec<&str> = Vec::new();
    let mut layers = vec![("merged".to_string(), Label::from(tl!("Merged")), None)];
    for (_, _, l) in all.iter().rev() {
        if l.surface().is_none() {
            continue;
        }
        let id = if names.contains(&l.name.as_str()) { format!("{LAYER_ID}{}", l.id.0) } else { apply_image_layer_option(&l.name) };
        names.push(&l.name);
        layers.push((id, Label::from(l.name.clone()), Some(*l)));
    }
    (layers, "merged".to_string())
}

/// The Channel row of the target's layer `layer` when it is not the layer the dialog opens on (that one keeps
/// `sourceChannel`): each source layer has its own list (#14484), and only the chosen layer's row is shown.
fn target_channel_key(layer: &str) -> String {
    format!("__sourceChannelOf/{layer}")
}

/// Shows the Channel row of the target's layer `layer` ([`target_channel_key`]).
fn target_channel_shown_key(layer: &str) -> String {
    format!("__sourceChannelShown/{layer}")
}

/// Shows the `sourceChannel` row: the target is the Source and its layer is the one that row belongs to.
const DEFAULT_CHANNEL_SHOWN: &str = "__sourceChannelShown";

/// The Channel list of the target read through source layer `layer` (`None`: Merged) and the channel the row opens on.
/// RGB and Grayscale documents list the channels of that source: the composite, the colour channels, the layer's own
/// Layer Mask (only when it has one) and Transparency (a layer, not Merged), then the alpha channels. The cases the
/// issue marks *not measured* (other colour modes, Merged on a document without a Background, a layer inside a group)
/// keep `shared`, the list of today. A Grayscale source lists Gray alone.
fn apply_image_layer_channels(
    doc: &photocraft_doc::Document,
    layer: Option<&photocraft_doc::Layer>,
    alphas: &[(String, Label)],
    shared: (Vec<(String, Label)>, String),
) -> (Vec<(String, Label)>, String) {
    let mode = doc.pixel_format().mode;
    if !matches!(mode, photocraft_doc::ColorMode::Rgb | photocraft_doc::ColorMode::Grayscale) || (layer.is_none() && doc.background().is_none()) {
        return shared;
    }
    // A layer inside a group was not measured: it keeps the shared list.
    if layer.is_some_and(|l| !doc.layers.iter().any(|top| top.id == l.id)) {
        return shared;
    }
    let composite = photocraft_engine::channel_cmds::composite_name(mode);
    let colors = photocraft_engine::channel_cmds::color_names(mode);
    // A Grayscale source lists Gray alone: no layer mask, transparency or alpha channels.
    if colors.len() <= 1 {
        return (vec![(composite.to_string(), Label::from(tl!("Gray")))], composite.to_string());
    }
    let mut options: Vec<(String, Label)> = Vec::new();
    if colors.len() > 1 {
        options.push((composite.to_string(), Label::from(tl!("RGB"))));
        options.extend(colors.iter().map(|n| (n.to_string(), Label::from(tl!(*n)))));
    } else {
        options.push((composite.to_string(), Label::from(tl!("Gray"))));
    }
    if layer.is_some_and(|l| l.mask.is_some()) {
        options.push(("mask".to_string(), Label::from(tl!("Layer Mask"))));
    }
    // A Background has no transparency of its own (not measured: it reads like Merged).
    if layer.is_some_and(|l| doc.background().is_none_or(|bg| bg.id != l.id)) {
        options.push(("transparency".to_string(), Label::from(tl!("Transparency"))));
    }
    options.extend_from_slice(alphas);
    (options, shared.1)
}

/// The mask Channel list of a source document and its default (#14489): its composite, read as luminosity and so named
/// Gray, the colour channels of a colour document, then its alpha channels (and Selection while it has one). A colour
/// document starts at its first colour channel and separates the alpha channels with a rule. A one-channel document
/// starts at Gray.
fn apply_image_mask_channel_row(key: &str, doc: &photocraft_doc::Document) -> Param {
    let mode = doc.pixel_format().mode;
    let colour = mode.color_channels() > 1;
    let composite = photocraft_engine::channel_cmds::composite_name(mode).to_string();
    let mut list = vec![(composite.clone(), Label::from(tl!("Gray")))];
    let mut default = composite;
    if colour {
        let colors = photocraft_engine::channel_cmds::color_names(mode);
        if let Some(first) = colors.first() {
            default = (*first).to_string();
        }
        list.extend(colors.iter().map(|n| (n.to_string(), Label::from(n.to_string()))));
    }
    let alpha_start = list.len();
    let alphas = apply_image_alpha_options(doc);
    let separate_alpha = colour && !alphas.is_empty();
    list.extend(alphas);
    if doc.selection.is_some() {
        list.extend(channels(&["selection".to_string()]));
    }
    let row = choice(key, tl!("Channel"), list, &default);
    if separate_alpha { row.separated_at(alpha_start) } else { row }
}

/// Apply Image's Mask... checkbox and the group it opens (#14489): Source (the documents of [`apply_image_documents`],
/// the first by default), then that document's Layer and Channel, and Invert.
fn apply_image_mask_rows(app: &PhotocraftApp) -> Vec<Param> {
    let documents = apply_image_documents(app);
    let shown = |row: Param| row.visible_when(MASK_ON, true);
    let names: Vec<(String, Label)> = documents.iter().map(|(i, d)| (i.to_string(), Label::from(d.name.clone()))).collect();
    let first = names.first().map(|(id, _)| id.clone()).unwrap_or_default();
    let mut rows = vec![Param::new(MASK_ON, tl!("Mask…"), ParamKind::bool(false)), shown(choice(MASK_SOURCE, tl!("Source"), names, &first))];
    for (i, doc) in documents {
        let (layers, layer) = apply_image_layers(doc);
        rows.push(choice(&mask_layer_key(i), tl!("Layer"), layers, &layer).separated_at(1).visible_when(mask_shown_key(i), true));
        rows.push(apply_image_mask_channel_row(&mask_channel_key(i), doc).visible_when(mask_shown_key(i), true));
    }
    rows.push(shown(Param::new(MASK_INVERT, tl!("Invert"), ParamKind::bool(false))));
    rows
}

/// Brings the mask group's shell keys and the `mask*` parameters of `image.applyImage` up to date: the chosen
/// document's Layer and Channel rows are shown, and OK sends `maskDocument`, `maskLayer`, `maskChannel` and, only when
/// Invert is ticked, `maskInvert`. With Mask unticked it sends no mask at all. A layer or alpha the engine would read as
/// something else by its name goes as an explicit selector.
fn apply_image_mask_derive(fields: &mut DialogFields) {
    let on = fields.bool(MASK_ON) == Some(true);
    let source = fields.text(MASK_SOURCE).and_then(|s| s.parse::<usize>().ok());
    let documents: Vec<usize> = fields.iter().filter_map(|(k, _)| k.strip_prefix("__maskLayer/").and_then(|i| i.parse().ok())).collect();
    for i in documents {
        fields.set(mask_shown_key(i), on && source == Some(i));
    }
    for key in ["maskDocument", "maskLayer", "maskChannel", "maskInvert"] {
        fields.remove(key);
    }
    let Some(i) = source.filter(|_| on) else { return };
    let Some(channel) = fields.text(&mask_channel_key(i)).map(apply_image_channel_selector) else { return };
    let layer = apply_image_layer_selector(fields.text(&mask_layer_key(i)).unwrap_or("merged"));
    fields.set("maskDocument", FieldValue::Int(i64::try_from(i).unwrap_or(i64::MAX)));
    fields.set("maskLayer", selector_field(layer));
    fields.set("maskChannel", selector_field(channel));
    if fields.bool(MASK_INVERT) == Some(true) {
        fields.set("maskInvert", true);
    }
}

#[cfg(test)]
#[path = "../../dialogs/apply_image_mask_group_tests.rs"]
mod apply_image_mask_group_tests;

/// The blend modes that show Apply Image's Scale and Offset rows (#14488).
const ADDITIVE: [&str; 2] = ["add", "subtract"];

/// Scale and Offset only take part in Add and Subtract: with any other blending they are hidden, and OK sends Scale 1
/// and Offset 0 (#14488).
fn apply_image_additive_derive(fields: &mut DialogFields) {
    if fields.text("blending").is_some_and(|mode| !ADDITIVE.contains(&mode)) {
        fields.set("scale", FieldValue::Number(1.0));
        fields.set("offset", FieldValue::Int(0));
    }
}

/// Apply Image's Preserve Transparency row, greyed where the target has no transparency to keep (#14488): the
/// Background layer, and a single targeted channel (one colour channel or an alpha channel).
fn apply_image_preserve_row(app: &PhotocraftApp) -> Param {
    use photocraft_engine::channel_cmds::ChannelTarget;
    let row = Param::new("preserveTransparency", tl!("Preserve Transparency"), ParamKind::bool(false));
    let Some(st) = app.session.active() else { return row };
    let background = st.active_layer.is_some_and(|id| st.doc.background().is_some_and(|bg| bg.id == id));
    let one_channel =
        photocraft_engine::color_channels::selected(&app.session).is_some_and(|c| c.len() == 1) || matches!(st.channel_view.target, ChannelTarget::Alpha(_));
    if background || one_channel { row.disabled() } else { row }
}

#[cfg(test)]
#[path = "../../dialogs/apply_image_layout_tests.rs"]
mod apply_image_layout_tests;

/// The Channel options of one Image ▸ Calculations source (#14521), in the reference application's
/// order: the composite read as "Gray", the mode's colour channels, then the source layer's Layer
/// Mask and Transparency — Layer Mask only when that layer has one — and then the document's alpha
/// channels in channel order. The option ids stay the ids `image.calculations` reads, so the params
/// the form sends on OK are unchanged for every entry that stays. The reference application draws a
/// rule before the alpha channels; the hosted choice row builds its entries from `(id, label)` pairs
/// and takes no separators (only the blend row draws group lines, from the mode keys), so this list
/// carries that group as an order and the drawn rule waits on the framework.
///
/// `layer` is the source layer the dialog chose. The form sends no layer until #14520 adds its Layer
/// dropdown, which is Merged, so it offers neither Layer Mask nor Transparency. `None` is returned
/// for the colour modes the issue marks *not measured* (CMYK, Lab, Indexed and the rest), and for a
/// Merged source on a document without a Background, which the issue marks *not measured* too
/// (`has_background`): whether that source lists Transparency is unknown, so its list and default
/// stay the shared ones of [`channel_form`]. A row starts at the source's first colour channel,
/// "Red" on an RGB document; a one-channel source starts at its composite.
fn calculations_channels(
    mode: photocraft_doc::ColorMode,
    layer: Option<&photocraft_doc::Layer>,
    has_background: bool,
    alphas: &[String],
) -> Option<(Vec<(String, Label)>, String)> {
    if !matches!(mode, photocraft_doc::ColorMode::Rgb | photocraft_doc::ColorMode::Grayscale) || (layer.is_none() && !has_background) {
        return None;
    }
    let composite = photocraft_engine::channel_cmds::composite_name(mode);
    let colors = photocraft_engine::channel_cmds::color_names(mode);
    // The composite is the Gray entry, and a one-channel mode has no colour rows of its own.
    let mut options: Vec<(String, Label)> = vec![(composite.to_string(), Label::from(tl!("Gray")))];
    if colors.len() > 1 {
        options.extend(colors.iter().map(|n| (n.to_string(), Label::from(tl!(*n)))));
    }
    if layer.is_some_and(|l| l.mask.is_some()) {
        options.push(("mask".to_string(), Label::from(tl!("Layer Mask"))));
    }
    if layer.is_some() {
        options.push(("transparency".to_string(), Label::from(tl!("Transparency"))));
    }
    options.extend(alphas.iter().map(|n| (n.clone(), Label::from(n.clone()))));
    // `color_names` returns at least one name for every mode, so `first` is never none.
    let first_color = colors.first().copied().unwrap_or(composite);
    Some((options, if colors.len() > 1 { first_color } else { composite }.to_string()))
}

/// Batch's OK with Source: Folder and no source folder chosen (#13669).
pub(crate) const NO_SOURCE_FOLDER: &str = "You must choose a source folder.";
/// Batch's OK with a folder destination and no destination folder chosen (#13669).
pub(crate) const NO_DESTINATION_FOLDER: &str = "You must choose a destination folder.";

/// Does a Batch folder field name a folder? No value and an empty or blank path count as nothing chosen.
fn batch_folder_chosen(path: Option<&str>) -> bool {
    path.is_some_and(|path| !path.trim().is_empty())
}

/// The first of the reference's OK checks the Batch dialog's values fail, in its order: the source folder, then the
/// destination folder. Only a folder source has either: Opened Files reads no folder, and without an output it leaves
/// the documents open.
fn batch_missing_choice(fields: &DialogFields) -> Option<&'static str> {
    if fields.text("source").is_some_and(|source| source != "folder") {
        return None;
    }
    if !batch_folder_chosen(fields.text("input")) {
        return Some(NO_SOURCE_FOLDER);
    }
    let folder_destination = fields.text("destination").is_none_or(|destination| destination == "folder");
    (folder_destination && !batch_folder_chosen(fields.text("output"))).then_some(NO_DESTINATION_FOLDER)
}

/// The `ParamFamily::check` of the Batch dialog (#13669): OK, from the button or a confirm through the control channel,
/// is refused while a folder source or its destination names no folder. As in the reference, a one-button alert
/// titled "Batch" shows the message; the dialog stays open with its values (the refusal also shows under its rows and
/// answers a control-channel confirm), and nothing runs.
pub(crate) fn batch_check(app: &mut PhotocraftApp, result: &ParamResult) -> Result<(), Label> {
    let message = match batch_missing_choice(&result.fields) {
        Some(NO_SOURCE_FOLDER) => tl!("You must choose a source folder."),
        Some(_) => tl!("You must choose a destination folder."),
        None => return Ok(()),
    };
    crate::dialogs::alerts::show(app, craft::ui::dialog::Alert::new(tl!("Batch"), message));
    Err(Label::from(message))
}

/// Layer Comps to Files' OK (#13953): an empty Destination or one that does not exist shows its alert and keeps the
/// dialog open with its values; nothing is written. The path is checked as typed, as the engine takes it; only the
/// whitespace-only check trims.
pub(crate) fn comps_destination_check(app: &mut PhotocraftApp, result: &ParamResult) -> Result<(), Label> {
    let dir = result.fields.text("dir").unwrap_or_default();
    let message = if dir.trim().is_empty() {
        tl!("Please specify destination.")
    } else if cfg!(not(target_arch = "wasm32")) && matches!(std::path::Path::new(&dir).try_exists(), Ok(false)) {
        tl!("Destination does not exist.")
    } else {
        return Ok(());
    };
    crate::dialogs::alerts::alert(app, message);
    Err(Label::from(message))
}

/// File › Export › Data Sets as Files (#13767).
pub(crate) const DATA_SETS: &str = "file.export.dataSetsAsFiles";

/// The Data Sets as Files form's OK: runs the export with `missingImage: "stop"`, so a data set
/// whose replacement image is missing asks whether to export the remaining sets.
pub(crate) fn data_sets_run(app: &mut PhotocraftApp, ctx: &egui::Context, mut result: ParamResult) {
    result.fields.set("missingImage", FieldValue::Text("stop".into()));
    let doc = app.session.active().map(|st| st.doc.id);
    let params = crate::dialogs::filter_dialog::command_params(DATA_SETS, &result.fields);
    let journal = app.session.journal.len();
    let outcome = crate::dialogs::filter_dialog::run_command(app, ctx, DATA_SETS, result);
    keep_prompt_params_out_of_the_journal(app, journal, false);
    match outcome {
        Ok(reply) => data_sets_went_on(app, doc, params, Vec::new(), &reply),
        Err(error) => crate::notices::error(app, error),
    }
}

/// `missingImage` and `start` belong to the question this form asks, not to the export: a recorded step
/// that kept them would, on playback, stop at a missing image without an error and skip the sets after it,
/// or write from a position chosen for another document. The step the form ran loses `missingImage`
/// (a playback is the plain export, and a missing image is an error again); the resumed run after Yes
/// (`resumed`) is part of the same export, so its step is not recorded at all.
fn keep_prompt_params_out_of_the_journal(app: &mut PhotocraftApp, from: usize, resumed: bool) {
    let journal = &mut app.session.journal;
    if journal.len() <= from {
        return;
    }
    if resumed {
        let mut index = 0;
        journal.retain(|(id, _)| {
            let keep = index < from || id != DATA_SETS;
            index += 1;
            keep
        });
        return;
    }
    for (id, params) in journal.iter_mut().skip(from) {
        if id == DATA_SETS
            && let Some(map) = params.as_object_mut()
        {
            map.remove("missingImage");
            map.remove("start");
        }
    }
}

/// The question a missing replacement image asks: the document, its edit revision and its variables
/// and data sets as the export read them, the export's parameters, the set it stopped at and where
/// the batch resumes, and the sets skipped so far.
pub(crate) struct DataSetsMissingImage {
    pub(crate) doc: Option<photocraft_doc::DocId>,
    pub(crate) revision: u64,
    pub(crate) defs: Vec<photocraft_doc::VariableDef>,
    pub(crate) sets: Vec<photocraft_doc::DataSet>,
    pub(crate) params: Value,
    pub(crate) name: String,
    pub(crate) resume: usize,
    pub(crate) skipped: Vec<String>,
}

/// After one run of the export: a set it stopped at asks Yes / No, unless it was the last set
/// (not measured: today's error stands). A finished export lists the sets skipped in the status bar.
fn data_sets_went_on(app: &mut PhotocraftApp, doc: Option<photocraft_doc::DocId>, params: Value, skipped: Vec<String>, reply: &Value) {
    let Some(stopped) = reply.get("stopped").filter(|s| s.is_object()) else {
        if !skipped.is_empty() {
            app.ui.status = crate::i18n::fmt(tl!("Data sets not exported (replacement file not found): {names}"), &[("names", &skipped.join(", "))]);
            app.ui.status_error = false;
        }
        return;
    };
    let name = stopped.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
    let index = stopped.get("index").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok());
    let remaining = stopped.get("remaining").and_then(Value::as_u64).unwrap_or(0);
    let (Some(index), true) = (index, remaining > 0) else {
        let mut error = stopped.get("error").and_then(Value::as_str).unwrap_or(photocraft_engine::DATA_SET_FILE_MISSING).to_owned();
        // Sets an earlier Yes left out stay listed next to the last set's error.
        if !skipped.is_empty() {
            error.push(' ');
            error.push_str(&crate::i18n::fmt(tl!("Data sets not exported (replacement file not found): {names}"), &[("names", &skipped.join(", "))]));
        }
        crate::notices::error(app, error);
        return;
    };
    let message = crate::i18n::fmt(tl!("“{name}” was not exported: its replacement file was not found. Export the remaining data sets?"), &[("name", &name)]);
    // The sets of the document the export ran on, as Yes compares them: a resumed run restores the document that was
    // active, which may be another one by now.
    let (revision, defs, sets) = app
        .session
        .documents()
        .iter()
        .find(|st| Some(st.doc.id) == doc)
        .map(|st| (edit_revision(st), st.doc.variables.defs.clone(), st.doc.variables.data_sets.clone()))
        .unwrap_or_default();
    let tag = DataSetsMissingImage { doc, revision, defs, sets, params, name, resume: index.saturating_add(1), skipped };
    let prompt = craft::ui::dialog::StandardPrompt::custom(message)
        .title(tl!("Data Sets as Files"))
        .icon(craft::behavior::IconId::new("info"))
        .button(craft::ui::dialog::PromptChoice::Proceed, tl!("Yes"))
        .button(craft::ui::dialog::PromptChoice::Cancel, tl!("No"))
        .tag(tag);
    if crate::dialogs::alerts::open_prompt(app, prompt).is_err() {
        crate::dialogs::alerts::report_error(app, tl!("Data Sets as Files stopped: another question is open"));
    }
}

/// A document's revision without its view-only changes (channel eyes, Layers panel isolation),
/// which leave the exported files as they are.
fn edit_revision(st: &photocraft_engine::DocState) -> u64 {
    st.revision.wrapping_sub(st.view_revision)
}

/// The `PROMPTS` entry of the missing-image question: Yes skips that set and exports the rest
/// (asking again at the next missing image), No stops with the files written so far.
pub(crate) fn data_sets_answer(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut craft::ui::dialog::PromptAnswer) -> bool {
    let Some(mut pending) = answer.take_tag::<DataSetsMissingImage>() else { return false };
    pending.skipped.push(pending.name.clone());
    if answer.choice != craft::ui::dialog::PromptChoice::Proceed {
        // Sets skipped by an earlier Yes stay listed next to the one it stopped at.
        app.ui.status = if pending.skipped.len() > 1 {
            crate::i18n::fmt(
                tl!("Data Sets as Files stopped at “{name}”. Data sets not exported (replacement file not found): {names}"),
                &[("name", &pending.name), ("names", &pending.skipped.join(", "))],
            )
        } else {
            crate::i18n::fmt(tl!("Data Sets as Files stopped at “{name}”"), &[("name", &pending.name)])
        };
        app.ui.status_error = false;
        return true;
    }
    // The batch resumes by position from the document as it is now: data sets edited while the
    // question was open would resume at another set, variables bound anew would write the rest from
    // other layers, and an edited or resized document would make the rest differ from the files
    // already written, so the export ends there instead.
    let unchanged = app
        .session
        .documents()
        .iter()
        .find(|st| Some(st.doc.id) == pending.doc)
        .is_some_and(|st| edit_revision(st) == pending.revision && st.doc.variables.defs == pending.defs && st.doc.variables.data_sets == pending.sets);
    if pending.doc.is_some() && !unchanged {
        crate::dialogs::alerts::report_error(app, tl!("Data Sets as Files stopped: the document changed while the question was open"));
        return true;
    }
    let mut params = pending.params.clone();
    if let Some(map) = params.as_object_mut() {
        map.insert("start".into(), json!(pending.resume));
        map.insert("missingImage".into(), json!("stop"));
    }
    let run = |app: &mut PhotocraftApp| app.run(DATA_SETS, params.clone());
    let journal = app.session.journal.len();
    let outcome = match pending.doc {
        Some(doc) => app.with_document(doc, run),
        None => run(app),
    };
    keep_prompt_params_out_of_the_journal(app, journal, true);
    match outcome {
        Ok(reply) => data_sets_went_on(app, pending.doc, pending.params, pending.skipped, &reply),
        Err(error) => crate::notices::error(app, error),
    }
    true
}

#[cfg(test)]
#[path = "batch_errors_dropdown_tests.rs"]
mod batch_errors_dropdown_tests;
#[cfg(test)]
#[path = "batch_ok_validation_tests.rs"]
mod batch_ok_validation_tests;

#[cfg(test)]
#[path = "layers_to_files_tests.rs"]
mod layers_to_files_tests;

/// Handle menu commands that need a shell action or a parameter dialog before execution.
pub(super) fn front(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, params: &Value) -> Option<Result<Value, String>> {
    if id == "file.closeAll" || id == "file.closeOthers" {
        // Keep the remaining document's view (views are index-aligned with documents).
        let keep = app.session.active_index().and_then(|i| app.ui.views.get(i).cloned());
        let r = app.run(id, params.clone());
        if r.is_ok() {
            app.ui.views = if id == "file.closeAll" { Vec::new() } else { keep.into_iter().collect() };
            app.ui.windows.clear();
            app.sync_views();
        }
        return Some(r);
    }
    if id == "type.pasteLoremIpsum" && no_params(params) {
        // While typing, replace the selected characters, or insert at the caret.
        if let Some(te) = app.ui.text_edit.clone() {
            let [start, end] = crate::type_tool::selected_range(app).unwrap_or([te.caret; 2]);
            let r = app.run(id, json!({"layer": te.layer, "at": start, "end": end, "coalesce": te.session}));
            if let (Ok(v), Some(te)) = (&r, app.ui.text_edit.as_mut())
                && let Some(c) = v.get("caret").and_then(Value::as_u64)
            {
                te.caret = c as usize;
                te.anchor = c as usize;
            }
            return Some(r);
        }
        return None;
    }
    // The form's own OK runs the command with every part chosen; only a lone `path` asks for the parts of that file.
    let path_only = params.as_object().is_some_and(|o| o.len() == 1 && o.contains_key("path"));
    if id == "file.openExrParts" && (no_params(params) || path_only) {
        return open_exr_parts_dialog(app, params);
    }
    if !no_params(params) {
        return None;
    }
    if id == "file.export.layersToFiles"
        && let Some(st) = app.session.active()
        && photocraft_engine::file_cmds::layers_to_files_needs_more_layers(&st.doc)
    {
        let message = tl!("Layers to Files needs a document with multiple layers.");
        crate::dialogs::alerts::alert(app, message);
        return Some(Err(message.to_owned()));
    }
    let label = photocraft_engine::commands::find(id).map_or(id, |c| c.label);
    match id {
        "file.fileInfo" => Some(crate::file_info_ui::open(app).map(opened)),
        "file.openAs" => Some(app.open_as_dialog_file()),
        "file.openAsSmartObject" => Some(app.open_dialog_as_smart_object()),
        "file.saveACopy" => Some(save_a_copy(app)),
        "file.placeEmbedded" | "file.placeLinked" => {
            if app.ui.transform.is_some() {
                return Some(Err("Commit or cancel the transform first".into()));
            }
            let doc = match app.active_doc_id() {
                Ok(doc) => doc,
                Err(e) => return Some(Err(e)),
            };
            let linked = id == "file.placeLinked";
            let (ctx, queue_ctx) = (ctx.clone(), ctx.clone());
            let place = move |app: &mut PhotocraftApp, name: String, bytes: Vec<u8>| {
                if app.ui.transform.is_some() {
                    return Err("Commit or cancel the transform first".into());
                }
                app.refocus(doc)?;
                let linked = linked.then(|| name.clone());
                let result = app.place_bytes(&name, bytes, linked)?;
                // In the background, Free Transform starts when the layer has landed.
                if result.get("frame").and_then(Value::as_u64).is_none() && !crate::jobs_ui::track_place(app, &name, &result) {
                    crate::transform_tool::begin_placed(app, &ctx)?;
                }
                Ok(result)
            };
            if linked {
                return Some(app.pick_file_bytes(place));
            }
            // Place Embedded takes several files (#14107) and names its picker (#14110); one file is placed as before.
            Some(app.pick_files_bytes(Some(tl!("Place Embedded").to_string()), move |app, files| {
                match <[crate::file_dialog::PickedFile; 1]>::try_from(files) {
                    Ok([file]) => {
                        let (name, bytes) = file.read()?;
                        place(app, name, bytes)
                    }
                    Err(files) => {
                        if app.ui.transform.is_some() {
                            return Err("Commit or cancel the transform first".into());
                        }
                        app.refocus(doc)?;
                        let count = files.len();
                        app.place_picked(&queue_ctx, doc, files);
                        Ok(json!({ "files": count }))
                    }
                }
            }))
        }
        "layer.smartObjects.replaceContents" => {
            let st = app.session.active()?;
            let (doc, layer) = (st.doc.id, st.active_layer?);
            Some(app.pick_file_bytes(move |app, name, bytes| {
                app.with_document(doc, |app| {
                    let result = photocraft_engine::smart_cmds::replace_contents_bytes(&mut app.session, layer, &name, bytes).map_err(|e| e.to_string());
                    app.sync_views();
                    if let Ok(value) = &result {
                        crate::notices::io_result_warnings(app, value, tl!("Replaced Smart Object contents"));
                    }
                    result
                })
            }))
        }
        "layer.smartObjects.exportContents" => Some(export_contents(app)),
        "layer.smartObjects.relinkToFile" => {
            let st = app.session.active()?;
            let (doc, layer) = (st.doc.id, st.active_layer?);
            // A link needs a file on disk: the desktop picker answers its full path, the web
            // picker only a name and the bytes, which can't be linked to.
            Some(app.pick_file_bytes(move |app, path, _| {
                if !std::path::Path::new(&path).is_absolute() {
                    return Err(format!("{path}: Relink to File needs a file on disk"));
                }
                app.with_document(doc, |app| {
                    let value = app.run("layer.smartObjects.relinkToFile", json!({"layer": layer.0, "path": path}))?;
                    crate::notices::io_result_warnings(app, &value, tl!("Relinked Smart Object"));
                    Ok(value)
                })
            }))
        }
        "layer.smartObjects.convertToLinked" => {
            let st = app.session.active()?;
            let (doc, layer) = (st.doc.id, st.active_layer?);
            let (name, _) = match photocraft_engine::smart_cmds::contents_of(&st.doc, layer) {
                Ok(c) => c,
                Err(e) => return Some(Err(e.to_string())),
            };
            Some(app.pick_save(&name, move |app, path| {
                app.with_document(doc, |app| {
                    let value = app.run("layer.smartObjects.convertToLinked", json!({"layer": layer.0, "path": path}))?;
                    crate::notices::io_result_warnings(app, &value, tl!("Converted to a linked Smart Object"));
                    Ok(value)
                })
            }))
        }
        "layer.videoLayers.newVideoLayerFromFile" | "layer.videoLayers.replaceFootage" => {
            let doc = match app.active_doc_id() {
                Ok(doc) => doc,
                Err(e) => return Some(Err(e)),
            };
            let cmd = id.to_string();
            Some(app.pick_file_bytes(move |app, path, _bytes| {
                app.with_document(doc, |app| {
                    let r = app.run(&cmd, json!({"path": path}));
                    if let Ok(v) = &r {
                        // #11113: footage salvaged from a truncated GIF or WebP must say so.
                        let what = crate::i18n::fmt(crate::i18n::t("Imported {name}"), &[("name", &crate::file_open::display_name(&path))]);
                        crate::notices::footage_warnings(app, v, &what);
                    }
                    if r.is_ok() && app.session.active().is_some_and(|d| d.doc.timeline.is_some()) {
                        let _ = crate::panel_docking::show_panel(app, "timeline", Some(true));
                    }
                    app.sync_views();
                    r
                })
            }))
        }
        "view.newGuideLayout" => Some(crate::guide_layout_ui::open(app).map(opened).ok_or_else(|| "no document".into())),
        "type.warpText" => Some(crate::dialogs::open_command_dialog(app, id, label).map(opened)),
        "file.scripts.loadFilesIntoStack" => Some(Ok(json!({"dialog": crate::stack_dialog::open(app).value().to_string()}))),
        "file.export.dataSetsAsFiles" if cfg!(target_arch = "wasm32") => Some(Err(tl!("Data Sets as Files is unavailable on the web").to_string())),
        "file.automate.batch" if crate::actions::selected_action(app).is_none() => Some(Err("record an action in the Actions panel first".into())),
        _ if is_form(id) => {
            let (rows, fields) = params_for(app, id)?;
            if id == "file.fileInfo" {
                let doc = app.session.active()?.doc.id;
                let title = Label::from(crate::dialogs::file_info_title(app));
                Some(Ok(opened(open_form_label(app, id, title, rows, fields, json!({"document": doc.0})))))
            } else {
                Some(Ok(opened(open_form(app, id, label, rows, fields, Value::Null))))
            }
        }
        _ => None,
    }
}

/// The name Save a Copy suggests: "<name> copy.psd" for a document with a file, or with
/// Preferences › File Handling › Do not append "copy" to filename (`copy_suffix` empty) the
/// document's own name (only the extension may change), as in Photoshop (#8080). A document that
/// was never saved suggests its own name without " copy" either way (#14169).
pub(super) fn suggested_copy_name(doc_name: &str, has_file: bool, copy_suffix: &str) -> String {
    let stem = doc_name.rsplit_once('.').map_or(doc_name, |(a, _)| a);
    let suffix = if has_file { copy_suffix } else { "" };
    format!("{stem}{suffix}.psd")
}

/// File › Save a Copy: pick a name, encode with the export service, write; the document's path
/// and saved state are untouched. An action being recorded keeps it as a `file.saveACopy` step
/// with its path (#4373).
fn save_a_copy(app: &mut PhotocraftApp) -> Result<Value, String> {
    let doc = app.session.active().ok_or("no document")?.doc.clone();
    let has_file = app.session.active().is_some_and(|d| d.path.is_some());
    let suggested = suggested_copy_name(&doc.name, has_file, app.session.prefs().file_handling.copy_suffix());
    // The copy is of the document as it was when asked.
    app.pick_save_copy(&suggested, doc.mode, doc.depth, move |app, path| {
        // An RGB Targa asks for its bits per pixel first, a DDS texture for its compression, a
        // JPEG for its JPEG Options and a TIFF for its TIFF Options; the copy is written from the
        // prompt.
        let parked = app.with_document(doc.id, |app| {
            if crate::targa_options_ui::wants_prompt(app, &path) {
                crate::targa_options_ui::park(app, path.clone(), true, "file.saveACopy")?;
                return Ok(true);
            }
            if crate::dds_options_ui::wants_prompt(&path) {
                crate::dds_options_ui::park(app, path.clone(), true, "file.saveACopy")?;
                return Ok(true);
            }
            if crate::jpeg_options_ui::wants_prompt(app, &path) {
                crate::jpeg_options_ui::park(app, path.clone(), true, "file.saveACopy")?;
                return Ok(true);
            }
            if crate::tiff_options_ui::wants_prompt(app, &path) {
                crate::tiff_options_ui::park(app, path.clone(), true, "file.saveACopy")?;
                return Ok(true);
            }
            Ok(false)
        })?;
        if parked {
            return Ok(json!({"path": path, "warnings": []}));
        }
        let r = write_copy(app, &doc, &path, crate::FormatChoices::default())?;
        let step = json!({"path": path});
        photocraft_engine::actions_cmds::note_automation_step(&mut app.session, "file.saveACopy", &step);
        app.session.journal.push(("file.saveACopy".into(), step));
        Ok(r)
    })
}

/// Writes `doc` to `path` as a copy (Save a Copy, and its replayed action step): the document's
/// path and saved state are untouched. `choices` are the Targa, DDS and JPEG answers, when there
/// are any.
pub(crate) fn write_copy(app: &mut PhotocraftApp, doc: &photocraft_doc::Document, path: &str, choices: crate::FormatChoices) -> Result<Value, String> {
    let settings = choices.apply(app.save_settings());
    crate::app::ensure_memory_to_save(doc, path)?;
    let export = app.services.export.as_ref().ok_or("no exporter configured")?;
    let (bytes, warnings) = export(doc, path, &settings)?;
    let write = app.services.write.as_mut().ok_or("no writer configured")?;
    write(path, &bytes)?;
    app.detach_others_from_file(path, doc.id);
    let template = "Saved a copy as {path}";
    app.ui.status = crate::i18n::fmt(tl!(template), &[("path", path)]);
    app.ui.status_error = false;
    let what = crate::i18n::fmt(tl!(template), &[("path", &crate::file_open::display_name(path))]);
    crate::notices::io_warnings(app, &what, &warnings);
    Ok(json!({"path": path, "warnings": warnings}))
}

/// Layer › Smart Objects › Export Contents: saves the contents file under its own name by default.
fn export_contents(app: &mut PhotocraftApp) -> Result<Value, String> {
    let st = app.session.active().ok_or("no document")?;
    let layer = st.active_layer.ok_or("no layer selected")?;
    // The contents as they were when asked, like Save a Copy.
    let (name, bytes) = photocraft_engine::smart_cmds::contents_of(&st.doc, layer).map_err(|e| e.to_string())?;
    app.pick_save(&name.clone(), move |app, path| {
        let write = app.services.write.as_mut().ok_or("no writer configured")?;
        write(&path, &bytes)?;
        let template = "Exported contents to {path}";
        app.ui.status = crate::i18n::fmt(tl!(template), &[("path", &path)]);
        app.ui.status_error = false;
        Ok(json!({"path": path, "fileName": name, "bytes": bytes.len()}))
    })
}

#[cfg(test)]
#[path = "../../artboards_to_files_selected_tests.rs"]
mod artboards_to_files_selected_tests;
#[cfg(test)]
#[path = "../../artboards_to_pdf_dialog_tests.rs"]
mod artboards_to_pdf_dialog_tests;
#[cfg(test)]
#[path = "artboards_to_pdf_mode_tests.rs"]
mod artboards_to_pdf_mode_tests;
#[cfg(test)]
#[path = "../../artboards_to_pdf_selected_tests.rs"]
mod artboards_to_pdf_selected_tests;
#[cfg(test)]
#[path = "calculations_channel_list_tests.rs"]
mod calculations_channel_list_tests;

#[cfg(test)]
#[path = "../../export_data_sets_folder_tests.rs"]
mod export_data_sets_folder_tests;
