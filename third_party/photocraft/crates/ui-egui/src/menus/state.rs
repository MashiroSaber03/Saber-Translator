use craft::behavior::{canvas::ZoomScheme, kurbo::Size};
use craft::menu::{LANGUAGE_COMMAND, THEME_COMMAND};
use photocraft_engine::color_cmds::ColorExt;

use super::invoke::{panel_alias, proof_preset, workspace_id};
use super::{DOCUMENT_ITEM, PhotocraftApp, Value};

#[cfg(test)]
#[path = "type_paste_lorem_greyed_tests.rs"]
mod type_paste_lorem_greyed_tests;

#[cfg(test)]
#[path = "../stack_mode_check_mark_tests.rs"]
mod stack_mode_check_mark_tests;

/// Whether View › Zoom Out has stopped at a document-specific minimum.
pub(crate) fn zoom_out_at_minimum(app: &PhotocraftApp) -> bool {
    let Some(document) = app.session.active() else { return false };
    let size = document.doc.size;
    let scheme = ZoomScheme::PHOTOSHOP;
    let minimum = scheme.min(Size::new(f64::from(size.width), f64::from(size.height)));
    // The lowest ladder stop stays available. Compare other minima in the view's precision:
    // 20% stored in the view is slightly above 20% stored in the scheme.
    minimum > scheme.rungs[0] && app.current_zoom() <= minimum as f32
}

/// The layer-opacity History name belongs in Edit > Undo only when Undo reaches that document step.
pub(super) fn undo_menu_label(app: &PhotocraftApp) -> Option<&'static str> {
    if crate::vector_ui::pen_can_undo(app)
        || crate::transform_tool::is_enabled(app, "edit.undo").is_some()
        || crate::crop_ui::is_enabled(app, "edit.undo").is_some()
        || crate::caf_ui::owns_history_shortcuts(app)
        || (app.ui.tool == crate::state::Tool::Remove && !app.remove_pending.is_empty())
    {
        return None;
    }
    if let Some(label) = crate::actions::library::edit_undo_label(app) {
        return Some(label);
    }
    match app.session.active()?.history.undo_label()? {
        "Master Opacity Change" => Some("Undo Master Opacity Change"),
        _ => None,
    }
}

pub fn is_enabled(app: &PhotocraftApp, id: &str) -> bool {
    if app.hosted() {
        if crate::page_host::host_manages(id) {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        if id == "file.placeEmbedded" {
            return app.session.active().is_some() && app.services.file_dialog.is_some() && app.services.import.is_some();
        }
    }
    if crate::perspective_crop_ui::blocks_menu(app, id) {
        return false;
    }
    // Shortcut-only: the tool host owns presses during a gesture.
    if id == "layer.selectUnderCursor" {
        return app.session.active().is_some() && !app.brush_resize.active();
    }
    if crate::tool_shortcuts::tool(id).is_some() {
        return true;
    }
    // Fit Artboard on Screen needs a board to fit (the bridged view command carries no engine rule).
    if id == "view.fitArtboardOnScreen" {
        return app.session.active().is_some_and(|d| d.doc.has_artboards());
    }
    if id == "ui.symmetryTransform" {
        return crate::symmetry_ui::can_transform(app);
    }
    // Share only works on some systems; the item stays in the menu but is greyed.
    if id == "file.export.shareJpg" && !crate::export_dialog::share_supported() {
        return false;
    }
    // Draft Pen points can be undone even when the document has no History entries; Redo would
    // put a finished Pen path back beside its own edited draft. Step Backward/Forward alike.
    if let Some(on) = crate::vector_ui::pen_history_enabled(app, id) {
        return on;
    }
    // Waiting Remove strokes can be taken back even when the document has no History entries (#12544).
    if id == "edit.undo" && app.ui.tool == crate::state::Tool::Remove && !app.remove_pending.is_empty() {
        return true;
    }
    if id == "edit.undo" && crate::actions::library::edit_undo_label(app).is_some() {
        return true;
    }
    // Photoshop greys these for the Background layer, other layer kinds or single-layer documents.
    if crate::enable_rules::disabled(app, id) {
        return false;
    }
    // A pending crop greys what Photoshop greys during one (#1918).
    if crate::crop_ui::blocks(app, id) {
        return false;
    }
    // Filters stay live on a type layer: choosing one asks to rasterize it (#4303).
    if crate::rasterize_prompt::filter_needs(app, id).is_some() {
        return true;
    }
    // Rulers, Flip Horizontal, Pattern Preview, Extras and Pixel Aspect Ratio are greyed with no document open (#19551).
    if crate::view_cmds::needs_document(id) {
        return app.session.active().is_some();
    }
    if let Some(e) = crate::workspace_ui::is_enabled(app, id) {
        return e;
    }
    if let Some(enabled) = crate::analysis::enabled(app, id) {
        return enabled;
    }
    // The view command wrapper otherwise uses the engine's document-level availability.
    if id == "type.pasteLoremIpsum" {
        return app.ui.text_edit.is_some() && app.session.is_enabled(id);
    }
    if let Some(e) = crate::view_cmds::is_enabled(app, id) {
        return e;
    }
    if let Some(e) = crate::plugin_ui::is_enabled(app, id) {
        return e;
    }
    if let Some(e) = crate::transform_tool::is_enabled(app, id) {
        return e;
    }
    if let Some(e) = crate::crop_ui::is_enabled(app, id) {
        return e;
    }
    match id {
        "window.panel.activate" | "window.panel.layout" | "ui.dock" => true,
        "window.panel.group"
        | "window.panel.move"
        | "window.panel.float"
        | "window.panel.window"
        | "window.panel.dock"
        | "window.panel.close"
        | "window.panel.closeGroup"
        | "window.panel.closeOthers"
        | "window.panel.minimize"
        | "window.panel.iconic" => !app.workspaces.set.locked,
        "file.open" | "file.exit" | "file.clearRecent" | "file.removeRecent" | "help.about" | "help.systemInfo" | "edit.search" => true,
        i if i.starts_with("file.openRecent.") => true,
        i if i.starts_with(DOCUMENT_ITEM) => true,
        i if crate::links::url_for(i).is_some() => true,
        // Interface brightness works with or without a document, as in Photoshop.
        "view.darkenInterface" | "view.lightenInterface" => true,
        // Appearance and Language rows: the theme and the language change with or without a document.
        THEME_COMMAND | LANGUAGE_COMMAND => true,
        "file.save" | "file.saveAs" | "file.export.exportAs" | "file.export.quickExportAsPng" | "file.export.shareJpg" => {
            app.session.active().is_some() && app.services.export.is_some()
        }
        i if i.starts_with("window.toggle.") => true,
        "window.togglePanels" => true,
        // With one document open the key stays quiet, as in Photoshop, rather than reporting why.
        "window.nextDocument" | "window.previousDocument" => app.session.active().is_some(),
        // Home over the open documents, or back to them (the Home rail's Home row fires it, #16802). With no document
        // open there is nothing behind Home.
        "window.home" => !app.session.documents().is_empty(),
        i if panel_alias(i).is_some() || workspace_id(i).is_some() => true,
        i if proof_preset(i).is_some() => app.session.active().is_some(),
        // "Custom…" is the full Proof Setup dialog.
        "view.proofSetup.custom" => app.session.active().is_some(),
        "view.rulers" | "view.show.grid" | "view.show.guides" | "view.snap" | "view.lockGuides" => true,
        "view.editSelectedGuides" | "view.clearSelectedGuides" => crate::guide_select::selected(app).is_some(),
        "edit.cut" | "edit.copy" if app.ui.text_edit.is_some() => crate::type_tool::selected_range(app).is_some(),
        "edit.paste" | "select.all" if app.ui.text_edit.is_some() => true,
        // An image copied in another app can only be seen by reading the OS clipboard, which happens
        // on an explicit paste. The two Edit commands require an open document.
        "edit.paste" | "edit.pasteSpecial.pasteInPlace" => {
            app.session.is_enabled(id) || (app.services.clipboard_get_image.is_some() && app.session.active().is_some())
        }
        "file.newFromClipboard" => app.session.is_enabled(id) || app.services.clipboard_get_image.is_some(),
        "select.selectAndMask" => app.session.is_enabled("select.refineEdge"),
        "type.editText" => app
            .session
            .active()
            .and_then(|s| s.active_layer.and_then(|id| s.doc.layer(id)))
            .is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Text(_))),
        "select.transformSelection" => app.ui.transform.is_none() && app.session.is_enabled("select.transformSelection"),
        // ⇧[ / ⇧] only step the hardness of a tool that paints with the brush tip, as in Photoshop,
        // and of the Selection Brush's own tip (#20341).
        "tools.decreaseBrushHardness" | "tools.increaseBrushHardness" => app.ui.tool.is_brushlike() || app.ui.tool == crate::state::Tool::SelectionBrush,
        "view.zoomOut" => app.session.active().is_some() && !zoom_out_at_minimum(app),
        i if (i.starts_with("view.zoom") || (i.starts_with("view.") && crate::shortcut_dispatch::is_bridged(i))) || i == "window.newWindowForDocument" => {
            app.session.active().is_some()
        }
        "edit.freeTransformCopy" => app.ui.transform.is_none() && app.session.active().and_then(|s| s.active_layer).is_some(),
        "edit.freeTransform"
        | "edit.transform.scale"
        | "edit.transform.rotate"
        | "edit.transform.skew"
        | "edit.transform.distort"
        | "edit.transform.perspective" => match &app.ui.transform {
            Some(t) => t.session.warp().is_none(),
            None => app.session.active().and_then(|s| s.active_layer).is_some(),
        },
        // A targeted layer mask enables what edits it (Invert on an adjustment layer's mask).
        i => app.session.is_enabled_with(i, &app.with_mask_target(i, Value::Null)),
    }
}

/// Image › Mode items that carry a checkmark.
const MODE_CHECKS: [&str; 11] = ["rgb", "grayscale", "cmyk", "lab", "multichannel", "indexedColor", "bitmap", "duotone", "bits8", "bits16", "bits32"];

/// `window.panel.*` ids that are commands on a panel, not panels.
const PANEL_VERBS: [&str; 13] =
    ["activate", "layout", "group", "move", "float", "window", "dock", "close", "closeGroup", "closeOthers", "minimize", "iconic", "modifierKeys"];

/// The dock panel a Window menu id shows or hides.
fn panel_of(id: &str) -> Option<&str> {
    if let Some(toggle) = id.strip_prefix("window.toggle.") {
        // The toggle names are the dock panel ids (`toolbar` is the Tools panel); `dock` is not a panel.
        return (toggle != "dock").then_some(toggle);
    }
    let panel = id.strip_prefix("window.panel.")?;
    (!PANEL_VERBS.contains(&panel)).then_some(panel)
}

/// The tracked source distinguishes a reopened document even when its saved DocId is reused.
type TransformModeMemory = std::collections::HashMap<(photocraft_doc::DocId, u64), String>;

fn transform_modes_id() -> egui::Id {
    egui::Id::unique("last-transform-menu-modes")
}

fn transform_document(app: &PhotocraftApp) -> Option<(photocraft_doc::DocId, u64)> {
    let document = app.session.active()?.doc.id;
    Some((document, app.session.tracked(document)?.source()))
}

pub(super) fn remember_transform_mode(app: &PhotocraftApp, ctx: &egui::Context, command: &str) {
    if let Some(document) = transform_document(app) {
        ctx.data_mut(|data| data.get_temp_mut_or_default::<TransformModeMemory>(transform_modes_id()).insert(document, command.to_owned()));
    }
}

/// Drop only closed or replaced document lifetimes; switching tabs and ordinary edits keep theirs.
pub(crate) fn retain_transform_modes(app: &PhotocraftApp) {
    app.ctx().data_mut(|data| {
        data.get_temp_mut_or_default::<TransformModeMemory>(transform_modes_id())
            .retain(|(document, source), _| app.session.tracked(*document).is_some_and(|live| live.source() == *source));
    });
}

/// The last transform menu mode for this document, kept only for this UI session.
pub(super) fn last_transform_mode(app: &PhotocraftApp) -> Option<String> {
    let document = transform_document(app)?;
    app.ctx().data_mut(|data| data.get_temp_mut_or_default::<TransformModeMemory>(transform_modes_id()).get(&document).cloned())
}

/// Is a UI-level toggle currently on (for checkmarks)?
pub(super) fn checked(app: &PhotocraftApp, id: &str) -> Option<bool> {
    use photocraft_doc::{ColorMode, LayerContent, SampleType, StackMode};
    if let Some(c) = crate::view_cmds::checked(app, id) {
        return Some(c);
    }
    if let Some(c) = crate::analysis::checked(app, id).or_else(|| crate::workspace_ui::checked(app, id)).or_else(|| crate::file_ui::checked(app, id)) {
        return Some(c);
    }
    if let Some(alias) = panel_alias(id) {
        return checked(app, alias);
    }
    // Check items stay check items with no document open (`Some(false)`, not `None`): a native
    // menu can't change an item's kind in place, so a change would rebuild the whole menu.
    if id == "select.isolateLayers" {
        return Some(app.session.active().is_some_and(|d| !d.isolated_layers.is_empty()));
    }
    // Select › Edit in Quick Mask Mode carries a check while the active document is in Quick Mask;
    // the mode is the document's, so switching documents switches the mark (#17792).
    if id == "select.editInQuickMaskMode" {
        return Some(app.session.active().is_some_and(|d| d.doc.quick_mask.is_some()));
    }
    if matches!(
        id,
        "edit.freeTransform"
            | "edit.transform.scale"
            | "edit.transform.rotate"
            | "edit.transform.skew"
            | "edit.transform.distort"
            | "edit.transform.perspective"
    ) {
        // Keep the selected menu mode after Done or Cancel, independently of enablement.
        // The menu id, not the session's mode, says which item was picked last.
        let last = last_transform_mode(app);
        let free_controls = last.is_none() && crate::canvas::transform_controls_frame(app).is_some();
        return Some(last.is_some_and(|command| command == id) || (free_controls && id == "edit.freeTransform"));
    }
    // Edit › Transform › Warp carries a check while the active layer is warped (a smart object
    // with a stored warp, or a Warp box open), as the reference's does: picking it then edits
    // that warp (#9798).
    if id == "edit.transform.warp" {
        return Some(crate::transform_tool::warps_active_layer(app));
    }
    if let Some(mode) = id.strip_prefix("layer.smartObjects.stackMode.").and_then(StackMode::from_id) {
        let active_layer = app.session.active().and_then(|d| d.doc.layer(d.active_layer?));
        return Some(matches!(active_layer.map(|layer| &layer.content), Some(LayerContent::Smart(smart)) if smart.stack_mode == Some(mode)));
    }
    if id == "view.proofColors" || id == "view.gamutWarning" {
        let Some(d) = app.session.active() else { return Some(false) };
        let pv = app.session.color().proof(d.doc.id);
        return Some(if id == "view.proofColors" { pv.enabled } else { pv.gamut_warning });
    }
    if let Some(rest) = id.strip_prefix("window.workspace.") {
        let set = &app.workspaces.set;
        let want = workspace_id(id).or_else(|| set.saved.iter().find(|w| w.id == rest).map(|w| w.id.as_str()))?;
        return Some(set.current == want);
    }
    if let Some(m) = id.strip_prefix("image.mode.") {
        let Some(d) = app.session.active().map(|s| &s.doc) else {
            return MODE_CHECKS.contains(&m).then_some(false);
        };
        return match m {
            "rgb" => Some(d.mode == ColorMode::Rgb),
            "grayscale" => Some(d.mode == ColorMode::Grayscale),
            "cmyk" => Some(d.mode == ColorMode::Cmyk),
            "lab" => Some(d.mode == ColorMode::Lab),
            "multichannel" => Some(d.mode == ColorMode::Multichannel),
            "indexedColor" => Some(d.mode == ColorMode::Indexed),
            "bitmap" => Some(d.mode == ColorMode::Bitmap),
            "duotone" => Some(d.mode == ColorMode::Duotone),
            "bits8" => Some(d.depth == SampleType::U8),
            "bits16" => Some(d.depth == SampleType::U16),
            "bits32" => Some(d.depth == SampleType::F32),
            _ => None,
        };
    }
    let e = &app.ui.extras;
    match id {
        "view.rulers" => return Some(e.rulers),
        "view.show.grid" => return Some(e.grid),
        "view.show.guides" => return Some(e.guides),
        "view.snap" => return Some(app.active_snap()),
        "view.lockGuides" => return Some(e.lock_guides),
        _ => {}
    }
    let shown = |panel: &str| crate::panel_docking::is_checked(app, panel);
    Some(match id {
        "window.toggle.dock" => shown("dock"),
        "window.togglePanels" => ["tools", "options", "dock"].into_iter().any(shown),
        // A panel's row is ticked while it is the active tab of its group (#19813).
        _ => return panel_of(id).map(|panel| crate::panel_docking::window_menu_checked(app, panel)),
    })
}

/// "Reveal in Finder" named after the file manager the engine opens on this platform (UI-217-19):
/// Explorer on Windows, a plain folder elsewhere (xdg-open, the web). English action key; each
/// display translates it.
pub(crate) fn reveal_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "Reveal in Finder"
    } else if cfg!(windows) {
        "Reveal in Explorer"
    } else {
        "Show in Folder"
    }
}

/// Translate the fixed command label and substitute the currently configured export format.
/// Reuse the existing translated PNG sentence, so dynamic formats work in every UI language.
pub(super) fn translated_menu_label(lang: crate::i18n::Lang, id: &str, label: &str) -> String {
    // A document's name is shown as it is.
    if id.starts_with(DOCUMENT_ITEM) {
        return label.to_string();
    }
    if id == "file.export.quickExportAsPng"
        && let Some(fmt) = label.strip_prefix("Quick Export as ")
    {
        return crate::i18n::tr_id(lang, id, "Quick Export as PNG").replace("PNG", fmt);
    }
    if id == "window.arrange.newWindowForDocument"
        && let Some(name) = label.strip_prefix("New Window for ")
    {
        return crate::i18n::fmt(crate::i18n::tr(lang, "New Window for {name}"), &[("name", name)]);
    }
    // Its own text, not the command id's Free Transform (#19685).
    if id == "edit.freeTransform" && label == "Free Transform Path" {
        return crate::i18n::tr(lang, label).to_string();
    }
    if id == "edit.fade" {
        return translated_fade_label(lang, label);
    }
    if id == "edit.undo"
        && let Some(step) = label.strip_prefix("Undo ").filter(|step| *step == "Master Opacity Change")
    {
        return format!("{} {}", crate::i18n::tr_id(lang, id, "Undo"), crate::i18n::tr(lang, step));
    }
    crate::i18n::tr_id(lang, id, label).to_string()
}

/// Edit › Fade's `label` translated: `Fade Invert…` is the translated "Fade…" around the step's own
/// history name (#13803), plain `Fade…` just the translation.
pub(super) fn translated_fade_label(lang: crate::i18n::Lang, label: &str) -> String {
    match label.strip_prefix("Fade ").and_then(|l| l.strip_suffix('…')) {
        Some(step) => crate::i18n::tr_id(lang, "edit.fade", "Fade…").replace('…', &format!(" {step}…")),
        None => crate::i18n::tr_id(lang, "edit.fade", label).to_string(),
    }
}

/// Edit › Fade's label as the menus show it, translated (#13803): `Fade Invert…` while Fade can
/// run, `Fade…` when it can't. The selection right-click menu shows the same. Read from the engine,
/// not from the menu rows, so hiding Fade in Edit › Menus does not change the right-click menu.
pub fn fade_label(app: &crate::PhotocraftApp) -> String {
    translated_fade_label(crate::i18n::current(), &photocraft_engine::edit_menu_cmds::fade_menu_label(&app.session))
}

#[cfg(test)]
#[path = "transform_mode_check_tests.rs"]
mod transform_mode_check_tests;
