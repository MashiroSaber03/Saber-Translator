//! The Crop tool's host. The tool itself is the framework's `CropTool`: its session keeps the frame, its history,
//! Straighten and the default-frame rules, and its pass handles the gestures, keys, cursors and the overlay. This module
//! builds each pass's input from the app (`CropRun`), maps what a pass reports to the app (`finish`: `image.crop`, the
//! stored options, an upright view) and gives the other parts of the app their reads of the crop state.

use serde_json::{Value, json};

use craft::behavior::geometry::CropBox;
use craft::behavior::kurbo::{Rect, Size};
use craft::draw::ui::crop::{CropBarWords, CropCommit, CropDocKey, CropDocument, CropEvent, CropFill, CropInput, CropOutput, CropSettings, CropTool};
use craft::ui::canvas::ShieldColor;
use craft::ui::runtime::env::{Env, Units};

use crate::PhotocraftApp;
use crate::state::Tool;

pub(crate) mod bar;

#[cfg(test)]
mod bitmap_straighten_tests;

/// The crop host kept at `app.canvas_tools.crop`: the framework tool and nothing else.
#[derive(Default)]
pub(crate) struct CropHost {
    /// The Crop tool, with the pending frame and its history.
    pub(crate) tool: CropTool,
}

/// What one pass of the Crop tool needs from the app, taken before the app is lent to the tool host.
pub(crate) struct CropRun {
    settings: CropSettings,
    document: CropDocument,
    nudge_pause: Option<f64>,
}

impl CropRun {
    /// The run for this pass; `None` unless the Crop tool is current on a document.
    pub(crate) fn of(app: &PhotocraftApp) -> Option<CropRun> {
        if app.ui.tool != Tool::Crop {
            return None;
        }
        Some(CropRun { settings: settings(app), document: document(app)?, nudge_pause: None })
    }

    /// The tool's input for the pass on `ctx`.
    pub(crate) fn input<'a>(&'a self, ctx: &'a egui::Context) -> CropInput<'a> {
        CropInput::new(ctx, &self.settings, &self.document).nudge_pause(self.nudge_pause)
    }
}

/// The units of the app's root scope, for code that runs outside a pass.
pub(crate) fn units(app: &PhotocraftApp) -> Units {
    Env::of_root(app.ctx()).units()
}

/// The crop bar's words, for code that runs outside a pass.
pub(crate) fn words(app: &PhotocraftApp) -> std::sync::Arc<CropBarWords> {
    Env::of_root(app.ctx()).words::<CropBarWords>()
}

/// The active document always deletes cropped pixels (Indexed, Bitmap and Multichannel): Delete Cropped Pixels shows
/// greyed and checked and the tool crops as with it on, as `image.crop` does (#17676).
pub(crate) fn delete_forced(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| photocraft_engine::image_cmds::crop_deletes_always(st.doc.mode))
}

/// Why the Fill select's Content-Aware Fill entry is greyed, `None` while it can be picked (#17686): it synthesises
/// pixels on a plain pixel layer, or on the Background when that is the only layer. Any other active layer (a smart
/// object, a shape, type or adjustment layer), or the Background with other layers, greys it. `None` without a
/// document or an active layer and with several layers selected (not measured), which keep the entry as it is.
pub(crate) fn content_aware_unavailable(app: &PhotocraftApp) -> Option<String> {
    let st = app.session.active()?;
    if st.selected_layers().len() > 1 {
        return None;
    }
    let layer = st.doc.layer(st.active_layer()?)?;
    if !matches!(layer.content, photocraft_doc::LayerContent::Raster(_)) {
        let kind = layer.content.kind_name().to_lowercase();
        return Some(format!("Content-Aware Fill is unavailable with {} {kind} layer active", layer.content.article()));
    }
    (st.doc.is_background(layer.id) && st.doc.layer_count() > 1)
        .then(|| "Content-Aware Fill is unavailable with the Background active while the document has other layers".to_string())
}

/// The active document has no Background layer: Fill's first entry reads Transparent also with Delete Cropped Pixels
/// on (#17688).
pub(crate) fn no_background(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| st.doc.background().is_none())
}

/// The options the tool works with: the stored ones, with Delete Cropped Pixels on where the document forces it. The
/// stored option keeps the user's value for the next document.
pub(crate) fn settings(app: &PhotocraftApp) -> CropSettings {
    let mut settings = app.ui.tool_options.crop.clone();
    settings.delete_pixels |= delete_forced(app);
    settings
}

/// The active document as the Crop tool sees it: identity, size, resolution and the selection's bounds on the canvas.
pub(crate) fn document(app: &PhotocraftApp) -> Option<CropDocument> {
    let st = app.session.active()?;
    let canvas = st.doc.bounds();
    let selection = st.doc.selection.as_ref().map(|s| s.content_bounds().intersect(&canvas)).filter(|b| !b.is_empty());
    let bounds = selection.map(|b| Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)));
    let size = Size::new(f64::from(st.doc.size.width), f64::from(st.doc.size.height));
    Some(CropDocument::new(CropDocKey::new(st.doc.id.0), size, f64::from(st.doc.resolution_dpi)).selection(bounds).upright(upright(app)))
}

/// The active document cannot be turned (a Bitmap document, #17678): `image.crop` refuses an angle there as Image
/// Rotation › Arbitrary does, so Straighten is greyed and a drag outside the frame moves it instead of turning it.
pub(crate) fn upright(app: &PhotocraftApp) -> bool {
    app.session.active().is_some() && !app.session.is_enabled("image.rotation.arbitrary")
}

/// Maps what a canvas pass reported and acknowledges the crop on the tool that emitted it.
pub(crate) fn finish(app: &mut PhotocraftApp, tool: &mut CropTool, output: CropOutput) {
    for event in output.events {
        if let CropEvent::Apply(commit) = event {
            tool.applied(apply_commit(app, &commit));
        } else {
            handle_event(app, event);
        }
    }
}

/// Runs once per pass: while another tool is current, a drawn frame is cropped as leaving the tool does, and the view
/// is upright after it.
pub(crate) fn each_pass(app: &mut PhotocraftApp) {
    if app.ui.tool == Tool::Crop {
        return;
    }
    let Some(document) = document(app) else { return };
    let keeps_pending = app.stylus.tool_before_eraser == Some(Tool::Crop);
    let (settings, units) = (settings(app), units(app));
    let event = app.canvas_tools.crop.tool.leave(&settings, &document, &units, keeps_pending);
    // The tool drives the view only while it is picked: the view a default-mode crop turned goes upright with the
    // commit leaving the tool makes, accepted or refused, as Enter's does (#16330).
    let commits = matches!(event, Some(CropEvent::Apply(_)));
    handle_event(app, event);
    if commits {
        upright_view(app, document.key);
    }
}

/// The one commit: the menus, the bar, the task bar and the canvas menu call it. True when the document was cropped.
pub(crate) fn apply(app: &mut PhotocraftApp) -> bool {
    let Some(document) = document(app) else { return false };
    let (settings, units) = (settings(app), units(app));
    let event = app.canvas_tools.crop.tool.apply(&settings, &document, &units);
    let event = event.or_else(|| default_trim_frame(app).map(|frame| CropEvent::Apply(CropCommit::new(frame, &settings, &document, &units))));
    handle_event(app, event)
}

/// Drops the pending frame (Esc, the cancel button).
pub(crate) fn discard(app: &mut PhotocraftApp) {
    let event = app.canvas_tools.crop.tool.discard();
    handle_event(app, event);
}

/// Reset: the default frame again.
pub(crate) fn reset(app: &mut PhotocraftApp) {
    let Some(document) = document(app) else { return };
    let (settings, units) = (settings(app), units(app));
    let event = app.canvas_tools.crop.tool.reset_frame(&settings, &document, &units);
    handle_event(app, event);
}

/// Fits the frame to the options after the ratio or W × H × Resolution changed; `editing` while a ratio field is scrubbed.
pub(crate) fn refit(app: &mut PhotocraftApp, editing: bool) {
    let Some(document) = document(app) else { return };
    let (settings, units) = (settings(app), units(app));
    let event = app.canvas_tools.crop.tool.refit(&settings, &document, &units, editing);
    handle_event(app, event);
}

/// The Straighten button.
pub(crate) fn toggle_straighten(app: &mut PhotocraftApp) {
    if upright(app) {
        return;
    }
    app.canvas_tools.crop.tool.toggle_straighten();
}

/// Runs one event of the tool. True for an `Apply` that cropped the document.
pub(super) fn handle_event(app: &mut PhotocraftApp, event: impl Into<Option<CropEvent>>) -> bool {
    match event.into() {
        Some(CropEvent::Apply(commit)) => {
            let accepted = apply_commit(app, &commit);
            app.canvas_tools.crop.tool.applied(accepted);
            accepted
        }
        Some(CropEvent::Discard(key)) => {
            upright_view(app, key);
            false
        }
        Some(CropEvent::Settings(mut settings)) => {
            // The tool reports the options it was given: a forced Delete Cropped Pixels stays out of the stored ones.
            if delete_forced(app) {
                settings.delete_pixels = app.ui.tool_options.crop.delete_pixels;
            }
            app.ui.tool_options.crop = settings;
            false
        }
        // The tool mirrored the frame itself; Crop To has no command in the app.
        Some(CropEvent::Frame(_) | CropEvent::Straightened(_) | CropEvent::CropTo(_)) | None => false,
        Some(_) => false,
    }
}

/// Runs `image.crop` for `commit` and returns whether the document accepted it.
fn apply_commit(app: &mut PhotocraftApp, commit: &CropCommit) -> bool {
    let rect = commit.frame.rect;
    let px = |v: f64| v.round().max(1.0) as u64;
    let mut params = json!({
        "x": rect.x0.round(), "y": rect.y0.round(), "width": px(rect.width()), "height": px(rect.height()),
        "deleteCroppedPixels": commit.delete_pixels,
    });
    if commit.fill == CropFill::ContentAware {
        params["contentAware"] = json!(true);
    }
    if commit.frame.angle != 0.0 {
        params["angle"] = json!(commit.frame.angle);
    }
    if let Some(target) = &commit.target {
        params["targetWidth"] = json!(px(target.width));
        params["targetHeight"] = json!(px(target.height));
        params["resample"] = json!(crate::sizing::pref_resample(app.session.prefs().general.image_interpolation));
        if let Some(resolution) = target.resolution {
            params["resolution"] = json!(resolution);
        }
    }
    match app.run("image.crop", params) {
        Ok(_) => {
            if let Some(view) = app.session.active_index().and_then(|i| app.ui.views.get_mut(i)) {
                view.place(craft::ui::canvas::ViewCommands::FitOnScreen);
            }
            true
        }
        Err(error) => {
            app.ui.status = error;
            app.ui.status_error = true;
            false
        }
    }
}

/// The default mode turned the view of the document whose frame was dropped: it goes upright (Classic Mode never turns it).
fn upright_view(app: &mut PhotocraftApp, key: CropDocKey) {
    if !app.ui.tool_options.crop.image_mode() {
        return;
    }
    // `ui.views` is still in the order of `view_docs` while the documents are being synced.
    let synced = app.view_docs.iter().position(|d| d.0 == key.0);
    let index = synced.or_else(|| app.session.documents().iter().position(|st| st.doc.id.0 == key.0));
    if let Some(view) = index.and_then(|i| app.ui.views.get_mut(i)) {
        view.rotation = 0.0;
    }
}

/// A crop is pending: a frame was drawn, moved, resized, turned or keyed, not just the untouched default one.
pub fn pending(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && app.canvas_tools.crop.tool.session().pending()
}

/// A pending crop in default mode: the document shows the Crop Preview layer in place of its layers, as Photoshop
/// does. Classic Mode keeps the real layers.
pub(crate) fn previews_layer(app: &PhotocraftApp) -> bool {
    pending(app) && app.ui.tool_options.crop.image_mode()
}

/// A press in the panel `ui` shows (the Layers panel) while a crop is pending commits the crop first, so the panel then
/// acts on the cropped document, as in Photoshop. A right press that commits opens no row menu: `true` until its
/// release, for the panel to hold its menu back. Classic Mode keeps the panel as it was (not measured there).
pub(crate) fn commit_on_panel_press(app: &mut PhotocraftApp, ui: &egui::Ui) -> bool {
    let hold = egui::Id::unique("crop-commit-holds-menu");
    let (pressed, secondary_held) = ui.input(|i| {
        let pressed = (i.pointer.primary_pressed() || i.pointer.secondary_pressed()).then(|| i.pointer.press_origin()).flatten();
        (pressed.map(|at| (at, i.pointer.secondary_pressed())), i.pointer.secondary_down() || i.pointer.secondary_released())
    });
    let mut holds = secondary_held && ui.ctx().data(|d| d.get_temp::<bool>(hold)).unwrap_or(false);
    let on_panel = |at: egui::Pos2| ui.clip_rect().intersect(ui.max_rect()).contains(at) && ui.ctx().layer_id_at(at) == Some(ui.layer_id());
    if let Some((at, secondary)) = pressed
        && on_panel(at)
        && pending(app)
        && app.ui.tool_options.crop.image_mode()
        && apply(app)
    {
        holds = secondary;
    }
    ui.ctx().data_mut(|d| d.insert_temp(hold, holds));
    holds
}

#[cfg(test)]
/// The frame is the untouched default one, not a drawn, moved, resized or turned box.
pub(crate) fn is_default_frame(app: &PhotocraftApp) -> bool {
    app.canvas_tools.crop.tool.session().is_default()
}

#[cfg(test)]
/// A drag of the frame or a Straighten line runs.
pub(crate) fn dragging(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && (app.canvas_tools.crop.tool.dragging() || app.canvas_tools.crop.tool.session().straighten().on())
}

#[cfg(test)]
/// The Straighten line is armed or held.
pub(crate) fn straightening(app: &PhotocraftApp) -> bool {
    app.canvas_tools.crop.tool.straighten_armed() || app.canvas_tools.crop.tool.session().straighten().on()
}

/// The untouched canvas may be explicitly applied to delete pixels lying outside it.
/// It is still a default frame, so leaving the tool never commits it.
pub(super) fn default_trim_frame(app: &PhotocraftApp) -> Option<CropBox> {
    use craft::draw::ui::crop::CropRatio;

    let settings = &app.ui.tool_options.crop;
    let tool = &app.canvas_tools.crop.tool;
    let session = tool.session();
    if app.ui.tool != Tool::Crop
        || !(settings.delete_pixels || delete_forced(app))
        || settings.ratio != CropRatio::Free
        || !session.is_default()
        || session.from_selection()
        || session.dismissed()
        || tool.dragging()
        || tool.straighten_armed()
    {
        return None;
    }
    let st = app.session.active()?;
    let canvas = st.doc.bounds();
    let frame = tool.frame()?;
    let full = Rect::new(0.0, 0.0, f64::from(canvas.width()), f64::from(canvas.height()));
    if frame.angle != 0.0 || frame.rect != full {
        return None;
    }

    // The options bar can ask several times per pass. Scan only when the document changes.
    let key = egui::Id::unique("crop-default-has-outside-pixels");
    let stamp = (st.doc.id, st.revision);
    let cached = app.ctx().data(|d| d.get_temp::<((photocraft_doc::DocId, u64), bool)>(key)).filter(|(cached, _)| *cached == stamp);
    let outside = cached.map(|(_, outside)| outside).unwrap_or_else(|| {
        let clips = |surface: &photocraft_raster::Surface| {
            let bounds = photocraft_compose::bounds::content_bounds(surface);
            !bounds.is_empty() && !canvas.contains_rect(&bounds)
        };
        // These are the surfaces cropped by image.crop with Delete Cropped Pixels enabled.
        let outside = st.doc.walk().into_iter().any(|(_, _, layer)| {
            matches!(&layer.content, photocraft_doc::LayerContent::Raster(surface) if clips(surface))
                || layer.fill_cache.as_ref().is_some_and(|cache| clips(&cache.surface))
                || layer.video.as_ref().is_some_and(|video| video.frames.iter().chain(video.original_frames.iter().flatten()).any(clips))
        });
        app.ctx().data_mut(|d| d.insert_temp(key, (stamp, outside)));
        outside
    });
    if outside { frame_on_document(session, stamp.0) } else { None }
}

fn frame_on_document(session: &craft::draw::ui::crop::CropSession, doc: photocraft_doc::DocId) -> Option<CropBox> {
    // The SDK's owner check drops stale frames. Check a copy so the UI does not change tool state
    // if a document switch occurs before the canvas pass updates the frame.
    let mut session = session.clone();
    let _ = session.for_document(CropDocKey::new(doc.0));
    session.frame()
}

/// The frame after the last pass.
pub fn frame(app: &PhotocraftApp) -> Option<CropBox> {
    app.canvas_tools.crop.tool.frame()
}

/// The canvas shows the pixels past its edges under the shield. Default mode only: in Classic Mode the frame lies over
/// the pasteboard and the layers stop at the canvas edge, as in Photoshop.
pub(crate) fn shows_beyond_canvas(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && app.ui.tool_options.crop.image_mode() && app.canvas_tools.crop.tool.shows_beyond_canvas()
}

/// The colour the area a crop adds past the canvas previews in (`shows_beyond_canvas`), as the commit fills it: the
/// background colour on a visible Background with Delete Cropped Pixels on and Fill: Background. `None` previews
/// transparency (Delete off turns the Background into a layer; Content-Aware Fill makes its own pixels).
pub(crate) fn grown_fill(app: &PhotocraftApp, doc: &photocraft_doc::Document) -> Option<[f32; 4]> {
    let crop = settings(app);
    let fills = crop.delete_pixels && crop.fill == CropFill::Background && doc.background().is_some_and(|layer| layer.visible);
    fills.then_some(app.session.tools.background)
}

/// The active layer can't take Fill: Content-Aware Fill ([`content_aware_unavailable`] has a reason).
pub(crate) fn content_aware_fill_greyed(app: &PhotocraftApp) -> bool {
    content_aware_unavailable(app).is_some()
}

/// Show Cropped Area is off with the Crop tool showing a frame: nothing outside it shows.
pub(crate) fn hides_canvas_edge(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && frame(app).is_some() && !app.ui.tool_options.crop.shield.shows_cropped_area()
}

/// The gestures move and turn the image rather than the frame (default mode with the Crop tool).
pub(crate) fn moves_view(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && app.ui.tool_options.crop.image_mode()
}

/// The Crop tool drives the view: it shows a frame on the active document.
pub(crate) fn turns_view(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::Crop && frame(app).is_some() && app.session.active().is_some()
}

/// The Info panel's W and H while the Crop tool shows a frame: its own size before any turn.
pub fn info_size(app: &PhotocraftApp) -> Option<[f64; 2]> {
    if app.ui.tool != Tool::Crop {
        return None;
    }
    let r = frame(app)?.rect;
    let (w, h) = (r.width(), r.height());
    (w.is_finite() && h.is_finite()).then(|| [w.round().max(1.0), h.round().max(1.0)])
}

/// While the Crop tool has box history, Undo/Redo step the box, not the document. `Some(enabled)` for those commands,
/// else `None` so the caller falls back to document history.
pub fn is_enabled(app: &PhotocraftApp, id: &str) -> Option<bool> {
    let session = app.canvas_tools.crop.tool.session();
    if app.ui.tool != Tool::Crop || !session.owns_undo() {
        return None;
    }
    match id {
        "edit.undo" => Some(session.can_undo()),
        "edit.redo" => Some(session.can_redo()),
        "edit.toggleLastState" => Some(false),
        _ => None,
    }
}

/// Intercepts Undo/Redo/Toggle Last State while the Crop tool owns box history, for every caller (menus, shortcuts, the
/// control channel).
pub fn intercept(app: &mut PhotocraftApp, id: &str) -> Option<Result<Value, String>> {
    if holds_history(app, id) {
        return Some(Err("Commit or cancel the crop first".into()));
    }
    if app.ui.tool != Tool::Crop || !app.canvas_tools.crop.tool.session().owns_undo() {
        return None;
    }
    match id {
        "edit.undo" => {
            app.canvas_tools.crop.tool.undo();
            Some(Ok(Value::Null))
        }
        "edit.redo" => {
            app.canvas_tools.crop.tool.redo();
            Some(Ok(Value::Null))
        }
        "edit.toggleLastState" => Some(Err("Commit or cancel the crop first".into())),
        _ => None,
    }
}

/// A History jump waits for a drawn frame: it would resize the document under the frame, which keeps its coordinates.
pub fn holds_history(app: &PhotocraftApp, id: &str) -> bool {
    pending(app) && matches!(id, "history.selectState" | "history.selectSnapshot" | "history.stepBackward" | "history.stepForward" | "history.deleteState")
}

/// Menu commands Photoshop greys out while a crop is pending, until it is committed or cancelled.
pub fn blocks(app: &PhotocraftApp, id: &str) -> bool {
    pending(app) && !available_while_pending(id)
}

/// Whether command `id` still runs while a crop is pending: everything except Close, Save, Save As, Save a Copy; Undo,
/// Redo, Toggle Last State, Search; Image › Crop; the View menu but Proof Setup, Pixel Aspect Ratio (Correction), 32-bit
/// Preview Options, Flip Horizontal and Screen Mode; the Window menu but Workspace and Adjustments; Help but System Info.
pub(crate) fn available_while_pending(id: &str) -> bool {
    if id.starts_with("workspace.") {
        return false;
    }
    if let Some(v) = id.strip_prefix("view.") {
        let greyed = ["proofSetup.", "pixelAspectRatio", "thirtyTwoBitPreviewOptions", "flipHorizontal", "screenMode."];
        return !greyed.iter().any(|g| v.starts_with(g));
    }
    if let Some(w) = id.strip_prefix("window.") {
        return !(w.starts_with("workspace.") || w == "panel.adjustments");
    }
    if id.starts_with("help.") {
        return id != "help.systemInfo";
    }
    matches!(
        id,
        "file.close"
            | "file.save"
            | "file.saveAs"
            | "file.saveACopy"
            | "file.exit"
            | "edit.undo"
            | "edit.redo"
            | "edit.toggleLastState"
            | "edit.search"
            | "image.crop"
    )
}

/// The Color Picker's OK for the custom shield colour (`"#rrggbb"`).
pub(crate) fn set_shield_color(app: &mut PhotocraftApp, hex: &str) -> Result<(), String> {
    let rgb = crate::color_picker_ui::parse_hex(hex).ok_or_else(|| format!("not a colour: {hex}"))?;
    let shield = &mut app.ui.tool_options.crop.shield;
    shield.custom_color = rgb.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    shield.color = ShieldColor::Custom;
    Ok(())
}

#[cfg(test)]
mod default_canvas_trim_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod delete_forced_tests;
