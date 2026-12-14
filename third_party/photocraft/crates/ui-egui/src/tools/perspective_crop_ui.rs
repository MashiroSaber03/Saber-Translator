//! The Perspective Crop tool (C, in the Crop flyout), as in Photoshop:
//!
//! - drag a box, or click four corners, to make a quad (the framework's `PerspectiveCropTool`: TL, TR, BR, BL in
//!   document px, clicked corners put in that order);
//! - drag a corner to move it alone, or drag inside the quad to move it (the framework's quad control);
//! - the quad shows its perspective grid (Show Grid) and turns red while it isn't a convex quad, which can't be
//!   applied; one flipped on one axis (wound the other way) applies mirrored (#12489);
//! - ↵ (or ✓) applies: `image.perspectiveCrop` maps the quad onto an upright rectangle, the whole document in one
//!   undo step. Its size comes from the options bar's W × H and resolution (`CropSizeFields`), or with them empty
//!   from the rectangle the quad shows in perspective. Esc (or ⊘) cancels.
//! - a document holding a type layer or a smart object, and a Bitmap document, refuse the press with the reference's
//!   alert (message + OK) and start nothing: no box, no corner, no session (#11799). `image.perspectiveCrop` answers
//!   with the same text, so ↵ is refused the same way.
//!
//! The quad lives in the tool, not in the document: its edits are no history steps. A pending quad belongs to the
//! document it was drawn on, like the Crop tool's frame.

use craft::behavior::CancelReason;
use craft::behavior::kurbo::Size;
use craft::draw::ui::crop::{CropDocKey, CropDocument, PerspectiveCropBar, PerspectiveCropEvent, PerspectiveCropTool, PerspectiveInput};
use craft::ui::bars::BarOutput;
use craft::ui::canvas::{CropShield, ToolHostResponse};
use craft::ui::contract::bind_tracked;
use craft::ui::dialog::{PromptAnswer, PromptChoice, StandardPrompt};
use craft::ui::runtime::edit::cancel_all;
use craft::ui::sections::DialogRole;
use photocraft_engine::perspective_crop_cmds::{BITMAP_MODE_ERROR, UNSUPPORTED_LAYERS_ERROR};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::document_display::CanvasHost;
use crate::canvas::tools::{FamilyTool, ToolScope};
use crate::state::Tool;

/// The Perspective Crop family's state between passes (`CanvasTools::perspective`).
#[derive(Default)]
pub struct PerspectiveCrop {
    /// The framework tool: the quad, the clicked corners and the press.
    pub(crate) tool: PerspectiveCropTool,
}

/// A quad or corners clicked: what the options bar's Commit and Cancel end.
pub fn pending(app: &PhotocraftApp) -> bool {
    app.canvas_tools.perspective.tool.pending()
}

/// Nothing is pending: no quad, no clicked corner and no press. Only then is ⌘ (Ctrl off the Mac) the temporary Move
/// tool, as in the reference application (#18083); a quad or clicked corners keep ⌘ for the tool.
pub(crate) fn hands_command_to_move(state: &PerspectiveCrop) -> bool {
    !state.tool.pending()
}

/// The pending quad's corners (TL, TR, BR, BL; document px), for the control route.
pub(crate) fn quad(app: &PhotocraftApp) -> Option<[[f64; 2]; 4]> {
    let quad = *app.canvas_tools.perspective.tool.quad();
    quad.map(|q| q.map(|p| [p.x, p.y]))
}

/// The document whose completed quad limits the File and Window menus. The first three corner clicks leave them alone.
pub(crate) fn menu_document(app: &PhotocraftApp) -> Option<usize> {
    if app.ui.tool == Tool::PerspectiveCrop && app.canvas_tools.perspective.tool.quad().is_some() { app.session.active_index() } else { None }
}

/// Whether a menu command remains available while the given document has a complete Perspective Crop quad.
pub(crate) fn menu_available(id: &str, active: usize) -> bool {
    if file_menu_blocks(id) {
        return false;
    }
    if let Some(index) = id.strip_prefix(crate::menus::DOCUMENT_ITEM) {
        return index.parse::<usize>() == Ok(active);
    }
    !id.starts_with("window.arrange.")
        && !id.starts_with("window.workspace.")
        && !matches!(
            id,
            "window.newWindowForDocument"
                | "window.nextDocument"
                | "window.previousDocument"
                | "window.panel.adjustments"
                | "window.panel.contextualTaskBar"
                | "window.toggle.contextualTaskBar"
                | "workspace.reset"
                | "workspace.new"
                | "workspace.delete"
                | "workspace.lock"
        )
}

/// Keeps automation-only commands and tab actions outside the File menu on their existing paths.
fn file_menu_blocks(id: &str) -> bool {
    if !id.starts_with("file.") || matches!(id, "file.close" | "file.save" | "file.saveAs" | "file.saveACopy" | "file.exit" | "file.generate.imageAssets") {
        return false;
    }
    id.starts_with("file.openRecent.")
        || id == "file.clearRecent"
        || photocraft_engine::commands::find(id).is_some_and(|command| command.menu.first() == Some(&"File"))
        || crate::menus::UI_COMMANDS.iter().any(|(command, _, path, _)| *command == id && path.first() == Some(&"File"))
        || crate::menu_catalog::CATALOG.iter().any(|(path, _, _, command)| *command == id && path.first() == Some(&"File"))
}

/// A direct shell invocation must obey the same rule as the visible menus.
pub(crate) fn blocks_menu(app: &PhotocraftApp, id: &str) -> bool {
    menu_document(app).is_some_and(|active| !menu_available(id, active))
}

/// Drops the quad and the clicked corners.
pub fn cancel(app: &mut PhotocraftApp) {
    app.canvas_tools.perspective.tool.clear();
}

/// What the "Crop the image before closing?" prompt asked about (#18074): the document whose quad was pending and the
/// `file.close` parameters, so the answer closes the same way the command would have.
pub(crate) struct CloseDocument {
    doc: u64,
    params: Value,
}

/// `file.close` of the active document while its Perspective Crop quad is pending asks "Crop the image before closing?"
/// first, as the reference application does: Crop (the default) commits the crop and goes on to the close, Don't Crop
/// drops the quad and goes on, Cancel keeps the document and the quad. Returns whether it asked: the close waits for
/// the answer, and goes on to the unsaved-changes question as ever. Clicked corners without a quad don't ask, and
/// neither does closing another document or a prompt that is already up (not measured).
///
/// The reference orders the prompt Crop, Cancel, Don't Crop, so Don't Crop takes the `Other` role: Windows puts it
/// after Cancel, and the other platforms keep their own order for it.
pub(crate) fn ask_before_close(app: &mut PhotocraftApp, id: &str, params: &Value) -> bool {
    if id != "file.close" || app.discard.is_some() || menu_document(app).is_none() {
        return false;
    }
    let Some(active) = app.session.active_index() else { return false };
    let target = params.get("document").and_then(Value::as_u64).map_or(active, |index| index as usize);
    if target != active {
        return false;
    }
    let Some(doc) = app.session.active().map(|st| st.doc.id.0) else { return false };
    let prompt = StandardPrompt::custom(tl!("Crop the image before closing?").to_owned())
        .title(tl!("PhotoCraft").to_owned())
        .button(PromptChoice::Proceed, tl!("Crop").to_owned())
        .button(PromptChoice::Alternate, tl!("Don't Crop").to_owned())
        .button(PromptChoice::Cancel, tl!("Cancel").to_owned())
        .alternate_role(DialogRole::Other)
        .tag(CloseDocument { doc, params: params.clone() });
    // One prompt at a time: a second close while it is up leaves it as it is.
    let _ = crate::dialogs::alerts::open_prompt(app, prompt);
    true
}

/// The `PROMPTS` entry: Proceed crops to the quad and closes, Alternate drops the quad and closes, Cancel does
/// nothing. A quad the commit refuses stays, with the document, and the reason is shown as ↵ shows it. An answer for
/// another document than the one asked about changes nothing. The close is the command's own, so a document with
/// unsaved changes (the cropped one) gets its Save, Don't Save, Cancel question. `false` for another family's answer.
pub(crate) fn answer(app: &mut PhotocraftApp, ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(CloseDocument { doc, params }) = answer.take_tag::<CloseDocument>() else { return false };
    if answer.choice == PromptChoice::Cancel {
        return true;
    }
    if app.session.active().map(|st| st.doc.id.0) != Some(doc) {
        crate::dialogs::alerts::report_error(app, tl!("The document this question was about is no longer the active document, so nothing was cropped."));
        return true;
    }
    // Tabs may have closed while the prompt was up: the close goes by the document's current place, not the index it had.
    let mut params = params;
    if let (Some(slot), Some(active)) = (params.get_mut("document"), app.session.active_index()) {
        *slot = json!(active);
    }
    if answer.choice == PromptChoice::Proceed {
        apply(app);
        // A quad the commit refused is still there: the document stays open with it.
        if pending(app) {
            return true;
        }
    } else {
        cancel(app);
    }
    if let Err(error) = crate::menus::invoke(app, ctx, "file.close", params) {
        app.ui.status = error;
        app.ui.status_error = true;
    }
    true
}

/// The Perspective Crop tool for one pass: the framework's pass over the family's state, with the options bar's Show
/// Grid and the Perspective Crop shield. Its idle cursor, box and corner rules, clicks and preview are the pass's.
pub(crate) fn tool<'a>(scope: &'a ToolScope<'a>, state: &'a mut PerspectiveCrop, _host: CanvasHost) -> FamilyTool<'a> {
    Box::new(state.tool.pass(scope.with_app(|app| input(app))))
}

/// What the pass is given each frame: the active document, whose pending quad the pass keeps and drops when another
/// document becomes active, and the options bar's Show Grid.
fn input<'a>(app: &PhotocraftApp) -> PerspectiveInput<'a> {
    let mut input = PerspectiveInput::default();
    input.document = app.session.active().map(|st| CropDocKey::new(st.doc.id.0));
    input.show_grid = app.ui.tool_options.perspective_crop_grid;
    input.shield = Some(&CropShield::PERSPECTIVE);
    input
}

/// The alert this document gets instead of a perspective crop (#11799): `Some(text)` means the tool
/// refuses the press. The check is the engine's, so the press and `image.perspectiveCrop` can never
/// disagree about what is cropped.
fn document_alert(app: &PhotocraftApp) -> Option<&'static str> {
    app.session.active().and_then(|st| photocraft_engine::perspective_crop_cmds::refusal(&st.doc))
}

/// The alert as `image.perspectiveCrop`'s error text (#11799), so ↵ shows what the press shows
/// rather than only the status bar.
fn error_alert(error: &str) -> Option<&'static str> {
    [UNSUPPORTED_LAYERS_ERROR, BITMAP_MODE_ERROR].into_iter().find(|text| *text == error)
}

/// Opens the alert: the message and an OK button, as a refused Move does (`move_lock::prompt`).
fn refuse(app: &mut PhotocraftApp, message: &str) {
    crate::dialogs::alerts::alert(app, alert_text(message));
}

/// The alert in the UI language. Literal keys, so `cargo xtask i18n-coverage` lists both alerts for
/// the translators; `alert_keys_match_the_engine_texts` keeps them equal to the engine's texts.
fn alert_text(message: &str) -> &str {
    match message {
        UNSUPPORTED_LAYERS_ERROR => tl!("Could not use the perspective crop tool because the image contains unsupported layers types."),
        BITMAP_MODE_ERROR => {
            tl!("Could not use the perspective crop tool because it does not work with Bitmap images (convert image to Grayscale mode to edit).")
        }
        other => tl!(other),
    }
}

/// What the app does with a finished pass: a new quad's first press drops an active selection as its own "Deselect"
/// step, as in Photoshop (#11975), so it is gone after the commit and after Esc too. The pass reports the session's
/// first press as `Started`; refused (a job locks the document, the reason in the status bar), the press is cancelled
/// and the tool cleared, so it starts no quad.
///
/// A second pass of a frame has no events of the first (they are taken here), so it runs no second Deselect.
pub(crate) fn drain(app: &mut PhotocraftApp, state: &mut PerspectiveCrop, _response: &ToolHostResponse) {
    let events = state.tool.take_events();
    if app.ui.tool != Tool::PerspectiveCrop {
        return;
    }
    // The pass reports a session's first press once, so the Deselect runs once per session.
    if !events.iter().any(|event| matches!(event, PerspectiveCropEvent::Started)) {
        return;
    }
    // A document the tool can't crop (#11799): the press shows the reference's alert and starts
    // nothing - cancelled and cleared like a refused Deselect, so no box, no clicked corner and no
    // session are left. It runs no Deselect either: the press never gets that far.
    if let Some(message) = document_alert(app) {
        refuse(app, message);
        cancel_all(app.ctx(), CancelReason::HostChanged);
        state.tool.clear();
        return;
    }
    let selected = app.session.active().is_some_and(|st| st.doc.selection.is_some());
    if selected && app.run("select.deselect", json!({})).is_err() {
        cancel_all(app.ctx(), CancelReason::HostChanged);
        state.tool.clear();
    }
}

/// The canvas body's quad: its handles, grid and shield. Enter applies and Esc cancels through the control.
///
/// The control reads the frame's keys itself and an applied quad is gone from the tool, so a second pass of the frame
/// applies nothing of the first.
pub fn body(app: &mut PhotocraftApp, ui: &mut egui::Ui, rect: egui::Rect) {
    if app.ui.tool != Tool::PerspectiveCrop || app.session.active().is_none() || app.canvas_tools.perspective.tool.quad().is_none() {
        return;
    }
    let input = input(app);
    let out = app.canvas_tools.perspective.tool.pass(input).show_quad(ui, rect);
    if out.apply {
        apply(app);
    } else if out.discard {
        cancel(app);
    }
}

/// The active document as the options fields and the crop size see it.
fn document(app: &PhotocraftApp) -> Option<CropDocument> {
    let st = app.session.active()?;
    let size = Size::new(f64::from(st.doc.size.width), f64::from(st.doc.size.height));
    Some(CropDocument::new(CropDocKey::new(st.doc.id.0), size, f64::from(st.doc.resolution_dpi)))
}

/// ↵: crops to the pending quad. W and H come from the options fields (inches at the typed resolution; an empty side
/// takes the perspective size), each at least 1 px. An invalid quad stays for fixing, with the engine's reason.
pub fn apply(app: &mut PhotocraftApp) {
    let Some(corners) = quad(app) else { return };
    let mut params = json!({"corners": corners});
    if let Some(document) = document(app) {
        let target = app.ui.tool_options.perspective_crop.target(&document, &crate::crop_ui::units(app));
        let side = |px: Option<f64>| px.map(|v| v.round().max(1.0));
        if let Some(width) = side(target.width) {
            params["width"] = json!(width);
        }
        if let Some(height) = side(target.height) {
            params["height"] = json!(height);
        }
        if let Some(resolution) = target.resolution {
            params["resolution"] = json!(resolution);
        }
    }
    match app.run("image.perspectiveCrop", params) {
        Ok(_) => cancel(app),
        Err(err) => {
            // A document the crop refuses (#11799) gets the alert the press gets, not just the status
            // bar; the quad stays for fixing or cancelling after the document can be cropped.
            if let Some(message) = error_alert(&err) {
                refuse(app, message);
            }
            app.ui.status = err.to_string();
            app.ui.status_error = true;
        }
    }
}

/// Whether the options bar shows Commit and Cancel: during a session, a quad or clicked corners (#11978).
pub fn commit_shown(app: &PhotocraftApp) -> bool {
    pending(app)
}

/// The bar's Commit or Cancel, when its button was pressed this pass.
pub fn committed(app: &mut PhotocraftApp, out: &BarOutput) {
    if out.committed {
        apply(app);
    } else if out.cancelled {
        cancel(app);
    }
}

/// Options bar: W, ⇄, H, the resolution, Front Image, Clear and Show Grid. A value typed out of range raises the
/// range alert once.
pub fn options(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let document = document(app).unwrap_or_else(|| CropDocument::new(CropDocKey::new(0), Size::ZERO, 72.0));
    let mut size = app.ui.tool_options.perspective_crop.clone();
    let shown = PerspectiveCropBar::new(&mut size, &document, bind_tracked!(app.ui.tool_options => perspective_crop_grid)).show(ui);
    if size != app.ui.tool_options.perspective_crop {
        app.ui.tool_options.perspective_crop = size;
    }
    if let Some(alert) = shown.out_of_range {
        crate::option_cells::range_alert(app, ui, &alert);
    }
}

#[cfg(test)]
#[path = "perspective_crop_close_prompt_tests.rs"]
mod perspective_crop_close_prompt_tests;

#[cfg(test)]
#[path = "perspective_crop_session_keys_tests.rs"]
mod perspective_crop_session_keys_tests;

#[cfg(test)]
#[path = "perspective_crop_fields_tests.rs"]
mod perspective_crop_fields_tests;

#[cfg(test)]
#[path = "perspective_crop_bar_buttons_tests.rs"]
mod perspective_crop_bar_buttons_tests;

#[cfg(test)]
#[path = "perspective_crop_deselect_tests.rs"]
mod perspective_crop_deselect_tests;

#[cfg(test)]
#[path = "perspective_crop_mirrored_tests.rs"]
mod perspective_crop_mirrored_tests;

#[cfg(test)]
#[path = "perspective_crop_snap_tests.rs"]
mod perspective_crop_snap_tests;

#[cfg(test)]
#[path = "perspective_crop_ctrl_move_tests.rs"]
mod perspective_crop_ctrl_move_tests;

#[cfg(test)]
mod tests {
    use craft::behavior::kurbo::Point;
    use craft::draw::ui::CropLength;
    use craft::ui::runtime::env::UnitKind;
    use egui::Modifiers;
    use photocraft_doc::{Color, ColorMode, Document, Layer, LayerContent, SampleType, ShapeLayer, Size as DocSize, SmartObject, SmartSource, TextLayer};

    use super::*;
    use crate::canvas::testing::{ToolEvent, tool_event};

    fn app_with(documents: &[(&str, u32, u32)]) -> Box<PhotocraftApp> {
        let mut s = photocraft_engine::Session::new();
        for (name, w, h) in documents {
            s.add_document(Document::with_background(*name, DocSize::new(*w, *h), ColorMode::Rgb, SampleType::U8, Color::WHITE), None);
        }
        s.set_active(0);
        let mut app = PhotocraftApp::new(s, crate::Services::default());
        app.sync_views();
        app.ui.tool = Tool::PerspectiveCrop;
        app
    }

    fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
        tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
        tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
        tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, Modifiers::NONE);
    }

    fn size(app: &PhotocraftApp) -> (u32, u32) {
        let size = app.session.active().unwrap().doc.size;
        (size.width, size.height)
    }

    /// #11799: a document holding a type layer or a smart object (hidden or not), and a Bitmap
    /// document, refuse the press with the reference's alert - the message and an OK button - and
    /// start nothing: no quad, no clicked corner, no drag, and the document is untouched.
    #[test]
    fn a_press_on_a_refused_document_shows_the_alert_and_starts_nothing() {
        /// The reference's two alerts, as measured.
        const UNSUPPORTED: &str = "Could not use the perspective crop tool because the image contains unsupported layers types.";
        const NOT_BITMAP: &str =
            "Could not use the perspective crop tool because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

        /// A 200 x 150 RGB document with `extra` on the Background.
        fn doc(mode: ColorMode, extra: Option<Layer>) -> Document {
            let mut d = Document::with_background("p", DocSize::new(200, 150), mode, SampleType::U8, Color::WHITE);
            if let Some(l) = extra {
                d.insert_above(None, l);
            }
            d
        }

        fn text(visible: bool) -> Layer {
            let mut l = Layer::new("Hello", LayerContent::Text(TextLayer { text: "Hello".into(), ..Default::default() }));
            l.visible = visible;
            l
        }

        fn smart(visible: bool) -> Layer {
            let mut l = Layer::new(
                "Photo",
                LayerContent::Smart(SmartObject::new(SmartSource::Linked { path: "photo.psd".into() }, photocraft_geom::Affine::IDENTITY, None)),
            );
            l.visible = visible;
            l
        }

        let cases = [
            ("visible type layer", doc(ColorMode::Rgb, Some(text(true))), UNSUPPORTED),
            ("hidden type layer", doc(ColorMode::Rgb, Some(text(false))), UNSUPPORTED),
            ("visible smart object", doc(ColorMode::Rgb, Some(smart(true))), UNSUPPORTED),
            ("hidden smart object", doc(ColorMode::Rgb, Some(smart(false))), UNSUPPORTED),
            ("Bitmap", doc(ColorMode::Bitmap, None), NOT_BITMAP),
        ];
        for (case, document, want) in cases {
            let mut s = photocraft_engine::Session::new();
            s.add_document(document, None);
            s.set_active(0);
            let mut app = PhotocraftApp::new(s, crate::Services::default());
            app.sync_views();
            app.ui.tool = Tool::PerspectiveCrop;
            let st = app.session.active().unwrap();
            let (size, layer_kinds, steps) = (st.doc.size, kinds(&st.doc), st.history.past_len());
            // The first press-and-drag: one alert with the reference's text (message and an OK
            // button), and nothing started: no box, no drag, no session.
            drag(&mut app, [10.0, 10.0], [120.0, 90.0]);
            assert_eq!(alert_message(&app).as_deref(), Some(want), "{case}: the alert, with its text");
            assert_eq!(quad(&app), None, "{case}: no quad");
            assert!(!pending(&app), "{case}: no session");
            // OK closes the alert: it answers with nothing but closing.
            close_alerts(&mut app);
            // A press after that is refused the same way: it places no corner.
            drag(&mut app, [30.0, 30.0], [30.0, 30.0]);
            assert_eq!(alert_message(&app).as_deref(), Some(want), "{case}: the click is refused too");
            assert_eq!(app.canvas_tools.perspective.tool.placing(), 0, "{case}: no clicked corner");
            let st = app.session.active().unwrap();
            assert_eq!(st.doc.size, size, "{case}: canvas untouched");
            assert_eq!(kinds(&st.doc), layer_kinds, "{case}: layers untouched");
            assert_eq!(st.history.past_len(), steps, "{case}: no history step");
        }
    }

    /// Every layer's kind, bottom to top.
    fn kinds(doc: &Document) -> Vec<&'static str> {
        doc.walk().iter().map(|(_, _, l)| l.content.kind_name()).collect()
    }

    /// #11874: the literal translation keys are the engine's alert texts, so an English UI shows
    /// exactly what `image.perspectiveCrop` answers and the catalogs translate the right string.
    #[test]
    fn alert_keys_match_the_engine_texts() {
        crate::i18n::with_language(crate::i18n::Lang::EN, || {
            for text in [UNSUPPORTED_LAYERS_ERROR, BITMAP_MODE_ERROR] {
                assert_eq!(alert_text(text), text);
            }
        });
    }

    /// The message of the open alert, if any (the host keeps one alert at a time).
    fn alert_message(app: &PhotocraftApp) -> Option<String> {
        use craft::ui::dialog::StackDialog;
        app.framework
            .dialogs
            .get::<craft::ui::dialog::HostedAlert>()
            .and_then(|alert| alert.json_fields())
            .and_then(|fields| fields.get("message").and_then(|m| m.as_str()).map(str::to_owned))
    }

    /// Closes every open dialog: OK closes the alert.
    fn close_alerts(app: &mut PhotocraftApp) {
        let ctx = app.ctx().clone();
        let ids: Vec<_> = app.framework.dialogs.stack().ids().collect();
        for id in ids {
            app.framework.dialogs.cancel_by_id(&ctx, id);
        }
    }

    /// #11799: a document of only pixel, shape and fill layers takes the press as before, and a
    /// commit on such a document keeps working (the refusal is about type and smart object layers
    /// and the Bitmap mode alone).
    #[test]
    fn a_press_on_a_cropable_document_still_draws_the_quad() {
        let mut d = Document::with_background("p", DocSize::new(200, 150), ColorMode::Rgb, SampleType::U8, Color::WHITE);
        let path = photocraft_vector::shapes::rect(20.0, 20.0, 40.0, 30.0);
        d.insert_above(None, Layer::new("Rectangle 1", LayerContent::Shape(ShapeLayer { path, ..Default::default() })));
        let mut s = photocraft_engine::Session::new();
        s.add_document(d, None);
        s.set_active(0);
        let mut app = PhotocraftApp::new(s, crate::Services::default());
        app.sync_views();
        app.ui.tool = Tool::PerspectiveCrop;
        drag(&mut app, [20.0, 10.0], [120.0, 90.0]);
        assert_eq!(quad(&app), Some([[20.0, 10.0], [120.0, 10.0], [120.0, 90.0], [20.0, 90.0]]));
        assert_eq!(alert_message(&app), None, "no alert");
        apply(&mut app);
        assert_eq!(size(&app), (100, 80), "the quad's mean side lengths");
    }

    /// Apply sends `image.perspectiveCrop` with the quad drawn on the canvas and the size from the fields: typed
    /// lengths at the typed resolution, empty W and H the perspective size; one undo step, and the tool is cleared.
    #[test]
    fn apply_maps_the_quad_and_size_to_image_perspective_crop() {
        // A box drag, W and H typed in pixels.
        let mut app = app_with(&[("p", 200, 150)]);
        drag(&mut app, [20.0, 10.0], [120.0, 90.0]);
        let corners = [[20.0, 10.0], [120.0, 10.0], [120.0, 90.0], [20.0, 90.0]];
        assert_eq!(quad(&app), Some(corners), "the drag drew the box");
        let fields = &mut app.ui.tool_options.perspective_crop;
        fields.width = Some(CropLength::new(60.0, UnitKind::Pixels));
        fields.height = Some(CropLength::new(40.0, UnitKind::Pixels));
        let steps = app.session.active().unwrap().history.past_len();
        apply(&mut app);
        assert_eq!(size(&app), (60, 40));
        assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1, "one undo step");
        assert_eq!(quad(&app), None, "the tool is cleared");

        // Inches at the typed resolution.
        let mut app = app_with(&[("p", 800, 500)]);
        app.canvas_tools.perspective.tool.set(Some([Point::new(100.0, 50.0), Point::new(700.0, 80.0), Point::new(760.0, 450.0), Point::new(40.0, 420.0)]));
        let fields = &mut app.ui.tool_options.perspective_crop;
        fields.width = Some(CropLength::new(2.0, UnitKind::Inches));
        fields.height = Some(CropLength::new(1.0, UnitKind::Inches));
        fields.resolution = "100".into();
        apply(&mut app);
        assert_eq!(size(&app), (200, 100));
        assert!((app.session.active().unwrap().doc.resolution_dpi - 100.0).abs() < 0.01);

        // W and H empty: the perspective size.
        let mut app = app_with(&[("p", 800, 500)]);
        app.canvas_tools.perspective.tool.set(Some([Point::new(100.0, 50.0), Point::new(700.0, 80.0), Point::new(760.0, 450.0), Point::new(40.0, 420.0)]));
        apply(&mut app);
        let (w, h) = size(&app);
        assert!(w.abs_diff(731) <= 1 && h.abs_diff(588) <= 1, "{w} x {h}");
        assert_eq!(quad(&app), None);
    }

    /// The pending quad and clicked corners belong to their document (#1918): switching documents drops them, so they
    /// are never drawn on the other one; on their own document they stay.
    #[test]
    fn switching_documents_drops_the_pending_quad() {
        let mut app = app_with(&[("a", 200, 150), ("b", 200, 150)]);
        drag(&mut app, [20.0, 10.0], [120.0, 90.0]);
        app.sync_views();
        assert!(quad(&app).is_some(), "same document: the quad stays");
        app.session.set_active(1);
        app.sync_views();
        // The tool host drops what belongs to the other document in its next pass.
        crate::canvas::testing::frame(&mut app);
        assert_eq!(quad(&app), None);
        tool_event(&mut app, ToolEvent::Down { x: 30.0, y: 30.0, pressure: 1.0 }, Modifiers::NONE);
        tool_event(&mut app, ToolEvent::Up { x: 30.0, y: 30.0 }, Modifiers::NONE);
        assert_eq!(app.canvas_tools.perspective.tool.placing(), 1, "a corner clicked on the second document");
        app.session.set_active(0);
        app.sync_views();
        crate::canvas::testing::frame(&mut app);
        assert_eq!(app.canvas_tools.perspective.tool.placing(), 0, "the clicks are dropped too");
    }
}
