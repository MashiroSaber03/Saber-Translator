//! The versions of what the shell's slots, the docked panels and the document area show (#16118). The shell replays
//! a slot, and PhotoCraft's views a panel body or the document area, while its version holds and no input reaches it:
//! the frame adds its last run again instead of running every control in it. The title and options bars are the shell's
//! versioned slots ([`title_bar`], [`options_bar`]); the status bar ([`status_bar`]) is a `MemoView` at the bottom of
//! the document area, or the shell's status slot in n-up layouts; each panel body and the document area is a `MemoView`
//! whose key is its version. A version covers the app data its region shows that
//! can change while no input reaches the region: the active document and layer, the targets, the tool and the
//! preferences in every version (`chrome`); what a command changes (the commands run and the active document's
//! revision) in the versions of the regions that show the document, which `version` builds on `chrome`; the
//! `chrome` regions (the title bar, the toolbar, the toolbar footer and a hidden panel) hold neither, so they follow
//! the narrower `chrome` set (the title bar adds both while one of its menus is open); what the region shows of the
//! canvas view, a job or the brush and colours; and what an edit elsewhere changes without a command, such as a box or
//! pin dragged on the canvas. Input inside a region runs it whatever its version, and so does a repaint it asks for
//! itself.

use std::hash::{Hash, Hasher};

use craft::ui::contract::{MemoKey, MemoProps, MemoView};
use photocraft_engine::color_cmds::ColorExt;

use super::PhotocraftApp;
use crate::color_picker_ui::PickWindow;
use crate::state::Tool;

/// A docked panel's body: the panel and the app it reads, which its version stands for.
#[derive(MemoProps)]
struct PanelBody<'a> {
    id: &'a str,
    version: u64,
    #[memo_props(covered_by = "version", reason = "the panel's version holds everything its body shows of the app")]
    app: &'a mut PhotocraftApp,
}

/// Panel `id`'s body, replaying while [`panel`]'s version holds.
pub(crate) fn show_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: &str) {
    let version = panel(app, id);
    let body = PanelBody { id, version, app };
    let _ =
        MemoView::new(("photocraft.panel", id), body, |body: &mut PanelBody<'_>, ui: &mut egui::Ui| super::panel_docking::body(body.app, ui, body.id)).show(ui);
}

/// The version of the options bar: every tool option (`app.ui.tool_options`, all of which the bar shows; keys, the
/// canvas menu, the canvas and its task bars, panels and presets write them without a command), the commit and cancel
/// cells and hints of an edit the canvas opens or ends ([`options_bar::edit_key`](super::options_bar::edit_key)), the
/// Zoom and Rotate View tools' zoom and rotation ([`bar_view`]), an open Free Transform, Puppet Warp or Perspective Warp, which shows its own members in place
/// of the tool's, with what a drag on the canvas changes (the box, the picked pin, the planes; Escape ends them without
/// a command, #15547), the Crop tool's frame state, the type members' caret or selection and the font families they
/// list ([`families_key`](crate::type_tool::families_key)), the brush and its presets, the colours, and the vector bar's "Make" row's own two ingredients: the Pen draft's anchor count and the Work Path the
/// app hides (#12892), which a Pen drawing click by click changes with no History step (#12890). Which path is
/// selected is already in [`version`]; the hidden path is held as its document's place, since its content can only
/// change with the document's revision, which `version` holds too.
pub(crate) fn options_bar(app: &PhotocraftApp) -> u64 {
    options_bar_of(app, crate::transform_tool::bar_key(app))
}

/// The layout version of the options bar ([`options_bar`] with the open Free Transform's [`bar_layout_key`] in place of
/// its live box): a Free Transform drag changes the values of the bar's fields in every frame and not what the bar
/// shows, so the bar keeps its layout through the drag instead of measuring itself again in every frame (#21698).
///
/// [`bar_layout_key`]: crate::transform_tool::bar_layout_key
pub(crate) fn options_bar_layout(app: &PhotocraftApp) -> u64 {
    options_bar_of(app, crate::transform_tool::bar_layout_key(app))
}

/// [`options_bar`] with `transform` as the open Free Transform's key.
fn options_bar_of(app: &PhotocraftApp, transform: Option<u64>) -> u64 {
    let sessions = (transform, crate::puppet_ui::bar_key(app), crate::perspective_ui::bar_key(app), crate::crop_ui::bar::bar_key(app));
    let shown = (app.ui.tool_options.revision(), super::options_bar::edit_key(app), text_target(app), crate::type_tool::families_key());
    // A canvas gesture's start and end change what the bar enables (the symmetry menu's Transform entry), and ⇧ held
    // over the canvas the mode a marquee shows (#18124): a key held there is no input to the bar. The Selection
    // Brush's and the Brush's Enter ask the bar's Opacity field to take the keyboard (#20341, #17611).
    let focus = (app.ui.focus_selection_brush_opacity, app.ui.focus_brush_opacity);
    let gesture = (crate::canvas::tools::in_gesture(app), super::options_bar::selection::shift_adds(app), focus);
    let hidden = app.session.active().map(|st| (st.doc.id.0, app.ui.hidden_work_path.as_ref().map(|(id, _)| *id)));
    let paths = (app.ui.pen.as_ref().map(|p| p.draft.knots.len()), hidden);
    // The bar's right end: the Search button shows whether the search is open (Escape closes it without a command), and
    // the workspace switcher's menu the workspaces and the current one (the New and Delete dialogs change them without
    // a command).
    let set = &app.workspaces.set;
    let right_end = (app.ui.palette.open, &set.current, set.saved.iter().map(|w| (&w.id, &w.name)).collect::<Vec<_>>());
    version(app, (bar_view(app), sessions, shown, brush(app), colours(app), gesture, paths, right_end, app.session.prefs().workspace.narrow_options_bar()))
}

/// The version of the status bar: the readout's item and the zoom of the active canvas, the status message, the
/// render-path note, and the background redraw's and the job's progress. The readout's document values follow the
/// active document and its revision and name the tool, which every version holds; the language its labels are in
/// reaches the slot's view through its place.
pub(crate) fn status_bar(app: &PhotocraftApp) -> u64 {
    let item = MemoKey::of(&super::chrome_ui::status_item(&app.ui.chrome));
    let zoom = crate::canvas::active_view(app).map(|view| view.zoom.to_bits());
    let message = (&app.ui.status, app.ui.status_error);
    let progress = MemoKey::of(&(crate::background_redraw::progress(app), crate::jobs_ui::status_job(app).map(|(_, progress)| progress)));
    version(app, (item, zoom, message, super::chrome_ui::render_path_label(app), progress))
}

/// The version of the toolbar's footer: the colour chips, the active document's Quick Mask state and the screen mode.
/// A shortcut changed in the keymap reaches the buttons' tooltips through the framework, which tracks the keymap a
/// view reads. The footer's "Add or generate images" flyout greys its entry exactly while File > Place Embedded... is
/// greyed, which the active document and the file service decide (#16880): a document closed or a service released
/// runs no command, so those two inputs are in the version and not only in the footer's own read.
pub(crate) fn toolbar_footer(app: &PhotocraftApp) -> u64 {
    let quick_mask = super::toolbar::QuickMaskState::of(app);
    let place = (app.session.active().is_some(), app.services.files.is_some(), crate::menus::is_enabled(app, super::toolbar::PLACE_IMAGE));
    chrome(app, (colours(app), quick_mask, app.ui.view.screen_mode, place))
}

/// The version of the toolbar's group view, which the dock keys the toolbar's column by: the rail's slots (in the
/// preferences, which [`chrome`] holds with the tool), the tools its groups remember, and what the
/// footer shows ([`toolbar_footer`]).
pub(crate) fn toolbar(app: &PhotocraftApp) -> u64 {
    chrome(app, (toolbar_footer(app), &app.ui.group_tools))
}

/// The version of the title bar: the title it shows (the active document's name and its unsaved mark), the language
/// its menu titles are in, whether the menus are in the bar (not in the macOS menu bar) and whether the bar takes the
/// menu keys (F10, Alt, Alt+letter), which a dialog or the shortcut recorder holds back: a dialog closed with Escape
/// runs no command, and the bar registers for the keys again only when it runs. An open menu is an overlay, so the
/// view runs for pointer contact, a press or a key while one is shown, but not on every frame. View › Zoom Out changes
/// state at the document's minimum. A closed menu shows only its title, so while none is open a command that edits the
/// document runs no title bar: the menus' rows follow it when one opens. While a menu is open its rows (enabled states,
/// labels) come from the menu model, which is built only when the bar runs, so the commands run and the active
/// document's revision join the version then: a command that arrives with no input at the bar (the control channel,
/// action playback, a finishing job) runs the bar and refreshes the rows.
pub(crate) fn title_bar(app: &PhotocraftApp) -> u64 {
    let (gate, _) = crate::menus::menu_gate(app);
    let keys = (gate.modal, gate.recording_shortcut);
    let rows = craft::ui::menu::bar::is_open(app.ctx()).then(|| (app.commands_run, app.session.active().map(|st| st.revision)));
    chrome(
        app,
        (
            super::title_bar::title_text(app),
            crate::i18n::current().code(),
            app.services.native_menu.is_none(),
            keys,
            crate::menus::zoom_out_at_minimum(app),
            rows,
        ),
    )
}

/// The version of panel `id`'s body. The Navigator shows the active view and the adjustment preview its picture
/// shows, the Layers panel the layer the Move tool's
/// rollover outlines on the canvas, which effects lists and groups are open (view state off the document's revision,
/// the active document's `Tracked` revision, #15709), a pending crop's rows and the background colour they show, the Smart Filter row picked on its own and what it is asked to do in its next
/// pass (open a row for renaming, focus its Name filter, reveal a layer, follow the Move tool's pick), the Info panel the pointer's document pixel, the zoom and the Eyedropper's Sample
/// Size it samples at, the Crop tool's frame size, the Zoom tool's hint inputs and whether the Type tool has a text edit open, the Clone Source panel the pairing at the last hover point, the
/// Modifier Keys panel the latched keys, which their use releases, the Properties panel the colour its well's open
/// Color Picker previews and the answer that picker left, the Histogram the adjustment preview it counts and the
/// histograms its worker lands (`histogram_panel::update`, with no command). Brush
/// Settings and Brushes show the brush and its presets; Color, Swatches, Gradients and the Gradient Editor show the
/// colours, and so do Properties (a shape layer's fill and stroke swatches, a gradient fill's Foreground and
/// Background stops, the adjustment editors' swatches) and Character (the colour of new type is the foreground).
/// Character and Paragraph show the type defaults, and they and Properties the values at the caret or selection of the
/// type being edited, which Glyphs inserts at; Character, Properties and Glyphs list the font families
/// ([`families_key`](crate::type_tool::families_key)). Every other panel shows only what every version holds.
pub(crate) fn panel(app: &PhotocraftApp, id: &str) -> u64 {
    match id {
        "navigator" => version(app, (view(app), adjustment_preview(app))),
        "layers" => {
            let filter_pick = app.session.active().and_then(|st| app.smart_filter_picks.get(&st.doc.id).copied());
            let requests = (app.layers_rename, app.find_layers_focus, app.pending_reveal.as_ref().map(|(layer, _)| *layer), app.move_pick, filter_pick);
            // A pending crop's rows, and the background colour its Background row shows (#17661).
            let crop = crate::layer_row_ui::CropRows::of(app).map(|rows| (rows, app.session.tools.background.map(f32::to_bits)));
            // The platform can report a new monitor profile without running an editor command.
            let monitor =
                app.session.active().filter(|st| super::layers_tree::uses_thumbnail_display(&st.doc)).map(|_| app.session.color().monitor().content_hash());
            version(app, (app.canvas_hover_layer, app.session.active_tracked().map(|st| st.revision().count), requests, crop, monitor))
        }
        "info" => {
            let crop = crate::crop_ui::info_size(app).map(|size| size.map(f64::to_bits));
            let pointer = app.hover_doc.map(|at| at.map(f64::to_bits));
            let sample = (app.current_zoom().to_bits(), app.ui.tool_options.eyedropper.size.pixels());
            // The Zoom tool's hint reads the options bar's direction and a drag's end (#17963); the Type tool's
            // whether a text edit is open (#17908). Only the Type tool's hint shows the edit, so the key is
            // Type-tool scoped: a text edit opened by another tool (Vertical Type, a Type Mask session, the Move
            // tool's double-click, the paragraph dialog) leaves the Info body alone.
            let hints = (super::info::zoom_hint_inputs(app), app.ui.tool == Tool::Type && app.ui.text_edit.is_some());
            version(app, (pointer, sample, crop, app.ui.analysis.hide_color_samplers, hints))
        }
        "cloneSource" => version(app, app.ui.presets_ui.clone_cursor.map(|(document, at)| (document, at.map(f64::to_bits)))),
        "modifierKeys" => version(app, app.ui.shell.latched),
        "properties" => version(
            app,
            (crate::color_picker_ui::window_picker_state(app, PickWindow::Properties), colours(app), text_target(app), crate::type_tool::families_key()),
        ),
        "brushSettings" | "brushes" => version(app, brush(app)),
        "histogram" => version(app, (adjustment_preview(app), histograms(app))),
        "character" => version(app, (colours(app), type_defaults(app), text_target(app), crate::type_tool::families_key())),
        "paragraph" => version(app, (type_defaults(app), text_target(app))),
        "glyphs" => version(app, (text_target(app), crate::type_tool::families_key())),
        "color" | "swatches" | "gradients" | "gradientEditor" => version(app, colours(app)),
        _ => version(app, ()),
    }
}

/// The version of a panel in the dock whose body does not show: its title and icon, which every version holds.
pub(crate) fn hidden_panel(app: &PhotocraftApp) -> u64 {
    chrome(app, ())
}

/// Whether running command `id` leaves every settling region's version as it is: a view command (zoom, fit, print size,
/// rotate) changes only the canvas view, which every region that shows it holds in its version (the Navigator, the Info
/// panel and the options bar through [`view`] and [`bar_view`], the status bar in its own props), so it need not count as a command run
/// and run every panel body in the next frame (#15493). While an action is recorded it counts: the Actions panel lists
/// the step it records.
pub(crate) fn changes_only_the_view(app: &PhotocraftApp, id: &str) -> bool {
    crate::shortcut_dispatch::is_view_command(id) && app.session.recording.target.is_none()
}

/// What every slot that shows the document may show, joined with `extra`: the commands run (any of them may change
/// anything), the active document, its revision, its active layers and which part of them is targeted (the layer mask,
/// the vector mask, a filter mask, the selected path; the Layers, Channels, Paths and Properties panels and the canvas
/// set it without a command), the tool and the preferences (Preferences' Apply and OK and other writers change them
/// through the engine or `prefs.edit`, not as a counted command: units, the language, toolbar slots).
fn version(app: &PhotocraftApp, extra: impl Hash) -> u64 {
    chrome(app, (app.commands_run, app.session.active().map(|st| st.revision), extra))
}

/// What [`version`] holds less the commands run and the active document's revision, joined with `extra`: the version of
/// a region that shows nothing a command changes in the document (the title bar, the toolbar, a panel whose body does
/// not show), so it replays while commands edit the document, such as one per step of an opacity scrub.
fn chrome(app: &PhotocraftApp, extra: impl Hash) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    app.session.prefs.settings_rev().hash(&mut hasher);
    app.session.active_generation().hash(&mut hasher);
    app.session.active_layer_changes().hash(&mut hasher);
    (app.ui.mask_target, app.ui.vector_mask_target, app.ui.filter_mask_target, &app.ui.selected_path).hash(&mut hasher);
    app.ui.tool.hash(&mut hasher);
    extra.hash(&mut hasher);
    hasher.finish()
}

/// A hash of `value` through its serialized form, which holds every stored field: for app state whose type has no
/// `Hash` (floats, framework types).
fn serialized(value: &impl serde::Serialize) -> u64 {
    struct HashWriter<'a>(&'a mut std::collections::hash_map::DefaultHasher);
    impl std::io::Write for HashWriter<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.write(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // Writing to a hasher cannot fail, and the state it hashes serializes (it is saved).
    let _ = serde_json::to_writer(HashWriter(&mut hasher), value);
    hasher.finish()
}

/// The brush and its presets, for the options bar: their revisions move with every change of either.
fn brush(app: &PhotocraftApp) -> (u64, u64) {
    (app.session.tools.brush_rev, app.session.tools.presets_rev)
}

/// The Type tool's defaults for new type, for the panels that show them with no type target: an edit in one of them
/// with nothing targeted changes the defaults and runs no command.
fn type_defaults(app: &PhotocraftApp) -> impl Hash + '_ {
    let o = &app.ui.tool_options;
    (&o.type_font, &o.type_style, o.type_size.to_bits(), &o.type_aa, &o.type_align, &o.type_direction, &o.type_style_defaults)
}

/// The adjustment preview the Histogram counts while it shows: an adjustment layer's Properties drag (its proposed
/// values) or an Image › Adjustments dialog's preview. Both change on every move with no command until the release.
fn adjustment_preview(app: &PhotocraftApp) -> impl Hash + '_ {
    (app.live_adjust.as_ref(), crate::adjust_preview::shown_key(app))
}

/// The histograms the Histogram panel shows, by when each landed: a worker lands one with no command or revision.
fn histograms(app: &PhotocraftApp) -> [Option<u64>; 2] {
    [app.doc_hist.as_ref().map(|h| h.at.to_bits()), app.doc_hist_preview.as_ref().map(|h| h.at.to_bits())]
}

/// The caret and selection of the type being edited: the type members show the values there, and a click, a drag or an
/// arrow key on the canvas moves them without a command.
fn text_target(app: &PhotocraftApp) -> Option<(u64, Option<u64>, usize, usize)> {
    app.ui.text_edit.as_ref().map(|edit| (edit.layer, edit.document, edit.caret, edit.anchor))
}

/// The foreground and background colours, for the bars and panels that show them.
fn colours(app: &PhotocraftApp) -> [u32; 8] {
    let tools = &app.session.tools;
    let mut bits = [0; 8];
    for (bit, channel) in bits.iter_mut().zip(tools.foreground.iter().chain(&tools.background)) {
        *bit = channel.to_bits();
    }
    bits
}

/// The part of the active document's view the options bar shows: the Zoom tool's bar the zoom, the Rotate View tool's
/// the rotation, every other tool's none (the Hand tool's bar has no view field).
fn bar_view(app: &PhotocraftApp) -> Option<u64> {
    let view = crate::canvas::active_view(app)?;
    match app.ui.tool {
        Tool::Zoom => Some(view.zoom.to_bits()),
        Tool::RotateView => Some(view.rotation.to_bits()),
        _ => None,
    }
}

/// The active document's view as the canvas showed it: its zoom, centre and turn.
fn view(app: &PhotocraftApp) -> Option<[u64; 5]> {
    crate::canvas::active_view(app)
        .map(|view| [view.zoom.to_bits(), view.center.x.to_bits(), view.center.y.to_bits(), view.rotation.to_bits(), u64::from(view.flip_x)])
}

/// The document area's props: the app it reads, which [`canvas`] stands for.
#[derive(MemoProps)]
struct CanvasSlot<'a> {
    version: u64,
    #[memo_props(covered_by = "version", reason = "the canvas version holds everything the document area shows of the app")]
    app: &'a mut PhotocraftApp,
    #[memo_props(covered_by = "version", reason = "the document area's one drawing function, the same in every pass")]
    show: fn(&mut PhotocraftApp, &mut egui::Ui),
}

/// The document area's tabs and documents in `ui`, replaying while [`canvas`] holds. `show` draws them; the per-pass
/// work around them runs before, outside the view (`canvas::document_area`).
pub(crate) fn show_canvas(app: &mut PhotocraftApp, ui: &mut egui::Ui, show: fn(&mut PhotocraftApp, &mut egui::Ui)) {
    let version = canvas(app);
    let _ = MemoView::new("photocraft.canvas", CanvasSlot { version, app, show }, |slot: &mut CanvasSlot<'_>, ui: &mut egui::Ui| (slot.show)(slot.app, ui))
        .show(ui);
}

/// The dock's document group includes the status bar, but its memoized tabs and canvas do not.
pub(crate) fn canvas_dock(app: &PhotocraftApp) -> u64 {
    let status = (app.ui.panels.status_bar && !super::status_bar::uses_shell_slot(app)).then(|| status_bar(app));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (canvas(app), status).hash(&mut hasher);
    hasher.finish()
}

/// The version of the tabs and document canvas, which keys their view and contributes to the dock group's version.
/// It holds what the tabs and every shown canvas draw that can change while no input reaches the area and its run
/// asked for no pass: what every slot holds ([`version`]); each document's revision and unsaved mark (the tabs, the
/// arranged panes); each view as stored, with the view commands queued for its next pass and a zoom ease asked; the
/// document windows, the arrangement and its dividers; the View menu's options and the panels shown (the scroll bars
/// go with the screen mode); the tool options and the on-canvas state of the tools (a transform box, a crop frame and whether its crop is pending, a pen draft, the
/// type caret, a picked guide, the samplers, slices, frames and artboards), whose drags and keys change them without a
/// command; the canvas menu and where the Brush Preset picker is open; whether a dialog is open (it holds back the tools and the task bars); the Layers panel's hovered layer, which the Move tool outlines; the previews a dialog or a panel drag shows
/// on the canvas (an adjustment's live values or its held previous state, a filter's or Levels' preview, Color Range's mask, the blend mode
/// the Layers panel's list previews); the opening files
/// and their progress; the Batch input shown in place of the documents; the display the window is on; and the blocks a background redraw has landed
/// (`background_redraw::poll`). A run that waits for work of its own (a preview worker, a tile stream) asks for its
/// next pass through the framework, which runs the view then.
pub(crate) fn canvas(app: &PhotocraftApp) -> u64 {
    let ui = &app.ui;
    let documents: Vec<(u64, u64, bool)> = app.session.documents().iter().map(|st| (st.doc.id.0, st.revision, st.is_dirty())).collect();
    let views: Vec<_> = ui.views.iter().chain(ui.window_views.values()).map(view_key).collect();
    let windows = serialized(&(&ui.view, &ui.panels, &ui.windows, &ui.document_windows, &ui.split_at));
    let tools = serialized(&(
        &ui.brush_tool,
        &ui.cam_transform,
        &ui.transform,
        &ui.symmetry_transform,
        &ui.layer_picker,
        (&ui.clone_source, &ui.clone_offset, &ui.pattern_stamp_phase),
        (&ui.canvas_tool_menu, &ui.brush_picker),
        &ui.selected_guide,
        &ui.direct_selection,
        &ui.hidden_work_path,
        (&ui.analysis, ui.analysis.hide_color_samplers, &ui.slices, &ui.frame_tool, &ui.artboard_tool),
    ));
    let sessions =
        (crate::transform_tool::bar_key(app), crate::puppet_ui::bar_key(app), crate::perspective_ui::bar_key(app), crate::crop_ui::bar::bar_key(app));
    let crop = app.canvas_tools.crop.tool.frame().map(|frame| [frame.rect.x0, frame.rect.y0, frame.rect.x1, frame.rect.y1, frame.angle].map(f64::to_bits));
    let task_bars = (
        crate::transform_task_bar::eligible(app),
        crate::crop_task_bar::eligible(app),
        crate::crop_ui::pending(app),
        app.canvas_tools.crop.tool.straighten_armed(),
    );
    let editing = (text_target(app), ui.pen.as_ref().map(|p| p.draft.knots.len()), crate::canvas::tools::in_gesture(app), crop, task_bars);
    let previews = (
        crate::transform_tool::preview_ready(app),
        adjustment_preview(app),
        crate::adjustment_bottom_row::canvas_key(app),
        crate::canvas::filter_preview::canvas_key(app),
        crate::levels_clipping::canvas_key(app),
        crate::color_range_ui::canvas_key(app),
        crate::prefs_ui::overlay_preview_key(app),
        crate::filter_dialog::convert_profile_previewing(app),
        crate::blend_preview::canvas_key(app),
    );
    let opening: Vec<_> = crate::jobs_ui::open_tabs(app).into_iter().map(|(job, _, fraction)| (job, fraction.map(f32::to_bits))).collect();
    let display = crate::monitor_status::view_display(app, app.ctx());
    // The open Brush Preset picker lists the presets and shows the brush.
    let picker = ui.brush_picker.map(|_| brush(app));
    let gpu = app.gpu.as_ref().map(|gpu| gpu.canvas_budget());
    version(
        app,
        (
            documents,
            views,
            (windows, ui.tool_options.revision(), tools, picker, app.session.prefs().artboard_names_hidden),
            sessions,
            editing,
            previews,
            (app.hover_layer, app.dialog_open(), app.jobs.focus, opening, crate::jobs_ui::batch_preview_key(app), display, gpu, app.redraw_landed),
        ),
    )
}

/// A view as its canvas shows it next: the camera, the document size it last showed, how many view commands wait for
/// its next pass (only that pass drains them) and a zoom ease asked.
fn view_key(view: &crate::state::View) -> impl Hash + '_ {
    let bits = |[x, y]: [f32; 2]| [x.to_bits(), y.to_bits()];
    (
        [view.zoom.to_bits(), view.rotation.to_bits()],
        bits(view.center),
        view.doc_size,
        view.pending.len(),
        view.zoom_animating,
        view.zoom_anchor.map(|(doc, screen)| (doc.map(f64::to_bits), bits(screen))),
        view.zoom_from.map(|(zoom, center)| (zoom.to_bits(), bits(center))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The brush, the colours, the type defaults, the tool options, the type caret, the Move tool's rollover, an
    /// adjustment's live preview and the status message move the versions of the bars and panels that show them and of no other, so a drag that
    /// edits one leaves the rest replaying; a version that missed one would replay a stale bar or panel.
    #[test]
    fn what_a_region_shows_moves_only_its_version() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        let regions = |app: &PhotocraftApp| -> Vec<(&'static str, u64)> {
            let mut all: Vec<(&'static str, u64)> = [
                "layers",
                "history",
                "navigator",
                "info",
                "histogram",
                "properties",
                "character",
                "paragraph",
                "glyphs",
                "brushSettings",
                "brushes",
                "color",
                "swatches",
                "gradients",
                "gradientEditor",
            ]
            .into_iter()
            .map(|id| (id, panel(app, id)))
            .collect();
            all.extend([("optionsBar", options_bar(app)), ("titleBar", title_bar(app)), ("statusBar", status_bar(app))]);
            all
        };
        let moved = |app: &mut PhotocraftApp, change: &dyn Fn(&mut PhotocraftApp)| -> Vec<&'static str> {
            let before = regions(app);
            change(app);
            regions(app).into_iter().zip(before).filter(|((_, now), (_, was))| now != was).map(|((id, _), _)| id).collect()
        };
        assert_eq!(regions(&app), regions(&app), "the same state settles");
        let brush = moved(&mut app, &|app| {
            app.session.tools.brush.size += 1.0;
            app.session.tools.brush_changed();
        });
        assert_eq!(brush, ["brushSettings", "brushes", "optionsBar"], "the brush");
        assert_eq!(moved(&mut app, &|app| app.session.tools.presets_rev += 1), ["brushSettings", "brushes", "optionsBar"], "the brush presets");
        let colours = moved(&mut app, &|app| app.session.tools.background[2] = 0.5);
        assert_eq!(colours, ["properties", "character", "color", "swatches", "gradients", "gradientEditor", "optionsBar"], "the colours");
        assert_eq!(moved(&mut app, &|app| app.ui.tool_options.type_size += 1.0), ["character", "paragraph", "optionsBar"], "the type defaults");
        app.ui.tool = Tool::Crop;
        let ratio = moved(&mut app, &|app| app.ui.tool_options.crop.ratio = craft::draw::ui::crop::CROP_RATIOS[1]);
        assert_eq!(ratio, ["optionsBar"], "a crop ratio picked in the task bar");
        assert_eq!(moved(&mut app, &|app| crate::crop_ui::toggle_straighten(app)), ["optionsBar"], "Straighten pressed in the task bar");
        assert_eq!(moved(&mut app, &|app| app.ui.tool_options.fill_opacity = 50.0), ["optionsBar"], "a tool option a key sets");
        let sample = moved(&mut app, &|app| app.ui.tool_options.eyedropper.size = craft::color_ui::ui::SampleSize::Avg5);
        assert_eq!(sample, ["info", "optionsBar"], "the Sample Size the canvas menu picks");
        app.ui.tool = Tool::Type;
        let edit = |caret| crate::state::TextEdit { layer: 1, document: None, caret, anchor: 0, session: String::new(), created: false, mask: false };
        app.ui.text_edit = Some(edit(0));
        let caret = moved(&mut app, &|app| app.ui.text_edit = Some(edit(2)));
        assert_eq!(caret, ["properties", "character", "paragraph", "glyphs", "optionsBar"], "the caret moved in the type being edited");
        assert_eq!(moved(&mut app, &|app| app.canvas_hover_layer = Some(photocraft_doc::LayerId(1))), ["layers"], "the Move tool's rollover on the canvas");
        let preview = moved(&mut app, &|app| app.live_adjust = Some((photocraft_doc::LayerId(1), serde_json::json!({"brightness": 10}))));
        assert_eq!(preview, ["navigator", "histogram"], "an adjustment layer's live preview");
        let landed = moved(&mut app, &|app| {
            let key = crate::histogram_panel::HistKey { doc: photocraft_doc::DocId(1), revision: 0, source: 0, preview: 0, max_level: 0 };
            app.doc_hist = Some(crate::histogram_panel::PanelHist { key, at: 30.0, hist: Default::default() });
        });
        assert_eq!(landed, ["histogram"], "a histogram the worker landed");
        assert_eq!(moved(&mut app, &|app| app.ui.status = "Saved".into()), ["statusBar"], "a status message");
    }

    /// Opening or closing a layer's effects list or a group is view state off the document's revision, and a command
    /// the engine runs directly is no counted command: the Layers panel's version still moves, so it shows the new rows.
    #[test]
    fn a_disclosure_toggle_moves_the_layers_version() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.session.execute("file.new", serde_json::json!({"width": 100, "height": 100})).unwrap();
        let layer = app.session.execute("layer.new.layer", serde_json::json!({})).unwrap()["layer"].as_u64().unwrap();
        app.session.execute("layer.layerStyle.dropShadow", serde_json::json!({"layer": layer})).unwrap();
        let before = panel(&app, "layers");
        app.session.execute("layer.setEffectsExpanded", serde_json::json!({"layer": layer, "expanded": false})).unwrap();
        assert_ne!(panel(&app, "layers"), before, "closing the effects list moves the Layers version");
    }

    /// What every slot may show moves every version: the tool, a targeted layer mask or a selected path (panels and the
    /// canvas set them without a command).
    #[test]
    fn the_tool_and_the_target_move_every_version() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        let all = |app: &PhotocraftApp| (options_bar(app), panel(app, "layers"), title_bar(app));
        let every = |app: &mut PhotocraftApp, name: &str, change: &dyn Fn(&mut PhotocraftApp)| {
            let before = all(app);
            change(app);
            let after = all(app);
            assert!(after.0 != before.0 && after.1 != before.1 && after.2 != before.2, "{name} moves every version");
        };
        every(&mut app, "the tool", &|app| app.ui.tool = Tool::Brush);
        every(&mut app, "the layer mask targeted", &|app| app.ui.mask_target = true);
        every(&mut app, "a path selected", &|app| app.ui.selected_path = Some("work".into()));
        every(&mut app, "a preference written", &|app| {
            app.session.prefs.edit(|p| p.general.image_interpolation = photocraft_engine::prefs::Interpolation::Nearest)
        });
    }

    /// The UI language moves the title bar's version (its menu titles).
    /// A view command from a key or a menu changes only the view: it is no command run, so the panel bodies keep their
    /// versions (#15493). While an action is recorded it is one, because the Actions panel lists the step.
    #[test]
    fn a_view_command_is_no_command_run_unless_an_action_is_recorded() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        let ctx = egui::Context::default();
        let before = (app.commands_run, panel(&app, "layers"), panel(&app, "history"));
        let fired = crate::blend_keys::test_fired(craft::ui::canvas::ViewCommands::ZoomIn.into());
        crate::shortcut_dispatch::run_fired(&mut app, &ctx, &[fired]);
        let _ = crate::menus::invoke(&mut app, &ctx, "view.fitOnScreen", serde_json::json!({}));
        assert_eq!((app.commands_run, panel(&app, "layers"), panel(&app, "history")), before, "a zoom key and Fit on Screen run no panel");
        app.session.recording.target = Some((0, 0));
        let _ = crate::menus::invoke(&mut app, &ctx, "view.fitOnScreen", serde_json::json!({}));
        assert_eq!(app.commands_run, before.0 + 1, "recorded, Fit on Screen is a command run");
        let fired = crate::blend_keys::test_fired(craft::ui::canvas::ViewCommands::ZoomIn.into());
        crate::shortcut_dispatch::run_fired(&mut app, &ctx, &[fired]);
        assert_eq!(app.commands_run, before.0 + 2, "recorded, a zoom key is a command run");
    }

    #[test]
    fn the_language_moves_the_title_bar() {
        let app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        if crate::i18n::needs_catalogs() {
            let before = title_bar(&app);
            let fr = crate::i18n::Lang::from_code("fr").expect("registered language");
            let _lang = crate::i18n::language_scope(fr);
            assert_ne!(title_bar(&app), before, "a new UI language");
        }
    }

    /// A command a key fires is a command run, as one from a menu is: the opacity and blend keys and the Artboard,
    /// Slice and panel commands change what a slot shows without going through `menus::invoke`. The title bar and the
    /// toolbar show none of what a command changes in the document, so they keep their versions.
    #[test]
    fn a_fired_command_moves_every_version_that_shows_the_document() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        let before = (options_bar(&app), panel(&app, "layers"), title_bar(&app), toolbar(&app));
        let fired = crate::blend_keys::test_fired(craft::draw::ui::artboard::ArtboardCommand::AddNew.into());
        crate::shortcut_dispatch::run_fired(&mut app, &egui::Context::default(), &[fired]);
        assert!(app.ui.artboard_tool.adding, "Add New Artboard ran");
        let after = (options_bar(&app), panel(&app, "layers"), title_bar(&app), toolbar(&app));
        assert!(after.0 != before.0 && after.1 != before.1, "the options bar and the panels moved");
        assert_eq!((after.2, after.3), (before.2, before.3), "the title bar and the toolbar held");
    }
}
