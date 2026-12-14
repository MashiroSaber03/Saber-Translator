//! The main window's document area: the canvas panel with the tab strip and the documents, the Home screen, and the
//! panes of a Window › Arrange n-up or Tile arrangement.

use std::cell::RefCell;

use craft::behavior::PressPhase;
use craft::behavior::dock::Arrangement;
use craft::ui::bars::{Bar, BarKind};
use craft::ui::canvas::{PanePress, SplitAt, SplitViews};
use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Elide, Text};
use craft::ui::docking::Arranged;
use craft::ui::shell::CanvasPanel;
use craft::ui::style::StyleCx;
use craft::ui::tabs::{Tab, TabPartEvent};
use egui::Rect;

use super::document_display::CanvasHost;
use super::start_screen::start_screen;
use super::tabs::{self, document_index, main_canvas_document};
use super::textures::retain_gpu_documents;
use super::{PhotocraftApp, canvas_view};
use super::{sampling, tools};

/// The canvas panel with the tab strip and the document, or the Home screen; then drops layers dragged onto another
/// document (`layer_transfer`). The tabs and documents are a memoized view keyed by `region_versions::canvas`, and the
/// dock's column around the area replays with that version too: the app work every pass needs ([`each_pass`]) runs
/// outside both, before the window's body.
pub fn document_area(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    crate::panels::status_bar::document_area_status(app, ui);
    crate::transform_tool::poll_preview(app, ui.ctx());
    // Files the OS drops on the main window outside the tab strip: the Home screen has no other target (#16588).
    let dropped = super::window_drop::take(ui, ui.max_rect());
    if crate::jobs_ui::batch_preview(app, ui) {
        // The preview replaces the tabs: a floating window dropped meanwhile docks nowhere (#16415).
        app.dock_drop_rect = None;
        // It replaces the canvas too: a file dropped where the canvas was opens, not into the hidden document.
        app.drop_canvas_rect = None;
        app.ui.task_bar_shown = None;
    } else {
        crate::distort_ui::drop_foreign(app, ui.ctx());
        crate::layer_transfer::prepare(app, ui.ctx());
        if app.home_screen_up() {
            // The Home screen hides the tabs: a floating window dropped on it docks nowhere (#16415).
            app.dock_drop_rect = None;
            app.drop_canvas_rect = None;
            app.ui.task_bar_shown = None;
            start_screen(app, ui);
        } else {
            crate::panels::region_versions::show_canvas(app, ui, documents);
        }
        crate::layer_transfer::finish(app, ui.ctx());
        // The Shift+Alt+right-click HUD Color Picker (#6098), while its gesture is held.
        crate::color_hud::show(app, ui);
    }
    if let Some(files) = dropped {
        super::window_drop::open(app, ui.ctx(), files);
    }
}

/// The document area's work of every pass, which the window's body runs before the dock: the GPU canvas's documents
/// and their texture budget, a Content-Aware Scale step, the blocks background redraws landed, the tablet settings, and
/// what a tool switch or a layer switch leaves behind (a pending crop, a Properties eyedropper). A replayed view or dock
/// column runs none of its own code, so none of this lives in them. A Batch preview in place of the documents
/// ([`crate::jobs_ui::batch_preview`]) holds all of it back.
pub(crate) fn each_pass(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if crate::jobs_ui::batch_preview_key(app).is_some() {
        return;
    }
    retain_gpu_documents(app);
    publish_shown(app);
    crate::transform_tool::poll_preview(app, ctx);
    crate::cas_transform::tick(app, ctx);
    crate::background_redraw::poll_all(app);
    // Pen pressure/tilt for the tools' events (mouse = 1.0), unless Preferences › Tools › Use Tablet Pressure is off;
    // the pen's eraser end selects the Eraser.
    app.stylus.use_pressure = app.session.prefs().tools.use_tablet_pressure;
    let curve = app.session.prefs().tools.pressure_curve.clone();
    app.stylus.set_pressure_curve(&curve);
    crate::stylus::Stylus::sync_eraser_tool(app);
    // A Properties Levels/Curves eyedropper left behind by a tool or layer switch is dropped.
    crate::layer_picker::prune(app);
    // A crop left pending when another tool was picked is applied or dropped.
    crate::crop_ui::each_pass(app);
}

/// Where each pane of Window › Arrange's n-up or Tile arrangement is in `rect`, with the document it shows: pane `i` is
/// docked group `i` of `app.ui.document_windows`, showing that group's shown document, in the rect `SplitViews`
/// places it in with the dividers at `app.ui.split_at`. `None` with no arrangement or fewer than two docked groups:
/// the single canvas fills the area.
pub(super) fn arranged_panes(app: &PhotocraftApp, rect: Rect) -> Option<Vec<(usize, Rect)>> {
    let windows = &app.ui.document_windows;
    let layout = windows.arrangement?;
    let count = windows.docked.len();
    if count < 2 {
        return None;
    }
    let panes = app.ui.split_at.placed(layout, count, rect, crate::direction::is_rtl());
    Some(
        windows
            .docked
            .iter()
            .zip(panes)
            .filter_map(|(group, pane)| {
                let shown = group.shown.or_else(|| group.documents.first().copied())?;
                Some((document_index(app, shown)?, pane))
            })
            .collect(),
    )
}

/// The inactive document whose main canvas owns a context request in a tiled arrangement.
pub(super) fn inactive_tiled_document(app: &PhotocraftApp, canvas: egui::Id) -> Option<usize> {
    let windows = &app.ui.document_windows;
    let tiled = matches!(windows.arrangement, Some(Arrangement::Tile | Arrangement::TileAllVertically | Arrangement::TileAllHorizontally));
    if !tiled || windows.docked.len() < 2 {
        return None;
    }
    let active = app.session.active_index()?;
    windows
        .docked
        .iter()
        .filter_map(|group| group.shown.or_else(|| group.documents.first().copied()))
        .filter_map(|doc| document_index(app, doc))
        .find(|&idx| idx != active && CanvasHost::main(idx).canvas_id() == canvas)
}

/// The arranged canvases' display and drop areas, inside any title and status bars.
pub(crate) fn arranged_cells(app: &PhotocraftApp, rect: Rect) -> Option<Vec<(usize, Rect)>> {
    let mut panes = arranged_panes(app, rect)?;
    if app.ui.document_windows.arrangement == Some(Arrangement::Tile) {
        let heights = tile_bar_heights(app);
        for (_, pane) in &mut panes {
            *pane = TilePane::new(*pane, heights).canvas;
        }
    }
    Some(panes)
}

fn tile_bar_heights(app: &PhotocraftApp) -> (f32, f32) {
    StyleCx::with_root(app.ctx(), |cx| {
        let size = &cx.tokens.size.bar;
        let title = if app.session.prefs().workspace.large_tabs { size.title } else { size.tab };
        (title, size.status)
    })
}

/// Tile chrome takes its own rows so it is outside the tools and drop targets of the canvas.
struct TilePane {
    title: Rect,
    canvas: Rect,
    status: Rect,
}

impl TilePane {
    fn new(pane: Rect, (title, status): (f32, f32)) -> Self {
        // With an exceptionally short pane, preserve a canvas before adding either full-height bar.
        let top = pane.top() + if pane.height() > title { title } else { 0.0 };
        let bottom = pane.bottom() - if pane.bottom() - top > status { status } else { 0.0 };
        Self {
            title: Rect::from_x_y_ranges(pane.x_range(), pane.top()..=top),
            canvas: Rect::from_x_y_ranges(pane.x_range(), top..=bottom),
            status: Rect::from_x_y_ranges(pane.x_range(), bottom..=pane.bottom()),
        }
    }
}

/// Tell the GPU canvas which documents are on screen (the arranged panes or the main canvas's, plus the shown
/// document of every floating window): they split the display texture budget, and the textures of the others are
/// freed first. Only a change of that set (or a document's size) re-splits it, so switching between shown documents
/// or windows moves no texture.
pub(crate) fn publish_shown(app: &PhotocraftApp) {
    let Some(gpu) = &app.gpu else { return };
    let docs = app.session.documents();
    let mut shown: Vec<usize> = match arranged_panes(app, app.last_canvas_rect) {
        Some(cells) => cells.into_iter().map(|(d, _)| d).collect(),
        None => single_canvas_document(app).into_iter().collect(),
    };
    if !super::document_windows::full_screen_shows_active(app) {
        shown.extend(app.ui.document_windows.floating.iter().filter_map(|(group, _)| group.shown).filter_map(|id| document_index(app, id)));
    }
    let mut shown: Vec<(u64, u64)> = shown.into_iter().filter_map(|d| docs.get(d)).map(|st| (st.doc.id.0, gpu.canvas_bytes(&st.doc))).collect();
    shown.sort_unstable();
    shown.dedup();
    gpu.show_documents(&shown);
}

/// What the document area does after Window › Arrange changed the document windows (top-w15 calls it after
/// `arrange`). A new n-up or Tile arrangement starts from even panes; every document keeps its zoom and view centre,
/// as the reference application's layouts do (#16885), so it shows centred in its new pane. Tile is a pane per open
/// document, floating windows docked first (the framework's `arrange` consolidates before it splits). The other window
/// commands and the Match commands leave the panes and views alone.
pub(crate) fn apply_arranged(app: &mut PhotocraftApp, arranged: Arranged) {
    if arranged == Arranged::Windows && app.ui.document_windows.arrangement.is_some() {
        app.ui.split_at = SplitAt::default();
    }
}

/// The height of the band at the top of the document area that takes a floating window's drop where no tab strip
/// shows: a tab's height.
const DOCK_BAND: f32 = 32.0;

fn documents(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    // The web build's drop path reads where the canvas is (`file_open::target_at`); set again when one shows.
    app.drop_canvas_rect = None;
    // A run that shows no canvas of the active document shows no crop task bar (`crop_task_bar::show` reports one).
    app.ui.task_bar_shown = None;
    // A floating window's title bar docks on the tab strip (`tabs::strip` sets its rect); where no strip shows, on a
    // band of a tab's height at the top of the area, where the strip would be.
    let area = ui.max_rect();
    app.dock_drop_rect = Some(Rect::from_min_size(area.min, egui::vec2(area.width(), DOCK_BAND.min(area.height()))));
    // Files opening in the background (#210) have tabs before they have documents.
    let opening = !app.jobs.opens.is_empty();
    let has_tabs = opening || app.ui.document_windows.docked.iter().any(|group| !group.documents.is_empty());
    // The tabs region and the document run one after the other inside `show`, each with the app to itself.
    let out = {
        let shared = RefCell::new(&mut *app);
        let mut panel = CanvasPanel::new().opening(opening);
        if has_tabs && !shared.borrow().hosted() {
            panel = panel.tabs(|ui, cx| tabs::strip(&mut shared.borrow_mut(), ui, cx));
        }
        panel.show(ui, |ui, cx| document(&mut shared.borrow_mut(), ui, cx.rect))
    };
    // Auto Show the Home Screen off: double-clicking the empty workspace shows File › Open, as in Photoshop (#5367).
    if out.empty_double && app.session.documents().is_empty() && app.jobs.opens.is_empty() {
        let _ = app.open_dialog_file();
    }
}

/// The document the single canvas of the main window shows: the active document while the full-screen modes show it
/// in place of the floating windows (#16846), else the active docked document or the first docked one.
pub(super) fn single_canvas_document(app: &PhotocraftApp) -> Option<usize> {
    if super::document_windows::full_screen_shows_active(app) {
        return app.session.active_index();
    }
    main_canvas_document(app)
}

/// The document pane: an opening file's progress, the arranged panes, or the single canvas. With no docked document
/// it shows nothing over the surround: a floating document belongs to its own window, and drawing it here too would
/// show the same page twice. The full-screen modes are the exception: with every document floating they show the
/// active one here, without its window ([`single_canvas_document`]).
fn document(app: &mut PhotocraftApp, ui: &mut egui::Ui, rect: Rect) {
    if !ui.is_sizing_pass() {
        crate::view_cmds::document_area_laid_out(app, rect);
    }
    // A tab click switches documents before any canvas is drawn this pass.
    publish_shown(app);
    let n = app.session.documents().len();
    if let Some(job) = app.jobs.focus.or_else(|| (n == 0).then(|| app.jobs.opens.last().map(|o| o.job)).flatten()) {
        crate::jobs_ui::open_card(app, ui, job);
        return;
    }
    let Some(active) = app.session.active_index() else { return };
    let Some(idx) = single_canvas_document(app) else { return };
    // The panel's document area (`CanvasPanelOutput::document`).
    app.last_canvas_rect = rect;
    app.last_canvas_layer = ui.layer_id();
    app.drop_canvas_rect = Some(rect);
    if arranged(app, ui, rect, active) {
        return;
    }
    let view = app.ui.views[idx].clone();
    let primary = app.session.active_index() == Some(idx);
    // While the active document floats, a press on the main canvas activates the document it shows: the canvas
    // output reports the press, the app activates (as `SplitViews` reports `activated`).
    let host = CanvasHost::main(idx);
    let scoped = idx != active && ((view.zoom >= 1.0 && sampling::plain_eyedropper(app, ui.ctx())) || tools::inactive_eyedropper_owns(app, host));
    let (shown, output) = if scoped {
        let doc = app.session.documents()[idx].doc.id;
        sampling::in_inactive_document(app, doc, f64::from(view.zoom), |app| canvas_view(app, ui, host, rect, view, primary))
    } else {
        canvas_view(app, ui, host, rect, view, primary)
    };
    // `canvas_view` stores only the primary canvas's view: an inactive document's sampling drag keeps its scroll, as
    // the arranged panes keep theirs.
    if scoped {
        app.ui.views[idx] = shown;
    }
    if idx != active && matches!(output.press.phase, PressPhase::Down { .. }) && !(scoped && sampling::inactive_image_press(app, idx, &output)) {
        app.session.set_active(idx);
    }
}

/// Window › Arrange's n-up or Tile arrangement: a canvas per pane in `SplitViews`. The active document is the active pane;
/// a press on another pane activates its document, and a divider drag moves the panes. Returns false when no
/// arrangement shows.
fn arranged(app: &mut PhotocraftApp, ui: &mut egui::Ui, rect: Rect, active: usize) -> bool {
    let Some(layout) = app.ui.document_windows.arrangement else { return false };
    // The active document shows in its group's pane, whichever tab chose it.
    let active_id = app.session.documents()[active].doc.id;
    for group in &mut app.ui.document_windows.docked {
        if group.documents.contains(&active_id) {
            group.shown = Some(active_id);
        }
    }
    let Some(panes) = arranged_panes(app, rect) else { return false };
    let heights = (layout == Arrangement::Tile).then(|| tile_bar_heights(app));
    let count = app.ui.document_windows.docked.len();
    let active_pane = app.ui.document_windows.docked.iter().position(|group| group.shown == Some(active_id)).unwrap_or(0);
    let shown: Vec<Option<usize>> = app.ui.document_windows.docked.iter().map(|group| group.shown.and_then(|id| document_index(app, id))).collect();
    // The panes are laid out from the dividers as this pass starts; an edit of them lands after the pass.
    let mut at = app.ui.split_at.clone();
    // Keep the canvas hit targets in place before the next press. Only an accepted image press
    // suppresses activation, so keyboard activation and the title controls keep their route.
    let eyedropper = app.ui.tool == crate::state::Tool::Eyedropper && !app.dialog_open();
    let plain_eyedropper = sampling::plain_eyedropper(app, ui.ctx());
    let pane_press = if eyedropper { PanePress::Interact } else { PanePress::Select };
    let mut sampled = None;
    let out = SplitViews::new(tl!("Documents"), layout, Bind::bound(&mut at)).count(count).active(active_pane).pane_press(pane_press).show(ui, |ui, _| {
        for &(d, pane) in &panes {
            let view = app.ui.views[d].clone();
            let tile = heights.map(|heights| TilePane::new(pane, heights));
            let canvas = tile.as_ref().map_or(pane, |tile| tile.canvas);
            let host = CanvasHost::main(d);
            let scoped = d != active && ((plain_eyedropper && view.zoom >= 1.0) || tools::inactive_eyedropper_owns(app, host));
            let (v, output) = if scoped {
                let doc = app.session.documents()[d].doc.id;
                sampling::in_inactive_document(app, doc, f64::from(view.zoom), |app| canvas_view(app, ui, host, canvas, view, false))
            } else {
                canvas_view(app, ui, host, canvas, view, d == active)
            };
            if scoped && sampling::inactive_image_press(app, d, &output) {
                sampled = Some(d);
            }
            if let Some(tile) = &tile
                && tile.status.height() > 0.0
            {
                let id = app.session.documents()[d].doc.id;
                let zoom = format!("{}%", super::fmt_zoom(v.zoom * 100.0));
                Bar::new("", BarKind::Status).id_salt(("tile-status", id)).show_at(ui, tile.status, |ui, _| {
                    Text::new(zoom.clone()).elide(Elide::End).show(ui);
                });
            }
            if d != active {
                app.ui.views[d] = v;
            }
        }
    });
    app.ui.split_at = at;
    let mut selected = out.output.activated.and_then(|pane| shown.get(pane).copied().flatten()).filter(|d| Some(*d) != sampled);
    let mut closing = Vec::new();
    if let Some(heights) = heights {
        // SplitViews places a hit surface above each inactive canvas to handle its first press.
        // Title controls are siblings above those surfaces so Close works even on an inactive tile.
        for &(d, pane) in &panes {
            let title = TilePane::new(pane, heights).title;
            if title.height() <= 0.0 {
                continue;
            }
            let doc = &app.session.documents()[d];
            let label = tabs::tab_title_at(app, d, app.ui.views[d].zoom * 100.0);
            let mut tab = Tab::new(label).id_salt(("tile-title", doc.doc.id)).selected(d == active);
            if app.session.prefs().workspace.large_tabs {
                tab = tab.large();
            }
            if doc.is_dirty() {
                tab = tab.modified();
            }
            let out = tab.show_at(ui, title);
            if matches!(out.event, Some(TabPartEvent::Close)) {
                closing.push(doc.doc.id);
            } else if out.response.clicked() {
                selected = Some(d);
            }
        }
    }
    if let Some(d) = selected {
        // The tiles drew before the press activated another one: run the pass again, so this frame already shows the
        // contextual task bar on the new active tile and not on the tile that was active.
        if d != active {
            ui.ctx().request_discard("a pressed tile became the active document");
        }
        app.session.set_active(d);
    }
    // A clean document can leave the session immediately, so close only after the pane indices were used.
    for id in closing {
        tabs::close_tab(app, ui.ctx(), id);
    }
    true
}

#[cfg(test)]
#[path = "arrange_keeps_zoom_tests.rs"]
mod arrange_keeps_zoom_tests;

#[cfg(test)]
#[path = "status_bar_in_document_area_tests.rs"]
mod status_bar_in_document_area_tests;

#[cfg(test)]
#[path = "eyedropper_inactive_right_click_tests.rs"]
mod eyedropper_inactive_right_click_tests;

#[cfg(test)]
#[path = "eyedropper_inactive_document_tests.rs"]
mod eyedropper_inactive_document_tests;
