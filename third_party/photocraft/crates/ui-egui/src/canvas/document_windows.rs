//! The document windows of Window › New Window for Document and Float in Window: one framework
//! `DocumentWindow` for each floating group of `app.ui.document_windows`, with the document's canvas
//! as its body.

use craft::behavior::canvas::zoom::wrapped_canvas;
use craft::behavior::kurbo::Size;
use craft::host::target::WindowState;
use craft::ui::canvas::ToolHost;
use craft::ui::contract::{Show as _, ShowContainer as _, SizeLimits};
use craft::ui::runtime::windows::{WindowAction, WindowHost};
use craft::ui::shell::{DocumentWindow, ScreenMode, Title, TitleBar, Wrapped};
use craft::ui::tabs::{DocumentTab, DocumentTabs};
use craft::window::policy::Frame;
use egui::{Rect, Vec2, vec2};
use photocraft_doc::DocId;

use super::canvas_view;
use super::document_display::CanvasHost;
use super::tabs::DocTab;
use crate::PhotocraftApp;
use crate::state::View;

/// The smallest a document window gets: the Zoom Resizes Windows wrap never shrinks it below this.
const MIN_SIZE: Vec2 = vec2(240.0, 160.0);

/// A Standard-mode return keeps its document while the OS reopens the two floating windows.
#[derive(Clone, Copy)]
struct ScreenModeReturn {
    document: DocId,
    eligible: bool,
    opening_frame: Option<u64>,
    requested_frame: Option<u64>,
}

/// Each phase waits for one native host update, not a timer or an unbounded focus retry loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReturnFocus {
    Request,
    Wait,
    Release,
}

impl ScreenModeReturn {
    fn retarget(&mut self, document: DocId) {
        if self.document != document {
            self.document = document;
            self.opening_frame = None;
            self.requested_frame = None;
        }
    }

    fn focus_step(&mut self, frame: u64, ready: bool, target_exists: bool, target_focused: bool, other_focused: bool) -> ReturnFocus {
        let opened = *self.opening_frame.get_or_insert(frame);
        if let Some(requested) = self.requested_frame {
            // One completed root frame gives the host its opportunity to deliver the queued focus/attention request.
            // A denied request must release focus-follow as well (native Wayland can only ask for attention).
            if (ready && target_focused && !other_focused) || frame > requested { ReturnFocus::Release } else { ReturnFocus::Wait }
        } else if ready && target_exists {
            self.requested_frame = Some(frame);
            ReturnFocus::Request
        } else if frame > opened {
            // Both window bodies have had a host update to publish facts; missing facts cannot hold focus forever.
            ReturnFocus::Release
        } else {
            ReturnFocus::Wait
        }
    }
}

/// The native facts collected while both returning document windows draw.
#[derive(Default)]
struct ReturnWindowFacts {
    target_viewport: Option<egui::ViewportId>,
    target_focused: bool,
    other_focused: bool,
    windows_ready: bool,
    focused_document: Option<DocId>,
    ambiguous_focus: bool,
}

/// Finalize the bounded return after window bodies and minimized-document selection have run.
fn finish_screen_mode_return(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    returning: Option<ScreenModeReturn>,
    return_key: egui::Id,
    facts: ReturnWindowFacts,
) {
    let ReturnWindowFacts { target_viewport, target_focused, other_focused, windows_ready, focused_document, ambiguous_focus } = facts;
    if let Some(mut returning) = returning {
        let host = WindowHost::of(ctx);
        let still_floating = app.ui.document_windows.floating.iter().any(|(group, _)| group.documents.contains(&returning.document));
        let active = app.session.active().map(|state| state.doc.id);
        let mut release = !still_floating || !host.viewports_available() || active.is_none();
        let mut follow_focused = false;
        if !release {
            if let Some(active) = active.filter(|active| *active != returning.document) {
                // An explicit activation inside a window body also wins; collect the new target's facts next pass.
                returning.retarget(active);
                ctx.data_mut(|data| data.insert_temp(return_key, returning));
                ctx.request_repaint();
            } else {
                let frame = ctx.cumulative_frame_nr_for(egui::ViewportId::ROOT);
                match returning.focus_step(frame, windows_ready, target_viewport.is_some(), target_focused, other_focused) {
                    ReturnFocus::Release => {
                        release = true;
                        follow_focused = true;
                    }
                    ReturnFocus::Request => {
                        // Ask once, after both bodies, so a window opened later cannot steal the requested focus.
                        let queued = target_viewport.is_some_and(|viewport| host.act(viewport, WindowAction::Focus));
                        if queued {
                            ctx.data_mut(|data| data.insert_temp(return_key, returning));
                            ctx.request_repaint();
                        } else {
                            release = true;
                            follow_focused = true;
                        }
                    }
                    ReturnFocus::Wait => {
                        ctx.data_mut(|data| data.insert_temp(return_key, returning));
                        ctx.request_repaint();
                    }
                }
            }
        }
        if release {
            ctx.data_mut(|data| data.remove::<ScreenModeReturn>(return_key));
            // A denied focus request may leave another window focused without a new focus-gained edge.
            // Reconcile once on release, then future native focus gains use the ordinary path again.
            if follow_focused
                && !ambiguous_focus
                && let Some(doc) = focused_document.and_then(|document| crate::canvas::tabs::document_index(app, document))
                && app.session.active_index() != Some(doc)
            {
                app.session.set_active(doc);
                ctx.request_repaint();
            }
        }
    }
}

/// Whether a zoom edit in a window asks the window to wrap the image (Preferences › General › Zoom
/// Resizes Windows): the preference is on, the zoom differs from `seen`, the zoom the window last
/// drew (compared bitwise, so a NaN never asks again and again), and neither view is waiting for a
/// Fit or Fill Screen: those size the window to their own result whatever the preference says
/// ([`size_window_to`]), and where the window is unknown they size the image to the window.
pub(crate) fn wants_wrap(preference: bool, seen: f32, before: &View, after: &View) -> bool {
    preference && after.zoom.is_finite() && after.zoom.to_bits() != seen.to_bits() && !sizes_to_window(before) && !sizes_to_window(after)
}

/// Whether `view` is waiting for Fit or Fill Screen, which size the image to the window and not the
/// window to the image. This counts the first fit a new view is placed with (`ViewRequest::Place`) too: a new window
/// records its zoom on its first pass and is not wrapped, since Float in Window sized it (#16892).
pub(crate) fn sizes_to_window(view: &View) -> bool {
    view.asks(craft::ui::canvas::ViewCommands::FitOnScreen) || view.asks(craft::ui::canvas::ViewCommands::FillScreen)
}

/// Whether the window records `zoom` as the one it drew: the pass that drew the document once the
/// camera is the view's, or a pass whose Fit or Fill it consumed. That request is gone by the pass an
/// animated Fit or Fill lands, so recording it now keeps the window's size then (#18194).
pub(crate) fn records_zoom(settled: bool, start: &View, after: &View) -> bool {
    settled || sizes_to_window(start) || sizes_to_window(after)
}

/// Whether a pass of a floating window can wrap it: there are no OS windows (nothing to size), or the
/// OS has reported the window's geometry. A window the OS reopens, as every floating one is when Standard
/// Screen Mode returns from a full-screen mode, reports it only a pass or two later; until then its zoom
/// change stays pending, so the zoom set in full screen still fits the window (#18198).
pub(crate) fn reported(viewports_available: bool, has_geometry: bool) -> bool {
    !viewports_available || has_geometry
}

/// Whether a floating window's zoom moved while a full-screen mode hid it: `already`, or a hidden pass whose `zoom`
/// differs from `seen`, the zoom the window last drew. The zoom may come back to `seen` before Standard Screen Mode
/// returns (200 % and back to 100 %), so the window's last drawn zoom alone cannot tell (#18198).
pub(crate) fn zoomed_while_hidden(already: bool, seen: f32, zoom: f32) -> bool {
    already || zoom.to_bits() != seen.to_bits()
}

/// The zoom a floating window's wrap compares with: `seen`, unless `refit`, the active window coming back from a
/// full-screen mode in which its zoom moved. That window fits the zoom it has now whatever zoom it last drew, so the
/// baseline is NaN, which no zoom equals (#18198).
pub(crate) fn wrap_baseline(seen: f32, refit: bool) -> f32 {
    if refit { f32::NAN } else { seen }
}

/// Whether a floating window coming back from a full-screen mode fits its zoom: it is the active window (`focused`)
/// and `noted`, the document whose zoom moved in it while hidden, is the one it shows. A tab chosen in full screen
/// whose own zoom did not move keeps the window's size (#18198).
pub(crate) fn refits(focused: bool, noted: Option<DocId>, shown: DocId) -> bool {
    focused && noted == Some(shown)
}

/// Whether the floating window whose note is at `key` refits on this pass ([`refits`]); a note that does not refit
/// it goes.
fn take_refit(ctx: &egui::Context, key: egui::Id, focused: bool, shown: DocId) -> bool {
    let noted = ctx.data(|d| d.get_temp::<DocId>(key));
    let refit = refits(focused, noted, shown);
    if noted.is_some() && !refit {
        ctx.data_mut(|d| d.remove::<DocId>(key));
    }
    refit
}

/// The zoom a floating window last drew, with the document it drew it for.
fn zoom_key(window: u64) -> egui::Id {
    egui::Id::unique(("floating document zoom", window))
}

/// The document whose zoom moved in a floating window while a full-screen mode hid it ([`zoomed_while_hidden`]).
fn refit_key(window: u64) -> egui::Id {
    egui::Id::unique(("floating document zoomed in full screen", window))
}

/// Notes, while a full-screen mode hides the floating windows, each one whose zoom moved since it last drew
/// ([`zoomed_while_hidden`]): back in Standard Screen Mode the active one fits its zoom (#18198).
fn note_hidden_zooms(app: &PhotocraftApp, ctx: &egui::Context) {
    for (group, _) in &app.ui.document_windows.floating {
        let Some(document) = group.shown.or_else(|| group.documents.first().copied()) else { continue };
        let Some(doc) = crate::canvas::tabs::document_index(app, document) else { continue };
        let Some(zoom) = app.ui.window_views.get(&group.id).or_else(|| app.ui.views.get(doc)).map(|view| view.zoom) else { continue };
        let Some((seen_doc, seen)) = ctx.data(|d| d.get_temp::<(DocId, f32)>(zoom_key(group.id))) else { continue };
        let already = ctx.data(|d| d.get_temp::<DocId>(refit_key(group.id))) == Some(document);
        if seen_doc == document && zoomed_while_hidden(already, seen, zoom) {
            ctx.data_mut(|d| d.insert_temp(refit_key(group.id), document));
        }
    }
}

/// Whether the camera the canvas drew this pass is the zoom its view asks for: an animated zoom draws
/// the eases in between, and a floating window fits the zoom the canvas comes to rest at (#18194).
pub(crate) fn settled(drawn_zoom: f64, pixels_per_point: f32, view_zoom: f32) -> bool {
    let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 { pixels_per_point } else { 1.0 };
    let asked = f64::from(view_zoom);
    view_zoom.is_finite() && (drawn_zoom * f64::from(ppp) - asked).abs() <= asked.abs() * 1e-6
}

/// The zoom a floating window's wrap compares with: the zoom it last drew, when it drew `seen_doc`
/// then too, else the zoom it starts this pass with. A window whose shown document was removed
/// shows its group's next one, and that document's zoom is no change of this one's (#18194).
pub(crate) fn baseline(seen_doc: DocId, shown_doc: DocId, seen_zoom: f32, start_zoom: f32) -> f32 {
    if seen_doc == shown_doc { seen_zoom } else { start_zoom }
}

/// The Fit Screen or Fill Screen the user asked of `view` (a menu row, the options bar, an action step), if one waits and
/// nothing later undoes it. The canvas runs the queued requests in order, so the last one decides: Fit Screen then Fill
/// Screen is Fill Screen, and either followed by Actual Pixels is neither. A view a new window places fitted
/// (`ViewRequest::Place`) is not asked: that window is sized by Float in Window (#16892).
///
/// What the runtime fires at the canvas itself (a chord such as Ctrl+0, a menu-bar row) never enters this queue: the
/// canvas takes it inside its own pass and the app is told nothing then, so those do not size the window (#18195).
fn asked_fit_or_fill(view: &View) -> Option<craft::ui::canvas::ViewCommands> {
    use craft::ui::canvas::{ViewCommands, ViewRequest};
    view.pending.last().and_then(|request| match request {
        ViewRequest::Command(command @ (ViewCommands::FitOnScreen | ViewCommands::FillScreen)) => Some(*command),
        _ => None,
    })
}

/// The canvas size the floating window of this pass would have at the largest size its monitor's work area allows,
/// the frame around the canvas kept; `None` where the window or its monitor is unknown (no OS window, maximised,
/// minimised), which leaves Fit and Fill Screen sizing the image to the window.
fn free_canvas(ctx: &egui::Context, canvas: Rect) -> Option<Vec2> {
    let host = WindowHost::of(ctx);
    let viewport = ctx.viewport_id();
    let facts = host.facts(viewport).filter(|facts| facts.state == WindowState::Normal)?;
    let frame = facts.outer?.size() - facts.inner.size();
    let monitor = host.monitor_of(viewport)?;
    let biggest = at_scale(ctx, |z| craft::behavior::placement::capped(vec2(1.0e5, 1.0e5), &monitor, frame * z, MIN_SIZE * z));
    Some(canvas.size() + biggest - facts.inner.size())
}

/// `size_in_native_points` (given the interface scale, the context's zoom factor) in egui points. The window's own rects
/// and the canvas are in egui points, which the interface scale shrinks against the desktop's points, and the monitor's
/// work area, and what [`craft::behavior::placement::capped`] makes of it, is in the desktop's own points.
fn at_scale(ctx: &egui::Context, size_in_native_points: impl FnOnce(f32) -> Vec2) -> Vec2 {
    let zoom = ctx.zoom_factor();
    size_in_native_points(zoom) / zoom
}

/// The view a Fit Screen or Fill Screen (`command`) gives a floating window that may grow to `free`, the canvas size at
/// the largest the work area allows: `drawn` is the view the window's canvas showed this pass at `canvas`, `start` the
/// view it started the pass with. Fit Screen fits the image to the free area; Fill Screen covers it. The window then
/// wraps to this view ([`wrapped_canvas`]), so Fit Screen sizes it to the fitted image and Fill Screen to the free area.
fn fit_fill_view(
    command: craft::ui::canvas::ViewCommands,
    drawn: &craft::behavior::CanvasView,
    start: &View,
    canvas: Rect,
    free: Vec2,
    target: &craft::ui::canvas::ViewTarget,
    ppp: f32,
) -> craft::behavior::CanvasView {
    let mut view = *drawn;
    view.rect = Rect::from_min_size(drawn.rect.min, drawn.rect.size() + free - canvas.size());
    view.zoom = craft::behavior::CanvasView::points_per_unit(f64::from(start.zoom), ppp);
    view.center = craft::behavior::kurbo::Point::new(f64::from(start.center[0]), f64::from(start.center[1]));
    command.apply(&mut view, target, None, ppp, &craft::behavior::canvas::ZoomScheme::PHOTOSHOP);
    view
}

/// Sizes the floating window of this pass so its `canvas` becomes `wanted`, at most the work area of its monitor: its
/// top-left corner stays where it is while the new size fits, else the window moves up and left just enough to stay
/// inside the work area, as the reference application does (#18195). Returns false where the window or its monitor is
/// unknown, which leaves the window as it is.
fn size_window_to(ctx: &egui::Context, canvas: Rect, wanted: Vec2) -> bool {
    let host = WindowHost::of(ctx);
    let viewport = ctx.viewport_id();
    let Some(facts) = host.facts(viewport).filter(|facts| facts.state == WindowState::Normal) else { return false };
    let (Some(outer), Some(scale), Some(monitor)) = (facts.outer, facts.scale, host.monitor_of(viewport)) else { return false };
    let frame = outer.size() - facts.inner.size();
    let asked = facts.inner.size() - canvas.size() + wanted;
    let size = at_scale(ctx, |z| craft::behavior::placement::capped(asked * z, &monitor, frame * z, MIN_SIZE * z)) + frame;
    // The work area in the window's own (egui) points: the pixels over the monitor's scale and the interface scale.
    let per_point = scale * ctx.zoom_factor();
    let area = monitor.work_px.map_or_else(
        || {
            let native = monitor.points_at(scale);
            Rect::from_min_max(native.min / ctx.zoom_factor(), native.max / ctx.zoom_factor())
        },
        |([x, y], [w, h])| {
            let px = Rect::from_min_size(egui::pos2(x as f32, y as f32), vec2(w as f32, h as f32));
            Rect::from_min_max(px.min / per_point, px.max / per_point)
        },
    );
    let min = egui::pos2((area.max.x - size.x).min(outer.min.x).max(area.min.x), (area.max.y - size.y).min(outer.min.y).max(area.min.y));
    host.set_outer(viewport, Rect::from_min_size(min, size))
}

/// A Ctrl+Alt++ / Ctrl+Alt+- press: the zoom the window had drawn and the frame of the press. It
/// inverts Resize Windows to Fit until the pass that lands its zoom (#18196).
#[derive(Clone, Copy, Debug)]
pub(crate) struct InvertedZoom {
    pub(crate) from: f32,
    pub(crate) frame: u64,
}

impl InvertedZoom {
    /// Whether a pass at `frame` whose canvas rests at `zoom` ends the press: it landed a new zoom,
    /// or it comes after the frame the key was dispatched in and still shows the old zoom, as a key
    /// at the zoom limit leaves it. The pass of the press itself may not have run the key yet.
    pub(crate) fn ends(self, frame: u64, zoom: f32) -> bool {
        zoom.to_bits() != self.from.to_bits() || frame > self.frame.saturating_add(1)
    }
}

/// Whether this pass's Ctrl+Alt++ / Ctrl+Alt+- should invert Resize Windows to Fit for that zoom
/// (#18196). Only those zoom keys: Alt+wheel and Ctrl+Alt+wheel stay on the preference as-is.
pub(crate) fn invert_resize_for_ctrl_alt_zoom(input: &egui::InputState) -> bool {
    input.events.iter().any(|event| match event {
        egui::Event::Key { key, pressed: true, modifiers, .. } if modifiers.command && modifiers.alt => {
            matches!(*key, egui::Key::Equals | egui::Key::Plus | egui::Key::Minus)
        }
        _ => false,
    })
}

/// Closes the floating window `id`: its own view goes, and its documents return to the docked tabs.
fn close_window(app: &mut PhotocraftApp, id: u64) {
    app.ui.window_views.remove(&id);
    app.ui.document_windows.close_window(id);
}

/// Puts `app.ui.document_windows` in step with the open documents: a document no group holds joins the docked
/// group (the first one, or a new one), and a closed document leaves every group, the windows it empties going with
/// it. The framework keeps groups of document ids and has no add of its own, so a new document floats in a
/// throwaway window and closing that window docks it.
pub(crate) fn sync_documents(app: &mut PhotocraftApp, ids: &[DocId]) {
    let windows = &mut app.ui.document_windows;
    for group in windows.docked.iter_mut().chain(windows.floating.iter_mut().map(|(group, _)| group)) {
        group.documents.retain(|id| ids.contains(id));
        if group.shown.is_some_and(|shown| !group.documents.contains(&shown)) {
            group.shown = group.documents.first().copied();
        }
    }
    windows.docked.retain(|group| !group.documents.is_empty());
    let emptied: Vec<u64> = windows.floating.iter().filter(|(group, _)| group.documents.is_empty()).map(|(group, _)| group.id).collect();
    for id in emptied {
        close_window(app, id);
    }
    for id in ids {
        app.ui.document_windows.add_document(id);
    }
}

/// Whether the main window's document area shows the active document in place of the floating windows: in Full
/// Screen Mode With Menu Bar and Full Screen Mode while every open document floats (#16846). The windows are not
/// shown then, and they keep their places and sizes, so Standard Screen Mode floats them again where they were. A mix
/// of docked and floating documents keeps the windows.
pub(crate) fn full_screen_shows_active(app: &PhotocraftApp) -> bool {
    app.ui.view.screen_mode != ScreenMode::Standard
        && !app.ui.document_windows.floating.is_empty()
        && app.session.active().is_some()
        && super::tabs::docked_document_indices(app).is_empty()
}

/// With Open Documents as Tabs on, the documents in `new` that just opened join the window of `previous`, the
/// document that was active before them, as tabs, the active one in front: as a tab next to the active document,
/// wherever its window is (#19797). When `previous` is docked, or floats only in a New Window for Document, they stay
/// in the docked tabs where [`sync_documents`] put them. A new document a command already floated keeps its window.
pub(crate) fn join_active_window(app: &mut PhotocraftApp, previous: DocId, new: &[DocId]) {
    let windows = &app.ui.document_windows;
    if windows.docked.iter().any(|group| group.documents.contains(&previous)) {
        return;
    }
    let Some(at) = windows.floating.iter().position(|(group, _)| group.documents.contains(&previous) && !app.ui.window_views.contains_key(&group.id)) else {
        return;
    };
    let joining: Vec<DocId> = new.iter().copied().filter(|id| windows.docked.iter().any(|group| group.documents.contains(id))).collect();
    if joining.is_empty() {
        return;
    }
    let active = app.session.active().map(|st| st.doc.id);
    let windows = &mut app.ui.document_windows;
    for group in &mut windows.docked {
        group.documents.retain(|id| !joining.contains(id));
        if group.shown.is_some_and(|shown| joining.contains(&shown)) {
            group.shown = group.documents.first().copied();
        }
    }
    windows.docked.retain(|group| !group.documents.is_empty());
    let Some((group, _)) = windows.floating.get_mut(at) else { return };
    group.shown = active.filter(|id| joining.contains(id)).or_else(|| joining.last().copied());
    group.documents.extend(joining);
}

/// Records the last active document while its windows are hidden, and reads the pending Standard-mode return.
fn screen_mode_return(app: &PhotocraftApp, ctx: &egui::Context, hidden: bool) -> Option<ScreenModeReturn> {
    let return_key = egui::Id::unique("screen mode floating document return");
    if hidden {
        // The measurement covers two ordinary floating windows. Keep other layouts and minimized windows on
        // their existing focus path, and refresh the target when Ctrl+Tab changes it while full screen.
        let minimized = ctx.input(|i| i.raw.viewports.iter().any(|(id, info)| *id != egui::ViewportId::ROOT && info.minimized == Some(true)));
        // Once an unmeasured layout was observed, keep that choice while its OS windows are hidden.
        let eligible = app.session.documents().len() == 2
            && app.ui.document_windows.floating.len() == 2
            && !minimized
            && ctx.data(|data| data.get_temp::<ScreenModeReturn>(return_key).is_none_or(|pending| pending.eligible));
        let returning = app.session.active().map(|st| ScreenModeReturn { document: st.doc.id, eligible, opening_frame: None, requested_frame: None });
        ctx.data_mut(|data| match returning {
            Some(returning) => {
                data.insert_temp(return_key, returning);
            }
            None => {
                data.remove::<ScreenModeReturn>(return_key);
            }
        });
        return None;
    }
    ctx.data_mut(|data| {
        if app.ui.view.screen_mode == ScreenMode::Standard {
            let returning = data
                .get_temp::<ScreenModeReturn>(return_key)
                // A layout changed during reopening returns to its existing native focus path.
                .filter(|pending| pending.eligible && app.session.documents().len() == 2 && app.ui.document_windows.floating.len() == 2)
                .and_then(|mut pending| {
                    // Ctrl+Tab, menu and control activations own the next focus request just as a pointer choice does.
                    pending.retarget(app.session.active()?.doc.id);
                    Some(pending)
                });
            if returning.is_none() {
                data.remove::<ScreenModeReturn>(return_key);
            }
            returning
        } else {
            data.remove::<ScreenModeReturn>(return_key);
            None
        }
    })
}

/// The floating document windows, each in its own OS window (or on the fallback layer where there is
/// none). `ui` is the frame's root `Ui`: `DocumentWindow` is a container shown in a parent. None shows while the
/// document area shows the active document full screen ([`full_screen_shows_active`]).
pub fn extra_windows(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let hidden = full_screen_shows_active(app);
    let mut returning = screen_mode_return(app, ui.ctx(), hidden);
    if hidden {
        note_hidden_zooms(app, ui.ctx());
        return;
    }
    let return_key = egui::Id::unique("screen mode floating document return");
    let mut return_facts = ReturnWindowFacts { windows_ready: true, ..Default::default() };
    let windows: Vec<(u64, Rect)> = app.ui.document_windows.floating.iter().map(|(g, rect)| (g.id, *rect)).collect();
    let mut closed = Vec::new();
    let mut docked = Vec::new();
    let dock_target = app.dock_drop_rect;
    // Which document each window shows and which container shows it this pass, so the window of the active document
    // can be found afterwards, and whether a window asked for the keyboard as the app was opening it (#16891).
    let mut shown_by_window: Vec<(usize, egui::Id)> = Vec::with_capacity(windows.len());
    let mut the_app_took_the_keyboard = false;
    let mut minimized_active = None;
    let mut tab_rows = Vec::new();
    let main_focused = WindowHost::of(ui.ctx()).facts(egui::ViewportId::ROOT).is_some_and(|facts| facts.focused && facts.state != WindowState::Minimized);
    if main_focused {
        raise_in_stacking(ui.ctx(), None);
    }
    for (id, rect) in windows {
        // A window of tabs shows the active document when it holds it, whichever way it became active (#19797).
        if let Some(active) = app.session.active().map(|st| st.doc.id)
            && let Some((group, _)) = app.ui.document_windows.floating.iter_mut().find(|(g, _)| g.id == id)
            && group.documents.len() > 1
            && group.documents.contains(&active)
        {
            group.shown = Some(active);
        }
        let tab_row = window_tabs(app, id);
        let shown = app.ui.document_windows.floating.iter().find(|(g, _)| g.id == id).and_then(|(g, _)| g.shown.or_else(|| g.documents.first().copied()));
        let Some(doc) = shown.and_then(|d| crate::canvas::tabs::document_index(app, d)) else { continue };
        let document = app.session.documents()[doc].doc.id;
        let title = format!("{} — window {}", crate::canvas::tabs::titled_name(app, &app.session.documents()[doc]), id);
        // A New Window for Document keeps its own view beside the document's; any other floating window
        // draws the document's own view, which the Navigator, the status bar's zoom and the View commands
        // edit (#11276). Either is read here, inside the loop: a Scroll All Windows pan in a window drawn
        // earlier in it may have moved it since the list was taken.
        let own = app.ui.window_views.contains_key(&id);
        let Some(start) = (if own { app.ui.window_views.get(&id) } else { app.ui.views.get(doc) }).cloned() else { continue };
        // The zoom this window last drew, which a View › Zoom In, Zoom Out or 100 % changed while the
        // main window ran and the floating one had not drawn yet (#18194). Remembered with the
        // document it was drawn for: one the window begins to show starts a fresh baseline.
        let zoom_key = zoom_key(id);
        let seen = ui
            .ctx()
            .data(|d| d.get_temp::<(DocId, f32)>(zoom_key))
            .map_or(start.zoom, |(seen_doc, seen_zoom)| baseline(seen_doc, document, seen_zoom, start.zoom));
        let invert_key = egui::Id::unique(("floating document zoom inverts", id));
        let frame = ui.ctx().cumulative_frame_nr();
        let size = app.session.documents()[doc].doc.size;
        let doc_size = Size::new(f64::from(size.width), f64::from(size.height));
        let focused = app.session.active_index() == Some(doc);
        // Back from a full-screen mode in which this window's zoom moved, the active window fits its zoom and the
        // others keep their size (#18198). The note is the document's: a tab the window shows instead, unzoomed,
        // keeps the window's size.
        let refit_key = refit_key(id);
        let refit = take_refit(ui.ctx(), refit_key, focused, document);
        let bar_title = {
            let text = crate::canvas::tabs::tab_title_at(app, doc, start.zoom * 100.0);
            if app.session.documents()[doc].is_dirty() { Title::unsaved(text) } else { Title::new(text) }
        };
        let mut view = start.clone();
        let mut dock = false;
        let mut bar_rect = None;
        let mut clicked = false;
        let mut sampling_press = false;
        let mut sampling_viewport = egui::ViewportId::ROOT;
        let inner = DocumentWindow::new(title).first_placed(rect).overlay(|o| o.size_limits(SizeLimits::at_least(MIN_SIZE))).show(ui, |ui, cx| {
            clicked |= ui.rect_contains_pointer(ui.max_rect()) && ui.input(|i| i.pointer.any_pressed());
            // Ctrl+Alt++ / Ctrl+Alt+- invert Resize Windows to Fit for this zoom only; the preference stays (#18196).
            // The zoom eases in over a few passes, so the press is kept until the pass that lands it. The key is
            // read from this window's own input: a native window's keys never reach the main window's.
            let pressed = ui.input(invert_resize_for_ctrl_alt_zoom).then_some(InvertedZoom { from: seen, frame });
            let inverted = pressed.or_else(|| ui.ctx().data(|d| d.get_temp::<InvertedZoom>(invert_key)));
            let preference = app.session.prefs().general.zoom_resizes_windows ^ inverted.is_some();
            if let Some(pressed) = pressed {
                ui.ctx().data_mut(|d| d.insert_temp(invert_key, pressed));
            }
            if let Some(bar) = window_title_bar(ui, bar_title.clone()) {
                if bar.close {
                    cx.request_close();
                }
                dock |= dropped_on_main(ui, id, bar.rect, dock_target);
                bar_rect = Some(bar.rect);
            }
            // A window holding more than one document shows a tab row under its title bar (#19797).
            if let Some((tabs, selected)) = &tab_row {
                let large = app.session.prefs().workspace.large_tabs;
                let row = egui::Panel::top(egui::IdSalt::new(("floating document tabs", id)))
                    .resizable(false)
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| DocumentTabs::new(tl!("Documents"), tabs).selected(*selected).large(large).tear_off(true).show(ui))
                    .inner;
                tab_rows.push(row);
            }
            // The window's status bar along its bottom, before the canvas takes the rest; a zoom typed into it applies
            // to the view the canvas draws this pass.
            let host = CanvasHost { idx: doc, window: Some(id) };
            let shown = ToolHost::shown_space(ui.ctx(), host.canvas_id()).map(|space| space.view);
            let edited = egui::Panel::bottom(egui::IdSalt::new(("floating document status", id)))
                .resizable(false)
                .frame(egui::Frame::NONE)
                .show(ui, |ui| crate::panels::document_window_status(app, ui, doc, shown))
                .inner;
            if let Some(edited) = edited {
                // The window's own scale, which its canvas builds its view with: it may sit on another display.
                let ppp = ui.ctx().pixels_per_point();
                view.set_from(&edited, ppp);
            }
            // A second run of the body in one pass continues from the first run's view; the wrap rule
            // compares with the view the window started the pass with, so both runs file the same ask.
            let (mut after, canvas, sampled) = document_window_canvas(app, ui, id, doc, view.clone(), focused);
            sampling_press |= sampled;
            if sampled {
                sampling_viewport = ui.ctx().viewport_id();
            }
            // The view the window's canvas showed this pass, kept by the tool host that ran in it.
            // Fit Screen and Fill Screen in a floating window size the window to the result, with the preference on
            // or off: Fit Screen to the image fitted to the free area, Fill Screen to the free area (#18195).
            let sized = asked_fit_or_fill(&start).and_then(|command| {
                let free = free_canvas(ui.ctx(), canvas)?;
                let drawn = ToolHost::shown_space(ui.ctx(), host.canvas_id()).map(|space| space.view)?;
                let fitted = fit_fill_view(
                    command,
                    &drawn,
                    &start,
                    canvas,
                    free,
                    &super::view_target(app, doc, ui.ctx().pixels_per_point(), super::scroll_bar_thickness(app, ui)),
                    ui.ctx().pixels_per_point(),
                );
                // The window's size is the canvas's frame (rulers, scroll bars) around the image at the new zoom.
                let mut framed = fitted;
                framed.rect = drawn.rect;
                let wanted = wrapped_canvas(&framed, doc_size, canvas);
                Some((fitted, wanted))
            });
            if let Some((fitted, wanted)) = sized
                && size_window_to(ui.ctx(), canvas, wanted)
            {
                after.set_from(&fitted, ui.ctx().pixels_per_point());
                // The window now fits this zoom: no later pass wraps it again (#18194).
                ui.ctx().data_mut(|d| {
                    d.insert_temp(zoom_key, (document, after.zoom));
                    d.remove::<DocId>(refit_key);
                });
            } else if let Some(drawn) = ToolHost::shown_space(ui.ctx(), host.canvas_id()).map(|space| space.view) {
                // An animated zoom draws the eases between the old zoom and the asked one: the window fits the
                // camera the canvas comes to rest at, not the first eased frame.
                let settled = settled(drawn.zoom, ui.ctx().pixels_per_point(), after.zoom);
                if settled && wants_wrap(preference, wrap_baseline(seen, refit), &start, &after) {
                    DocumentWindow::wrap_in(cx, canvas, wrapped_canvas(&drawn, doc_size, canvas));
                }
                // Only the pass that drew the document records its zoom: one that drew nothing, as a window
                // yet to be shown does, keeps the change pending for the pass that draws it (#18194). So does
                // an ease still running: the wrap waits for the zoom it lands on, unless it eases a Fit or
                // Fill, whose consumed request no later pass can see.
                // A window the OS has not reported yet could not wrap: its change stays pending too (#18198).
                let os = WindowHost::of(ui.ctx());
                let has_geometry = os.facts(ui.ctx().viewport_id()).is_some_and(|facts| facts.outer.is_some() && facts.scale.is_some());
                let settled = settled && reported(os.viewports_available(), has_geometry);
                if records_zoom(settled, &start, &after) {
                    ui.ctx().data_mut(|d| {
                        d.insert_temp(zoom_key, (document, after.zoom));
                        d.remove::<DocId>(refit_key);
                    });
                }
                if settled && inverted.is_some_and(|inverted| inverted.ends(frame, after.zoom)) {
                    ui.ctx().data_mut(|d| d.remove::<InvertedZoom>(invert_key));
                }
            }
            view = after;
        });
        let output = inner.output;
        dock |= os_move_dropped(app, ui.ctx(), id, output.response.id, bar_rect, dock_target);
        if dock {
            // By identity: a tab-row close applied after the windows drew may shift the document's index.
            docked.push((id, app.session.documents()[doc].doc.id));
            continue;
        }
        follow_os_window(app, ui.ctx(), id, output.response.id);
        if follow_minimized(ui.ctx(), id, output.response.id) && app.session.active_index() == Some(doc) {
            // By identity: a later window's close in this pass may shift the document's index.
            minimized_active = Some((id, app.session.documents()[doc].doc.id));
        }
        if output.close_requested.is_some() {
            if own {
                // A New Window for Document is a second view: closing it leaves the document open.
                closed.push(id);
            } else {
                // Closing a floating document closes the document, as in the reference application, through the
                // guarded close the tab's × takes: a document with unsaved changes asks first, and the window stays
                // until it is answered (#16415). The window goes with the document.
                let doc_id = app.session.documents()[doc].doc.id;
                super::tabs::close_document(app, ui.ctx(), doc_id);
            }
        }
        // Whether the app has already seen this window standing without the keyboard: from then on its keyboard came
        // from the user, whoever opened the window (#16891).
        let picked_return = returning.is_some() && clicked;
        if picked_return {
            // A pointer choice ends restoration, even without native focus acknowledgement.
            // Sampling below still defers activation rather than changing the painting target.
            returning = None;
            ui.ctx().data_mut(|data| data.remove::<ScreenModeReturn>(return_key));
        }
        let brought_forward = the_user_brought_it_forward(ui.ctx(), id, output.response.id);
        if (output.focus_gained || picked_return) && returning.is_none() && app.session.active_index() != Some(doc) {
            if !brought_forward && !picked_return {
                // The keyboard went to a window the app opened itself: that is not a choice of document. The
                // document that was active when the command ran stays active, and its own window is the one to
                // bring in front of the run the command opened (#16891). No activation is due later either, so
                // the sampling case below does not apply to it.
                the_app_took_the_keyboard = true;
            } else if sampling_press {
                // Sampling keeps the session's active document. Its next non-sampling gesture or genuine keyboard
                // interaction promotes the sampled window in its own input pass, before commands can edit a document.
                ui.ctx().data_mut(|d| d.insert_temp(deferred_activation_key(), DeferredActivation { window: id, viewport: sampling_viewport }));
            } else {
                app.session.set_active(doc);
                ui.ctx().data_mut(|d| d.remove::<DeferredActivation>(deferred_activation_key()));
            }
        }
        if output.focused {
            return_facts.ambiguous_focus |= return_facts.focused_document.is_some_and(|focused| focused != document);
            return_facts.focused_document = Some(document);
        }
        if let Some(returning) = returning {
            let host = WindowHost::of(ui.ctx());
            let viewport = host.viewport_of(output.response.id);
            return_facts.windows_ready &= viewport.and_then(|viewport| host.facts(viewport)).is_some();
            if document == returning.document {
                return_facts.target_viewport = viewport;
                return_facts.target_focused = output.focused;
            } else {
                return_facts.other_focused |= output.focused;
            }
        }
        shown_by_window.push((doc, output.response.id));
        // A window that took the wanted size shows the whole image: centre it. One the work area capped
        // keeps the zoomed spot.
        if output.wrapped == Some(Wrapped::Fits) {
            view.center = [size.width as f32 / 2.0, size.height as f32 / 2.0];
        }
        if own {
            if let Some(v) = app.ui.window_views.get_mut(&id) {
                *v = view;
            }
        } else if let Some(v) = app.ui.views.get_mut(doc) {
            *v = view;
        }
    }
    // What was done on the windows' tab rows, once every window drew: a close there may shift document indices.
    for row in tab_rows {
        let _ = super::tabs::apply(app, ui.ctx(), row);
    }
    // Second views closed this pass go first, so none of them is picked as the minimised window's successor.
    for id in closed {
        close_window(app, id);
    }
    if let Some((window, doc)) = minimized_active
        && app.session.active().is_some_and(|active| active.doc.id == doc)
        && let Some(next) = frontmost_visible(app, ui.ctx(), window)
    {
        app.session.set_active(next);
    }
    finish_screen_mode_return(app, ui.ctx(), returning, return_key, return_facts);
    // A window the app opened took the keyboard as it opened: the document that was active when the command ran is
    // still the active one, so its own window is the one the system should hold the keyboard in (#16891). The
    // request goes after the loop, because the window the command opened last is the one that took the keyboard.
    if the_app_took_the_keyboard {
        let host = WindowHost::of(ui.ctx());
        let active = app.session.active_index();
        if let Some((_, container)) = shown_by_window.iter().find(|(doc, _)| Some(*doc) == active)
            && let Some(viewport) = host.viewport_of(*container)
        {
            host.act(viewport, WindowAction::Focus);
        }
    }
    // A window whose title bar was dropped on the main window's tabs goes back into them, its document in front.
    for (id, doc) in docked {
        close_window(app, id);
        if let Some(doc) = super::tabs::document_index(app, doc) {
            app.session.set_active(doc);
        }
        // The OS window closes in the next pass, the first that no longer shows it; nothing else may ask for one.
        ui.ctx().request_repaint();
    }
}

/// Whether the floating document window `window` (the container `container`) took the keyboard because the user
/// brought it forward. The app has to have seen the window standing without the keyboard once for that: a window
/// that arrives holding it, as every window of Float All in Windows does as it opens, was opened by the app, and
/// its keyboard is not a choice of document (#16891).
///
/// Once the app has seen a window without the keyboard it reads every later focus gain of that window as the user's,
/// because it cannot tell the user's click from a window system that hands the keyboard back to the window it opened
/// last - which is also what a refused focus request leaves behind, on Windows among a run of windows that is still
/// being created. That case belongs to the manual look at the window system; no test of ours can tell the two apart.
fn the_user_brought_it_forward(ctx: &egui::Context, window: u64, container: egui::Id) -> bool {
    let host = WindowHost::of(ctx);
    // A window the system has told the app nothing about is not yet known to be standing without the keyboard.
    let standing = host.viewport_of(container).and_then(|viewport| host.facts(viewport)).is_some_and(|facts| !facts.focused);
    let key = egui::Id::unique(("document window without the keyboard", window));
    let seen = ctx.data(|d| d.get_temp::<bool>(key)).unwrap_or(false) || standing;
    if seen {
        ctx.data_mut(|d| d.insert_temp(key, true));
    }
    seen
}

/// The tab row of floating window `id` and its selected tab: one tab per document when the window holds more than
/// one, `None` otherwise.
fn window_tabs(app: &PhotocraftApp, id: u64) -> Option<(Vec<DocumentTab<DocTab>>, DocTab)> {
    let (group, _) = app.ui.document_windows.floating.iter().find(|(g, _)| g.id == id)?;
    if group.documents.len() < 2 {
        return None;
    }
    let docs = app.session.documents();
    let tabs: Vec<DocumentTab<DocTab>> = group
        .documents
        .iter()
        .filter_map(|&d| {
            let i = super::tabs::document_index(app, d)?;
            let st = docs.get(i)?;
            let zoom = app.ui.views.get(i).map_or(100.0, |v| v.zoom * 100.0);
            Some(DocumentTab::new(DocTab::Doc(d), super::tabs::tab_title_at(app, i, zoom)).modified(st.is_dirty()))
        })
        .collect();
    let selected = DocTab::Doc(group.shown.or_else(|| group.documents.first().copied())?);
    Some((tabs, selected))
}

/// Whether an OS move of the floating window `window` (the container `container`) by its title bar (`bar`, in the
/// window's points) ended this pass with the pointer on the bar over `target`, the main window's tab strip in its
/// points. Where the platform answers the window's hit test (Windows, the app-drawn frame), the OS runs the move and
/// the app sees neither the press nor the release: the window moving from one pass to the next starts it, the
/// physical primary button going up (`Services::primary_down`) ends it, and the OS pointer (`Services::cursor_pos`)
/// says where (#16415).
fn os_move_dropped(app: &mut PhotocraftApp, ctx: &egui::Context, window: u64, container: egui::Id, bar: Option<Rect>, target: Option<Rect>) -> bool {
    let host = WindowHost::of(ctx);
    let Some(facts) = host.viewport_of(container).and_then(|viewport| host.facts(viewport)) else { return false };
    let (last_key, moving_key) = (egui::Id::unique(("floating document place", window)), egui::Id::unique(("floating document moving", window)));
    let previous = ctx.data(|d| d.get_temp::<Rect>(last_key));
    ctx.data_mut(|d| d.insert_temp(last_key, facts.inner));
    // A move keeps the size; a resize or a wrap to the zoom is no move.
    let moved = previous.is_some_and(|before| before.min != facts.inner.min && (before.size() - facts.inner.size()).length() < 0.5);
    let Some(primary_down) = app.services.primary_down.as_ref() else { return false };
    let down = primary_down();
    // The OS may run the whole move between two of the app's passes (Windows draws no frame of the app while it
    // moves a window), so a move first seen with the button up ends at once.
    let moving = ctx.data(|d| d.get_temp::<bool>(moving_key).unwrap_or(false)) || moved;
    if down || !moving {
        ctx.data_mut(|d| d.insert_temp(moving_key, moving));
        // Nothing wakes the app when the OS move ends: look again soon while it lasts.
        if moving {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
        return false;
    }
    ctx.data_mut(|d| d.remove_temp::<bool>(moving_key));
    let (Some(bar), Some(target), Some(main)) = (bar, target, host.facts(egui::ViewportId::ROOT)) else { return false };
    let Some(pointer) = app.services.cursor_pos.as_mut().and_then(|cursor| cursor(ctx)) else { return false };
    // The pointer is in the main window's points; the release on the bar is where the move held the window.
    let on_bar = bar.translate(facts.inner.min.to_vec2()).expand(2.0).contains(main.inner.min + pointer.to_vec2());
    on_bar && target.contains(pointer)
}

/// Whether this pass ends a move of the floating window `window` by its title bar (`bar`, in the window's points) with
/// the pointer over `target`, the main window's tab strip in its points (`PhotocraftApp::dock_drop_rect`): the press on
/// the bar notes where the window was, and the release, which the runtime adds once the OS move ends, docks when the
/// window moved and the pointer is over the strip (#16415). A click on the bar, which moves nothing, docks nothing.
fn dropped_on_main(ui: &egui::Ui, window: u64, bar: Rect, target: Option<Rect>) -> bool {
    let ctx = ui.ctx();
    let host = WindowHost::of(ctx);
    let Some(facts) = host.facts(ctx.viewport_id()) else { return false };
    let key = egui::Id::unique(("floating document press", window));
    let (pressed, released, pos) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_released(), i.pointer.interact_pos()));
    if pressed && pos.is_some_and(|p| bar.contains(p)) {
        ctx.data_mut(|d| d.insert_temp(key, facts.inner.min));
        return false;
    }
    if !released {
        return false;
    }
    let Some(start) = ctx.data_mut(|d| d.remove_temp::<egui::Pos2>(key)) else { return false };
    let (Some(target), Some(main), Some(pos)) = (target, host.facts(egui::ViewportId::ROOT), pos) else { return false };
    if start == facts.inner.min {
        return false;
    }
    target.translate(main.inner.min.to_vec2()).contains(facts.inner.min + pos.to_vec2())
}

/// Keeps the rect the floating window `window` is placed at (`DocumentWindow::first_placed`, the container `container`)
/// where its OS window is. The placed rect is the caller's: the framework puts the window back there on every pass, so
/// without this a move by the title bar or by the OS snapped back at the next pass (#16415). A minimized or maximized
/// window keeps the normal rect.
fn follow_os_window(app: &mut PhotocraftApp, ctx: &egui::Context, window: u64, container: egui::Id) {
    let host = WindowHost::of(ctx);
    let Some(facts) = host.viewport_of(container).and_then(|viewport| host.facts(viewport)) else { return };
    if facts.state != WindowState::Normal {
        return;
    }
    // The outer origin with the inner size, as the framework places the window: it takes the rect's size as the inner
    // size, so the outer size of a decorated window (the system's title bar) would grow it by its frame every pass.
    let placed = Rect::from_min_size(facts.outer.unwrap_or(facts.inner).min, facts.inner.size());
    if !placed.is_finite() || placed.width() <= 0.0 || placed.height() <= 0.0 {
        return;
    }
    if let Some((_, rect)) = app.ui.document_windows.floating.iter_mut().find(|(group, _)| group.id == window)
        && *rect != placed
    {
        *rect = placed;
    }
}

/// The floating windows from the one focused longest ago to the one focused last, the main window as `None`: the
/// stacking order a minimized window's successor is taken from (#19794).
fn stacking_key() -> egui::Id {
    egui::Id::unique("floating document stacking")
}

/// Puts `window` (`None` for the main window) at the front of the stacking order.
fn raise_in_stacking(ctx: &egui::Context, window: Option<u64>) {
    ctx.data_mut(|d| {
        let stacking = d.get_temp_mut_or_default::<Vec<Option<u64>>>(stacking_key());
        stacking.retain(|stacked| *stacked != window);
        stacking.push(window);
    });
}

/// Whether the floating window `window` (the container `container`) is minimized now and was not in the last pass. A
/// focused window that is not minimized comes to the front of the stacking order.
fn follow_minimized(ctx: &egui::Context, window: u64, container: egui::Id) -> bool {
    let host = WindowHost::of(ctx);
    let Some(facts) = host.viewport_of(container).and_then(|viewport| host.facts(viewport)) else { return false };
    let minimized = facts.state == WindowState::Minimized;
    if facts.focused && !minimized {
        raise_in_stacking(ctx, Some(window));
    }
    let key = egui::Id::unique(("floating document minimized", window));
    let was = ctx.data_mut(|d| {
        let was = d.get_temp::<bool>(key).unwrap_or(false);
        d.insert_temp(key, minimized);
        was
    });
    minimized && !was
}

/// The document of the frontmost visible window other than the floating window `minimized`, in the stacking order
/// (floating windows never focused behind those that were, the main window last): a floating window that is not
/// minimized shows its document, and the main window, while not minimized, its docked document. `None` when no other
/// document is visible.
fn frontmost_visible(app: &PhotocraftApp, ctx: &egui::Context, minimized: u64) -> Option<usize> {
    let floating: Vec<u64> = app.ui.document_windows.floating.iter().map(|(group, _)| group.id).collect();
    let stacking = ctx.data_mut(|d| {
        let stacking = d.get_temp_mut_or_default::<Vec<Option<u64>>>(stacking_key());
        stacking.retain(|stacked| stacked.is_none_or(|window| floating.contains(&window)));
        stacking.clone()
    });
    let never_focused = floating.iter().rev().filter(|window| !stacking.contains(&Some(**window))).map(|window| Some(*window));
    let main_unstacked = (!stacking.contains(&None)).then_some(None);
    stacking.iter().rev().copied().chain(never_focused).chain(main_unstacked).find_map(|window| match window {
        Some(window) if window == minimized => None,
        Some(window) => {
            let hidden = ctx.data(|d| d.get_temp::<bool>(egui::Id::unique(("floating document minimized", window)))).unwrap_or(false);
            let (group, _) = app.ui.document_windows.floating.iter().find(|(group, _)| group.id == window)?;
            let shown = group.shown.or_else(|| group.documents.first().copied())?;
            if hidden { None } else { super::tabs::document_index(app, shown) }
        }
        None => {
            let main_minimized = WindowHost::of(ctx).facts(egui::ViewportId::ROOT).is_some_and(|facts| facts.state == WindowState::Minimized);
            if main_minimized { None } else { super::tabs::main_canvas_document(app).filter(|&doc| app.session.active_index() != Some(doc)) }
        }
    })
}

/// The title bar of a floating document window with the app-drawn frame (`Frame::Integrated`, the default on Windows
/// and Linux): the app mark, document title, move band and caption buttons. `DocumentWindow` leaves that bar to its
/// body there (#16415); without it the window could not be moved, minimized, maximized or closed. With the system's
/// frame the OS draws the bar, and where OS windows are unavailable the fallback layer has its own title row, so
/// nothing is drawn then. Returns the bar's rect and whether its Close was clicked, or `None` with no bar.
fn window_title_bar(ui: &mut egui::Ui, title: Title) -> Option<ShownBar> {
    let host = WindowHost::of(ui.ctx());
    if !host.viewports_available() || matches!(host.frame(), Frame::Native) {
        return None;
    }
    let out = TitleBar::new().show_titled(
        ui,
        title,
        |ui, _| {
            crate::panels::brand::mark().show(ui);
        },
        |_, _| {},
    );
    Some(ShownBar { rect: out.response.rect, close: out.close_requested })
}

#[cfg(test)]
#[path = "floating_title_bar_icon_tests.rs"]
mod floating_title_bar_icon_tests;

/// A floating document window's title bar as this pass showed it.
struct ShownBar {
    /// Its rect, in the window's points.
    rect: Rect,
    /// Its Close was clicked.
    close: bool,
}

/// The floating window and actual viewport whose Eyedropper sample deferred session activation.
#[derive(Clone, Copy)]
struct DeferredActivation {
    window: u64,
    viewport: egui::ViewportId,
}

/// Only the window that last gained OS focus through sampling has a deferred activation.
fn deferred_activation_key() -> egui::Id {
    egui::Id::unique("floating document window activation deferred")
}

fn primary_press_in_canvas(ui: &egui::Ui, rect: Rect) -> bool {
    let ctx = ui.ctx();
    let layer = ui.layer_id();
    let rect = ctx.layer_transform_to_global(layer).map_or(rect, |transform| transform * rect);
    craft::ui::runtime::pointer::press_state(ctx).press.is_some_and(|press| {
        press.button == craft::behavior::PointerButton::Primary && rect.contains(press.origin) && ctx.layer_id_at(press.origin).is_none_or(|top| top == layer)
    })
}

/// The canvas of the document window `window` showing document `doc`, drawn in its own viewport.
/// Returns the view after this frame's input and the canvas rect.
///
/// While a framework modal is open in the main viewport, the framework drops presses, keys, wheel
/// and text in this viewport (`drop_under_modal`) and keeps moves and releases, so the canvas is as
/// inert as the main one's; no layer of its own is needed here.
pub(super) fn document_window_canvas(app: &mut PhotocraftApp, ui: &mut egui::Ui, window: u64, doc: usize, view: View, focused: bool) -> (View, Rect, bool) {
    let mut out = (view.clone(), Rect::NOTHING, false);
    egui::CentralPanel::default().frame(egui::Frame::NONE.fill(crate::theme::Tokens::get(ui.ctx()).canvas)).show(ui, |ui| {
        let rect = ui.available_rect_before_wrap();
        let host = CanvasHost { idx: doc, window: Some(window) };
        // Only the tool's sampling callbacks use this read target; hover and a gesture owned
        // by another canvas never sample here. Do not depend on raw egui button transitions:
        // framework-injected pointer presses must take the same document-scoped path.
        let held_sample = super::tools::inactive_eyedropper_owns(app, host);
        let scoped = app.session.active_index() != Some(doc) && (super::sampling::plain_eyedropper(app, ui.ctx()) || held_sample);
        let mods = craft::ui::runtime::pointer::mods(ui.ctx());
        let focus_only = !scoped
            && app.session.active_index() != Some(doc)
            && app.ui.tool == crate::state::Tool::Eyedropper
            && !app.dialog_open()
            && (mods.shift || mods.cmd || mods.ctrl);
        // The runtime strips shortcut keys before this body. `keyed` retains real press/text/clipboard input for
        // this viewport (not release-only passes), so promotion happens at the input's origin, not a later drain
        // whose current OS focus might belong to a different window.
        let deferred = ui.ctx().data(|d| d.get_temp::<DeferredActivation>(deferred_activation_key()));
        let keyed = deferred.is_some_and(|pending| {
            pending.window == window
                && pending.viewport == ui.ctx().viewport_id()
                && pending.viewport != egui::ViewportId::ROOT
                && ui.input(|i| i.viewport().focused) == Some(true)
                && WindowHost::of(ui.ctx()).facts(pending.viewport).is_some_and(|facts| facts.focused)
                && craft::ui::runtime::keys::keyed(ui.ctx())
        });
        let mut focused = focused;
        if app.session.active_index() != Some(doc)
            && !app.dialog_open()
            && ((!scoped && !focus_only) || keyed)
            && ui.input(|i| i.viewport().focused) != Some(false)
            && (deferred.is_some_and(|pending| pending.window == window) || primary_press_in_canvas(ui, rect))
        {
            // A focus gain and the first press can arrive in the same pass. The window reports the focus gain
            // after drawing its body, so switch the session here before a tool reads the previous document.
            app.session.set_active(doc);
            ui.ctx().data_mut(|d| d.remove::<DeferredActivation>(deferred_activation_key()));
            focused = true;
        }
        let document = app.session.documents().get(doc).map(|state| state.doc.id);
        let (after, canvas) = if scoped && let Some(document) = document {
            super::sampling::in_inactive_document(app, document, f64::from(view.zoom), |app| canvas_view(app, ui, host, rect, view, focused))
        } else {
            canvas_view(app, ui, host, rect, view, focused)
        };
        if focus_only
            && matches!(canvas.press.phase, craft::behavior::PressPhase::Down { start, .. } | craft::behavior::PressPhase::Release { start, click: true, .. } if start.button == craft::behavior::PointerButton::Primary)
        {
            app.session.set_active(doc);
            ui.ctx().data_mut(|d| d.remove::<DeferredActivation>(deferred_activation_key()));
        }
        // The host releases ownership during its finishing pass. That pass still belongs to the sample.
        let preserve_active = scoped && (held_sample || super::sampling::inactive_image_press(app, doc, &canvas));
        out = (after, rect, preserve_active);
    });
    out
}

#[cfg(test)]
#[path = "../zoom_fit_fill_floating_window_tests.rs"]
mod zoom_fit_fill_floating_window_tests;

#[cfg(test)]
#[path = "../screen_mode_return_resize_window_tests.rs"]
mod screen_mode_return_resize_window_tests;

#[cfg(test)]
#[path = "../zoom_ctrl_alt_inverts_resize_tests.rs"]
mod zoom_ctrl_alt_inverts_resize_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn view(zoom: f32, fit: bool, fill: bool) -> View {
        let pending = [(fit, craft::ui::canvas::ViewCommands::FitOnScreen), (fill, craft::ui::canvas::ViewCommands::FillScreen)]
            .into_iter()
            .filter_map(|(asked, command)| asked.then_some(craft::ui::canvas::ViewRequest::Place(command)))
            .collect();
        View { zoom, pending, ..View::default() }
    }

    #[test]
    fn a_zoom_edit_wraps_the_window_and_a_fit_or_an_unchanged_zoom_does_not() {
        // (preference, before, after, asks)
        let rows = [
            (true, view(1.0, false, false), view(2.0, false, false), true),
            (true, view(1.0, false, false), view(1.0, false, false), false),
            (true, view(1.0, false, false), view(2.0, true, false), false),
            (true, view(1.0, false, false), view(2.0, false, true), false),
            (true, view(1.0, true, false), view(2.0, false, false), false),
            (false, view(1.0, false, false), view(2.0, false, false), false),
            (true, view(f32::NAN, false, false), view(f32::NAN, false, false), false),
        ];
        for (i, (preference, before, after, asks)) in rows.iter().enumerate() {
            // A zoom edit inside the window: the window drew `before` last pass.
            assert_eq!(wants_wrap(*preference, before.zoom, before, after), *asks, "row {i}");
        }
    }
}

#[cfg(test)]
#[path = "floating_minimise_activates_next_tests.rs"]
mod floating_minimise_activates_next_tests;

#[cfg(test)]
#[path = "eyedropper_floating_window_tests.rs"]
pub(super) mod eyedropper_floating_window_tests;

#[cfg(test)]
#[path = "new_tab_joins_floating_window_tests.rs"]
mod new_tab_joins_floating_window_tests;

#[cfg(test)]
#[path = "screen_mode_return_active_document_tests.rs"]
mod screen_mode_return_active_document_tests;
