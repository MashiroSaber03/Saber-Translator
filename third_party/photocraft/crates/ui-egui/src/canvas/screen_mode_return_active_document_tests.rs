//! #19015: reopened native document windows preserve the last full-screen document and its keyboard focus.

use std::{cell::RefCell, rc::Rc};

use egui::{Pos2, Rect, ViewportCommand, ViewportId, ViewportIdMap, ViewportInfo, vec2};
use egui_kittest::Harness;
use serde_json::json;

use super::*;

#[derive(Default)]
struct Desktop {
    windows: Vec<(ViewportId, u64, Rect)>,
    shown: Vec<ViewportId>,
    keyboard: Option<ViewportId>,
    raised: Vec<u64>,
    minimized: Option<ViewportId>,
    reject_focus: bool,
    pointer_press: Option<ViewportId>,
    pointer_position: Option<Pos2>,
    pointer_keeps_native_focus: bool,
    time: f64,
}

impl Desktop {
    fn infos(&self) -> ViewportIdMap<ViewportInfo> {
        let info = |rect: Rect, focused, minimized| ViewportInfo {
            inner_rect: Some(rect),
            outer_rect: Some(rect),
            focused: Some(focused),
            minimized: Some(minimized),
            native_pixels_per_point: Some(1.0),
            ..Default::default()
        };
        let mut infos: ViewportIdMap<ViewportInfo> =
            [(ViewportId::ROOT, info(Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 900.0)), self.keyboard.is_none(), false))].into_iter().collect();
        for (viewport, _, rect) in &self.windows {
            infos.insert(*viewport, info(*rect, self.keyboard == Some(*viewport), self.minimized == Some(*viewport)));
        }
        infos
    }

    fn follow_focus(&mut self, output: &egui::FullOutput) {
        for (viewport, output) in &output.viewport_output {
            if output.commands.contains(&ViewportCommand::Focus) {
                if *viewport == ViewportId::ROOT {
                    self.keyboard = None;
                } else if let Some((_, window, _)) = self.windows.iter().find(|(id, _, _)| id == viewport) {
                    self.raised.push(*window);
                    if !self.reject_focus {
                        self.keyboard = Some(*viewport);
                    }
                }
            }
        }
    }

    /// Each newly opened OS window takes focus. A frame that omits it closes it, so returning from full screen
    /// genuinely reopens both windows and reproduces the focus race that the fallback-only tests cannot show.
    fn render(shared: &RefCell<Self>, ctx: &egui::Context, mut viewport: egui::ImmediateViewport<'_>) {
        let id = viewport.ids.this;
        let size = viewport.builder.inner_size.unwrap_or(vec2(420.0, 340.0));
        let time = {
            let mut desktop = shared.borrow_mut();
            desktop.shown.push(id);
            if !desktop.windows.iter().any(|(seen, _, _)| *seen == id) {
                let window = viewport.builder.title.as_deref().and_then(|title| title.rsplit_once("window ")?.1.parse::<u64>().ok()).unwrap();
                let rect = Rect::from_min_size(viewport.builder.position.unwrap_or(Pos2::new(30.0, 120.0)), size);
                desktop.windows.push((id, window, rect));
                desktop.keyboard = Some(id);
            }
            desktop.time += 1.0 / 60.0;
            desktop.time
        };
        let pressed = {
            let mut desktop = shared.borrow_mut();
            let pressed = desktop.pointer_press == Some(id);
            if pressed {
                desktop.pointer_press = None;
                if !desktop.pointer_keeps_native_focus {
                    desktop.keyboard = Some(id);
                }
            }
            pressed
        };
        let viewports = shared.borrow().infos();
        let focused = shared.borrow().keyboard == Some(id);
        let input = egui::RawInput {
            viewport_id: id,
            viewports,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            focused,
            events: if pressed {
                let pos = shared.borrow().pointer_position.unwrap_or(Pos2::new(80.0, 10.0));
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE },
                    egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE },
                ]
            } else {
                Vec::new()
            },
            time: Some(time),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| (viewport.viewport_ui_cb)(ui));
        output.textures_delta.clear();
        shared.borrow_mut().follow_focus(&output);
    }
}

type App = Harness<'static, Box<PhotocraftApp>>;

fn steps<State>(h: &mut Harness<'_, State>, desktop: &RefCell<Desktop>, count: usize) {
    for _ in 0..count {
        {
            let mut desktop = desktop.borrow_mut();
            desktop.shown.clear();
            h.input_mut().viewports = desktop.infos();
            h.input_mut().focused = desktop.keyboard.is_none();
        }
        let frame = h.ctx.cumulative_frame_nr_for(ViewportId::ROOT);
        h.step();
        assert_eq!(h.ctx.cumulative_frame_nr_for(ViewportId::ROOT), frame + 1, "send root inputs through root_events");
        let mut desktop = desktop.borrow_mut();
        desktop.follow_focus(h.output());
        let shown = desktop.shown.clone();
        desktop.windows.retain(|(viewport, _, _)| shown.contains(viewport));
        if desktop.keyboard.is_some_and(|keyboard| !shown.contains(&keyboard)) {
            desktop.keyboard = None;
        }
    }
}

fn floating_pair() -> (App, Rc<RefCell<Desktop>>) {
    let desktop = Rc::new(RefCell::new(Desktop::default()));
    let shared = desktop.clone();
    egui::Context::set_immediate_viewport_renderer(move |ctx, viewport| Desktop::render(&shared, ctx, viewport));
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind};
        let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
        let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
        PhotocraftApp::setup_window(&cc.egui_ctx, crate::theme::AppTheme::pro(), Decision { frame, overridden: None, desktop }, None);
        cc.egui_ctx.set_embed_viewports(false);
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.background_jobs = false;
        app.run("file.new", json!({"width": 1200, "height": 800, "name": "big"})).unwrap();
        app.run("file.new", json!({"width": 400, "height": 300, "name": "small"})).unwrap();
        app.sync_views();
        app
    });
    steps(&mut h, &desktop, 3);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.arrange.floatAllInWindows", json!({})).unwrap();
    steps(&mut h, &desktop, 4);
    assert_eq!(desktop.borrow().windows.len(), 2, "the test uses native viewport callbacks");
    (h, desktop)
}

fn mode(h: &mut App, desktop: &RefCell<Desktop>, mode: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, &format!("view.screenMode.{mode}"), json!({})).unwrap();
    steps(h, desktop, 3);
}

/// The simulated desktop must receive each frame's native commands before the next input.
fn root_events<State>(h: &mut Harness<'_, State>, desktop: &RefCell<Desktop>, events: impl IntoIterator<Item = egui::Event>) {
    for event in events {
        h.input_mut().events.push(event);
        steps(h, desktop, 1);
    }
}

fn key(h: &mut App, desktop: &RefCell<Desktop>, key: egui::Key) {
    let events = [true, false].map(|pressed| egui::Event::Key { key, physical_key: Some(key), pressed, repeat: false, modifiers: egui::Modifiers::NONE });
    root_events(h, desktop, events);
    steps(h, desktop, 2);
}

#[test]
fn root_input_batch_applies_focus_from_the_first_frame() {
    let focused = ViewportId::from_hash_of("first-frame focus fixture");
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(420.0, 340.0));
    let desktop = Rc::new(RefCell::new(Desktop { windows: vec![(focused, 1, rect)], keyboard: Some(focused), ..Default::default() }));
    let shared = desktop.clone();
    let focus_at = Pos2::new(10.0, 10.0);
    let later = Pos2::new(20.0, 20.0);
    let mut h = Harness::builder().build_ui_state(
        move |ui, _| {
            shared.borrow_mut().shown.push(focused);
            let pointer = ui.input(|input| {
                input.events.iter().find_map(|event| match event {
                    egui::Event::PointerMoved(at) => Some(*at),
                    _ => None,
                })
            });
            if pointer == Some(focus_at) {
                ui.ctx().send_viewport_cmd(ViewportCommand::Focus);
            } else if pointer == Some(later) {
                assert!(shared.borrow().keyboard.is_none(), "the next frame sees the earlier root focus request");
            }
        },
        (),
    );
    assert_eq!(desktop.borrow().keyboard, Some(focused));
    root_events(&mut h, &desktop, [egui::Event::PointerMoved(focus_at), egui::Event::PointerMoved(later)]);
    assert!(desktop.borrow().keyboard.is_none(), "the later frame did not discard the earlier command");
}

fn keyboard_document(h: &App, desktop: &Desktop) -> Option<DocId> {
    let window = desktop.windows.iter().find(|(viewport, _, _)| Some(*viewport) == desktop.keyboard)?.1;
    h.state().ui.document_windows.floating.iter().find(|(group, _)| group.id == window)?.0.shown
}

fn return_to_standard_preserves_document_and_native_focus(full_screen: &str, escape: bool) {
    for switch in [false, true] {
        for initial in [0, 1] {
            let (mut h, desktop) = floating_pair();
            h.state_mut().session.set_active(initial);
            let placed = h.state().ui.document_windows.floating.clone();
            mode(&mut h, &desktop, full_screen);
            assert!(desktop.borrow().windows.is_empty(), "full screen hides both native windows");
            if switch {
                // The activation command shared by Ctrl+Tab.
                h.state_mut().run("document.activate", json!({"offset": 1})).unwrap();
                steps(&mut h, &desktop, 2);
            }
            let expected = h.state().session.active().unwrap().doc.id;
            desktop.borrow_mut().raised.clear();
            if escape {
                key(&mut h, &desktop, egui::Key::Escape);
            } else {
                // F cycles With Menu Bar through Full Screen before Standard.
                if full_screen == "fullScreenWithMenuBar" {
                    key(&mut h, &desktop, egui::Key::F);
                }
                key(&mut h, &desktop, egui::Key::F);
            }
            steps(&mut h, &desktop, 4);
            assert_eq!(h.state().ui.view.screen_mode, ScreenMode::Standard);
            assert_eq!(h.state().session.active().unwrap().doc.id, expected, "{full_screen}, Escape {escape}, switch {switch}, initial {initial}");
            assert_eq!(keyboard_document(&h, &desktop.borrow()), Some(expected), "the OS keyboard follows the preserved document");
            assert_eq!(h.state().ui.document_windows.floating, placed, "window places and sizes survive the return");
            let requests = desktop.borrow().raised.len();
            steps(&mut h, &desktop, 4);
            assert_eq!(desktop.borrow().raised.len(), requests, "restoration stops requesting focus after the OS acknowledges it");
        }
    }
}

#[test]
fn f_from_full_screen_with_menu_bar_preserves_document_and_native_focus() {
    return_to_standard_preserves_document_and_native_focus("fullScreenWithMenuBar", false);
}

#[test]
fn escape_from_full_screen_with_menu_bar_preserves_document_and_native_focus() {
    return_to_standard_preserves_document_and_native_focus("fullScreenWithMenuBar", true);
}

#[test]
fn f_from_full_screen_preserves_document_and_native_focus() {
    return_to_standard_preserves_document_and_native_focus("fullScreen", false);
}

#[test]
fn escape_from_full_screen_preserves_document_and_native_focus() {
    return_to_standard_preserves_document_and_native_focus("fullScreen", true);
}

#[test]
fn later_focus_of_another_standard_window_still_selects_its_document() {
    let (mut h, desktop) = floating_pair();
    mode(&mut h, &desktop, "fullScreen");
    key(&mut h, &desktop, egui::Key::Escape);
    steps(&mut h, &desktop, 4);
    let other = desktop.borrow().windows.iter().find(|(viewport, _, _)| Some(*viewport) != desktop.borrow().keyboard).copied().unwrap();
    desktop.borrow_mut().keyboard = Some(other.0);
    steps(&mut h, &desktop, 4);
    assert_eq!(Some(h.state().session.active().unwrap().doc.id), keyboard_document(&h, &desktop.borrow()));
}

#[test]
fn a_minimized_window_keeps_the_unmeasured_focus_path_while_hidden() {
    let (mut h, desktop) = floating_pair();
    let minimized = desktop.borrow().windows[0].0;
    desktop.borrow_mut().minimized = Some(minimized);
    mode(&mut h, &desktop, "fullScreen");
    steps(&mut h, &desktop, 3);
    let pending = h.ctx.data(|data| data.get_temp::<ScreenModeReturn>(egui::Id::unique("screen mode floating document return"))).unwrap();
    assert!(!pending.eligible, "losing viewport facts while hidden must not make the minimized layout eligible");
}

fn pending_return(document: DocId) -> ScreenModeReturn {
    ScreenModeReturn { document, eligible: true, opening_frame: None, requested_frame: None }
}

#[test]
fn return_focus_waits_for_host_updates_but_never_repeats_a_focus_request() {
    let mut pending = Some(pending_return(DocId(1)));
    let mut requests = 0;
    for frame in 20..60 {
        if let Some(returning) = pending.as_mut() {
            match returning.focus_step(frame, true, true, false, true) {
                ReturnFocus::Request => requests += 1,
                ReturnFocus::Wait => {}
                ReturnFocus::Release => pending = None,
            }
        }
    }
    assert_eq!(requests, 1);
    assert!(pending.is_none(), "a permanently denied focus/attention request releases the guard");
    let mut opening = pending_return(DocId(1));
    assert_eq!(opening.focus_step(20, false, false, false, false), ReturnFocus::Wait);
    assert_eq!(opening.focus_step(20, false, false, false, false), ReturnFocus::Wait, "a discard pass is not another host update");
    assert_eq!(opening.focus_step(21, false, false, false, false), ReturnFocus::Release, "missing window facts are bounded too");
}

#[test]
fn an_explicit_activation_retargets_without_renewing_the_same_documents_wait() {
    let mut pending = pending_return(DocId(1));
    assert_eq!(pending.focus_step(20, true, true, false, true), ReturnFocus::Request);
    pending.retarget(DocId(2));
    assert_eq!(pending.document, DocId(2));
    assert_eq!(pending.focus_step(20, true, true, false, true), ReturnFocus::Request);
    pending.retarget(DocId(2));
    assert_eq!(pending.focus_step(20, true, true, false, true), ReturnFocus::Wait);
    assert_eq!(pending.focus_step(21, true, true, true, false), ReturnFocus::Release);
}

fn start_unacknowledged_return(h: &mut App, desktop: &RefCell<Desktop>, initial: usize) -> DocId {
    h.state_mut().session.set_active(initial);
    mode(h, desktop, "fullScreen");
    let expected = h.state().session.active().unwrap().doc.id;
    desktop.borrow_mut().reject_focus = true;
    desktop.borrow_mut().raised.clear();
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "view.screenMode.standard", json!({})).unwrap();
    steps(h, desktop, 1);
    assert!(h.ctx.data(|data| data.get_temp::<ScreenModeReturn>(egui::Id::unique("screen mode floating document return"))).is_some());
    assert_eq!(h.state().session.active().unwrap().doc.id, expected);
    expected
}

#[test]
fn activation_while_a_return_is_pending_owns_the_next_native_focus_request() {
    let (mut h, desktop) = floating_pair();
    start_unacknowledged_return(&mut h, &desktop, 0);
    // The same activation command Ctrl+Tab dispatches, while the old return has not been acknowledged.
    h.state_mut().run("document.activate", json!({"offset":1})).unwrap();
    let expected = h.state().session.active().unwrap().doc.id;
    desktop.borrow_mut().reject_focus = false;
    desktop.borrow_mut().raised.clear();
    steps(&mut h, &desktop, 4);
    assert_eq!(h.state().session.active().unwrap().doc.id, expected);
    assert_eq!(keyboard_document(&h, &desktop.borrow()), Some(expected));
    assert_eq!(desktop.borrow().raised.len(), 1, "the new document gets one request, not the stale target");
}

#[test]
fn denied_focus_falls_back_once_and_a_late_native_focus_event_keeps_session_in_sync() {
    for activate in [false, true] {
        let (mut h, desktop) = floating_pair();
        let mut requested = start_unacknowledged_return(&mut h, &desktop, 0);
        let original_window = h.state().ui.document_windows.floating.iter().find(|(g, _)| g.shown == Some(requested)).unwrap().0.id;
        let mut expected_requests = vec![original_window];
        if activate {
            h.state_mut().run("document.activate", json!({"offset":1})).unwrap();
            requested = h.state().session.active().unwrap().doc.id;
            let new_window = h.state().ui.document_windows.floating.iter().find(|(g, _)| g.shown == Some(requested)).unwrap().0.id;
            assert_ne!(new_window, original_window);
            expected_requests.push(new_window);
            // Hold physical focus on the other window while the newly selected document's request is denied.
            let other = h.state().ui.document_windows.floating.iter().find(|(g, _)| g.shown != Some(requested)).unwrap().0.id;
            let viewport = desktop.borrow().windows.iter().find(|(_, id, _)| *id == other).unwrap().0;
            desktop.borrow_mut().keyboard = Some(viewport);
        }
        steps(&mut h, &desktop, 4);
        assert!(h.ctx.data(|data| data.get_temp::<ScreenModeReturn>(egui::Id::unique("screen mode floating document return"))).is_none());
        assert_eq!(desktop.borrow().raised, expected_requests, "the denied requests must name the original target, then the newly activated target");
        let focused = keyboard_document(&h, &desktop.borrow()).unwrap();
        assert_ne!(focused, requested, "this fixture leaves another reopened window focused");
        assert_eq!(h.state().session.active().unwrap().doc.id, focused, "release follows actual focus even without a new gained edge");
        let raised = desktop.borrow().raised.len();
        steps(&mut h, &desktop, 8);
        assert_eq!(desktop.borrow().raised.len(), raised);
        // The compositor may deliver the requested focus late, or the user may focus that window later.
        let window = h.state().ui.document_windows.floating.iter().find(|(g, _)| g.shown == Some(requested)).unwrap().0.id;
        let viewport = desktop.borrow().windows.iter().find(|(_, id, _)| *id == window).unwrap().0;
        desktop.borrow_mut().keyboard = Some(viewport);
        steps(&mut h, &desktop, 4);
        assert_eq!(keyboard_document(&h, &desktop.borrow()), Some(requested));
        assert_eq!(h.state().session.active().unwrap().doc.id, requested, "ordinary focus-follow resumes after fallback, including an explicit switch");
        assert_eq!(desktop.borrow().raised.len(), raised);
    }
}

#[test]
fn a_pointer_selection_cancels_an_unacknowledged_return() {
    let (mut h, desktop) = floating_pair();
    let requested = start_unacknowledged_return(&mut h, &desktop, 0);
    let physical = keyboard_document(&h, &desktop.borrow()).unwrap();
    let chosen = h.state().session.documents().iter().find(|state| state.doc.id != physical).unwrap().doc.id;
    assert_eq!(chosen, requested, "the pointer chooses the document that a denied-request timeout would not select");
    let window = h.state().ui.document_windows.floating.iter().find(|(g, _)| g.shown == Some(chosen)).unwrap().0.id;
    let viewport = desktop.borrow().windows.iter().find(|(_, id, _)| *id == window).unwrap().0;
    desktop.borrow_mut().pointer_keeps_native_focus = true;
    desktop.borrow_mut().pointer_press = Some(viewport);
    desktop.borrow_mut().raised.clear();
    steps(&mut h, &desktop, 1);
    assert_eq!(h.state().session.active().unwrap().doc.id, chosen, "pointer intent wins over the other window's existing physical focus");
    assert_eq!(keyboard_document(&h, &desktop.borrow()), Some(physical), "delivering the press does not implicitly focus its window");
    assert!(
        h.ctx.data(|data| data.get_temp::<ScreenModeReturn>(egui::Id::unique("screen mode floating document return"))).is_none(),
        "the press clears the guard immediately"
    );
    assert!(desktop.borrow().raised.is_empty(), "the cancelled return sends no further request for its old target");
    steps(&mut h, &desktop, 8);
    assert_eq!(h.state().session.active().unwrap().doc.id, chosen, "a later timeout cannot choose the physically focused document");
    assert!(desktop.borrow().raised.is_empty());
}

#[test]
fn sampling_during_a_pending_return_cancels_restoration_but_defers_activation() {
    let (mut h, desktop) = floating_pair();
    let active = start_unacknowledged_return(&mut h, &desktop, 0);
    let source = h.state().session.documents().iter().position(|state| state.doc.id != active).unwrap();
    let source_id = h.state().session.documents()[source].doc.id;
    let window = h.state().ui.document_windows.floating.iter().find(|(group, _)| group.shown == Some(source_id)).unwrap().0.id;
    let viewport = desktop.borrow().windows.iter().find(|(_, id, _)| *id == window).unwrap().0;
    let host = CanvasHost { idx: source, window: Some(window) };
    let at = ToolHost::shown_space(&h.ctx, host.canvas_id()).unwrap().view.rect.center();
    h.state_mut().ui.tool = crate::state::Tool::Eyedropper;
    {
        let mut desktop = desktop.borrow_mut();
        desktop.pointer_keeps_native_focus = true;
        desktop.pointer_position = Some(at);
        desktop.pointer_press = Some(viewport);
        desktop.raised.clear();
    }
    steps(&mut h, &desktop, 1);
    assert!(h.ctx.data(|data| data.get_temp::<ScreenModeReturn>(egui::Id::unique("screen mode floating document return"))).is_none());
    assert_eq!(h.state().session.active().unwrap().doc.id, active, "sampling keeps the original painting target");
    let deferred = h.ctx.data(|data| data.get_temp::<DeferredActivation>(deferred_activation_key())).expect("the sampled window defers activation");
    assert_eq!(deferred.window, window);
    assert_eq!(deferred.viewport, viewport);
    assert!(desktop.borrow().raised.is_empty(), "a cancelled return must not focus its old target");
}
