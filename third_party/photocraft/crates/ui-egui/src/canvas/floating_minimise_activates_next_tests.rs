//! #19794: minimising the active document's floating window activates the frontmost other visible document.
//! An OS-viewport stand-in reports each floating window's focus and minimised state to the normal window path.

use crate::PhotocraftApp;
use egui::{Pos2, Rect, ViewportId, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Default)]
struct Host {
    windows: HashMap<ViewportId, (String, Rect)>,
    focused: Option<ViewportId>,
    minimized: HashSet<ViewportId>,
    /// Windows whose OS close button was pressed.
    closing: HashSet<ViewportId>,
    time: f64,
}

impl Host {
    fn infos(&self) -> egui::ViewportIdMap<egui::ViewportInfo> {
        let info = |rect: Rect, id| egui::ViewportInfo {
            inner_rect: Some(rect),
            outer_rect: Some(rect),
            focused: Some(self.focused.unwrap_or(ViewportId::ROOT) == id),
            minimized: Some(self.minimized.contains(&id)),
            events: if self.closing.contains(&id) { vec![egui::ViewportEvent::Close] } else { Vec::new() },
            native_pixels_per_point: Some(1.0),
            ..Default::default()
        };
        std::iter::once((ViewportId::ROOT, info(Rect::from_min_size(Pos2::ZERO, vec2(1400.0, 900.0)), ViewportId::ROOT)))
            .chain(self.windows.iter().map(|(&id, (_, rect))| (id, info(*rect, id))))
            .collect()
    }
    fn render(shared: &RefCell<Self>, ctx: &egui::Context, mut viewport: egui::ImmediateViewport<'_>) {
        let id = viewport.ids.this;
        let (time, size, infos, focused) = {
            let mut host = shared.borrow_mut();
            let title = viewport.builder.title.clone().unwrap_or_else(|| host.windows.get(&id).map_or(String::new(), |(title, _)| title.clone()));
            let rect = host
                .windows
                .get(&id)
                .map_or_else(|| Rect::from_min_size(pos2(80.0 + 60.0 * host.windows.len() as f32, 80.0), vec2(400.0, 300.0)), |(_, rect)| *rect);
            host.windows.insert(id, (title, rect));
            host.time += 1.0 / 60.0;
            (host.time, viewport.builder.inner_size.unwrap_or(rect.size()), host.infos(), host.focused == Some(id))
        };
        let input = egui::RawInput {
            viewport_id: id,
            viewports: infos,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            focused,
            time: Some(time),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| (viewport.viewport_ui_cb)(ui));
        output.textures_delta.clear();
    }
}

type H = Harness<'static, Box<PhotocraftApp>>;
struct Desktop {
    h: H,
    host: Rc<RefCell<Host>>,
}

impl Desktop {
    /// Documents named `names`, each floating in its own window, except the ones `docked` names.
    fn new(names: &'static [&'static str], docked: &'static [&'static str]) -> Self {
        let host = Rc::new(RefCell::new(Host::default()));
        let shared = host.clone();
        egui::Context::set_immediate_viewport_renderer(move |ctx, viewport| Host::render(&shared, ctx, viewport));
        let h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
            use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
            let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
            let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
            PhotocraftApp::setup_window(&cc.egui_ctx, crate::theme::AppTheme::pro(), Decision { frame, overridden: None, desktop }, None);
            cc.egui_ctx.set_embed_viewports(false);
            let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
            app.background_jobs = false;
            for name in names {
                app.run("file.new", json!({"name":name,"width":64,"height":48,"background":"white"})).unwrap();
            }
            app.sync_views();
            app.ui.extras.rulers = false;
            app.ui.panels.context_task_bar = false;
            for (i, name) in names.iter().enumerate() {
                if !docked.contains(name) {
                    let id = app.session.documents()[i].doc.id;
                    app.ui.document_windows.float(&id, Rect::from_min_size(pos2(80.0 + 60.0 * i as f32, 80.0), vec2(400.0, 300.0))).unwrap();
                }
            }
            app
        });
        let mut result = Self { h, host };
        result.steps(6);
        assert_eq!(result.host.borrow().windows.len(), names.len() - docked.len(), "one OS viewport per floating document");
        result
    }
    fn steps(&mut self, count: usize) {
        for _ in 0..count {
            let infos = self.host.borrow().infos();
            let focused = self.host.borrow().focused.unwrap_or(ViewportId::ROOT) == ViewportId::ROOT;
            self.h.input_mut().viewports = infos;
            self.h.input_mut().focused = focused;
            self.h.step();
        }
    }
    fn viewport(&self, name: &str) -> ViewportId {
        self.host.borrow().windows.iter().find(|(_, (title, _))| title.starts_with(name)).map(|(&id, _)| id).unwrap()
    }
    fn index(&self, name: &str) -> usize {
        self.h.state().session.documents().iter().position(|state| state.doc.name == name).unwrap()
    }
    fn active(&self) -> Option<usize> {
        self.h.state().session.active_index()
    }
    /// Gives `name`'s window OS focus (`None`: the main window), as a click on it does.
    fn focus(&mut self, name: Option<&str>) {
        let viewport = name.map(|name| self.viewport(name));
        self.focus_viewport(viewport);
    }
    fn focus_viewport(&mut self, viewport: Option<ViewportId>) {
        self.host.borrow_mut().focused = viewport;
        self.steps(3);
    }
    /// Minimises `name`'s window as the OS – button does: the window loses focus, which goes to no window of the app.
    fn minimise(&mut self, name: &str) {
        let viewport = self.viewport(name);
        let mut host = self.host.borrow_mut();
        host.minimized.insert(viewport);
        host.focused = Some(ViewportId::from_hash_of("outside the app"));
        drop(host);
        self.steps(3);
    }
    /// Minimises `minimised`'s window and presses `closed`'s OS close button, both reported in the same pass.
    fn minimise_and_close(&mut self, minimised: &str, closed: &str) {
        let (minimised, closed) = (self.viewport(minimised), self.viewport(closed));
        self.minimise_and_close_viewports(minimised, closed);
    }
    fn minimise_and_close_viewports(&mut self, minimised: ViewportId, closed: ViewportId) {
        let mut host = self.host.borrow_mut();
        host.minimized.insert(minimised);
        host.closing.insert(closed);
        host.focused = Some(ViewportId::from_hash_of("outside the app"));
        drop(host);
        self.steps(1);
        self.host.borrow_mut().closing.clear();
        self.steps(2);
    }
}

#[test]
fn minimising_the_active_window_activates_the_window_behind_it() {
    let mut desktop = Desktop::new(&["Back", "Behind", "Front"], &[]);
    for name in ["Behind", "Back", "Front"] {
        desktop.focus(Some(name));
    }
    let (front, back) = (desktop.index("Front"), desktop.index("Back"));
    assert_eq!(desktop.active(), Some(front), "focusing a floating window activates its document");
    desktop.minimise("Front");
    assert_ne!(desktop.active(), Some(front), "the minimised window's document no longer stays active");
    assert_eq!(desktop.active(), Some(back), "the window focused just before the minimised one comes next");
}

#[test]
fn minimising_the_active_window_falls_back_to_the_docked_document() {
    let mut desktop = Desktop::new(&["Docked", "Floating"], &["Docked"]);
    desktop.focus(Some("Floating"));
    let floating = desktop.index("Floating");
    assert_eq!(desktop.active(), Some(floating));
    desktop.minimise("Floating");
    assert_eq!(desktop.active(), Some(desktop.index("Docked")), "the main window's document is the visible one left");
}

#[test]
fn minimising_an_inactive_window_or_the_last_visible_one_keeps_the_active_document() {
    let mut desktop = Desktop::new(&["One", "Two"], &[]);
    desktop.focus(Some("Two"));
    desktop.focus(Some("One"));
    let one = desktop.index("One");
    assert_eq!(desktop.active(), Some(one));
    desktop.minimise("Two");
    assert_eq!(desktop.active(), Some(one), "minimising a window whose document is not active changes nothing");
    desktop.minimise("One");
    assert_eq!(desktop.active(), Some(one), "with no other document visible the active one stays");
}

#[test]
fn closing_an_earlier_document_in_the_same_pass_keeps_the_handoff() {
    // Windows are drawn Front, Behind, Closed; Closed's document comes first in the session, so closing it in the
    // pass that minimises Front shifts Front's index after Front's window has been read.
    let mut desktop = Desktop::new(&["Front", "Behind", "Closed"], &[]);
    let closed = desktop.index("Closed");
    desktop.h.state_mut().run("document.move", json!({"document": closed, "to": 0})).unwrap();
    desktop.steps(2);
    assert_eq!(desktop.index("Closed"), 0);
    desktop.focus(Some("Behind"));
    desktop.focus(Some("Front"));
    assert_eq!(desktop.active(), Some(desktop.index("Front")));
    desktop.minimise_and_close("Front", "Closed");
    assert!(desktop.h.state().session.documents().iter().all(|state| state.doc.name != "Closed"), "the closed document is gone");
    assert_eq!(desktop.active(), Some(desktop.index("Behind")), "the window behind the minimised one still takes over");
}

#[test]
fn a_second_view_closed_in_the_same_pass_does_not_keep_the_document_active() {
    // Front's second view sits right behind Front's own window; closing it in the pass that minimises Front leaves
    // Front with no visible window, so Behind takes over.
    let mut desktop = Desktop::new(&["Behind", "Front"], &[]);
    let primary = desktop.viewport("Front");
    let before: HashSet<ViewportId> = desktop.host.borrow().windows.keys().copied().collect();
    let front_id = desktop.h.state().session.documents()[desktop.index("Front")].doc.id;
    let view = desktop.h.state().ui.views[desktop.index("Front")].clone();
    let state = desktop.h.state_mut();
    let window = state.ui.document_windows.new_window_for(&front_id, Rect::from_min_size(pos2(300.0, 200.0), vec2(400.0, 300.0)));
    state.ui.window_views.insert(window, view);
    desktop.steps(3);
    let second = desktop.host.borrow().windows.keys().copied().find(|id| !before.contains(id)).expect("the second view's OS window");
    desktop.focus(Some("Behind"));
    desktop.focus_viewport(Some(second));
    desktop.focus_viewport(Some(primary));
    let front = desktop.index("Front");
    assert_eq!(desktop.active(), Some(front));
    desktop.minimise_and_close_viewports(primary, second);
    assert_eq!(desktop.active(), Some(desktop.index("Behind")), "the closed second view is no successor");
}
