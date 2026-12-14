//! #19797: with Open Documents as Tabs on, a new document opens as a tab next to the active document, wherever its
//! window is: in the active floating window when that document floats, in the docked tabs when it is docked.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use photocraft_color::{ColorMode, SampleType};
use photocraft_doc::{DocId, Document};
use photocraft_geom::Size;
use serde_json::json;

use crate::PhotocraftApp;

/// An app with Open Documents as Tabs on (the default) and a document per name in `names`, the last one active, that
/// opens any file as a small RGB document.
fn app_with(names: &[&str]) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.services.import = Some(Box::new(|name: &str, _: &[u8], _: &photocraft_io::ImportOptions| {
        Ok((Document::new(name, Size::new(40, 30), ColorMode::Rgb, SampleType::U8), Vec::new()))
    }));
    assert!(app.session.prefs().workspace.open_documents_as_tabs, "the preference is on");
    for name in names {
        app.run("file.new", json!({"width": 400, "height": 300, "name": name})).unwrap();
    }
    app.sync_views();
    app
}

fn invoke(app: &mut PhotocraftApp, id: &str, params: serde_json::Value) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, params).unwrap();
}

fn active(app: &PhotocraftApp) -> DocId {
    app.session.active().expect("a document is active").doc.id
}

/// The floating window holding `doc`, when one does.
fn window_of(app: &PhotocraftApp, doc: DocId) -> Option<u64> {
    app.ui.document_windows.floating.iter().find(|(group, _)| group.documents.contains(&doc)).map(|(group, _)| group.id)
}

fn docked(app: &PhotocraftApp) -> Vec<DocId> {
    app.ui.document_windows.docked.iter().flat_map(|group| group.documents.iter().copied()).collect()
}

/// A way to open a document.
type Open = fn(&mut PhotocraftApp);

/// File > New, File > Open and Image > Duplicate, each with every document floating: the new document becomes the
/// active tab of the window the active document floats in, and the docked area stays empty.
#[test]
fn new_documents_join_the_active_floating_window_as_tabs() {
    let mut app = app_with(&["N1", "N2", "N3"]);
    invoke(&mut app, "window.arrange.floatAllInWindows", json!({}));
    let window = window_of(&app, active(&app)).expect("the active document floats");
    let windows = app.ui.document_windows.floating.len();
    let opens: [(&str, Open); 3] = [
        ("File > New", |app| {
            app.run("file.new", json!({"width": 200, "height": 100, "name": "M1"})).unwrap();
        }),
        ("File > Open", |app| {
            app.open_bytes("opened.png", b"x").unwrap();
        }),
        ("Image > Duplicate", |app| {
            app.run("image.duplicate", json!({})).unwrap();
        }),
    ];
    for (how, open) in opens {
        let before = active(&app);
        open(&mut app);
        app.sync_views();
        let new = active(&app);
        assert_ne!(new, before, "{how} makes the new document active");
        assert_eq!(window_of(&app, new), Some(window), "{how}: the new document is a tab of the active window");
        let group = &app.ui.document_windows.floating.iter().find(|(group, _)| group.id == window).expect("the window stays").0;
        assert_eq!(group.shown, Some(new), "{how}: the window shows the new tab");
        assert!(docked(&app).is_empty(), "{how}: nothing lands in the docked area behind the windows");
        assert_eq!(app.ui.document_windows.floating.len(), windows, "{how}: no window opens or closes");
    }
}

/// With the active document docked beside a floating one, a new document joins the docked tabs as before.
#[test]
fn a_new_document_joins_the_docked_tabs_when_the_active_document_is_docked() {
    let mut app = app_with(&["Floating", "Docked"]);
    let floating = app.session.documents()[0].doc.id;
    invoke(&mut app, "window.arrange.floatInWindow", json!({"document": floating.0}));
    app.session.set_active(1);
    app.sync_views();
    assert!(docked(&app).contains(&active(&app)), "the active document is docked");
    app.run("file.new", json!({"width": 200, "height": 100, "name": "New"})).unwrap();
    app.sync_views();
    let new = active(&app);
    assert!(docked(&app).contains(&new), "the new document is a docked tab");
    assert_eq!(window_of(&app, new), None, "and floats in no window");
}

/// The window a new document joined shows a tab row with both documents; picking the other tab activates its
/// document, and the window shows it.
#[test]
fn the_joined_window_shows_a_tab_row_whose_tabs_switch_documents() {
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300, "name": "Before"})).unwrap();
        app.sync_views();
        invoke(&mut app, "window.arrange.floatAllInWindows", json!({}));
        app.run("file.new", json!({"width": 400, "height": 300, "name": "Joined"})).unwrap();
        app
    });
    h.run_steps(6);
    let tab = |h: &Harness<'_, Box<PhotocraftApp>>, name: &str| {
        h.query_all_by_role(Role::Tab).filter(|n| n.accesskit_node().label().is_some_and(|label| label.contains(name))).count()
    };
    assert_eq!(h.state().ui.document_windows.floating.len(), 1, "one floating window holds both documents");
    assert_eq!((tab(&h, "Before"), tab(&h, "Joined")), (1, 1), "its tab row has a tab for each document");
    h.query_all_by_role(Role::Tab).find(|n| n.accesskit_node().label().is_some_and(|label| label.contains("Before"))).expect("the first tab").click();
    h.run_steps(4);
    let state = h.state();
    let before = state.session.documents().iter().find(|st| st.doc.name.starts_with("Before")).expect("Before is open").doc.id;
    assert_eq!(active(state), before, "picking a tab activates its document");
    assert_eq!(state.ui.document_windows.floating[0].0.shown, Some(before), "and the window shows it");
}

/// A stand-in for the window system: the floating window's pass runs on the harness's context with its own input and
/// window facts, as eframe does, and keeps the window's access tree.
mod desktop {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use egui::accesskit::{Node, NodeId};
    use egui::{Event, Pos2, Rect, ViewportId, pos2, vec2};

    /// Where the floating window opens on the desktop.
    pub(super) fn window_rect() -> Rect {
        Rect::from_min_size(pos2(100.0, 80.0), vec2(500.0, 400.0))
    }

    #[derive(Default)]
    pub(super) struct Host {
        pub(super) events: HashMap<ViewportId, Vec<Event>>,
        pub(super) nodes: HashMap<ViewportId, HashMap<NodeId, Node>>,
        time: f64,
        /// Where the OS has the floating window, once it moved from where it opened.
        pub(super) moved: Option<Rect>,
    }

    impl Host {
        /// The window facts of the main window and the floating window `id`, the floating one with the keyboard.
        pub(super) fn infos(&self, id: ViewportId) -> egui::ViewportIdMap<egui::ViewportInfo> {
            let info = |rect: Rect, focused: bool| egui::ViewportInfo {
                inner_rect: Some(rect),
                outer_rect: Some(rect),
                focused: Some(focused),
                native_pixels_per_point: Some(1.0),
                ..Default::default()
            };
            let main = info(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0)), false);
            [(ViewportId::ROOT, main), (id, info(self.moved.unwrap_or_else(window_rect), true))].into_iter().collect()
        }

        pub(super) fn render(host: &RefCell<Self>, ctx: &egui::Context, mut viewport: egui::ImmediateViewport<'_>) {
            let id = viewport.ids.this;
            let size = viewport.builder.inner_size.unwrap_or(window_rect().size());
            let (events, time) = {
                let mut host = host.borrow_mut();
                host.time += 1.0 / 60.0;
                (host.events.remove(&id).unwrap_or_default(), host.time)
            };
            let viewports = host.borrow().infos(id);
            let input = egui::RawInput {
                viewport_id: id,
                viewports,
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                events,
                focused: true,
                time: Some(time),
                ..Default::default()
            };
            let mut full = ctx.run_ui(input, |ui| (viewport.viewport_ui_cb)(ui));
            full.textures_delta.clear();
            if let Some(update) = full.platform_output.accesskit_update.take() {
                host.borrow_mut().nodes.entry(id).or_default().extend(update.nodes);
            }
        }
    }
}

/// A floating window of tabs docked by an OS move in the same pass as one of its tabs closes: the document the window
/// showed comes to the front, though the close moved it up the document list.
#[test]
fn docking_a_window_of_tabs_while_one_of_its_tabs_closes_fronts_the_shown_document() {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use egui::accesskit::{Action, ActionRequest, TreeId};
    use egui::{Event, Rect, ViewportId};

    use desktop::{Host, window_rect};

    type App = Box<PhotocraftApp>;
    let host = Rc::new(RefCell::new(Host::default()));
    let shared = host.clone();
    egui::Context::set_immediate_viewport_renderer(move |ctx, viewport| Host::render(&shared, ctx, viewport));
    let mut h: Harness<'static, App> = Harness::builder().with_size(vec2(900.0, 700.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        // The app's own frame, whose title bar the window is moved and docked by.
        use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
        let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
        let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
        PhotocraftApp::setup_window(&cc.egui_ctx, crate::theme::AppTheme::pro(), Decision { frame, overridden: None, desktop }, None);
        cc.egui_ctx.set_embed_viewports(false);
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.background_jobs = false;
        // Closing, Shown and Docked, in that order: Shown and Closing float together as tabs, Shown in front.
        for name in ["Closing", "Shown", "Docked"] {
            app.run("file.new", json!({"width": 200, "height": 150, "name": name})).unwrap();
        }
        app.sync_views();
        let ids: Vec<DocId> = app.session.documents().iter().map(|st| st.doc.id).collect();
        assert!(app.ui.document_windows.float(&ids[0], window_rect()).is_some(), "Closing floats");
        crate::canvas::document_windows::join_active_window(&mut app, ids[0], &[ids[1]]);
        app.session.set_active(1);
        app
    });
    let steps = |h: &mut Harness<'static, App>, n: usize| {
        for _ in 0..n {
            let id = *host.borrow().nodes.keys().next().unwrap_or(&ViewportId::ROOT);
            let infos = host.borrow().infos(id);
            let input = h.input_mut();
            input.viewports = infos;
            input.focused = false;
            h.step();
        }
    };
    h.run_steps(2);
    steps(&mut h, 4);
    let id = *host.borrow().nodes.keys().next().expect("the floating window opened");
    let doc = |h: &Harness<'static, App>, name: &str| h.state().session.documents().iter().find(|st| st.doc.name.starts_with(name)).map(|st| st.doc.id);
    let shown = doc(&h, "Shown").expect("Shown is open");
    assert_eq!(h.state().ui.document_windows.floating[0].0.documents.len(), 2, "one window holds both tabs");

    // The OS runs the move: the window moves with the button held, onto the main window's tabs.
    let down = Arc::new(AtomicBool::new(false));
    let pointer = Rc::new(Cell::new(None::<egui::Pos2>));
    {
        let (down, pointer) = (Arc::clone(&down), Rc::clone(&pointer));
        let app = h.state_mut();
        app.services.primary_down = Some(Box::new(move || down.load(Ordering::SeqCst)));
        app.services.cursor_pos = Some(Box::new(move |_| pointer.get()));
    }
    let target = h.state().dock_drop_rect.expect("the main window has a place to dock");
    let grab = egui::vec2(40.0, 10.0);
    let over = Rect::from_min_size(target.center() - grab, window_rect().size());
    down.store(true, Ordering::SeqCst);
    host.borrow_mut().moved = Some(over);
    pointer.set(Some(over.min + grab));
    steps(&mut h, 2);

    // The pass the button goes up in, the closing tab's close button is pressed too.
    let close = {
        let host = host.borrow();
        let nodes = host.nodes.get(&id).expect("the window's access tree");
        let labels: Vec<String> = nodes.values().filter_map(|n| n.label().map(str::to_owned)).collect();
        nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Button && n.label().is_some_and(|l| l.contains("Close") && l.contains("Closing")))
            .map(|(node, _)| *node)
            .unwrap_or_else(|| panic!("the Closing tab has a close button: {labels:?}"))
    };
    host.borrow_mut()
        .events
        .insert(id, vec![Event::AccessKitActionRequest(ActionRequest { action: Action::Click, target_tree: TreeId::ROOT, target_node: close, data: None })]);
    down.store(false, Ordering::SeqCst);
    steps(&mut h, 1);

    let state = h.state();
    assert!(doc(&h, "Closing").is_none(), "the tab's document closed in the pass");
    assert!(state.ui.document_windows.floating.is_empty(), "the window docked in the same pass");
    assert_eq!(active(state), shown, "the document the window showed is in front");
}
