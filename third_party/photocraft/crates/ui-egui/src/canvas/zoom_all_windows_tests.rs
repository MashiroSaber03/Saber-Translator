//! #12067 exercises the Zoom tool's Zoom All Windows through the application window.

use craft::behavior::canvas::ZoomScheme;
use craft::ui::canvas::ToolHost;
use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, PointerButton, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::canvas::document_display::CanvasHost;
use crate::state::{Tool, ToolOptions};
use crate::{PhotocraftApp, Services};

type Window = Harness<'static, Box<PhotocraftApp>>;

/// The measured case: two tiled documents, a 3000 × 2000 one at 33.33 % and the active 2000 × 1500
/// one at 50 %, the Zoom tool selected.
fn window() -> Window {
    let mut window = Harness::builder().with_size(vec2(1400.0, 900.0)).with_pixels_per_point(1.0).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Services::default());
        app.background_jobs = false;
        for (name, width, height) in [("other", 3000, 2000), ("clicked", 2000, 1500)] {
            app.run("file.new", json!({"width": width, "height": height, "name": name})).unwrap();
        }
        app.ui.tool = Tool::Zoom;
        app.session.prefs.edit(|prefs| prefs.general.animated_zoom = false);
        app
    });
    window.run_steps(6);
    let ctx = window.ctx.clone();
    crate::menus::invoke(window.state_mut(), &ctx, "window.arrange.twoUpVertical", json!({})).unwrap();
    window.run_steps(6);
    for (view, (zoom, center)) in window.state_mut().ui.views.iter_mut().zip([(1.0 / 3.0, [1092.0, 1000.5]), (0.5, [1000.0, 750.0])]) {
        view.zoom = zoom;
        view.center = center;
        view.clear_pending();
    }
    window.run_steps(4);
    assert_eq!(window.state().session.active_index(), Some(1));
    window
}

fn cameras(window: &Window) -> Vec<(f32, [f32; 2])> {
    window.state().ui.views.iter().map(|view| (view.zoom, view.center)).collect()
}

fn history_lengths(window: &Window) -> Vec<usize> {
    window.state().session.documents().iter().map(|state| state.history.entries().len()).collect()
}

fn enable_zoom_all(window: &mut Window) {
    let checkbox = window.get_by_role_and_label(Role::CheckBox, "Zoom All Windows");
    assert_eq!(checkbox.accesskit_node().toggled(), Some(Toggled::False), "Zoom All Windows is off by default");
    checkbox.click();
    window.run_steps(3);
    assert!(window.state().ui.tool_options.zoom_all_windows);
    assert_eq!(window.get_by_role_and_label(Role::CheckBox, "Zoom All Windows").accesskit_node().toggled(), Some(Toggled::True));
}

/// A click without movement at the centre of the active tile.
fn click_active(window: &mut Window, modifiers: Modifiers) {
    let pos = ToolHost::shown_space(&window.ctx, CanvasHost::main(1).canvas_id()).expect("the active tile is shown").view.rect.center();
    window.event(Event::ModifiersChanged(modifiers));
    window.hover_at(pos);
    window.run_steps(2);
    window.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers });
    window.run_steps(2);
    window.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, modifiers });
    window.run_steps(3);
    window.event(Event::ModifiersChanged(Modifiers::NONE));
    window.run_steps(2);
}

/// The zoom one ladder stop from `zoom` (in when `dir` > 0) for a document of `size`.
fn stop(zoom: f32, dir: i32, size: [f64; 2]) -> f32 {
    ZoomScheme::PHOTOSHOP.step(f64::from(zoom), dir, craft::behavior::kurbo::Size::new(size[0], size[1])) as f32
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

const OTHER: [f64; 2] = [3000.0, 2000.0];
const CLICKED: [f64; 2] = [2000.0, 1500.0];

#[test]
fn checkbox_is_saved_without_history_and_a_click_steps_every_shown_view() {
    let mut window = window();
    let history = history_lengths(&window);
    enable_zoom_all(&mut window);
    let saved = serde_json::to_value(&*window.state().ui.tool_options).unwrap();
    let restored: ToolOptions = serde_json::from_value(saved).unwrap();
    assert!(restored.zoom_all_windows, "the option persists with the other tool options");
    assert_eq!(history_lengths(&window), history, "ticking the checkbox adds no history state");
    let before = cameras(&window);
    click_active(&mut window, Modifiers::NONE);
    let after = cameras(&window);
    assert!(near(after[1].0, stop(before[1].0, 1, CLICKED)), "the clicked view steps in one stop: {:?} -> {:?}", before[1], after[1]);
    assert!(near(after[0].0, stop(before[0].0, 1, OTHER)), "the other view steps in one stop: {:?} -> {:?}", before[0], after[0]);
    assert!(after[0].0 > before[0].0 && after[1].0 > before[1].0, "both views zoom in");
    assert!((after[0].0 - 0.5).abs() < 1e-3 && (after[1].0 - 2.0 / 3.0).abs() < 1e-3, "33.33 % -> 50 % and 50 % -> 66.67 %: {after:?}");
    assert_eq!(after[0].1, before[0].1, "the other view keeps its own centre");
    assert_eq!(history_lengths(&window), history, "zooming adds no history state");
}

#[test]
fn alt_click_with_zoom_all_windows_steps_every_view_out() {
    let mut window = window();
    enable_zoom_all(&mut window);
    let before = cameras(&window);
    click_active(&mut window, Modifiers::ALT);
    let after = cameras(&window);
    assert!(near(after[1].0, stop(before[1].0, -1, CLICKED)) && after[1].0 < before[1].0, "the clicked view steps out: {before:?} -> {after:?}");
    assert!(near(after[0].0, stop(before[0].0, -1, OTHER)) && after[0].0 < before[0].0, "the other view steps out: {before:?} -> {after:?}");
    assert_eq!(after[0].1, before[0].1, "the other view keeps its own centre");
}

#[test]
fn with_zoom_all_windows_off_a_click_or_shift_click_zooms_only_the_clicked_view() {
    for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
        let mut window = window();
        let before = cameras(&window);
        click_active(&mut window, modifiers);
        let after = cameras(&window);
        assert!(after[1].0 > before[1].0, "{modifiers:?}: the clicked view zooms in");
        assert_eq!(after[0], before[0], "{modifiers:?}: the other view stays");
        assert!(!window.state().ui.tool_options.zoom_all_windows, "{modifiers:?}: Shift does not turn the option on");
    }
}

#[test]
fn a_view_at_its_limit_stays_while_the_others_step() {
    let mut window = window();
    enable_zoom_all(&mut window);
    let most = ZoomScheme::PHOTOSHOP.max_device() as f32;
    window.state_mut().ui.views[0].zoom = most;
    window.run_steps(3);
    let before = cameras(&window);
    click_active(&mut window, Modifiers::NONE);
    let after = cameras(&window);
    assert_eq!(after[0], before[0], "the view at the greatest zoom stays");
    assert!(after[1].0 > before[1].0, "the clicked view still steps in");
}

/// Two documents (400 × 300, 800 × 600), the first docked and shown, with document 1 active, and the
/// floating windows `floating` gives: (window id, document, whether the window has a view of its own).
fn floating_app(floating: &[(u64, usize, bool)]) -> Box<PhotocraftApp> {
    use craft::behavior::dock::DocumentGroup;
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    for (w, h) in [(400, 300), (800, 600)] {
        app.run("file.new", json!({"width": w, "height": h})).unwrap();
    }
    app.sync_views();
    for (view, center) in app.ui.views.iter_mut().zip([[200.0, 150.0], [400.0, 300.0]]) {
        view.zoom = 1.0;
        view.center = center;
        view.clear_pending();
    }
    let ids: Vec<_> = app.session.documents().iter().map(|state| state.doc.id).collect();
    let group = |id: u64, doc: usize| {
        let mut g = DocumentGroup::new(id, vec![ids[doc]]);
        g.shown = Some(ids[doc]);
        g
    };
    let area = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(300.0, 200.0));
    app.ui.document_windows.docked = floating.iter().all(|(_, doc, own)| *doc != 0 || *own).then(|| group(0, 0)).into_iter().collect();
    app.ui.document_windows.floating = floating.iter().map(|(id, doc, _)| (group(*id, *doc), area)).collect();
    for (id, doc, own) in floating {
        if *own {
            let mut view = app.ui.views[*doc].clone();
            view.center = [1.0, 1.0];
            app.ui.window_views.insert(*id, view);
        }
    }
    app.session.set_active(1);
    app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(800.0, 600.0));
    app
}

#[test]
fn the_other_views_follow_from_the_new_window_the_tool_ran_in() {
    // Document 1 is shown only in a New Window for Document (window 3, its own view); the tool ran there.
    let mut app = floating_app(&[(3, 1, true)]);
    let mut response = craft::ui::canvas::ToolHostResponse::default();
    response.pan = Some(craft::ui::canvas::ViewPan::new(craft::behavior::kurbo::Vec2::new(10.0, 5.0), true));
    let mut tools = std::mem::take(&mut app.canvas_tools);
    crate::canvas::tools::after_run(&mut app, &mut tools, CanvasHost { idx: 1, window: Some(3) }, &response);
    app.canvas_tools = tools;
    assert_eq!(app.ui.window_views[&3].center, [1.0, 1.0], "the window the tool ran in is not moved again");
    assert_eq!(app.ui.views[0].center, [210.0, 155.0], "the docked document follows");
}

#[test]
fn full_screen_leaves_the_put_away_floating_windows() {
    // Every document floats; full screen shows the active one in the main area and puts the windows away.
    let mut app = floating_app(&[(5, 0, false), (6, 1, false)]);
    app.ui.view.screen_mode = craft::ui::shell::ScreenMode::FullScreen;
    let mut visited = Vec::new();
    super::each_other_view(&mut app, super::Source::Main(1), |doc, _| visited.push(doc));
    assert!(!visited.contains(&Some(0)), "the hidden window's document keeps its view: {visited:?}");
    app.ui.view.screen_mode = craft::ui::shell::ScreenMode::Standard;
    let mut visited = Vec::new();
    super::each_other_view(&mut app, super::Source::Window(6), |doc, _| visited.push(doc));
    assert_eq!(visited, [Some(0)], "in Standard Screen Mode the other floating window follows");
}
