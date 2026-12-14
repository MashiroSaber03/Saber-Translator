//! #16880: the toolbar footer ends with an "Add or generate images" button. A left or right click opens a flyout
//! to its right with the single current entry "Add from device", which runs `file.placeEmbedded` exactly as
//! File > Place Embedded... does; Escape or an outside click closes it unchanged.

use super::*;
use craft::host::{PickKind, Picked, ScriptedFiles};
use egui::accesskit::{Role, Toggled};
use egui::{PointerButton, Pos2, Rect, Vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;
use std::sync::Arc;
const LABEL: &str = "Add or generate images";
const ENTRY: &str = "Add from device";
const SCREEN_MODE: &str = "Screen Mode";

/// The whole app with a small 64x64 document, the Rectangle tool picked and a scripted file service whose
/// dialogs answer `answers` in order (then Cancel).
fn harness_with(answers: impl IntoIterator<Item = Picked>) -> (Harness<'static, Box<PhotocraftApp>>, Arc<ScriptedFiles>) {
    let files = Arc::new(ScriptedFiles::answering(answers));
    let services = crate::Services { files: Some(files.clone()), ..Default::default() };
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 1100.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), services);
        app.run("file.new", json!({"width": 64, "height": 64})).expect("new document");
        app.ui.tool = crate::state::Tool::Rectangle;
        app
    });
    h.run_steps(4);
    (h, files)
}

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    harness_with([]).0
}

/// The center of the footer's "Add or generate images" button.
fn add_button_at(h: &Harness<'static, Box<PhotocraftApp>>) -> Pos2 {
    h.get_by_role_and_label(Role::Button, LABEL).rect().center()
}

/// The rect of the footer's "Add or generate images" button.
fn add_button_rect(h: &Harness<'static, Box<PhotocraftApp>>) -> Rect {
    h.get_by_role_and_label(Role::Button, LABEL).rect()
}

/// Press and release at `at` with `which` (one whole click), then settle.
fn click_at(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, which: PointerButton) {
    h.event(egui::Event::PointerMoved(at));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: at, button: which, pressed, modifiers: egui::Modifiers::NONE });
        h.run_steps(1);
    }
    h.run_steps(4);
}

fn click_left(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2) {
    click_at(h, at, PointerButton::Primary);
}

fn click_right(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2) {
    click_at(h, at, PointerButton::Secondary);
}

/// Every row of the open flyout: menu entries as the framework reports them, scoped to the popover hung from the
/// button's own rect (a wider window also holds the app's menu bar and other popovers).
fn flyout_rows(h: &Harness<'static, Box<PhotocraftApp>>, anchor: Rect) -> Vec<(String, Rect, bool)> {
    let reach = anchor.expand(240.0);
    h.query_all_by_role(Role::MenuItemCheckBox)
        .chain(h.query_all_by_role(Role::MenuItem))
        .filter(|row| reach.intersects(row.rect()))
        .map(|row| (row.accesskit_node().label().unwrap_or_default(), row.rect(), row.accesskit_node().is_disabled()))
        .collect()
}

/// The Screen Mode footer button's rect; the whole app names it by its Cycle command, the bare footer by the
/// shell's own word.
fn screen_rect(h: &Harness<'static, Box<PhotocraftApp>>) -> Rect {
    h.query_all_by_role(Role::Button)
        .find(|row| row.accesskit_node().label().is_some_and(|name| name.ends_with(SCREEN_MODE)))
        .expect("the footer's Screen Mode button")
        .rect()
}

/// The flyout's "Add from device" row, or panic: the flyout is not open without it.
fn entry_row(h: &Harness<'static, Box<PhotocraftApp>>) -> (String, Rect, bool) {
    let found = flyout_rows(h, add_button_rect(h)).into_iter().find(|(name, ..)| name == ENTRY);
    found.expect("the flyout shows an \"Add from device\" entry")
}

/// The rows of the flyout hung from the new button.
fn rows_open(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<(String, Rect, bool)> {
    flyout_rows(h, add_button_rect(h))
}

/// PNG bytes of a white `w`x`h` image, as place tests feed the scripted picker.
fn png(w: u32, h: u32) -> Vec<u8> {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": w, "height": h, "background": "white"})).unwrap();
    photocraft_io::export(&s.active().unwrap().doc, "p.png", &Default::default()).unwrap().bytes
}

/// The active document's layer count and history steps behind the head.
fn doc_state(h: &Harness<'static, Box<PhotocraftApp>>) -> (usize, usize) {
    let st = h.state().session.active().expect("the open document");
    (st.doc.layers.len(), st.history.past_len())
}

/// Inspect leaf paint shapes whether built directly or retained as a chunk.
fn leaf_shapes<'a>(shape: &'a egui::Shape, out: &mut Vec<&'a egui::Shape>) {
    match shape {
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| leaf_shapes(shape, out)),
        egui::Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| leaf_shapes(&clipped.shape, out)),
        shape => out.push(shape),
    }
}

/// The icon texture painted inside `rect` (a `Shape::Mesh` whose center sits in it).
fn icon_in(h: &Harness<'static, Box<PhotocraftApp>>, rect: Rect) -> Option<egui::TextureId> {
    let mut shapes = Vec::new();
    for clipped in &h.output().shapes {
        leaf_shapes(&clipped.shape, &mut shapes);
    }
    shapes.iter().find_map(|shape| match shape {
        egui::Shape::Mesh(mesh) if mesh.texture_id != egui::TextureId::default() && rect.contains(mesh.calc_bounds().center()) => Some(mesh.texture_id),
        _ => None,
    })
}

/// Draw the footer alone in a harness, laid out in `columns` rail columns.
fn footer_harness(columns: usize) -> Harness<'static, Box<PhotocraftApp>> {
    use crate::app::framework::BuildApp;
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).expect("new document");
    let mut h = Harness::builder().with_size(Vec2::new(260.0, 220.0)).with_max_steps(32).build_app(
        move |ui: &mut egui::Ui, app: &mut PhotocraftApp| {
            footer_now(app, ui, columns, false);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The flyout triangle the rail's tool buttons carry: the filled mark painted in the button's bottom-right corner.
fn flyout_mark_in(h: &Harness<'static, Box<PhotocraftApp>>, rect: Rect) -> bool {
    let mut shapes = Vec::new();
    for clipped in &h.output().shapes {
        leaf_shapes(&clipped.shape, &mut shapes);
    }
    let corner = Rect::from_min_max(Pos2::new(rect.max.x - 9.0, rect.max.y - 9.0), rect.max);
    shapes.iter().any(|shape| match shape {
        // The framework fills the mark as a polygon, so it reaches the output as a small tessellated mesh.
        egui::Shape::Mesh(mesh) => {
            let bounds = mesh.calc_bounds();
            bounds.width() <= 9.0 && bounds.height() <= 9.0 && corner.contains(bounds.center())
        }
        _ => false,
    })
}

/// Every shape painted around the button's bottom-right corner, to read what the button draws there.
fn shapes_near_corner(h: &Harness<'static, Box<PhotocraftApp>>, rect: Rect) -> Vec<String> {
    let mut shapes = Vec::new();
    for clipped in &h.output().shapes {
        leaf_shapes(&clipped.shape, &mut shapes);
    }
    let corner = Rect::from_min_max(Pos2::new(rect.max.x - 9.0, rect.max.y - 9.0), rect.max);
    shapes
        .iter()
        .filter(|shape| corner.intersects(shape.visual_bounding_rect()))
        .map(|shape| {
            let kind = match shape {
                egui::Shape::Mesh(_) => "Mesh",
                egui::Shape::Rect(_) => "Rect",
                egui::Shape::Path(_) => "Path",
                egui::Shape::Text(_) => "Text",
                egui::Shape::Circle(_) => "Circle",
                egui::Shape::QuadraticBezier(_) => "QuadraticBezier",
                egui::Shape::CubicBezier(_) => "CubicBezier",
                egui::Shape::Vec(_) => "Vec",
                egui::Shape::PaintChunk(_) => "PaintChunk",
                _ => "Other",
            };
            format!("{kind} {:?}", shape.visual_bounding_rect())
        })
        .collect()
}

#[test]
fn the_add_image_button_ends_the_footer_and_says_its_name() {
    let h = harness();
    let add = add_button_rect(&h);
    let screen = screen_rect(&h);
    // One column: the new button is the footer's last item, drawn below the Screen Mode button.
    assert!(add.center().y > screen.center().y, "the button sits below Screen Mode: {add:?} vs {screen:?}");
    assert!(icon_in(&h, add).is_some(), "the button paints its picture-and-plus icon");
    assert!(flyout_mark_in(&h, add), "the button carries the flyout triangle in its corner; near it: {:?}", shapes_near_corner(&h, add));
    // Hovering shows the tooltip text, drawn apart from the button.
    let mut h = h;
    h.event(egui::Event::PointerMoved(add.center()));
    h.run_steps(10);
    let mut shapes = Vec::new();
    for clipped in &h.output().shapes {
        leaf_shapes(&clipped.shape, &mut shapes);
    }
    let tip = shapes.iter().any(|shape| match shape {
        egui::Shape::Text(text) => text.galley.text().contains(LABEL) && !add.contains(text.pos),
        _ => false,
    });
    assert!(tip, "hovering the button draws the tooltip \"{LABEL}\"");
}

#[test]
fn the_button_is_the_footer_s_last_item_in_both_column_layouts() {
    for columns in [1, 2] {
        let h = footer_harness(columns);
        let add = add_button_rect(&h);
        let screen = screen_rect(&h);
        let mask = h.get_by_role_and_label(Role::Button, "Edit in Quick Mask Mode").rect();
        // The footer wraps to the rail's columns, so the new button is the last row in one column and the odd one
        // out on its own row below the pair in two columns; either way it is below Screen Mode.
        assert!(add.center().y > screen.center().y, "{columns} columns: the button is below Screen Mode: add {add:?}, screen {screen:?}");
        assert!(add.center().y > mask.center().y, "{columns} columns: it is the footer's last item: add {add:?}, mask {mask:?}, screen {screen:?}");
        if columns > 1 {
            assert_eq!(mask.center().y, screen.center().y, "{columns} columns: the first two buttons share a row: mask {mask:?}, screen {screen:?}");
        }
    }
}

#[test]
fn a_left_click_opens_a_flyout_of_one_current_entry_to_the_right() {
    let mut h = harness();
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let rows = rows_open(&h);
    assert_eq!(rows.iter().map(|(name, ..)| name.as_str()).collect::<Vec<_>>(), [ENTRY], "one entry, no stock or generation rows: {rows:?}");
    let (_, row, _) = entry_row(&h);
    let add = add_button_rect(&h);
    assert!(row.min.x >= add.max.x - 1.0, "the flyout hangs to the button's right: {row:?} vs {add:?}");
    let toggled =
        h.query_all_by_role(Role::MenuItemCheckBox).find(|r| r.accesskit_node().label().as_deref() == Some(ENTRY)).map(|r| r.accesskit_node().toggled());
    assert_eq!(toggled, Some(Some(Toggled::True)), "the entry is marked as the current one");
}

#[test]
fn a_right_click_opens_the_same_flyout() {
    let mut h = harness();
    let at = add_button_at(&h);
    click_right(&mut h, at);
    let rows = rows_open(&h);
    assert_eq!(rows.iter().map(|(name, ..)| name.as_str()).collect::<Vec<_>>(), [ENTRY], "the right click opens the same one-entry flyout: {rows:?}");
}

#[test]
fn escape_or_an_outside_click_closes_the_flyout_and_changes_nothing() {
    let mut h = harness();
    let (layers, steps) = doc_state(&h);
    let tool = h.state().ui.tool;
    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert!(!rows_open(&h).is_empty(), "the flyout is open");
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(rows_open(&h).is_empty(), "Escape closes it");
    assert_eq!(doc_state(&h), (layers, steps), "and changes no document or history");
    assert_eq!(h.state().ui.tool, tool, "and no tool");

    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert!(!rows_open(&h).is_empty(), "it opens again");
    click_left(&mut h, egui::pos2(700.0, 500.0));
    h.run_steps(4);
    assert!(rows_open(&h).is_empty(), "a click outside closes it");
    assert_eq!(doc_state(&h), (layers, steps), "and changes nothing else");
}

#[test]
fn the_entry_runs_place_embedded_as_the_file_menu_does() {
    let (mut h, files) = harness_with([Picked::Contents(vec![("one.png".into(), png(8, 6))])]);
    let (layers, steps) = doc_state(&h);
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (_, row, _) = entry_row(&h);
    click_left(&mut h, row.center());
    h.state_mut().poll_file_dialog();
    h.run_steps(6);
    assert_eq!(files.requests().iter().map(|r| r.kind).collect::<Vec<_>>(), [PickKind::OpenMany], "the same picker File > Place Embedded opens");
    // The place job runs in the background; wait for it to land.
    h.run_steps(20);
    let (new_layers, new_steps) = doc_state(&h);
    assert_eq!(new_layers, layers + 1, "the placed file adds one layer");
    assert_eq!(new_steps, steps + 1, "in one history state");
    assert_eq!(h.state().session.active().unwrap().doc.layers.last().unwrap().name, "one", "the placed layer");
}

#[test]
fn cancelling_the_file_dialog_changes_the_document_and_history_nothing() {
    let (mut h, _files) = harness_with([Picked::Cancelled]);
    let (layers, steps) = doc_state(&h);
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (_, row, _) = entry_row(&h);
    click_left(&mut h, row.center());
    h.state_mut().poll_file_dialog();
    h.run_steps(8);
    assert_eq!(doc_state(&h), (layers, steps), "Cancel leaves the document and history as they were");
}

#[test]
fn the_entry_is_disabled_when_file_place_embedded_is_disabled() {
    let mut h = harness();
    assert!(crate::menus::is_enabled(h.state(), PLACE_IMAGE), "with a file service the command is enabled");
    h.state_mut().services.files = None;
    h.run_steps(2);
    assert!(!crate::menus::is_enabled(h.state(), PLACE_IMAGE), "without one it is disabled, as in the File menu");
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (_, row, disabled) = entry_row(&h);
    assert!(disabled, "the flyout entry is disabled too");
    let (layers, steps) = doc_state(&h);
    click_left(&mut h, row.center());
    h.run_steps(4);
    assert_eq!(doc_state(&h), (layers, steps), "and clicking it runs nothing");
}

#[test]
fn opening_the_flyout_and_picking_the_entry_change_no_tool_no_options_bar_no_icon() {
    let mut h = harness();
    let icon = icon_in(&h, add_button_rect(&h)).expect("the button paints its icon");
    let bar_before = h.query_all_by_label("Rectangle Tool").count();
    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert_eq!(h.state().ui.tool, crate::state::Tool::Rectangle, "the active tool holds");
    assert_eq!(h.query_all_by_label("Rectangle Tool").count(), bar_before, "the options bar shows the same tool button");
    assert_eq!(icon_in(&h, add_button_rect(&h)), Some(icon), "the button's icon does not change while the flyout is open");
    let (_, row, _) = entry_row(&h);
    click_left(&mut h, row.center());
    assert_eq!(h.state().ui.tool, crate::state::Tool::Rectangle, "picking the entry changes no tool");
    assert_eq!(h.query_all_by_label("Rectangle Tool").count(), bar_before, "nor the options bar");
    assert_eq!(icon_in(&h, add_button_rect(&h)), Some(icon), "nor the button's icon");
}

#[test]
fn no_document_no_toolbar_and_no_add_image_button() {
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 1100.0)).with_max_steps(32).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default())
    });
    h.run_steps(4);
    assert!(h.query_all_by_label(LABEL).next().is_none(), "the toolbar is not drawn without a document, and neither is the button");
}

/// The Toolbar panel's own Show toggle: the button is drawn only where the toolbar is drawn.
#[test]
fn the_toolbar_panel_show_toggle_hides_the_button_with_the_panel() {
    let mut h = harness();
    h.state_mut().run("window.toggle.toolbar", json!({})).expect("the panel toggle runs");
    h.run_steps(4);
    assert!(h.query_all_by_label(LABEL).next().is_none(), "closing the toolbar panel hides the button too");
    h.state_mut().run("window.toggle.toolbar", json!({})).expect("the panel toggle runs again");
    h.run_steps(4);
    let _ = add_button_rect(&h);
}

#[test]
fn the_footer_buttons_keep_their_own_rects_beside_the_rail() {
    // Neighbor of the icon-reading tests: at a normal panel size the rail's last row and the footer's buttons do not
    // share rect space, so a glyph read inside a button rect is that button's own.
    let h = harness();
    let rect_of = |name: &str| h.query_all_by_role(Role::Button).find(|n| n.accesskit_node().label().as_deref() == Some(name)).expect(name).rect();
    let (edit, mask, screen, add) = (rect_of("Edit Toolbar…"), rect_of("Edit in Quick Mask Mode"), screen_rect(&h), add_button_rect(&h));
    for (name, other) in [("Quick Mask", &mask), ("Screen Mode", &screen), ("Add or generate images", &add)] {
        assert!(!edit.intersects(*other), "the rail's Edit Toolbar row keeps its rect from the {name} button: {edit:?} vs {other:?}");
    }
    assert!(!mask.intersects(screen) && !screen.intersects(add) && !mask.intersects(add), "the footer's buttons do not overlap: {mask:?} {screen:?} {add:?}");
}

#[test]
fn the_screen_mode_flyout_still_opens_beside_the_new_button() {
    // Neighbor: the Screen Mode button keeps its right-click flyout now the footer gained another button.
    let mut h = harness();
    let screen = screen_rect(&h);
    click_right(&mut h, screen.center());
    let modes = h.query_all_by_role(Role::MenuItemCheckBox).map(|row| row.accesskit_node().label().unwrap_or_default()).collect::<Vec<_>>();
    assert!(modes.iter().any(|name| name == "Standard Screen Mode"), "the Screen Mode flyout lists its modes: {modes:?}");
}

/// The whole app with the Tools palette floating: the dock measures the rail's height on every frame before it shows
/// it, so the footer runs twice in a frame and both runs see the same frame's pointer. One click opens the flyout
/// once, and one row click places one layer in one history state (#16880).
fn measuring_harness(answers: impl IntoIterator<Item = Picked>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness_with(answers).0;
    h.state_mut().run("window.panel.float", json!({"panel": "toolbar", "column": true, "x": 350.0, "y": 90.0})).expect("the Tools palette floats");
    h.run_steps(4);
    h
}

#[test]
fn one_click_opens_the_flyout_once_even_when_the_dock_measures_the_rail() {
    let mut h = measuring_harness([]);
    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert_eq!(rows_open(&h).len(), 1, "one click opens the flyout once in the real rail too");
}

#[test]
fn one_row_click_places_one_layer_even_when_the_dock_measures_the_rail() {
    let mut h = measuring_harness([Picked::Contents(vec![("one.png".into(), png(8, 6))])]);
    let (layers, steps) = doc_state(&h);
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (_, row, _) = entry_row(&h);
    click_left(&mut h, row.center());
    h.state_mut().poll_file_dialog();
    h.run_steps(20);
    let (new_layers, new_steps) = doc_state(&h);
    assert_eq!((new_layers, new_steps), (layers + 1, steps + 1), "and places exactly one layer in one history state");
}

#[test]
fn a_second_click_on_the_button_closes_the_flyout() {
    let mut h = harness();
    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert_eq!(rows_open(&h).len(), 1, "the first click opens it");
    click_left(&mut h, at);
    assert!(rows_open(&h).is_empty(), "the second click closes it");
}

#[test]
fn the_flyout_flips_to_the_left_when_the_toolbar_sits_at_the_window_s_right_edge() {
    let mut h = harness();
    h.state_mut()
        .run("window.panel.float", json!({"panel": "toolbar", "column": true, "x": 1150.0, "y": 90.0}))
        .expect("the Tools palette floats at the right edge");
    h.run_steps(4);
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (name, row, _) = entry_row(&h);
    let add = add_button_rect(&h);
    assert!(row.max.x <= add.min.x + 1.0, "the flyout hangs to the button's left so it stays in the window: {name} {row:?} vs {add:?}");
}

/// The rect the rail's own buttons were laid out in: the framework's TOOLBAR node. (The dock probe's
/// [`group_rect`](crate::panel_docking::probe::group_rect) names a tab group's panel node, which a floating palette of
/// one panel does not draw.)
fn rail_rect(h: &Harness<'static, Box<PhotocraftApp>>) -> Rect {
    h.get_by_role_and_label(Role::Toolbar, "Tools").rect()
}

#[test]
fn the_two_column_rail_footer_wraps_its_buttons_into_the_panel() {
    let mut h = harness();
    h.state_mut().run("window.panel.float", json!({"panel": "toolbar", "column": true, "x": 350.0, "y": 90.0})).expect("the Tools palette floats");
    h.run_steps(4);
    h.query_by_label("Show in two columns").expect("the floating palette's column button").click();
    h.run_steps(4);
    let rail = rail_rect(&h);
    let steps =
        h.state().ui.docking.layout().floating.iter().find(|window| window.panels().any(|panel| panel == "toolbar")).and_then(|window| window.column.steps);
    assert_eq!(steps, Some(2), "the palette really shows two columns");
    let (add, screen) = (add_button_rect(&h), screen_rect(&h));
    let mask = h.get_by_role_and_label(Role::Button, "Edit in Quick Mask Mode").rect();
    for (name, button) in [("Quick Mask", mask), ("Screen Mode", screen), ("Add or generate images", add)] {
        assert!(rail.contains(button.center()) && button.max.x <= rail.max.x + 0.5, "{name} stays inside the two-column rail: {button:?} in {rail:?}");
    }
    assert_eq!(mask.center().y, screen.center().y, "the first two buttons share the wrapped row: {mask:?} {screen:?}");
    assert!(add.center().y > screen.center().y, "the new button is the odd one out below them: {add:?} vs {screen:?}");
}

#[test]
fn the_open_flyout_greys_its_row_the_frame_the_file_menu_row_does() {
    let mut h = harness();
    let at = add_button_at(&h);
    click_left(&mut h, at);
    let (_, _, disabled) = entry_row(&h);
    assert!(!disabled, "the row is live while the File menu row is");
    h.state_mut().services.files = None;
    h.run_steps(4);
    let (_, _, disabled) = entry_row(&h);
    assert!(disabled, "and grey the very frame it goes grey, without closing and reopening the flyout");
}

#[test]
fn escape_closes_the_flyout_and_keeps_the_selection() {
    let mut h = harness();
    h.state_mut().run("select.all", json!({})).expect("a selection exists");
    h.run_steps(2);
    let (layers, steps) = doc_state(&h);
    assert!(h.state().session.active().expect("the document").doc.selection.is_some(), "Select All made a selection");
    let at = add_button_at(&h);
    click_left(&mut h, at);
    assert_eq!(rows_open(&h).len(), 1, "the flyout is open");
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(rows_open(&h).is_empty(), "Escape closes it");
    assert!(h.state().session.active().expect("the document").doc.selection.is_some(), "and the selection survives it: Escape runs no second deselect");
    assert_eq!(doc_state(&h), (layers, steps), "and nothing else changed");
}
