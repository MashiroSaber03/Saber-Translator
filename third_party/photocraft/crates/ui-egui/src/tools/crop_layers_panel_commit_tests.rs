//! #17660: a press in the Layers panel while a crop is pending commits the crop first (history **Crop**), then acts on
//! the cropped document's rows; a right press opens no row menu, an eye toggles as its own state after the crop, a
//! press in the Opacity field commits too. Switching to the Channels tab keeps the crop pending, and without a pending
//! crop the panel works as before. While the crop is pending the panel lists Crop Preview and Background in place of
//! the layers (#17661), so a press lands on a row by its place: the second row, Background during the session, is
//! Middle's place in the cropped document's list.

use craft::behavior::geometry::CropBox;
use craft::behavior::kurbo::Rect;
use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{click, layer_id, name_point, row};
use crate::state::Tool;
use crate::{PhotocraftApp, crop_ui};

type H = Harness<'static, Box<PhotocraftApp>>;

/// 400 × 300 with Background, "Middle" and "Top" (active); the Layers panel showing.
fn harness() -> H {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Middle"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    let ctx = h.ctx.clone();
    let (r, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &r);
    h.state_mut().ui.tool = Tool::Crop;
    h.run_steps(8);
    h
}

/// Draws a pending 200 × 150 frame at the top left.
fn pend(h: &mut H) {
    h.state_mut().canvas_tools.crop.tool.crop_to(CropBox::new(Rect::new(0.0, 0.0, 200.0, 150.0), 0.0));
    h.run_steps(3);
    assert!(crop_ui::pending(h.state()), "the frame is pending");
}

/// A point on the second row while the crop is pending: Background, standing in Middle's place.
fn second_row(h: &H) -> Pos2 {
    row(h, "Background").center()
}

fn width(h: &H) -> u32 {
    h.state().session.active().unwrap().doc.size.width
}

fn history(h: &H) -> Vec<String> {
    h.state().session.active().unwrap().history.entries()
}

fn active(h: &H) -> Option<String> {
    let st = h.state().session.active().unwrap();
    st.active_layer.map(|id| st.doc.layer(id).unwrap().name.clone())
}

fn visible(h: &H, name: &str) -> bool {
    let id = layer_id(h.state(), name);
    h.state().session.active().unwrap().doc.layer(id).unwrap().visible
}

/// Whether a menu is open (the row menu is the panel's "Layer" menu).
fn menu_open(h: &H) -> bool {
    h.query_all_by_role(Role::Menu).next().is_some()
}

/// A right click at `at`: hover, press, release over separate passes.
fn right_click(h: &mut H, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// The crop was committed as one **Crop** state, the last before `after` more.
fn cropped_then(h: &H, before: &[String], after: usize) {
    let now = history(h);
    assert_eq!(now.len(), before.len() + 1 + after, "one Crop state, then {after} more: {now:?}");
    assert_eq!(now[before.len()], "Crop", "{now:?}");
    assert!(width(h) < 400, "the document is cropped");
    assert!(!crop_ui::pending(h.state()), "nothing is pending");
}

#[test]
fn a_left_click_on_a_row_commits_the_crop_then_selects_the_row() {
    let mut h = harness();
    pend(&mut h);
    let before = history(&h);
    let at = second_row(&h);
    click(&mut h, at, Modifiers::NONE);
    cropped_then(&h, &before, 0);
    assert_eq!(active(&h).as_deref(), Some("Middle"));
}

#[test]
fn a_right_click_on_a_row_commits_the_crop_and_opens_no_menu() {
    let mut h = harness();
    pend(&mut h);
    let before = history(&h);
    let at = second_row(&h);
    right_click(&mut h, at);
    cropped_then(&h, &before, 0);
    assert!(!menu_open(&h), "the press that committed opens no row menu");
    assert_eq!(active(&h).as_deref(), Some("Middle"), "the row is selected");
    // The next right click opens the menu as before.
    right_click(&mut h, at);
    assert!(menu_open(&h), "a later right click opens the row menu");
}

#[test]
fn an_eye_click_commits_the_crop_then_hides_the_layer_as_its_own_state() {
    let mut h = harness();
    pend(&mut h);
    let before = history(&h);
    let eye = h.get_by_label("Visibility Background").rect().center();
    click(&mut h, eye, Modifiers::NONE);
    cropped_then(&h, &before, 1);
    assert!(!visible(&h, "Middle"), "the eye hid the layer after the crop");
}

#[test]
fn a_press_in_the_opacity_field_commits_the_crop() {
    let mut h = harness();
    pend(&mut h);
    let before = history(&h);
    let field = h.query_all_by_label("Opacity").find(|n| n.accesskit_node().role() != Role::Label).expect("the Opacity field").rect().center();
    click(&mut h, field, Modifiers::NONE);
    cropped_then(&h, &before, 0);
}

#[test]
fn switching_to_the_channels_tab_keeps_the_crop_pending() {
    let mut h = harness();
    pend(&mut h);
    let tab = h.query_all_by_label("Channels").find(|n| n.accesskit_node().role() == Role::Tab).expect("the Channels tab").rect().center();
    click(&mut h, tab, Modifiers::NONE);
    assert!(crop_ui::pending(h.state()), "the crop still waits");
    assert_eq!(width(&h), 400);
    let back = h.query_all_by_label("Layers").find(|n| n.accesskit_node().role() == Role::Tab).expect("the Layers tab").rect().center();
    click(&mut h, back, Modifiers::NONE);
    assert!(crop_ui::pending(h.state()), "the crop still waits after switching back");
}

#[test]
fn without_a_pending_crop_a_row_click_only_selects() {
    for tool in [Tool::Crop, Tool::Move] {
        let mut h = harness();
        // The untouched default frame (Crop), or another tool.
        h.state_mut().ui.tool = tool;
        h.run_steps(3);
        assert!(!crop_ui::pending(h.state()));
        let before = history(&h);
        let at = name_point(&h, "Middle");
        click(&mut h, at, Modifiers::NONE);
        assert_eq!(history(&h), before, "{tool:?}: no crop");
        assert_eq!(width(&h), 400, "{tool:?}");
        assert_eq!(active(&h).as_deref(), Some("Middle"), "{tool:?}");
    }
}
