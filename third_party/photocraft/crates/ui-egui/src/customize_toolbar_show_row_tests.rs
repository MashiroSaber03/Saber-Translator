//! #20034: the Customize Toolbar dialog's "Show:" row. Four toggle buttons, all on by default and in this order, for
//! the "…" slot, the colour chips, the Quick Mask button and the Screen Mode button, each with its tooltip as its
//! accessible name and its on/off state in the accessibility tree; on, the icon sits on a filled plate, off, it stands
//! alone. Done writes the four through `edit.toolbar` with the layout; Restore Defaults turns them all on; Cancel,
//! Escape and the title bar's × keep the stored values; no history state.

use craft::ui::dialog::{DialogId, StackDialog as _};
use egui::accesskit::{Role, Toggled};
use egui::{Key, Rect};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use super::{CustomizeToolbarDialog, SHOW, ToolLists};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The four flags in the row's order.
const FLAGS: [&str; 4] = ["showMore", "showColors", "showQuickMask", "showScreenMode"];

/// The four tooltips, as the issue measured them, in the row's order.
const TIPS: [&str; 4] =
    ["Toggle showing extra tools in the last toolbar slot", "Show Foreground/Background Colors", "Show Quick Mask Mode", "Show Screen Mode"];

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

fn open(app: &mut PhotocraftApp) -> DialogId {
    let ctx = app.ctx().clone();
    let reply = crate::menus::invoke(app, &ctx, "edit.toolbar", json!({})).expect("Edit › Toolbar… opens a dialog");
    let want = reply["dialog"].as_str().expect("a dialog id").to_owned();
    app.framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).expect("the dialog is open")
}

fn lists(app: &PhotocraftApp, id: DialogId) -> ToolLists {
    app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).expect("the dialog is open").lists.clone()
}

fn edit(app: &mut PhotocraftApp, id: DialogId, change: impl FnOnce(&mut ToolLists)) {
    change(&mut app.framework.dialogs.get_mut_by_id::<CustomizeToolbarDialog>(id).expect("the dialog is open").lists);
}

fn is_open(app: &PhotocraftApp, id: DialogId) -> bool {
    app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).is_some()
}

fn confirm(app: &mut PhotocraftApp, id: DialogId) {
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

fn cancel(app: &mut PhotocraftApp, id: DialogId) {
    let ctx = app.ctx().clone();
    crate::dialogs::cancel(app, &ctx, id).unwrap();
}

fn set(app: &mut PhotocraftApp, id: DialogId, key: &str, value: Value) -> Result<(), String> {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, key, value)
}

/// The four stored Show flags, in the row's order.
fn stored(app: &PhotocraftApp) -> [bool; 4] {
    let toolbar = &app.session.prefs().toolbar;
    [toolbar.show_more, toolbar.show_colors, toolbar.show_quick_mask, toolbar.show_screen_mode]
}

/// Stores the four flags through `edit.toolbar`, as the control channel would.
fn store(app: &mut PhotocraftApp, flags: [bool; 4]) {
    let params: serde_json::Map<String, Value> = FLAGS.iter().zip(flags).map(|(flag, on)| ((*flag).to_string(), json!(on))).collect();
    app.run("edit.toolbar", Value::Object(params)).unwrap();
}

fn harness(app: Box<PhotocraftApp>) -> (H, DialogId) {
    let mut app = app;
    let id = open(&mut app);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1100.0, 900.0))
        .with_max_steps(64)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    (h, id)
}

/// The toggle named `tip`: its toggled state and where it is drawn.
fn toggle(h: &H, tip: &str) -> (Option<Toggled>, Rect) {
    let node = h.get_by_role_and_label(Role::Button, tip);
    (node.accesskit_node().toggled(), node.rect())
}

fn leaf_shapes<'a>(shape: &'a egui::Shape, out: &mut Vec<&'a egui::Shape>) {
    match shape {
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| leaf_shapes(shape, out)),
        egui::Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| leaf_shapes(&clipped.shape, out)),
        shape => out.push(shape),
    }
}

/// Whether a filled plate is painted under the toggle at `rect`: an opaque filled rectangle covering most of it.
fn plate_in(h: &H, rect: Rect) -> bool {
    let mut shapes = Vec::new();
    for clipped in &h.output().shapes {
        leaf_shapes(&clipped.shape, &mut shapes);
    }
    shapes.iter().any(|shape| match shape {
        egui::Shape::Rect(plate) => plate.fill.a() > 0 && rect.expand(1.0).contains_rect(plate.rect) && plate.rect.area() >= rect.area() * 0.6,
        _ => false,
    })
}

#[test]
fn the_row_shows_four_toggles_in_order_each_named_by_its_tooltip_and_on() {
    let (h, _) = harness(app());
    assert!(h.query_all_by_label("Show:").next().is_some(), "the row's label is shown");
    let mut last = f32::MIN;
    for tip in TIPS {
        let node = h.get_by_role_and_label(Role::Button, tip);
        assert_eq!(node.accesskit_node().toggled(), Some(Toggled::True), "{tip} reads on by default");
        let x = node.rect().center().x;
        assert!(x > last, "{tip} sits after the toggle before it");
        last = x;
    }
    assert_eq!(SHOW.map(|(flag, ..)| flag), FLAGS, "each toggle writes its own flag, in the row's order");
}

#[test]
fn each_toggle_shows_its_tooltip_on_hover() {
    let (mut h, _) = harness(app());
    for tip in TIPS {
        let at = h.get_by_role_and_label(Role::Button, tip).rect().center();
        h.hover_at(at);
        h.run_steps(60);
        // The button's own name is the tooltip text, so the hovered tooltip is a second node with it.
        assert!(h.query_all_by_label(tip).count() >= 2, "hovering shows the tooltip {tip:?}");
        h.hover_at(egui::pos2(1.0, 1.0));
        h.run_steps(60);
    }
}

#[test]
fn a_click_turns_a_toggle_off_its_plate_goes_and_done_writes_it_with_the_layout() {
    let (mut h, id) = harness(app());
    let (_, on_rect) = toggle(&h, TIPS[1]);
    assert!(plate_in(&h, on_rect), "on, the icon sits on a filled plate");
    h.get_by_role_and_label(Role::Button, TIPS[1]).click();
    h.run_steps(4);
    // The pointer leaves, so the button's hover look is not read as its state.
    h.hover_at(egui::pos2(1.0, 1.0));
    h.run_steps(4);
    let (state, rect) = toggle(&h, TIPS[1]);
    assert_eq!(state, Some(Toggled::False), "the click turned Show Foreground/Background Colors off");
    assert!(!plate_in(&h, rect), "off, the icon stands alone: the state is the plate's shape, not only a colour");
    assert!(plate_in(&h, toggle(&h, TIPS[0]).1), "the other toggles keep their plates");
    assert_eq!(stored(h.state()), [true; 4], "nothing is stored before Done");
    h.get_by_role_and_label(Role::Button, "Clear Tools").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Button, "Done").click();
    h.run_steps(4);
    assert!(!is_open(h.state(), id), "Done closed the dialog");
    assert_eq!(stored(h.state()), [true, false, true, true], "Done wrote the toggles");
    assert!(h.state().session.prefs().toolbar.layout().toolbar.is_empty(), "together with the layout");
}

#[test]
fn the_toggles_open_on_the_stored_flags_and_done_writes_all_four() {
    let mut app = app();
    store(&mut app, [false, true, false, true]);
    let id = open(&mut app);
    assert_eq!(lists(&app, id).shown(), [false, true, false, true], "the dialog opens on the stored flags");
    edit(&mut app, id, |lists| {
        lists.set_shown(0, true);
        lists.set_shown(3, false);
    });
    confirm(&mut app, id);
    assert_eq!(stored(&app), [true, true, false, false]);
}

#[test]
fn restore_defaults_turns_all_four_on_and_a_later_click_still_counts() {
    let mut app = app();
    store(&mut app, [false; 4]);
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::restore_defaults);
    assert_eq!(lists(&app, id).shown(), [true; 4], "the toggles show on at once");
    confirm(&mut app, id);
    assert_eq!(stored(&app), [true; 4], "Done wrote them on");
    // A toggle turned off after Restore Defaults stays off; the others keep Restore Defaults' on.
    store(&mut app, [false; 4]);
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::restore_defaults);
    edit(&mut app, id, |lists| lists.set_shown(2, false));
    confirm(&mut app, id);
    assert_eq!(stored(&app), [true, true, false, true]);
}

#[test]
fn the_restore_defaults_button_turns_the_toggles_on() {
    let mut app = app();
    store(&mut app, [false; 4]);
    let (mut h, _) = harness(app);
    assert!(TIPS.iter().all(|tip| toggle(&h, tip).0 == Some(Toggled::False)), "the toggles show the stored flags off");
    h.get_by_role_and_label(Role::Button, "Restore Defaults").click();
    h.run_steps(4);
    assert!(TIPS.iter().all(|tip| toggle(&h, tip).0 == Some(Toggled::True)), "Restore Defaults turned them all on");
    assert_eq!(stored(h.state()), [false; 4], "only the dialog changed");
}

#[test]
fn cancel_escape_and_the_close_button_keep_the_stored_flags() {
    // Cancel.
    let mut app = app();
    store(&mut app, [true, false, true, false]);
    let id = open(&mut app);
    edit(&mut app, id, |lists| (0..4).for_each(|at| lists.set_shown(at, at % 2 == 1)));
    cancel(&mut app, id);
    assert_eq!(stored(&app), [true, false, true, false], "Cancel kept them");
    // Escape and the title bar's ×, each after a click on every toggle.
    for close in ["Escape", "Close"] {
        let mut app = self::app();
        store(&mut app, [true, false, true, false]);
        let (mut h, id) = harness(app);
        for tip in TIPS {
            h.get_by_role_and_label(Role::Button, tip).click();
            h.run_steps(2);
        }
        assert_eq!(lists(h.state(), id).shown(), [false, true, false, true], "the clicks flipped every toggle");
        if close == "Escape" {
            h.key_press(Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Button, "Close").click();
        }
        h.run_steps(4);
        assert!(!is_open(h.state(), id), "{close} closed the dialog");
        assert_eq!(stored(h.state()), [true, false, true, false], "{close} kept the stored flags");
    }
}

#[test]
fn changing_the_toggles_adds_no_history_state() {
    let mut app = app();
    app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
    let steps = app.session.active().unwrap().history.past_len();
    let id = open(&mut app);
    edit(&mut app, id, |lists| (0..4).for_each(|at| lists.set_shown(at, false)));
    confirm(&mut app, id);
    assert_eq!(stored(&app), [false; 4]);
    assert_eq!(app.session.active().unwrap().history.past_len(), steps, "no history state");
}

#[test]
fn the_toggles_are_read_and_set_over_the_control_channel_and_bad_values_are_refused() {
    let mut app = app();
    let id = open(&mut app);
    let fields = |app: &PhotocraftApp| app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).unwrap().json_fields().unwrap();
    for flag in FLAGS {
        assert_eq!(fields(&app)[flag], true, "{flag} reads on");
    }
    set(&mut app, id, "showQuickMask", json!(false)).unwrap();
    assert_eq!(fields(&app)["showQuickMask"], false);
    for bad in [json!("no"), json!(0), Value::Null, json!([true])] {
        assert!(set(&mut app, id, "showMore", bad.clone()).is_err(), "showMore = {bad} is refused");
    }
    assert!(set(&mut app, id, "showEverything", json!(true)).is_err(), "an unknown field is refused");
    assert_eq!(lists(&app, id).shown(), [true, true, false, true], "the refused values changed nothing");
    // Restore Defaults reads all on; a toggle set after it keeps the others on.
    edit(&mut app, id, ToolLists::restore_defaults);
    assert!(FLAGS.iter().all(|flag| fields(&app)[*flag] == true));
    set(&mut app, id, "showColors", json!(false)).unwrap();
    assert_eq!(fields(&app)["restored"], false, "a toggle after Restore Defaults is the dialog's own value now");
    confirm(&mut app, id);
    assert_eq!(stored(&app), [true, false, true, true]);
}
