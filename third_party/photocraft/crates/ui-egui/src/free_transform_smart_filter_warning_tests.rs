//! Free Transform over a smart object with smart filters, alone or inside a group, says first that
//! the filters are applied again when the transform is committed (#17909).

use craft::ui::dialog::{StackDialog as _, StandardPrompt};
use egui::accesskit::Role;
use egui_kittest::kittest::Queryable;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::alerts::{self, AlertOnce};
use crate::transform_tool::{SMART_FILTERS_ONE, SMART_FILTERS_PREF, SMART_FILTERS_SEVERAL};

/// A document with a filled pixel layer converted to a smart object, blurred as a smart filter when `filtered`.
fn smart_app(filtered: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 48, "height": 32})).unwrap();
    add_smart(&mut app, filtered);
    app
}

fn add_smart(app: &mut PhotocraftApp, filtered: bool) -> u64 {
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 6, "y": 4, "width": 20, "height": 14})).unwrap();
    app.run("edit.fill", json!({"color": "#2950b3"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    if filtered {
        app.run("filter.blur.gaussianBlur", json!({"radius": 2.0})).unwrap();
    }
    let state = app.session.active().unwrap();
    let id = state.active_layer.unwrap();
    let filters = match &state.doc.layer(id).unwrap().content {
        photocraft_doc::LayerContent::Smart(sm) => sm.smart_filters.len(),
        _ => panic!("the layer is a smart object"),
    };
    assert_eq!(filters > 0, filtered, "the smart object has smart filters only when asked");
    id.0
}

fn invoke(app: &mut PhotocraftApp, command: &str) -> Value {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, command, json!({})).unwrap()
}

/// The message of the open notice, if the open prompt is the smart-filter one.
fn notice(app: &PhotocraftApp) -> Option<String> {
    alerts::prompt_tagged::<AlertOnce>(app)?;
    let prompt = app.framework.dialogs.get::<StandardPrompt>()?;
    let host = app.framework.host();
    let buttons: Vec<String> = prompt.shown_buttons(host).into_iter().map(|(_, label)| label).collect();
    assert_eq!(buttons, ["OK"], "the notice has OK alone");
    Some(prompt.shown_message(host)).filter(|m| m == SMART_FILTERS_ONE || m == SMART_FILTERS_SEVERAL)
}

fn confirm(app: &mut PhotocraftApp, skip: bool) {
    let ctx = app.ctx().clone();
    let id = alerts::prompt_tagged::<AlertOnce>(app).unwrap();
    app.framework.dialogs.set_json_field(&ctx, id, "skip", json!(skip)).unwrap();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn a_filtered_smart_object_gets_the_notice_with_ok_and_an_unticked_box_and_no_history_step() {
    for command in ["edit.freeTransform", "edit.transform.scale", "edit.transform.rotate", "edit.transform.perspective"] {
        let mut app = smart_app(true);
        let before = history(&app);
        invoke(&mut app, command);
        assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_ONE), "{command} shows the one-layer notice");
        let fields = app.framework.dialogs.get::<StandardPrompt>().and_then(|p| p.json_fields()).unwrap();
        assert_eq!(fields["skip"], json!(false), "Don't show again starts unticked");
        confirm(&mut app, false);
        assert!(notice(&app).is_none(), "OK closes the notice");
        assert!(app.ui.transform.is_some(), "the box is open after OK");
        assert_eq!(history(&app), before, "the notice adds no History step");
    }
}

#[test]
fn several_layers_with_a_filtered_smart_object_get_the_several_layers_notice() {
    let mut app = smart_app(true);
    let filtered = app.session.active().unwrap().active_layer.unwrap().0;
    let plain = add_smart(&mut app, false);
    app.run("layer.select", json!({"layers": [filtered, plain]})).unwrap();
    invoke(&mut app, "edit.freeTransform");
    assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_SEVERAL));
    confirm(&mut app, false);
    assert!(app.ui.transform.as_ref().is_some_and(|t| !t.layers.is_empty()), "one box over both layers");
}

#[test]
fn unfiltered_smart_objects_and_pixel_layers_get_no_notice() {
    let mut app = smart_app(false);
    invoke(&mut app, "edit.freeTransform");
    assert!(notice(&app).is_none() && app.ui.transform.is_some());
    crate::transform_tool::cancel(&mut app);

    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#bb5522"})).unwrap();
    invoke(&mut app, "edit.freeTransform");
    assert!(notice(&app).is_none() && app.ui.transform.is_some());
}

#[test]
fn the_notice_returns_each_time_until_dismissed_and_the_warning_reset_brings_it_back() {
    let mut app = smart_app(true);
    for _ in 0..2 {
        invoke(&mut app, "edit.freeTransform");
        assert!(notice(&app).is_some(), "shown on every Free Transform while the box is unticked");
        confirm(&mut app, false);
        crate::transform_tool::cancel(&mut app);
    }
    invoke(&mut app, "edit.freeTransform");
    confirm(&mut app, true);
    crate::transform_tool::cancel(&mut app);
    assert!(alerts::dismissed(&app, SMART_FILTERS_PREF));
    invoke(&mut app, "edit.freeTransform");
    assert!(notice(&app).is_none() && app.ui.transform.is_some(), "a ticked box keeps it away");
    crate::transform_tool::cancel(&mut app);

    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    invoke(&mut app, "edit.freeTransform");
    assert!(notice(&app).is_some(), "resetting warning dialogs brings it back");
}

#[test]
fn the_engine_transform_command_shows_no_notice() {
    let mut app = smart_app(true);
    let before = history(&app);
    app.run("edit.transform", json!({"scaleX": 50.0, "scaleY": 50.0})).unwrap();
    assert!(notice(&app).is_none() && app.ui.transform.is_none());
    assert!(history(&app) > before, "the transform itself is applied");
}

#[test]
fn enter_and_escape_close_the_notice_and_leave_the_box_open() {
    for key in [egui::Key::Enter, egui::Key::Escape] {
        let app = smart_app(true);
        let mut h = egui_kittest::Harness::builder()
            .with_context(app.ctx().clone())
            .with_size(egui::vec2(1400.0, 900.0))
            .with_max_steps(64)
            .with_step_dt(1.0 / 60.0)
            .build_eframe(move |cc| {
                PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
                app
            });
        h.run_steps(4);
        let ctx = h.ctx.clone();
        crate::menus::invoke(h.state_mut(), &ctx, "edit.freeTransform", json!({})).unwrap();
        h.run_steps(4);
        let dialog = h.get_by_role(Role::Dialog);
        let _ = dialog.get_by_label_contains(SMART_FILTERS_ONE);
        let _ = dialog.get_by_role_and_label(Role::Button, "OK");
        let _ = dialog.get_by_role_and_label(Role::CheckBox, "Don't show again");
        h.key_press(key);
        h.run_steps(4);
        assert!(notice(h.state()).is_none(), "{key:?} closes the notice");
        assert!(h.state().ui.transform.is_some(), "{key:?} leaves the box open");
    }
}

/// The selected layer, put in a new group: the group's id.
fn group_active(app: &mut PhotocraftApp) -> u64 {
    app.run("layer.groupLayers", json!({})).unwrap();
    let st = app.session.active().unwrap();
    let g = st.active_layer.unwrap();
    assert!(st.doc.layer(g).is_some_and(|l| l.is_group()), "the active layer is the new group");
    g.0
}

#[test]
fn a_group_and_its_filtered_smart_object_selected_together_get_the_notice() {
    let mut app = smart_app(true);
    let filtered = app.session.active().unwrap().active_layer.unwrap().0;
    let group = group_active(&mut app);
    app.run("layer.select", json!({"layers": [group, filtered]})).unwrap();
    invoke(&mut app, "edit.freeTransform");
    assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_SEVERAL), "the box moves the filtered child with its group");
}

#[test]
fn a_group_holding_a_filtered_smart_object_gets_the_notice_however_deep() {
    let mut app = smart_app(true);
    let group = group_active(&mut app);
    invoke(&mut app, "edit.freeTransform");
    assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_SEVERAL), "the group alone");
    confirm(&mut app, false);
    crate::transform_tool::cancel(&mut app);

    app.run("layer.select", json!({"layer": group})).unwrap();
    let outer = group_active(&mut app);
    assert_ne!(outer, group);
    invoke(&mut app, "edit.freeTransform");
    assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_SEVERAL), "a group nested in the selected group");
}

#[test]
fn a_group_of_pixel_layers_and_unfiltered_smart_objects_gets_no_notice() {
    let mut app = smart_app(false);
    let smart = app.session.active().unwrap().active_layer.unwrap().0;
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#bb5522"})).unwrap();
    let pixels = app.session.active().unwrap().active_layer.unwrap().0;
    app.run("layer.select", json!({"layers": [smart, pixels]})).unwrap();
    group_active(&mut app);
    invoke(&mut app, "edit.freeTransform");
    assert!(notice(&app).is_none() && app.ui.transform.is_some());
}

/// A drag on a corner of the Move tool's transform controls (Show Transform Controls on) over a filtered smart object
/// scales the box as the drag goes, and the notice comes once the button is let go, not in the middle of the press.
#[test]
fn a_move_controls_handle_drag_on_a_filtered_smart_object_completes_and_then_shows_the_notice() {
    use crate::canvas::testing::control;
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 700, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 700, "height": 400})).unwrap();
    app.run("edit.fill", json!({"color": "#2950b3"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app.run("filter.blur.gaussianBlur", json!({"radius": 2.0})).unwrap();
    app.sync_views();
    crate::canvas::testing::window(&mut app, egui::vec2(1400.0, 900.0));
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    let set = control(&mut app, "ui.set", json!({"tool": "Move", "moveShowTransform": true, "zoom": 1.0, "center": [500, 350]}));
    assert_eq!(set["ok"], true, "{set}");
    let steps = history(&app);
    let pointer = |app: &mut PhotocraftApp, kind: &str, at: [f64; 2]| {
        let reply = control(app, "ui.pointer", json!({"events": [{"kind": kind, "x": at[0], "y": at[1]}]}));
        assert_eq!(reply["ok"], true, "{kind}: {reply}");
    };
    let quad = |app: &PhotocraftApp| app.ui.transform.as_ref().expect("a Free Transform session is open").session.quad();
    pointer(&mut app, "down", [800.0, 500.0]);
    pointer(&mut app, "move", [750.0, 470.0]);
    let started = quad(&app);
    assert!(notice(&app).is_none(), "no modal opens while the press that opened the box is held");
    pointer(&mut app, "move", [700.0, 440.0]);
    pointer(&mut app, "up", [700.0, 440.0]);
    let dragged = quad(&app);
    assert_ne!(dragged, started, "the drag carried on in the session's box");
    assert!(dragged[2].x < started[2].x && dragged[2].y < started[2].y, "the corner followed the pointer: {started:?} -> {dragged:?}");
    assert!(!crate::canvas::testing::in_gesture(&app), "the release ended the gesture");
    assert_eq!(notice(&app).as_deref(), Some(SMART_FILTERS_ONE), "the notice comes when the button is let go");
    confirm(&mut app, false);
    assert!(notice(&app).is_none(), "OK closes the notice");
    assert_eq!(quad(&app), dragged, "OK leaves the box where the drag left it");
    assert_eq!(history(&app), steps, "neither the notice nor the preview adds a History step");
}
