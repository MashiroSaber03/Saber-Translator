//! #17428: Fill › Pattern has a Script check box and list (greyed until ticked); OK with Script on opens the script's own
//! dialog and only that dialog's OK fills. Preset › Default sets the factory values, a changed value turns Preset to
//! Custom, Reset puts back the opening values, and the values are remembered per script. Cross Weave
//! (#17429) opens its own four values.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::smart_filter_dialog::tests::{cancel, confirm, newest, open_count, pass, set};

type H = Harness<'static, Box<PhotocraftApp>>;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 120, "height": 90, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app
}

fn harness(app: Box<PhotocraftApp>) -> H {
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1400.0, 900.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    h.run_steps(4);
    h
}

fn click(h: &mut H, at: egui::Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
        h.run_steps(1);
    }
}

fn past(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn alpha(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[3]
}

fn top_key(app: &PhotocraftApp) -> Option<String> {
    app.framework.dialogs.open_dialogs().pop().and_then(|d| d.key)
}

fn field(app: &PhotocraftApp, key: &str) -> Option<f64> {
    app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(app))?.fields().number(key)
}

fn text(app: &PhotocraftApp, key: &str) -> Option<String> {
    app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(app))?.fields().text(key).map(str::to_string)
}

/// Opens Fill with Contents Pattern and Script on (`script` chosen), and presses OK.
fn fill_with_script(app: &mut PhotocraftApp, script: &str) {
    let id = super::super::fill_ui::open(app);
    set(app, id, "contents", json!("pattern"));
    set(app, id, "script", json!(true));
    set(app, id, "scriptName", json!(script));
    confirm(app, id);
    pass(app);
}

/// Whether the Script list is greyed, or `None` without one.
fn list_greyed(h: &H) -> Option<bool> {
    h.query_all_by_role(Role::ComboBox)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Script"))
        .map(|n| n.accesskit_node().is_disabled())
}

#[test]
fn ok_in_fill_opens_the_script_dialog_and_only_its_ok_fills() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "brickFill");
    assert_eq!(open_count(&app), 1, "Fill closed, the script dialog is open");
    assert_eq!(top_key(&app).as_deref(), Some("edit.fill.script.brickFill"));
    assert_eq!(past(&app), before, "nothing filled yet");
    assert_eq!(text(&app, "preset").as_deref(), Some("default"));
    assert_eq!(field(&app, "offsetBetweenRows"), Some(50.0));
    let h = harness(app);
    assert!(h.query_all_by_role(Role::Dialog).any(|n| n.accesskit_node().label().as_deref() == Some("Brick Fill")), "titled with the script's name");
    let mut app = h.into_state();
    let top = newest(&app);
    confirm(&mut app, top);
    assert_eq!(open_count(&app), 0);
    assert_eq!(past(&app), before + 1, "one history state");
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Fill"));
    assert!(alpha(&app, 3, 3) > 0.99);
}

#[test]
fn cancel_in_the_script_dialog_fills_nothing() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "brickFill");
    let top = newest(&app);
    cancel(&mut app, top);
    assert_eq!(open_count(&app), 0);
    assert_eq!(past(&app), before);
    assert_eq!(alpha(&app, 3, 3), 0.0);
}

#[test]
fn preset_default_sets_the_factory_values_and_an_edit_turns_it_custom() {
    let mut app = app();
    fill_with_script(&mut app, "brickFill");
    let id = newest(&app);
    set(&mut app, id, "spacing", json!(7));
    pass(&mut app);
    assert_eq!(text(&app, "preset").as_deref(), Some("custom"));
    set(&mut app, id, "preset", json!("default"));
    pass(&mut app);
    assert_eq!(field(&app, "spacing"), Some(0.0), "Default puts back the factory spacing");
    assert_eq!(text(&app, "preset").as_deref(), Some("default"));
}

#[test]
fn values_are_remembered_per_script_and_reset_restores_the_opening_ones() {
    let mut app = app();
    fill_with_script(&mut app, "brickFill");
    let id = newest(&app);
    set(&mut app, id, "spacing", json!(6));
    confirm(&mut app, id);
    // The next Brick Fill opens on the confirmed values.
    fill_with_script(&mut app, "brickFill");
    assert_eq!(field(&app, "spacing"), Some(6.0));
    assert_eq!(text(&app, "preset").as_deref(), Some("custom"));
    let id = newest(&app);
    set(&mut app, id, "spacing", json!(20));
    pass(&mut app);
    // Reset, clicked in the dialog, puts back the opening 6, not the factory 0.
    let mut h = harness(app);
    let reset = h.get_by_role_and_label(Role::Button, "Reset").rect().center();
    click(&mut h, reset);
    h.run_steps(3);
    assert_eq!(field(h.state(), "spacing"), Some(6.0));
    assert_eq!(open_count(h.state()), 1, "Reset keeps the dialog open");
}

#[test]
fn fill_lists_the_six_scripts_greyed_until_script_is_ticked() {
    let mut app = app();
    let id = super::super::fill_ui::open(&mut app);
    set(&mut app, id, "contents", json!("pattern"));
    let mut h = harness(app);
    assert!(!h.get_by_role_and_label(Role::CheckBox, "Script").accesskit_node().is_disabled());
    assert_eq!(list_greyed(&h), Some(true), "the list is greyed while Script is off");
    set(h.state_mut(), id, "script", json!(true));
    h.run_steps(3);
    assert_eq!(list_greyed(&h), Some(false), "ticked, the list takes input");
}

#[test]
fn the_fill_dialog_remembers_the_last_script() {
    let mut app = app();
    let id = super::super::fill_ui::open(&mut app);
    set(&mut app, id, "contents", json!("pattern"));
    set(&mut app, id, "script", json!(true));
    set(&mut app, id, "scriptName", json!("symmetryFill"));
    confirm(&mut app, id);
    pass(&mut app);
    // Symmetry Fill has no layout yet: the fill is refused as not supported instead of filling.
    assert_eq!(alpha(&app, 3, 3), 0.0);
    while open_count(&app) > 0 {
        let top = newest(&app);
        cancel(&mut app, top);
    }
    let id = super::super::fill_ui::open(&mut app);
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().clone();
    assert_eq!(fields.text("scriptName"), Some("symmetryFill"));
}

#[test]
fn a_typed_value_past_the_range_is_clamped_with_the_range_alert() {
    let mut app = app();
    fill_with_script(&mut app, "brickFill");
    let mut h = harness(app);
    let at = h
        .query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Pattern Scale")))
        .expect("the Pattern Scale field")
        .rect()
        .center();
    click(&mut h, at);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text("5".into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(4);
    let dialogs = h.state().framework.dialogs.open_dialogs();
    let message =
        dialogs.iter().find(|d| d.key.as_deref() == Some("alert")).and_then(|d| d.fields.as_ref()?.get("message").and_then(Value::as_str).map(str::to_string));
    assert!(message.as_deref().is_some_and(|m| m.contains("Closest value inserted")), "{message:?}");
    let script = dialogs.iter().find(|d| d.key.as_deref() == Some("edit.fill.script.brickFill")).map(|d| d.id).unwrap();
    assert_eq!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(script).unwrap().fields().number("patternScale"), Some(1.25));
}

#[test]
fn cross_weave_opens_its_dialog_with_its_four_values() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "crossWeave");
    assert_eq!(top_key(&app).as_deref(), Some("edit.fill.script.crossWeave"));
    for (key, default) in [("patternScale", 1.0), ("spacing", 0.0), ("colorRandomness", 0.05), ("brightnessRandomness", 0.1)] {
        assert_eq!(field(&app, key), Some(default), "{key}");
    }
    let h = harness(app);
    assert!(h.query_all_by_role(Role::Dialog).any(|n| n.accesskit_node().label().as_deref() == Some("Cross Weave")), "titled with the script's name");
    // Each value's field and its range, top to bottom; Brick Fill's row offset and angle are not there.
    let fields: Vec<(String, Option<f64>, Option<f64>)> = h
        .query_all_by_role(Role::SpinButton)
        .filter_map(|n| {
            let node = n.accesskit_node();
            Some((node.label()?.to_string(), node.min_numeric_value(), node.max_numeric_value()))
        })
        .collect();
    let labels: Vec<&str> = fields.iter().map(|(l, _, _)| l.as_str()).collect();
    let order = ["Pattern Scale", "Spacing", "Color randomness", "Brightness randomness"];
    let at: Vec<Option<usize>> = order.iter().map(|o| labels.iter().position(|l| l.starts_with(o))).collect();
    assert!(at.iter().all(Option::is_some) && at.windows(2).all(|w| w[0] < w[1]), "{labels:?}");
    assert!(!labels.iter().any(|l| l.starts_with("Offset between rows") || l.starts_with("Pattern rotate angle")), "{labels:?}");
    let range = |name: &str| fields.iter().find(|(l, _, _)| l.starts_with(name)).map(|(_, lo, hi)| (*lo, *hi));
    assert_eq!(range("Pattern Scale"), Some((Some(0.1), Some(1.25))));
    assert_eq!(range("Color randomness"), Some((Some(0.0), Some(1.0))));
    assert_eq!(range("Brightness randomness"), Some((Some(0.0), Some(1.0))));
    let spacing = range("Spacing").unwrap();
    assert!(spacing.0.is_some_and(|lo| lo < 0.0) && spacing.1.is_some_and(|hi| hi > 0.0), "tiles may overlap or stand apart: {spacing:?}");
    // OK fills once, as "Fill".
    let mut app = h.into_state();
    let top = newest(&app);
    confirm(&mut app, top);
    assert_eq!(past(&app), before + 1);
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Fill"));
}

#[test]
fn cancel_in_cross_weave_fills_nothing() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "crossWeave");
    let top = newest(&app);
    cancel(&mut app, top);
    assert_eq!(open_count(&app), 0);
    assert_eq!(past(&app), before);
}

/// Whether the Max distance from path field of the open script dialog is greyed.
fn distance_greyed(app: Box<PhotocraftApp>) -> (bool, Box<PhotocraftApp>) {
    let h = harness(app);
    let field = h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Max distance from path")));
    let greyed = field.expect("the Max distance from path field").accesskit_node().is_disabled();
    (greyed, h.into_state())
}

/// Whether any pixel of row `y` of the active layer is painted.
fn row_painted(app: &PhotocraftApp, y: i32) -> bool {
    (0..120).any(|x| alpha(app, x, y) > 0.0)
}

#[test]
fn random_fill_greys_max_distance_without_a_selected_path_and_keeps_to_the_selected_one() {
    // #17431: no selected path: the field is greyed and the tiles spread over the whole layer.
    let mut app = app();
    app.run("path.set", json!({"name": "Line", "path": {"subpaths": [{"closed": false, "knots": [[10, 45], [110, 45]]}]}})).unwrap();
    app.ui.selected_path = None;
    fill_with_script(&mut app, "randomFill");
    assert_eq!(top_key(&app).as_deref(), Some("edit.fill.script.randomFill"));
    assert_eq!(field(&app, "density"), Some(2.0));
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(&app)).unwrap().fields().clone();
    assert_eq!(fields.bool("rotatePattern"), Some(true), "Rotate pattern is a ticked check box");
    let (greyed, mut app) = distance_greyed(app);
    assert!(greyed, "greyed without a selected path");
    let id = newest(&app);
    set(&mut app, id, "density", json!(10));
    confirm(&mut app, id);
    assert!(row_painted(&app, 3) && row_painted(&app, 87), "over the whole layer");
    // The selected path enables the field and keeps the tiles near it.
    let mut app = self::app();
    app.run("path.set", json!({"name": "Line", "path": {"subpaths": [{"closed": false, "knots": [[10, 45], [110, 45]]}]}})).unwrap();
    app.ui.selected_path = Some("Line".into());
    fill_with_script(&mut app, "randomFill");
    let (greyed, mut app) = distance_greyed(app);
    assert!(!greyed, "enabled with a selected path");
    let id = newest(&app);
    set(&mut app, id, "maxDistanceFromPath", json!(0));
    confirm(&mut app, id);
    assert!(row_painted(&app, 45), "on the path");
    assert!(!row_painted(&app, 3) && !row_painted(&app, 87), "nothing far from the path");
}

#[test]
fn cancel_in_random_fill_leaves_no_history_state() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "randomFill");
    let top = newest(&app);
    cancel(&mut app, top);
    assert_eq!(open_count(&app), 0);
    assert_eq!(past(&app), before);
}

#[test]
fn spiral_has_the_keep_upright_check_box_and_its_ok_fills_with_it() {
    let mut app = app();
    let before = past(&app);
    fill_with_script(&mut app, "spiral");
    assert_eq!(top_key(&app).as_deref(), Some("edit.fill.script.spiral"));
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(&app)).unwrap().fields().clone();
    assert_eq!(fields.bool("keepUpright"), Some(false), "off by default");
    assert_eq!((field(&app, "ringSpacing"), field(&app, "patternSpacing")), (Some(0.0), Some(0.0)));
    let mut h = harness(app);
    assert!(h.query_all_by_role(Role::Dialog).any(|n| n.accesskit_node().label().as_deref() == Some("Spiral")));
    let at = h.get_by_role_and_label(Role::CheckBox, "Keep pattern upright").rect().center();
    click(&mut h, at);
    h.run_steps(3);
    let mut app = h.into_state();
    assert_eq!(text(&app, "preset").as_deref(), Some("custom"), "ticking it leaves the factory values");
    let id = newest(&app);
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().clone();
    assert_eq!(super::params("spiral", &fields, &json!({}))["keepUpright"], json!(true), "the fill gets the ticked box");
    confirm(&mut app, id);
    assert_eq!(past(&app), before + 1, "one history state");
    assert!(alpha(&app, 60, 45) > 0.99, "the centre tile is painted");
    // The next Spiral opens with the box still ticked.
    fill_with_script(&mut app, "spiral");
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(&app)).unwrap().fields().clone();
    assert_eq!(fields.bool("keepUpright"), Some(true));
}

#[test]
fn place_along_path_without_a_selected_path_is_refused_without_its_dialog() {
    let mut app = app();
    app.run("path.set", json!({"name": "line", "path": {"subpaths": [{"closed": false, "knots": [[10, 45], [110, 45]]}]}})).unwrap();
    app.ui.selected_path = None;
    let before = past(&app);
    fill_with_script(&mut app, "placeAlongPath");
    assert_eq!(open_count(&app), 0, "the script dialog does not open");
    assert!(app.ui.status_error && app.ui.status.contains("No path selected"), "{}", app.ui.status);
    assert_eq!(past(&app), before, "no history state");
    assert_eq!(alpha(&app, 15, 45), 0.0, "no pixels");
}

#[test]
fn place_along_path_follows_the_selected_path_and_greys_what_a_check_box_overrides() {
    let mut app = app();
    app.run("path.set", json!({"name": "line", "path": {"subpaths": [{"closed": false, "knots": [[10, 45], [110, 45]]}]}})).unwrap();
    app.ui.selected_path = Some("line".into());
    let before = past(&app);
    fill_with_script(&mut app, "placeAlongPath");
    assert_eq!(top_key(&app).as_deref(), Some("edit.fill.script.placeAlongPath"));
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(&app)).unwrap().fields().clone();
    assert_eq!(
        (fields.bool("alternatePatterns"), fields.bool("adjustSpacingToFit"), fields.bool("skipSymbolRotation")),
        (Some(true), Some(false), Some(false))
    );
    let greyed = |h: &H, name: &str| {
        h.query_all_by_role(Role::SpinButton)
            .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with(name)))
            .unwrap_or_else(|| panic!("the {name} field"))
            .accesskit_node()
            .is_disabled()
    };
    let mut h = harness(app);
    assert!(!greyed(&h, "Spacing") && !greyed(&h, "Angle from path"));
    let id = newest(h.state());
    set(h.state_mut(), id, "adjustSpacingToFit", json!(true));
    set(h.state_mut(), id, "skipSymbolRotation", json!(true));
    h.run_steps(3);
    assert!(greyed(&h, "Spacing"), "Adjust spacing to fit greys Spacing");
    assert!(greyed(&h, "Angle from path"), "Skip symbol rotation greys Angle from path");
    let mut app = h.into_state();
    confirm(&mut app, id);
    assert_eq!(past(&app), before + 1, "one history state");
    assert!(alpha(&app, 15, 45) > 0.99, "a tile on the path");
    assert_eq!(alpha(&app, 15, 5), 0.0, "nothing away from it");
}
