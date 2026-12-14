//! #12558: the Remove tool's options bar has the Generative AI mode button between the brushed-area
//! pair and Sample all layers, labelled with the current mode (Generative AI off by default and after
//! Reset Tool). Its popup lists Mode (Auto, Generative AI on, Generative AI off) and Generative AI
//! processing (Cloud, Device), the processing greyed while the mode is Off. No generative fill is
//! wired, so Auto and On are greyed with the reason, and every mode keeps today's `paint.remove`.

use egui::accesskit::{Role, Toggled};
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::{GenerativeMode, Tool};

const OFF: &str = "Generative AI off";
const ON: &str = "Generative AI on";
const AUTO: &str = "Auto";
const MODE: &str = "Mode";
const PROCESSING: &str = "Generative AI processing";
const CLOUD: &str = "Cloud";
const DEVICE: &str = "Device";

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 60})).unwrap();
    app.ui.tool = Tool::Remove;
    app
}

/// A settled options bar of `app`.
fn bar(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1600.0, 400.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            crate::panels::options_bar(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// The node named `label` with `role`.
fn node<'a>(h: &'a Harness<'static, Box<PhotocraftApp>>, label: &'a str, role: Role) -> egui_kittest::Node<'a> {
    h.query_all_by_label(label).find(|n| n.accesskit_node().role() == role).unwrap_or_else(|| panic!("no {role:?} named {label:?}"))
}

fn radio<'a>(h: &'a Harness<'static, Box<PhotocraftApp>>, label: &'a str) -> egui_kittest::Node<'a> {
    node(h, label, Role::RadioButton)
}

fn checked(n: &egui_kittest::Node<'_>) -> bool {
    n.accesskit_node().toggled() == Some(Toggled::True)
}

fn disabled(n: &egui_kittest::Node<'_>) -> bool {
    n.accesskit_node().is_disabled()
}

/// The bar with the mode popup opened by a click on the button named `label`.
fn opened(app: Box<PhotocraftApp>, label: &str) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = bar(app);
    node(&h, label, Role::Button).click();
    h.run_steps(4);
    h
}

#[test]
fn the_button_sits_between_the_brushed_area_pair_and_sample_all_layers() {
    let h = bar(app());
    let button = node(&h, OFF, Role::Button).rect();
    let subtract = h.query_all_by_label("Subtract from brushed area").find(|n| n.accesskit_node().role() != Role::Label).unwrap().rect();
    let sample_all = node(&h, "Sample all layers", Role::CheckBox).rect();
    assert!(subtract.right() <= button.left(), "after the brushed-area pair: {subtract:?} then {button:?}");
    assert!(button.right() <= sample_all.left(), "before Sample all layers: {button:?} then {sample_all:?}");
}

#[test]
fn the_popup_lists_mode_then_processing_in_order() {
    let h = opened(app(), OFF);
    let tops = [
        node(&h, MODE, Role::Label).rect().top(),
        radio(&h, AUTO).rect().top(),
        radio(&h, ON).rect().top(),
        radio(&h, OFF).rect().top(),
        node(&h, PROCESSING, Role::Label).rect().top(),
        radio(&h, CLOUD).rect().top(),
        radio(&h, DEVICE).rect().top(),
    ];
    assert!(tops.windows(2).all(|w| w[0] < w[1]), "Mode, Auto, On, Off, processing, Cloud, Device top to bottom: {tops:?}");
    assert!(checked(&radio(&h, OFF)), "Generative AI off is the picked mode");
    assert!(!checked(&radio(&h, AUTO)) && !checked(&radio(&h, ON)));
}

#[test]
fn auto_and_on_are_greyed_and_say_why() {
    let mut h = opened(app(), OFF);
    for label in [AUTO, ON] {
        let r = radio(&h, label);
        assert!(disabled(&r), "{label} is greyed");
        let why = r.accesskit_node().description().unwrap_or_default().to_owned();
        assert!(why.contains("not available"), "{label} says why it is greyed: {why:?}");
    }
    assert!(!disabled(&radio(&h, OFF)), "Off can be picked");
    radio(&h, ON).click();
    h.run_steps(3);
    assert_eq!(h.state().ui.tool_options.remove_generative.mode, GenerativeMode::Off, "a greyed choice takes no pick");
}

#[test]
fn processing_is_greyed_while_the_mode_is_off() {
    let h = opened(app(), OFF);
    assert!(disabled(&radio(&h, CLOUD)) && disabled(&radio(&h, DEVICE)), "Cloud and Device greyed while Off");
    assert!(disabled(&node(&h, PROCESSING, Role::Label)), "the heading greyed while Off");
    drop(h);
    // A mode set through the control channel (or a later generative fill) lifts the grey.
    let mut on = app();
    on.ui.tool_options.remove_generative.mode = GenerativeMode::On;
    let h = opened(on, ON);
    assert!(!disabled(&radio(&h, CLOUD)) && !disabled(&radio(&h, DEVICE)), "Cloud and Device live while On");
}

#[test]
fn the_button_label_follows_the_mode() {
    for (mode, label) in [(GenerativeMode::Auto, AUTO), (GenerativeMode::On, ON), (GenerativeMode::Off, OFF)] {
        let mut app = app();
        app.ui.tool_options.remove_generative.mode = mode;
        let h = bar(app);
        let _ = node(&h, label, Role::Button);
    }
}

#[test]
fn reset_tool_and_fresh_settings_give_generative_ai_off() {
    assert_eq!(crate::state::ToolOptions::default().remove_generative.mode, GenerativeMode::Off);
    // Settings written before #12558 have no such field and load as Off.
    let mut old = serde_json::to_value(crate::state::ToolOptions::default()).unwrap();
    old.as_object_mut().unwrap().remove("remove_generative");
    let loaded: crate::state::ToolOptions = serde_json::from_value(old).unwrap();
    assert_eq!(loaded.remove_generative.mode, GenerativeMode::Off);
    let mut h = bar(app());
    h.state_mut().ui.tool_options.remove_generative.mode = GenerativeMode::Auto;
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "tool.reset", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.remove_generative.mode, GenerativeMode::Off, "Reset Tool restores Off");
    let _ = node(&h, OFF, Role::Button);
}

#[test]
fn the_mode_is_readable_through_the_control_channel() {
    let mut app = app();
    let ctx = app.ctx().clone();
    let (req, _rx) = crate::control::ControlRequest::new("ui.inspect", json!({}));
    let crate::control::Reply::Done(v) = crate::control::handle(&mut app, &ctx, &req) else { panic!("ui.inspect answers at once") };
    let mode = v.pointer("/result/toolOptions/remove_generative/mode").or_else(|| v.pointer("/toolOptions/remove_generative/mode"));
    assert_eq!(mode, Some(&json!("Off")), "ui.inspect reports the mode: {v}");
}

/// Whatever the mode holds, `paint.remove` gets today's params and fills alike.
#[test]
fn every_mode_keeps_todays_remove_params_and_fill() {
    let mut o = crate::state::ToolOptions::default();
    let off = super::remove_params(&o, true, false);
    assert_eq!(off, json!({"sampleAllLayers": false, "newLayer": false}));
    for mode in [GenerativeMode::Auto, GenerativeMode::On] {
        o.remove_generative.mode = mode;
        assert_eq!(super::remove_params(&o, true, false), off, "{mode:?} sends the params Off sends");
    }
    let fill = |mode: GenerativeMode| {
        let mut app = app();
        app.run("paint.pencil", json!({"points": [[0, 30], [100, 30]], "size": 200, "color": "#808080"})).unwrap();
        app.run("paint.pencil", json!({"points": [[50, 15], [50, 45]], "size": 4, "color": "#000000"})).unwrap();
        crate::paint_mouse::sync_tool_brush(&mut app);
        app.run("tools.setBrush", json!({"brush": {"size": 12.0, "hardness": 1.0}})).unwrap();
        app.ui.tool_options.remove_generative.mode = mode;
        // The stroke waits and ↩ applies it inline, as `paint.remove` with the bar's params.
        app.ui.tool_options.remove_after_each_stroke = false;
        let none = egui::Modifiers::NONE;
        tool_event(&mut app, ToolEvent::Down { x: 50.0, y: 15.0, pressure: 1.0 }, none);
        tool_event(&mut app, ToolEvent::Move { x: 50.0, y: 30.0, pressure: 1.0 }, none);
        tool_event(&mut app, ToolEvent::Move { x: 50.0, y: 45.0, pressure: 1.0 }, none);
        tool_event(&mut app, ToolEvent::Up { x: 50.0, y: 45.0 }, none);
        assert!(super::remove_pending_commit(&mut app), "the stroke waited");
        assert!(!app.ui.status_error, "{}", app.ui.status);
        let st = app.session.active().unwrap();
        let layer = st.active_layer.and_then(|id| st.doc.layer(id)).unwrap();
        let surface = layer.surface().unwrap();
        (0..60).flat_map(|y| (0..100).map(move |x| (x, y))).map(|(x, y)| surface.rgba(x, y)).collect::<Vec<_>>()
    };
    let today = fill(GenerativeMode::Off);
    assert_ne!(today[30 * 100 + 50][0], 0.0, "the Off stroke removed the dark mark");
    assert_eq!(fill(GenerativeMode::On), today, "On fills as Off does");
    assert_eq!(fill(GenerativeMode::Auto), today, "Auto fills as Off does");
}
