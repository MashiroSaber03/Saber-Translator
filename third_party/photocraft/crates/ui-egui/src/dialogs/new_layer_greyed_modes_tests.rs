//! #17369, #18166: New Layer keeps every mode listed and refuses the unavailable modes in measured document types.

use craft::ui::patterns::form_dialogs::ParamKind;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::BlendMode;
use photocraft_engine::{Session, float_cmds};
use serde_json::json;

use super::{COMMAND, layer_mode_param};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const RGB_32: &[&str] = &[
    "Color Burn",
    "Linear Burn",
    "Screen",
    "Color Dodge",
    "Overlay",
    "Soft Light",
    "Hard Light",
    "Vivid Light",
    "Linear Light",
    "Pin Light",
    "Hard Mix",
    "Exclusion",
];
const LAB_8: &[&str] = &["Darken", "Color Burn", "Lighten", "Color Dodge", "Difference", "Exclusion", "Subtract", "Divide"];
// #18166: Grayscale at 8 and 16 bits; Lab 16-bit greys as Lab 8-bit.
const GRAY: &[&str] = &["Darker Color", "Lighter Color", "Hue", "Saturation", "Color", "Luminosity"];

fn document(mode: &str, depth: u32) -> Session {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth})).unwrap();
    session
}

#[test]
fn the_mode_row_greys_only_the_measured_unavailable_modes() {
    for (mode, depth, unavailable) in [
        ("rgb", 32, RGB_32),
        ("lab", 8, LAB_8),
        ("grayscale", 8, GRAY),
        ("grayscale", 16, GRAY),
        ("lab", 16, LAB_8),
        ("rgb", 8, &[][..]),
        ("rgb", 16, &[][..]),
        ("cmyk", 8, &[][..]),
        ("cmyk", 16, &[][..]),
        ("bitmap", 1, &[][..]),
    ] {
        let session = document(mode, depth);
        let row = layer_mode_param(&session.active().unwrap().doc);
        let ParamKind::Blend { modes, .. } = &row.kind else { panic!("Mode is a blend row") };
        assert_eq!(modes.len(), BlendMode::LAYER_MODES.len(), "{mode} {depth}: every mode is listed");
        for blend in BlendMode::LAYER_MODES {
            assert_eq!(row.option_enabled(blend.key()), !unavailable.contains(&blend.label()), "{mode} {depth}: {}", blend.label());
        }
    }
}

fn lab_dialog() -> H {
    let mut app = PhotocraftApp::new(document("lab", 8), crate::Services::default());
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, COMMAND, json!({})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_max_steps(64)
        .with_context(ctx)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    h
}

fn pointer_click(h: &mut H, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(3);
    }
}

fn open_mode_list(h: &mut H) {
    let pos = h.get_by_role_and_label(Role::ComboBox, "Mode").rect().center();
    pointer_click(h, pos);
}

fn assert_mode(h: &H, mode: &str) {
    assert_eq!(h.get_by_role_and_label(Role::ComboBox, "Mode").accesskit_node().value().as_deref(), Some(mode));
}

#[test]
fn the_picker_skips_an_unavailable_mode_for_pointer_arrows_and_type_ahead() {
    let mut h = lab_dialog();
    open_mode_list(&mut h);
    let darken = h.get_by_role_and_label(Role::ListBoxOption, "Darken");
    assert!(darken.accesskit_node().is_disabled());
    let pos = darken.rect().center();
    pointer_click(&mut h, pos);
    assert_mode(&h, "Normal");

    let pos = h.get_by_role_and_label(Role::ListBoxOption, "Dissolve").rect().center();
    pointer_click(&mut h, pos);
    assert_mode(&h, "Dissolve");
    open_mode_list(&mut h);
    h.key_press(Key::ArrowDown);
    h.run_steps(3);
    assert_mode(&h, "Multiply");

    h.event(Event::Text("Darken".into()));
    h.run_steps(3);
    assert_mode(&h, "Multiply");
    // Start a second search after the picker's one-second type-ahead buffer expires.
    let next_search = h.ctx.input(|input| input.time) + 1.25;
    h.input_mut().time = Some(next_search);
    h.event(Event::Text("Hue".into()));
    h.run_steps(3);
    assert_mode(&h, "Hue");
}

#[test]
fn the_new_layer_command_refuses_greyed_modes_and_keeps_other_modes_available() {
    for (mode, depth, unavailable, allowed) in [
        ("rgb", 32, RGB_32, BlendMode::LinearDodge),
        ("lab", 8, LAB_8, BlendMode::Multiply),
        ("lab", 16, LAB_8, BlendMode::Multiply),
        ("grayscale", 8, GRAY, BlendMode::Multiply),
        ("rgb", 8, &[][..], BlendMode::Overlay),
        ("rgb", 16, &[][..], BlendMode::Overlay),
        ("cmyk", 8, &[][..], BlendMode::ColorBurn),
    ] {
        let mut session = document(mode, depth);
        let snapshot = |session: &Session| {
            let state = session.active().unwrap();
            (state.doc.layers.len(), state.active_layer, state.history.past_len(), state.doc.next_layer_suggestion())
        };
        let before = snapshot(&session);
        for &blend in unavailable {
            let params = json!({"mode": blend});
            let error = session.execute(COMMAND, params.clone()).unwrap_err().to_string();
            assert!(error.contains(blend) && error.contains("not available"), "{mode} {depth}: {error}");
            assert_eq!(session.precheck(COMMAND, &params).unwrap_err().to_string(), error, "Free Transform precheck agrees");
            assert_eq!(snapshot(&session), before, "{mode} {depth}: refusing {blend} leaves the document unchanged");
        }
        session.execute(COMMAND, json!({"mode": allowed.key()})).unwrap();
        let state = session.active().unwrap();
        assert_eq!(state.doc.layer(state.active_layer.unwrap()).unwrap().blend, allowed, "{mode} {depth}");
    }
}

#[test]
fn a_refused_mode_leaves_a_pending_selection_floating() {
    let mut session = document("rgb", 32);
    session.execute(COMMAND, json!({})).unwrap();
    session.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    session.execute("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
    session.execute("select.float", json!({"dx": 4})).unwrap();
    let state = session.active().unwrap();
    let history = state.history.past_len();
    let offset = float_cmds::floating(state).unwrap().offset;

    let error = session.execute(COMMAND, json!({"mode": "Overlay", "fillNeutral": true})).unwrap_err().to_string();
    assert!(error.contains("Overlay") && error.contains("not available"), "{error}");
    let state = session.active().unwrap();
    assert_eq!(state.history.past_len(), history);
    assert_eq!(float_cmds::floating(state).unwrap().offset, offset);
}
