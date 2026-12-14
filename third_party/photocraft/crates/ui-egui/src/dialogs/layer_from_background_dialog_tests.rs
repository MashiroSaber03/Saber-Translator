//! #14819: Layer › New › Layer from Background… and a plain double-click on the Background row open the New Layer
//! dialog without its neutral-fill row; OK converts the Background with its values in one step, Cancel changes
//! nothing, and ⌥-double-click and the lock icon still convert at once.

use craft::layers::ui::panel::{ActivateOn, LayerColumn, LayerToggle, LayersEvent};
use craft::layers::ui::tree::LayerRowKey;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{BlendMode, LabelColor, Layer};
use serde_json::json;

use super::COMMAND;
use crate::PhotocraftApp;
use crate::new_layer_ui::testing::{fields, set, top};

type H = Harness<'static, Box<PhotocraftApp>>;

fn app(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 16, "depth": depth})).unwrap();
    assert!(app.session.active().unwrap().doc.background().is_some(), "the fixture starts with a Background");
    app
}

fn open(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, COMMAND, json!({})).unwrap();
}

fn harness(mut app: Box<PhotocraftApp>) -> H {
    open(&mut app);
    let ctx = app.ctx().clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_max_steps(64)
        .with_context(ctx)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    h
}

fn has_background(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.background().is_some()
}

fn bottom(app: &PhotocraftApp) -> &Layer {
    app.session.active().unwrap().doc.layers.first().unwrap()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn dialog_open(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.stack().top().is_some()
}

/// The entries of the list `combo`, top to bottom, as the arrow keys walk the open list from its first entry.
fn list_entries(h: &mut H, combo: &str) -> Vec<String> {
    let value = |h: &H| h.get_by_role_and_label(Role::ComboBox, combo).accesskit_node().value().unwrap_or_default().to_string();
    h.get_by_role_and_label(Role::ComboBox, combo).click();
    h.run_steps(3);
    let mut entries = vec![value(h)];
    for _ in 0..64 {
        h.key_press(Key::ArrowDown);
        h.run_steps(2);
        let next = value(h);
        if entries.last() == Some(&next) {
            break;
        }
        entries.push(next);
    }
    h.key_press(Key::Escape);
    h.run_steps(2);
    entries
}

#[test]
fn the_menu_entry_opens_the_reduced_dialog_with_the_defaults() {
    let mut app = app(8);
    let before = steps(&app);
    open(&mut app);
    assert!(has_background(&app), "nothing converts until OK");
    assert_eq!(steps(&app), before);
    let id = top(&app);
    let f = fields(&app, id);
    assert_eq!(f.text("name"), Some("Layer 0"));
    assert_eq!(f.text("color"), Some(LabelColor::None.id()));
    assert_eq!(f.text("mode"), Some(BlendMode::Normal.key()));
    assert_eq!(f.number("opacity"), Some(100.0));
    assert_eq!(f.bool("clipToPrevious"), Some(false));
    assert_eq!(f.bool("fillNeutral"), None, "no neutral-fill row");
    assert!(set(&mut app, id, "clipToPrevious", json!(true)).is_err(), "the clipping checkbox is greyed");
    assert!(set(&mut app, id, "fillNeutral", json!(true)).is_err(), "no neutral-fill row");

    let mut h = harness(self::app(8));
    assert!(h.query_all_by_label("New Layer").next().is_some(), "titled New Layer");
    let clip = h.get_by_role_and_label(Role::CheckBox, "Use Previous Layer to Create Clipping Mask");
    assert!(clip.accesskit_node().is_disabled(), "the clipping checkbox is greyed");
    // The Name has the focus with its whole text selected: typing replaces it.
    h.event(Event::Text("Base".into()));
    h.run_steps(3);
    let id = top(h.state());
    assert_eq!(fields(h.state(), id).text("name"), Some("Base"));
}

#[test]
fn the_color_and_mode_lists_hold_the_measured_entries_in_order() {
    let mut h = harness(app(8));
    let colors = ["None", "Red", "Orange", "Yellow", "Green", "Seafoam", "Blue", "Indigo", "Magenta", "Fuchsia", "Violet", "Gray"];
    assert_eq!(list_entries(&mut h, "Color"), colors);
    let modes: Vec<String> = BlendMode::LAYER_MODES.iter().map(|m| m.label().to_string()).collect();
    let listed = list_entries(&mut h, "Mode");
    assert_eq!(listed, modes);
    for absent in ["Pass Through", "Behind", "Clear"] {
        assert!(!listed.iter().any(|m| m == absent), "{absent} is not listed");
    }
}

#[test]
fn ok_converts_with_the_values_in_one_step_and_enter_is_ok() {
    let mut app = app(8);
    open(&mut app);
    let id = top(&app);
    set(&mut app, id, "name", json!("Base")).unwrap();
    set(&mut app, id, "color", json!("red")).unwrap();
    set(&mut app, id, "mode", json!(BlendMode::Multiply.key())).unwrap();
    set(&mut app, id, "opacity", json!(50.0)).unwrap();
    let before = steps(&app);
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(!has_background(&app), "the Background became a layer");
    assert_eq!(steps(&app), before + 1, "in one History step");
    let l = bottom(&app);
    assert_eq!((l.name.as_str(), l.label, l.blend), ("Base", LabelColor::Red, BlendMode::Multiply));
    assert!((l.opacity - 0.5).abs() < 1e-6, "{}", l.opacity);
    assert_eq!(app.session.active().unwrap().active_layer, Some(l.id), "and active");

    let mut h = harness(self::app(8));
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert!(!dialog_open(h.state()), "Enter closes the dialog");
    assert!(!has_background(h.state()), "Enter converts");
    assert_eq!(bottom(h.state()).name, "Layer 0");
}

#[test]
fn cancel_and_escape_change_nothing() {
    let mut app = app(8);
    let before = steps(&app);
    open(&mut app);
    let id = top(&app);
    set(&mut app, id, "name", json!("Base")).unwrap();
    let ctx = app.ctx().clone();
    crate::dialogs::cancel(&mut app, &ctx, id).unwrap();
    assert!(has_background(&app));
    assert_eq!(steps(&app), before);

    let mut h = harness(self::app(8));
    let before = steps(h.state());
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(!dialog_open(h.state()), "Escape closes the dialog");
    assert!(has_background(h.state()));
    assert_eq!(steps(h.state()), before);
}

#[test]
fn an_empty_name_gives_the_default_and_opacity_is_clamped() {
    for (typed, want) in [("150", 1.0), ("-5", 0.0), ("37", 0.37)] {
        let mut h = harness(app(8));
        // Empty the Name (its text is selected), then type into Opacity and press Enter.
        h.key_press(Key::Backspace);
        h.run_steps(2);
        h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
        h.run_steps(2);
        h.key_press_modifiers(Modifiers::COMMAND, Key::A);
        h.event(Event::Text(typed.into()));
        h.run_steps(2);
        h.key_press(Key::Enter);
        h.run_steps(4);
        assert!(!has_background(h.state()), "{typed}: OK converted");
        let l = bottom(h.state());
        assert_eq!(l.name, "Layer 0", "{typed}: an empty Name gives the default");
        assert!((l.opacity - want).abs() < 1e-6, "{typed} -> {}", l.opacity);
    }
    let mut f = craft::ui::patterns::form_dialogs::DialogFields::new();
    f.set("name", "");
    f.set("opacity", 150.0);
    let p = super::params(&f);
    assert_eq!(p.get("name"), None, "an empty Name leaves the command's default");
    assert_eq!(p["opacity"], json!(1.0));
}

/// In a 32-bit document the Mode list greys the twelve modes the reference application greys there.
#[test]
fn a_32_bit_document_greys_the_measured_modes() {
    const GREYED: [&str; 12] = [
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
    let mut app = app(32);
    open(&mut app);
    let id = top(&app);
    for mode in BlendMode::LAYER_MODES {
        let refused = set(&mut app, id, "mode", json!(mode.key())).is_err();
        assert_eq!(refused, GREYED.contains(&mode.label()), "{}", mode.label());
    }
}

#[test]
fn values_are_not_remembered_between_openings() {
    let mut app = app(8);
    open(&mut app);
    let id = top(&app);
    set(&mut app, id, "name", json!("Base")).unwrap();
    set(&mut app, id, "color", json!("red")).unwrap();
    set(&mut app, id, "mode", json!(BlendMode::Multiply.key())).unwrap();
    set(&mut app, id, "opacity", json!(50.0)).unwrap();
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    // A new Background to convert again.
    app.run("layer.new.backgroundFromLayer", json!({})).unwrap();
    assert!(has_background(&app));
    open(&mut app);
    let f = fields(&app, top(&app));
    assert_eq!(f.text("name"), Some("Layer 0"));
    assert_eq!(f.text("color"), Some(LabelColor::None.id()));
    assert_eq!(f.text("mode"), Some(BlendMode::Normal.key()));
    assert_eq!(f.number("opacity"), Some(100.0));
}

/// A plain double-click on the Background row opens the dialog; ⌥-double-click and the lock icon convert at once.
#[test]
fn a_double_click_on_the_background_row_opens_the_dialog() {
    let background = |app: &PhotocraftApp| app.session.active().unwrap().doc.layers[0].id;
    let double_click = |app: &mut PhotocraftApp, modifiers: Modifiers| {
        let ctx = app.ctx().clone();
        // The panel's activation carries no modifiers: the app reads them from this pass's input.
        let mut out = ctx.run_ui(egui::RawInput { events: vec![Event::ModifiersChanged(modifiers)], ..Default::default() }, |_| {});
        out.textures_delta.clear();
        let row = LayerRowKey::Layer(background(app));
        crate::panels::layers_events::apply_layers_events(app, &ctx, vec![LayersEvent::activate(row, ActivateOn::Row)]);
    };

    let mut app = app(8);
    double_click(&mut app, Modifiers::NONE);
    assert!(has_background(&app), "nothing converts until OK");
    let id = top(&app);
    assert_eq!(fields(&app, id).text("name"), Some("Layer 0"), "the New Layer dialog is open");
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    assert!(!has_background(&app));

    let mut alt = self::app(8);
    double_click(&mut alt, Modifiers::ALT);
    assert!(!dialog_open(&alt), "no dialog");
    assert!(!has_background(&alt), "⌥-double-click converts at once");
    assert_eq!((bottom(&alt).name.as_str(), bottom(&alt).blend), ("Layer 0", BlendMode::Normal));

    let mut lock = self::app(8);
    let ctx = lock.ctx().clone();
    let toggle = LayerToggle::new(
        vec![LayerRowKey::Layer(background(&lock))],
        LayerColumn::Lock,
        craft::behavior::EditEvent::set(craft::behavior::Mixed::Mixed, true, "test".into(), None),
    );
    crate::panels::layers_events::apply_layers_events(&mut lock, &ctx, vec![LayersEvent::Toggle(toggle)]);
    assert!(!dialog_open(&lock), "no dialog");
    assert!(!has_background(&lock), "the lock icon converts at once");
}
