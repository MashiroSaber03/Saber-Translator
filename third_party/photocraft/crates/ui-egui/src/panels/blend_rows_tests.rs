//! The Layers panel's blend and opacity rows (craft-layers' `BlendRows`) as PhotoCraft applies
//! them: what the rows report becomes a canvas preview, one history step or nothing (#970,
//! #1481, #9065). How the rows look and read their input is craft-layers'.

use std::sync::Arc;

use craft::behavior::{CancelReason, EditEvent, GestureId, Mixed};
use craft::layers::ui::panel::LayersEvent;
use craft::layers::ui::rows::LayerPropertyEdit;
use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_color::BlendMode;
use photocraft_doc::{Layer, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

fn blend(e: EditEvent<String>) -> LayersEvent<LayerId> {
    LayersEvent::Properties(LayerPropertyEdit::Blend(e))
}

fn opacity(e: EditEvent<f64>) -> LayersEvent<LayerId> {
    LayersEvent::Properties(LayerPropertyEdit::Opacity(e))
}

fn key(m: BlendMode) -> String {
    m.key().to_string()
}

fn label() -> Arc<str> {
    Arc::from("Blend Mode")
}

/// The active layer after the events, each in its own pass: (blend, opacity, history steps added,
/// the blend mode the canvas previews).
#[derive(Debug, PartialEq)]
struct After {
    blend: BlendMode,
    opacity: f32,
    steps: usize,
    preview: Option<BlendMode>,
}

/// What the rows report, pass by pass, and what PhotoCraft makes of it.
#[test]
fn blend_rows_edits_become_previews_and_history_steps() {
    let g = GestureId::new(1);
    let normal = || Mixed::Same(key(BlendMode::Normal));
    type Case = (&'static str, Vec<LayersEvent<LayerId>>, After);
    let after = |blend, opacity, steps, preview| After { blend, opacity, steps, preview };
    let cases: Vec<Case> = vec![
        (
            "a mode hovered in the open list previews on the canvas, no step",
            vec![blend(EditEvent::update(g, key(BlendMode::Multiply)))],
            after(BlendMode::Normal, 1.0, 0, Some(BlendMode::Multiply)),
        ),
        (
            "the hovered mode picked: applied in one step, the preview ends",
            vec![blend(EditEvent::update(g, key(BlendMode::Multiply))), blend(EditEvent::commit(g, normal(), key(BlendMode::Multiply)))],
            after(BlendMode::Multiply, 1.0, 1, None),
        ),
        (
            "the list closed without a pick: no step, the preview ends",
            vec![blend(EditEvent::update(g, key(BlendMode::Multiply))), blend(EditEvent::cancel(g, CancelReason::Dismissed, Some(normal())))],
            after(BlendMode::Normal, 1.0, 0, None),
        ),
        (
            "each wheel notch over the closed list is one step",
            vec![
                blend(EditEvent::set(normal(), key(BlendMode::Dissolve), label(), None)),
                blend(EditEvent::set(Mixed::Same(key(BlendMode::Dissolve)), key(BlendMode::Darken), label(), None)),
            ],
            after(BlendMode::Darken, 1.0, 2, None),
        ),
        (
            "an opacity scrub is one step",
            vec![
                opacity(EditEvent::begin(g, Mixed::Same(100.0), Arc::from("Opacity"), None)),
                opacity(EditEvent::update(g, 80.0)),
                opacity(EditEvent::update(g, 55.0)),
                opacity(EditEvent::commit(g, Mixed::Same(100.0), 50.0)),
            ],
            after(BlendMode::Normal, 0.5, 1, None),
        ),
    ];
    for (case, events, want) in cases {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 32, "height": 24})).unwrap();
        let top = LayerId(s.execute("layer.new.layer", json!({"name": "top"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("edit.fill", json!({"color": "#cc3366"})).unwrap();
        let mut app = PhotocraftApp::new(s, crate::Services::default());
        let ctx = app.ctx().clone();
        let steps = app.session.active().unwrap().history.past_len();
        for event in events {
            super::layers_events::apply_layers_events(&mut app, &ctx, vec![event]);
        }
        let l: Layer = app.session.active().unwrap().doc.layer(top).unwrap().clone();
        let preview = super::blend_preview::display_doc(&mut app, 0).map(|(d, _)| d.layer(top).unwrap().blend);
        let got = After { blend: l.blend, opacity: l.opacity, steps: app.session.active().unwrap().history.past_len() - steps, preview };
        assert_eq!(got, want, "{case}");
    }
}

/// A document of `width` × `height` with one more layer, the Move tool active, in the real window.
fn harness(width: u32, height: u32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": width, "height": height})).unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        app.ui.tool = Tool::Move;
        app
    });
    h.run_steps(8);
    h
}

fn active_blend(h: &Harness<'_, Box<PhotocraftApp>>) -> BlendMode {
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().blend
}

fn list_open(h: &Harness<'_, Box<PhotocraftApp>>) -> bool {
    h.query_all_by_label("Multiply").next().is_some()
}

/// Opens the Layers panel's Blend Mode list with a click.
fn open_list(h: &mut Harness<'_, Box<PhotocraftApp>>) {
    let select = h
        .query_all_by_role(Role::ComboBox)
        .filter(|n| n.accesskit_node().label().as_deref() == Some("Blend Mode"))
        .map(|n| n.rect())
        .max_by(|a, b| a.top().total_cmp(&b.top()))
        .expect("the Layers panel's Blend Mode select");
    crate::layers_panel_nodes::click(h, select.center(), Modifiers::NONE);
    assert!(list_open(h), "the list is open");
}

/// With the Blend Mode list open, a letter is the list's and does not switch tools (#1481).
#[test]
#[ignore = "craft: a letter typed into an open Select list still reaches the app's egui input (consumed-chord class)"]
fn letters_in_the_open_blend_list_do_not_switch_tools() {
    let mut h = harness(64, 64);
    open_list(&mut h);
    h.key_press(egui::Key::M);
    h.event(egui::Event::Text("m".into()));
    h.run_steps(2);
    assert_eq!(h.state().ui.tool, Tool::Move, "M doesn't pick the Marquee tool");
}

/// With the Blend Mode list open, a command shortcut closes the list and runs (#9065: ⌘1, 100%, as
/// Photoshop's menus do).
#[test]
fn a_command_shortcut_closes_the_open_blend_list_and_runs() {
    let mut h = harness(3000, 2000);
    assert_ne!(h.state().ui.views[0].zoom, 1.0, "the document starts fitted, not at 100%");
    open_list(&mut h);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::Num1);
    h.run_steps(3);
    assert_eq!(h.state().ui.views[0].zoom, 1.0, "⌘1 (100%) runs with the list open");
    assert!(!list_open(&h), "and closes the list");
    assert_eq!(active_blend(&h), BlendMode::Normal, "the mode is unchanged");
}

/// The active layer's mode, its document's revision and its history steps.
fn recorded(h: &Harness<'_, Box<PhotocraftApp>>) -> (BlendMode, u64, usize) {
    let st = h.state().session.active().unwrap();
    (active_blend(h), st.revision, st.history.past_len())
}

/// The mode the canvas shows the active layer in, when it previews one.
fn previewed(h: &mut Harness<'_, Box<PhotocraftApp>>) -> Option<BlendMode> {
    let app = h.state_mut();
    let layer = app.session.active().unwrap().active_layer.unwrap();
    super::blend_preview::display_doc(app, 0).map(|(doc, _)| doc.layer(layer).unwrap().blend)
}

/// The centre of the open list's row named `label`.
fn option(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> egui::Pos2 {
    h.query_all_by_label(label)
        .find(|n| n.accesskit_node().role() == Role::ListBoxOption)
        .map(|n| n.rect().center())
        .unwrap_or_else(|| panic!("the open list's {label:?} row"))
}

/// A mode hovered in the open list shows on the canvas for as long as the pointer rests on it, not
/// one frame; the canvas version invalidates for each previewed mode, and it changes neither the
/// document nor its history until a click picks it, which is one step (#970, #22767).
#[test]
fn a_hovered_blend_mode_previews_until_the_list_closes() {
    let mut h = harness(64, 64);
    let before = recorded(&h);
    let canvas_before = super::region_versions::canvas(h.state());
    open_list(&mut h);
    let multiply = option(&h, "Multiply");
    h.hover_at(multiply);
    h.run_steps(2);
    let canvas_multiply = super::region_versions::canvas(h.state());
    assert_ne!(canvas_multiply, canvas_before, "hovering a blend mode invalidates the memoized canvas");
    for nudge in [1.0, 2.0, 3.0] {
        h.hover_at(multiply + egui::vec2(nudge, 0.0));
        h.run_steps(4);
        assert_eq!(previewed(&mut h), Some(BlendMode::Multiply), "the hovered mode still shows");
    }
    assert_eq!(recorded(&h), before, "the preview changes neither the document nor its history");
    let screen = option(&h, "Screen");
    h.hover_at(screen);
    h.run_steps(4);
    assert_eq!(previewed(&mut h), Some(BlendMode::Screen), "the next hovered mode replaces it");
    assert_ne!(super::region_versions::canvas(h.state()), canvas_multiply, "switching hovered mode invalidates the canvas again");
    crate::layers_panel_nodes::click(&mut h, screen, Modifiers::NONE);
    let (blend, revision, steps) = recorded(&h);
    assert_eq!((blend, steps), (BlendMode::Screen, before.2 + 1), "the click applies the mode in one step");
    assert_ne!(revision, before.1, "and changes the document");
    assert_eq!(previewed(&mut h), None, "the preview ends with the pick");
}

/// The arrow keys in the open list preview the mode they reach as the pointer does; Escape puts the
/// document's mode back with no step, and Enter applies the reached mode in one step.
#[test]
fn arrow_keys_in_the_open_blend_list_preview_the_mode_they_reach() {
    let mut h = harness(64, 64);
    let before = recorded(&h);
    open_list(&mut h);
    for _ in 0..3 {
        h.key_press(egui::Key::ArrowDown);
        h.run_steps(1);
    }
    h.run_steps(6);
    let reached = previewed(&mut h);
    assert!(reached.is_some_and(|m| m != BlendMode::Normal), "a mode the keys reached shows, not only for a frame: {reached:?}");
    assert_eq!(recorded(&h), before, "with no step");
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(!list_open(&h), "Escape closes the list");
    assert_eq!((previewed(&mut h), recorded(&h)), (None, before), "and shows the document's mode again, with no step");

    open_list(&mut h);
    for _ in 0..3 {
        h.key_press(egui::Key::ArrowDown);
        h.run_steps(1);
    }
    h.run_steps(6);
    let reached = previewed(&mut h).expect("the keys' mode shows");
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    let (blend, _, steps) = recorded(&h);
    assert_eq!((blend, steps, previewed(&mut h)), (reached, before.2 + 1, None), "Enter applies the previewed mode in one step");
}

/// Hiding the Layers panel while a mode is previewed clears the preview so reopening the panel
/// (or opening another menu) cannot resurrect the stale mode.
#[test]
fn hiding_layers_panel_clears_blend_preview_without_resurrecting() {
    let mut h = harness(64, 64);
    open_list(&mut h);
    let multiply = option(&h, "Multiply");
    h.hover_at(multiply);
    h.run_steps(4);
    assert_eq!(previewed(&mut h), Some(BlendMode::Multiply));

    crate::panel_docking::show_panel(h.state_mut(), "layers", Some(false)).unwrap();
    h.run_steps(3);
    assert_eq!(previewed(&mut h), None, "hiding the Layers panel ends the preview");

    crate::panel_docking::show_panel(h.state_mut(), "layers", Some(true)).unwrap();
    assert_eq!(previewed(&mut h), None, "reopening the panel does not flash the old preview");
    h.run_steps(3);
    assert_eq!(previewed(&mut h), None);
}
