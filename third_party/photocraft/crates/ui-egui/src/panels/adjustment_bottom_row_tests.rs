//! The row of icon buttons that ends an adjustment layer's Properties (#18411).

use egui::accesskit::{Role, Toggled};
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{Adjustment, LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;

const ROW: [&str; 5] = ["Clip to layer below", "View previous state", "Reset to defaults", "Layer visibility", "Delete layer"];

/// The Properties panel of a new adjustment layer of `kind`, picked in the Adjustments panel over two pixel layers.
fn harness(kind: &str) -> Harness<'static, Box<PhotocraftApp>> {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 16, "height": 8})).unwrap();
    session.execute("edit.fill", json!({"color": "#b04020"})).unwrap();
    session.execute("layer.new.layer", json!({})).unwrap();
    session.execute("select.rect", json!({"x": 8, "y": 0, "width": 8, "height": 8})).unwrap();
    session.execute("edit.fill", json!({"color": "#208040"})).unwrap();
    session.execute("select.deselect", json!({})).unwrap();
    let app = PhotocraftApp::new(session, Default::default());
    let mut properties = false;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(320.0, 900.0)).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            app.frame += 1;
            properties |= app
                .session
                .active()
                .and_then(|s| s.active_layer.and_then(|id| s.doc.layer(id)))
                .is_some_and(|l| matches!(l.content, LayerContent::Adjustment(_)));
            crate::i18n::with_language(crate::i18n::Lang::EN, || {
                if properties {
                    super::properties::panel(app, ui);
                } else {
                    super::properties::adjustments::panel(app, ui);
                }
            });
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h.get_by_label(kind).click();
    h.run_steps(4);
    h
}

fn active(h: &Harness<'_, Box<PhotocraftApp>>) -> LayerId {
    h.state().session.active().unwrap().active_layer.unwrap()
}

fn adjustment(h: &Harness<'_, Box<PhotocraftApp>>, id: LayerId) -> Adjustment {
    match &h.state().session.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Adjustment(a) => a.clone(),
        other => panic!("not an adjustment layer: {}", other.kind_name()),
    }
}

fn steps(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn disabled(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> bool {
    h.get_by_role_and_label(Role::Button, label).accesskit_node().is_disabled()
}

fn toggled(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> Option<Toggled> {
    h.get_by_role_and_label(Role::Button, label).accesskit_node().toggled()
}

/// The panel ends in five icon buttons, left to right, in place of the switches; clip and visibility report their
/// state and change the layer through its properties, one history step each.
#[test]
fn the_row_replaces_the_switches_and_reports_clip_and_visibility() {
    let mut h = harness("Levels");
    let id = active(&h);
    assert!(h.query_by_role_and_label(Role::Switch, "Clip to layer below").is_none(), "no clip switch");
    assert!(h.query_by_label("Adjustment visible").is_none(), "no visibility switch");
    let rects: Vec<_> = ROW.iter().map(|l| h.get_by_role_and_label(Role::Button, l).rect()).collect();
    for pair in rects.windows(2) {
        assert!(pair[0].right() <= pair[1].left() + 0.5, "in order, left to right: {rects:?}");
        assert!((pair[0].center().y - pair[1].center().y).abs() < 1.0, "one row: {rects:?}");
    }

    let unclipped = toggled(&h, "Clip to layer below");
    let before = steps(&h);
    h.get_by_role_and_label(Role::Button, "Clip to layer below").click();
    h.run_steps(4);
    assert!(h.state().session.active().unwrap().doc.layer(id).unwrap().clipped);
    assert_eq!(steps(&h), before + 1);
    assert_ne!(toggled(&h, "Clip to layer below"), unclipped, "the clip button reports the new state");

    let shown = toggled(&h, "Layer visibility");
    h.get_by_role_and_label(Role::Button, "Layer visibility").click();
    h.run_steps(4);
    assert!(!h.state().session.active().unwrap().doc.layer(id).unwrap().visible);
    assert_eq!(steps(&h), before + 2);
    assert_ne!(toggled(&h, "Layer visibility"), shown, "the visibility button reports the new state");
}

/// View previous state and Reset are greyed until the layer changes while the panel shows it; once it did, Reset
/// returns the settings to the defaults.
#[test]
fn previous_state_and_reset_wait_for_a_change() {
    let mut h = harness("Brightness/Contrast");
    let id = active(&h);
    let defaults = adjustment(&h, id);
    assert!(disabled(&h, "View previous state") && disabled(&h, "Reset to defaults"), "greyed before any change");
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "brightness": 40})).unwrap();
    h.run_steps(4);
    assert!(!disabled(&h, "View previous state") && !disabled(&h, "Reset to defaults"), "live after a change");
    h.get_by_role_and_label(Role::Button, "Reset to defaults").click();
    h.run_steps(4);
    assert_eq!(adjustment(&h, id), defaults, "Reset restored the defaults");
}

/// Holding View previous state shows the layer's settings from when the panel started showing it; releasing shows
/// the edited result again. Nothing is recorded.
#[test]
fn holding_view_previous_state_shows_the_settings_found() {
    let mut h = harness("Brightness/Contrast");
    let id = active(&h);
    let found = adjustment(&h, id);
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "brightness": 60})).unwrap();
    h.run_steps(4);
    let edited = adjustment(&h, id);
    assert_ne!(edited, found);
    let before = steps(&h);
    let shown = |h: &mut Harness<'_, Box<PhotocraftApp>>| {
        crate::adjustment_bottom_row::display_doc(h.state_mut(), 0).map(|(doc, _)| match &doc.layer(id).unwrap().content {
            LayerContent::Adjustment(a) => a.clone(),
            _ => panic!("not an adjustment layer"),
        })
    };
    assert_eq!(shown(&mut h), None, "not held: the document shows");
    let canvas = |h: &Harness<'_, Box<PhotocraftApp>>| crate::panels::region_versions::canvas(h.state());
    let idle = canvas(&h);

    let at = h.get_by_role_and_label(Role::Button, "View previous state").rect().center();
    h.event(egui::Event::PointerMoved(at));
    h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.run_steps(3);
    assert_eq!(shown(&mut h), Some(found), "held: the settings the panel found");
    let held = canvas(&h);
    assert_ne!(held, idle, "the press moves the canvas version, so the canvas redraws");
    h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(3);
    assert_eq!(shown(&mut h), None, "released: the edited result again");
    assert_ne!(canvas(&h), held, "the release moves the canvas version again");
    assert_eq!(adjustment(&h, id), edited, "the layer keeps its settings");
    assert_eq!(steps(&h), before, "nothing recorded");
}

/// Delete removes the adjustment layer in one undo step.
#[test]
fn delete_removes_the_layer_in_one_step() {
    let mut h = harness("Curves");
    let id = active(&h);
    let before = steps(&h);
    h.get_by_role_and_label(Role::Button, "Delete layer").click();
    h.run_steps(4);
    assert!(h.state().session.active().unwrap().doc.layer(id).is_none(), "the layer is gone");
    assert_eq!(steps(&h), before + 1, "one history step");
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert!(h.state().session.active().unwrap().doc.layer(id).is_some(), "one Undo brings it back");
}
