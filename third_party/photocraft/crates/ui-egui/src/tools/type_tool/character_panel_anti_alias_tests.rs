//! The Character panel's anti-aliasing select (#17958): the Type Options methods in menu order, the Windows ones after
//! a separator, showing the selected layer's method. A pick sets every selected type layer in one history step, and
//! without a type layer only the Type tool's option. Properties keeps the one select of its Type Options section.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerId;
use photocraft_doc::text::AntiAlias;
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp;

const SELECT: &str = "Anti-aliasing method";

fn new_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    app.ui.tool = crate::state::Tool::Type;
    app
}

/// Three type layers, the first two selected and Crisp; the third keeps the default method.
fn three_layers() -> (Box<PhotocraftApp>, [LayerId; 3]) {
    let mut app = new_app();
    let ids = std::array::from_fn(|i| {
        let made = app.run("type.create", json!({"text": "Abc", "font": "Inter", "size": 12 + i * 4, "x": 40, "y": 60 + i * 80})).unwrap();
        LayerId(made["layer"].as_u64().unwrap())
    });
    for id in &ids[..2] {
        app.run("type.edit", json!({"layer": id.0, "antialias": "crisp"})).unwrap();
    }
    app.run("layer.select", json!({"layer": ids[0].0, "mode": "replace"})).unwrap();
    app.run("layer.select", json!({"layer": ids[1].0, "mode": "add"})).unwrap();
    (app, ids)
}

/// The Character panel, or the Properties panel's type sections with `properties`.
fn harness(app: Box<PhotocraftApp>, properties: bool) -> Harness<'static, Box<PhotocraftApp>> {
    // Wait for the font scan: while it runs the panels repaint every 100 ms and `Harness::run` gives up.
    let _ = photocraft_text::shared();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(760.0, 1200.0)).with_max_steps(16).build_app(
        move |ui, app: &mut PhotocraftApp| {
            ui.set_width(340.0);
            if properties {
                super::type_properties(app, ui);
            } else {
                super::character_panel(app, ui, false);
            }
        },
        app,
    );
    h.run_steps(4);
    h
}

fn antialias(app: &PhotocraftApp, id: LayerId) -> AntiAlias {
    super::super::text_layer(&app.session.active().unwrap().doc, id).unwrap().antialias
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.entries().len()
}

fn shown(h: &Harness<'static, Box<PhotocraftApp>>) -> String {
    h.get_by_role_and_label(Role::ComboBox, SELECT).value().unwrap_or_default()
}

fn pick(h: &mut Harness<'static, Box<PhotocraftApp>>, method: &str) {
    h.get_by_role_and_label(Role::ComboBox, SELECT).click();
    h.run();
    h.get_by_role_and_label(Role::ListBoxOption, method).click();
    h.run();
}

#[test]
fn the_select_lists_the_methods_with_the_windows_ones_after_a_separator() {
    let (app, _) = three_layers();
    let mut h = harness(app, false);
    assert_eq!(shown(&h), "Crisp", "the selected layer's method");
    h.get_by_role_and_label(Role::ComboBox, SELECT).click();
    h.run();
    let mut rows: Vec<(String, egui::Rect)> =
        h.query_all_by_role(Role::ListBoxOption).map(|n| (n.accesskit_node().label().unwrap_or_default(), n.rect())).collect();
    rows.sort_by(|a, b| a.1.top().total_cmp(&b.1.top()));
    let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["None", "Sharp", "Crisp", "Strong", "Smooth", "Windows LCD", "Windows"]);
    // The separator has no access node: it shows as a wider gap before the Windows methods.
    let gap = |at: usize| rows[at + 1].1.top() - rows[at].1.bottom();
    assert!(gap(4) > gap(3), "a separator between Smooth and Windows LCD ({} vs {})", gap(4), gap(3));
}

#[test]
fn a_pick_sets_the_selected_type_layers_in_one_history_step() {
    let (app, ids) = three_layers();
    let untouched = antialias(&app, ids[2]);
    let steps = history(&app);
    let mut h = harness(app, false);
    pick(&mut h, "Strong");
    assert_eq!(antialias(h.state(), ids[0]), AntiAlias::Strong);
    assert_eq!(antialias(h.state(), ids[1]), AntiAlias::Strong);
    assert_eq!(antialias(h.state(), ids[2]), untouched, "an unselected type layer keeps its method");
    assert_eq!(history(h.state()), steps + 1, "one history step for the pick");
    assert_eq!(shown(&h), "Strong");
}

#[test]
fn without_a_type_layer_a_pick_sets_the_type_tool_option_only() {
    let app = new_app();
    let (steps, revision) = (history(&app), app.session.active().unwrap().revision);
    let mut h = harness(app, false);
    pick(&mut h, "Windows LCD");
    assert_eq!(h.state().ui.tool_options.type_aa, "windowsLcd");
    assert_eq!(history(h.state()), steps, "no history step");
    assert_eq!(h.state().session.active().unwrap().revision, revision, "no document edit");
    assert_eq!(shown(&h), "Windows LCD");
}

#[test]
fn properties_keeps_one_anti_aliasing_select() {
    let (app, _) = three_layers();
    let h = harness(app, true);
    assert_eq!(h.query_all_by_role_and_label(Role::ComboBox, SELECT).count(), 1);
}
