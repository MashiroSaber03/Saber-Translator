//! The Character panel's Language select (#17957): it sits below the OpenType row, lists its languages in alphabetical
//! order, shows the selected layers' language (mixed where they differ), and a pick sets the language of every
//! selected type layer in one history step, or the Type tool's option without one when no type layer is selected.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerId;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::app::framework::BuildApp;

const SELECT: &str = "Language";

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    app.ui.tool = crate::state::Tool::Type;
    app
}

/// A type layer with `language` (none when `None`).
fn type_layer(app: &mut PhotocraftApp, y: u32, language: Option<&str>) -> LayerId {
    let made = app.run("type.create", json!({"text": "Hello", "font": "Inter", "size": 24, "x": 40, "y": y, "language": language})).unwrap();
    LayerId(made["layer"].as_u64().unwrap())
}

/// Two type layers with the given languages, both selected.
fn two_layers(first: Option<&str>, second: Option<&str>) -> (Box<PhotocraftApp>, [LayerId; 2]) {
    let mut app = app();
    let ids = [type_layer(&mut app, 80, first), type_layer(&mut app, 200, second)];
    app.run("layer.select", json!({"layer": ids[0].0, "mode": "replace"})).unwrap();
    app.run("layer.select", json!({"layer": ids[1].0, "mode": "add"})).unwrap();
    (app, ids)
}

fn harness(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    // Wait for the font scan: while it runs the panels repaint every 100 ms and `Harness::run` gives up.
    let _ = photocraft_text::shared();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(760.0, 1400.0)).with_max_steps(16).build_app(
        move |ui, app: &mut PhotocraftApp| {
            ui.set_width(340.0);
            super::character_panel(app, ui, false);
        },
        app,
    );
    h.run_steps(4);
    h
}

fn languages(app: &PhotocraftApp, id: LayerId) -> Vec<Option<String>> {
    let text = super::super::text_layer(&app.session.active().unwrap().doc, id).unwrap();
    text.char_runs().into_iter().map(|r| r.style.language).collect()
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.entries().len()
}

fn shown(h: &Harness<'static, Box<PhotocraftApp>>) -> String {
    h.get_by_role_and_label(Role::ComboBox, SELECT).value().unwrap_or_default()
}

fn pick(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str) {
    h.get_by_role_and_label(Role::ComboBox, SELECT).click();
    h.run();
    h.get_by_role_and_label(Role::ListBoxOption, name).click();
    h.run();
}

#[test]
fn the_select_sits_below_the_opentype_row_and_lists_languages_alphabetically() {
    let (app, _) = two_layers(None, None);
    let mut h = harness(app);
    let select = h.get_by_role_and_label(Role::ComboBox, SELECT).rect();
    let opentype = h.get_by_label("Fractions").rect();
    assert!(select.top() >= opentype.bottom(), "the Language select {select:?} is below the OpenType row {opentype:?}");
    h.get_by_role_and_label(Role::ComboBox, SELECT).click();
    h.run();
    let names: Vec<String> = h.query_all_by_role(Role::ListBoxOption).filter_map(|n| n.accesskit_node().label()).collect();
    assert!(names.len() > 1, "the select lists languages: {names:?}");
    let mut sorted = names.clone();
    sorted.sort_by_key(|name| name.to_lowercase());
    assert_eq!(names, sorted, "the languages are in alphabetical order");
}

#[test]
fn a_pick_sets_the_language_of_every_selected_layer_in_one_history_step() {
    let (app, ids) = two_layers(None, Some("fr"));
    let steps = history(&app);
    let mut h = harness(app);
    let was = shown(&h);
    pick(&mut h, "German");
    for id in ids {
        let after = languages(h.state(), id);
        assert!(after.iter().all(|l| l.as_deref() == Some("de-DE")), "every run of layer {id:?} takes the pick: {after:?}");
    }
    assert_eq!(history(h.state()), steps + 1, "one history step");
    assert_ne!(shown(&h), was, "the select shows the picked language");
    assert_eq!(shown(&h), "German");
}

#[test]
fn the_select_shows_the_shared_language_and_mixed_where_the_layers_differ() {
    let same = harness(two_layers(Some("fr"), Some("fr")).0);
    assert_eq!(shown(&same), "French", "both layers' language");
    // The select draws its mixed word on the face; the accessibility value of a mixed select names no entry.
    let mixed = shown(&harness(two_layers(Some("fr"), Some("it")).0));
    assert!(!mixed.contains("French") && !mixed.contains("Italian"), "the layers' languages differ: {mixed:?}");
    let unset = shown(&harness(two_layers(None, None).0));
    assert_ne!(unset, mixed, "layers that set no language agree");
    let partly = shown(&harness(two_layers(None, Some("it")).0));
    assert_eq!(partly, mixed, "a layer with no language and one with a language differ");
}

#[test]
fn without_a_type_layer_a_pick_sets_the_tool_option_without_a_history_step() {
    let app = app();
    let steps = history(&app);
    let mut h = harness(app);
    pick(&mut h, "Catalan");
    assert_eq!(h.state().ui.tool_options.type_style_defaults.get("language"), Some(&Value::from("ca")), "the Type tool's language option");
    assert_eq!(history(h.state()), steps, "no history step");
    assert_eq!(shown(&h), "Catalan", "the select shows the tool's option");
}
