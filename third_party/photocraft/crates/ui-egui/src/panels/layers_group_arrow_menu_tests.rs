//! #17358: a right-click on a group's disclosure arrow selects the row and opens two entries: Close This Group (Open
//! This Group while it is closed) and Close All Other Groups, which reads Open Other Groups as soon as any other group
//! is closed. They change the disclosure state only: no history step, the document stays clean.

use craft::layers::ui::panel::{LayersEvent, MenuTarget};
use craft::layers::ui::tree::LayerRowKey;
use craft::ui::contract::Entry;
use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{LayerContent, LayerId};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{H, click, layer_id, menu_item, name_point, right_click};
use crate::panels::layers_events::apply_layers_events;
use crate::panels::layers_tree::{GROUP_OTHERS, GROUP_THIS, PhotoLayers, row_menu};

/// The id of the layer named `name` in the session's document.
fn id_of(s: &Session, name: &str) -> u64 {
    s.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == name).map(|(_, _, l)| l.id.0).unwrap()
}

/// Puts the layer named `layer` in a new group named `name`.
fn group(s: &mut Session, layer: &str, name: &str) {
    let id = id_of(s, layer);
    s.execute("layer.groupLayers", json!({"layer": id, "name": name})).unwrap();
}

/// `Group A` { a } · `Group B` { b } · `Outer` { `Inner` { c } } over the Background, every group open.
fn session() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 60, "height": 40, "background": "white"})).unwrap();
    for (layer, name) in [("a", "Group A"), ("b", "Group B"), ("c", "Inner")] {
        s.execute("layer.new.layer", json!({"name": layer})).unwrap();
        group(&mut s, layer, name);
    }
    group(&mut s, "Inner", "Outer");
    s.execute("layer.setExpanded", json!({"all": true, "expanded": true})).unwrap();
    s
}

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(session(), crate::Services::default())
}

fn open(app: &PhotocraftApp, name: &str) -> bool {
    let id = layer_id(app, name);
    matches!(&app.session.active().unwrap().doc.layer(id).unwrap().content, LayerContent::Group(g) if g.expanded)
}

fn set_open(app: &mut PhotocraftApp, name: &str, expanded: bool) {
    let id = layer_id(app, name);
    app.run("layer.setExpanded", json!({"layer": id.0, "expanded": expanded})).unwrap();
}

fn arrow(id: LayerId) -> MenuTarget<LayerId> {
    let mut target = MenuTarget::new(Some(LayerRowKey::Layer(id)));
    target.on_disclosure = true;
    target
}

fn menu_at(app: &PhotocraftApp, target: &MenuTarget<LayerId>) -> Vec<Entry<String>> {
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, target)
}

fn labels(menu: &[Entry<String>]) -> Vec<String> {
    menu.iter().map(|e| e.label().as_str().to_owned()).collect()
}

/// Whether `Group A` is open, the groups set open or closed besides, and the two entries the arrow menu then reads.
type Case = (bool, &'static [(&'static str, bool)], [&'static str; 2]);

/// The four measured cases on `Group A`, and a closed nested group counting as a closed other group.
#[test]
fn the_arrow_menu_words_follow_this_group_and_the_others() {
    let mut app = app();
    let a = layer_id(&app, "Group A");
    let cases: [Case; 5] = [
        (true, &[], ["Close This Group", "Close All Other Groups"]),
        (true, &[("Group B", false)], ["Close This Group", "Open Other Groups"]),
        (false, &[("Group B", false), ("Outer", false), ("Inner", false)], ["Open This Group", "Open Other Groups"]),
        (false, &[], ["Open This Group", "Close All Other Groups"]),
        (true, &[("Inner", false)], ["Close This Group", "Open Other Groups"]),
    ];
    for (this_open, closed, want) in cases {
        app.run("layer.setExpanded", json!({"all": true, "expanded": true})).unwrap();
        set_open(&mut app, "Group A", this_open);
        for (name, expanded) in closed {
            set_open(&mut app, name, *expanded);
        }
        let menu = menu_at(&app, &arrow(a));
        assert_eq!(labels(&menu), want, "this open: {this_open}, closed: {closed:?}");
        let values: Vec<_> = menu.iter().map(|e| e.value().cloned()).collect();
        assert_eq!(values, [Some(GROUP_THIS.to_string()), Some(GROUP_OTHERS.to_string())], "two entries, no separator");
    }
    // A closed frame is no closed other group: the command leaves frames alone, so the entry keeps closing.
    app.run("layer.setExpanded", json!({"all": true, "expanded": true})).unwrap();
    let pixels = app.run("layer.new.layer", json!({"name": "framed"})).unwrap()["layer"].as_u64().unwrap();
    // A frame takes a layer with ink: an empty one has nothing to crop its smart object to.
    app.run("edit.fill", json!({"color": "#3366cc"})).unwrap();
    let frame = app.run("layer.new.frame", json!({"x": 0, "y": 0, "width": 8, "height": 8, "layer": pixels})).unwrap()["layer"].as_u64().unwrap();
    let frame_open =
        |app: &PhotocraftApp| matches!(&app.session.active().unwrap().doc.layer(LayerId(frame)).unwrap().content, LayerContent::Group(g) if g.expanded);
    assert!(!frame_open(&app), "a frame starts as one closed row");
    assert_eq!(labels(&menu_at(&app, &arrow(a))), ["Close This Group", "Close All Other Groups"], "a closed frame is not counted");
    // The name area keeps the group's layer menu.
    let row = menu_at(&app, &MenuTarget::new(Some(LayerRowKey::Layer(a))));
    assert!(!row.iter().any(|e| e.value().is_some_and(|v| v == GROUP_THIS || v == GROUP_OTHERS)));
}

fn pick(app: &mut Box<PhotocraftApp>, group: &str, command: &str) {
    let ctx = app.ctx().clone();
    let id = layer_id(app, group);
    apply_layers_events(app, &ctx, vec![LayersEvent::menu(arrow(id), command.to_string())]);
}

/// Close/Open This Group toggles that group only; Close All Other Groups closes every other group, nested ones too
/// (also those inside the group), Open Other Groups opens them; the group keeps its state. No history step, and a
/// clean document stays clean.
#[test]
fn the_arrow_entries_open_and_close_groups_without_history() {
    let mut app = app();
    let st = app.session.active_mut().unwrap();
    st.saved_revision = st.revision;
    let steps = app.session.active().unwrap().history.past_len();
    let all = ["Group A", "Group B", "Outer", "Inner"];
    let state = |app: &PhotocraftApp| all.map(|name| open(app, name));

    pick(&mut app, "Group A", GROUP_THIS);
    assert_eq!(state(&app), [false, true, true, true], "Close This Group closes Group A only");
    pick(&mut app, "Group A", GROUP_THIS);
    assert_eq!(state(&app), [true, true, true, true], "Open This Group reopens it");

    pick(&mut app, "Outer", GROUP_OTHERS);
    assert_eq!(state(&app), [false, false, true, false], "Close All Other Groups: every group but Outer, Inner too");
    pick(&mut app, "Outer", GROUP_OTHERS);
    assert_eq!(state(&app), [true, true, true, true], "Open Other Groups opens them again");

    set_open(&mut app, "Group B", false);
    set_open(&mut app, "Group A", false);
    pick(&mut app, "Group A", GROUP_OTHERS);
    assert_eq!(state(&app), [false, true, true, true], "one closed other group: the entry opens the others, Group A stays closed");

    let st = app.session.active().unwrap();
    assert_eq!(st.history.past_len(), steps, "no history step");
    assert_eq!(st.saved_revision, st.revision, "the document stays clean");
}

fn harness() -> H {
    let mut s = session();
    // No update check: its prompt is modal and would take the clicks.
    s.execute("prefs.set", json!({"path": "general.automaticallyCheckUpdates", "value": false})).unwrap();
    crate::layers_panel_nodes::harness(s)
}

/// In the panel: a right-click on Group A's arrow selects Group A and opens the arrow menu; its Close All Other Groups
/// closes Group B. A right-click on the name keeps the layer menu.
#[test]
fn a_right_click_on_a_groups_arrow_opens_the_arrow_menu_in_the_panel() {
    let mut h = harness();
    let b = layer_id(h.state(), "Group B");
    h.state_mut().run("layer.select", json!({"layer": b.0, "mode": "replace"})).unwrap();
    h.run_steps(3);
    let node = h.get_by_role_and_label(Role::TreeItem, "Group A").accesskit_node().locate().0;
    let arrow = craft::layers::testing::disclosure_rect(&h.ctx, node).expect("Group A shows its disclosure arrow");
    right_click(&mut h, arrow.center());
    assert!(menu_item(&h, "Close This Group").is_some(), "the arrow menu opened");
    let a = layer_id(h.state(), "Group A");
    assert_eq!(h.state().session.active().unwrap().active_layer, Some(a), "the right-click selects the row");
    let others = menu_item(&h, "Close All Other Groups").expect("the arrow menu's second entry");
    click(&mut h, others, Modifiers::NONE);
    h.run_steps(3);
    assert!(!open(h.state(), "Group B") && open(h.state(), "Group A"), "the other groups closed, Group A stayed open");

    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    let at = name_point(&h, "Group A");
    right_click(&mut h, at);
    assert!(menu_item(&h, "Close This Group").is_none(), "the name keeps the layer menu");
}
