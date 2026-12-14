//! #16733: Edit › Content-Aware Scale's box right-click menu is the Free Transform menu with every
//! entry greyed. Free Transform, Scale and the rotate/flip presets stay enabled in the shared
//! session menu; [`super::context_menu`] greys them for this box.

use craft::draw::ui::transform::{TransformChoice, TransformMenuWords};
use craft::i18n::WordSet;
use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::*;
use crate::PhotocraftApp;
use crate::canvas::testing::to_screen;
use crate::canvas_tool_menu::tests::{harness, right_click};

/// A document with a filled pixel layer and Content-Aware Scale open on it.
fn cas_box() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let ctx = app.ctx().clone();
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#c03020"})).unwrap();
    app.sync_views();
    begin(&mut app, &ctx).unwrap();
    assert!(app.ui.transform.as_ref().is_some_and(|t| t.content_aware.is_some()));
    app
}

/// Labels of the open box's greyed-menu helper, and which of them are enabled.
fn menu_state(app: &PhotocraftApp) -> (Vec<String>, Vec<bool>) {
    let t = app.ui.transform.as_ref().expect("Content-Aware Scale box");
    let words = TransformMenuWords::english();
    let entries = context_menu(&t.session, &words);
    let labels = entries.iter().map(|e| if e.is_separator() { "---".to_string() } else { e.label().as_str().to_string() }).collect();
    let enabled = entries.iter().filter(|e| e.is_item()).map(|e| e.is_enabled()).collect();
    (labels, enabled)
}

#[test]
fn the_box_menu_matches_free_transform_and_greys_every_entry() {
    let app = cas_box();
    let t = app.ui.transform.as_ref().unwrap();
    let words = TransformMenuWords::english();
    let free = t.session.menu(&words);
    let cas = context_menu(&t.session, &words);
    assert_eq!(cas.len(), free.len(), "same rows as Free Transform");
    for (greyed, raw) in cas.iter().zip(free.iter()) {
        assert_eq!(greyed.value(), raw.value());
        assert_eq!(greyed.label().as_str(), raw.label().as_str());
        assert_eq!(greyed.is_separator(), raw.is_separator());
        if greyed.is_item() {
            assert!(!greyed.is_enabled(), "{} stays greyed", greyed.label().as_str());
        }
    }
    let (_, enabled) = menu_state(&app);
    assert!(enabled.iter().all(|on| !*on), "every entry is greyed");
    // The shared session still enables Free Transform, Scale and the presets; only the CAS list greys them.
    assert!(free.iter().any(|e| matches!(e.value(), Some(TransformChoice::Mode(_))) && e.is_enabled()), "session.menu still enables Free Transform / Scale");
    assert!(free.iter().any(|e| matches!(e.value(), Some(TransformChoice::Preset(_))) && e.is_enabled()), "session.menu still enables rotate / flip presets");
}

#[test]
fn a_right_click_in_the_box_lists_every_entry_greyed() {
    let mut h = harness(cas_box());
    let at = to_screen(h.state(), [32.0, 24.0]);
    right_click(&mut h, at, Modifiers::NONE);
    h.run_steps(2);
    // Query by role, not label: the box's own "Free Transform" text would also match get_by_label.
    // A checked row (Free Transform is the current mode) is a check-box item, not a plain one, so
    // collect every menu-item role.
    let mut items: Vec<(String, bool)> = Vec::new();
    for role in [Role::MenuItem, Role::MenuItemCheckBox, Role::MenuItemRadio] {
        items.extend(h.query_all_by_role(role).filter_map(|n| {
            let node = n.accesskit_node();
            Some((node.label()?.to_string(), node.is_disabled()))
        }));
    }
    assert!(items.iter().any(|(l, _)| l == "Free Transform"), "Free Transform is listed: {items:?}");
    assert!(items.iter().any(|(l, _)| l == "Scale"), "Scale is listed: {items:?}");
    assert!(items.iter().any(|(l, _)| l.contains("Flip")), "flips are listed: {items:?}");
    assert!(!items.is_empty(), "the box menu opened");
    for (label, disabled) in &items {
        assert!(disabled, "{label} is greyed in the open menu");
    }
}
