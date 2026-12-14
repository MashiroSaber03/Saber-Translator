use craft::menu::Node;
use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::{Role, Toggled};
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use super::{DEFAULT_SCALE, SET_SCALE};
use crate::control::{ControlRequest, Reply};
use crate::{PhotocraftApp, Services};

fn submenu<'a>(nodes: &'a [Node], name: &str) -> (&'a [Node], bool) {
    nodes
        .iter()
        .find_map(|node| match node {
            Node::Submenu { label, children, enabled, .. } if label == name => Some((children.as_slice(), *enabled)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing {name} submenu"))
}

#[test]
fn analysis_menu_groups_are_measured_and_scale_is_greyed_without_a_document() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    let ctx = app.ctx().clone();
    let image = crate::menus::model(&mut app, &ctx).source().menus.iter().find(|menu| menu.title == "Image").unwrap();
    let (analysis, _) = submenu(&image.children, "Analysis");
    let entries: Vec<_> = analysis
        .iter()
        .map(|node| match node {
            Node::Submenu { label, .. } => label.as_str(),
            Node::Item(item) => item.label.as_str(),
            Node::Separator => "---",
            other => panic!("unexpected Analysis node {other:?}"),
        })
        .collect();
    assert_eq!(
        entries,
        ["Set Measurement Scale", "Select Data Points", "Record Measurements", "---", "Ruler Tool", "Count Tool", "---", "Place Scale Marker…"]
    );

    let (scale, enabled) = submenu(analysis, "Set Measurement Scale");
    assert!(!enabled, "the macOS bridge reads the submenu's explicit availability");
    assert_eq!(scale.len(), 2, "only Default and Custom while there are no saved presets");
    for (node, (label, id)) in scale.iter().zip([("Default", DEFAULT_SCALE), ("Custom…", SET_SCALE)]) {
        let Node::Item(item) = node else { panic!("expected {label} menu item") };
        assert_eq!((item.label.as_str(), item.command.id.as_str()), (label, id));
        assert!(!item.enabled);
        assert_eq!(item.kind.checked(), Some(false));
        assert!(item.shortcut.is_none());
    }

    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    let image = crate::menus::model(&mut app, &ctx).source().menus.iter().find(|menu| menu.title == "Image").unwrap();
    assert!(submenu(submenu(&image.children, "Analysis").0, "Set Measurement Scale").1);
}

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _) = ControlRequest::new(method, params);
    let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else { panic!("{method} replies immediately") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

fn checked_scale_rows(app: &mut PhotocraftApp) -> (bool, bool) {
    let menu = call(app, "ui.menu.list", json!({}));
    let rows = menu.as_array().unwrap();
    let checked = |id: &str| rows.iter().find(|row| row["id"] == id).unwrap()["checked"].as_bool().unwrap();
    (checked(DEFAULT_SCALE), checked(SET_SCALE))
}

#[test]
fn the_scale_check_follows_engine_changes_and_menu_default_resets_immediately() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    assert_eq!(checked_scale_rows(&mut app), (true, false));

    // A ratio of one in another unit is still a custom scale. The same command remains scriptable.
    let custom = call(&mut app, "engine.execute", json!({"id": SET_SCALE, "params": {"pixelLength": 2, "logicalLength": 2, "units": "mm"}}));
    assert_eq!((custom["factor"].as_f64(), custom["units"].as_str()), (Some(1.0), Some("mm")));
    assert!(!app.dialog_open());
    assert_eq!(checked_scale_rows(&mut app), (false, true));

    let reset = call(&mut app, "ui.menu.invoke", json!({"id": DEFAULT_SCALE}));
    assert_eq!((reset["pixelLength"].as_f64(), reset["logicalLength"].as_f64(), reset["units"].as_str()), (Some(1.0), Some(1.0), Some("pixels")));
    assert!(!app.dialog_open());
    assert_eq!(checked_scale_rows(&mut app), (true, false));
}

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn focus_menu_item(h: &mut AppHarness, role: Role, label: &str) {
    for _ in 0..64 {
        if h.query_all_by_role(role).any(|node| node.accesskit_node().label().as_deref() == Some(label) && node.is_focused()) {
            return;
        }
        h.key_press(Key::ArrowDown);
        h.run_steps(2);
    }
    panic!("keyboard focus did not reach {label}");
}

#[test]
fn keyboard_reaches_checked_scale_choices_and_custom_focuses_the_dialog() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 32, "height": 24})).unwrap();
    // Use the in-window menu on every host.
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame, overridden: None, desktop }, None);
    let mut h = crate::shortcut_dispatch::tests::app_harness(PhotocraftApp::with_context(ctx, session, Services::default()));

    h.key_press_modifiers(Modifiers::ALT, Key::I);
    h.run_steps(6);
    focus_menu_item(&mut h, Role::MenuItem, "Analysis");
    h.key_press(Key::ArrowRight);
    h.run_steps(6);
    focus_menu_item(&mut h, Role::MenuItem, "Set Measurement Scale");
    h.key_press(Key::ArrowRight);
    h.run_steps(6);
    for (label, checked) in [("Default", Toggled::True), ("Custom…", Toggled::False)] {
        let node = h.get_by_role_and_label(Role::MenuItemCheckBox, label).accesskit_node();
        assert!(!node.is_disabled());
        assert_eq!(node.toggled(), Some(checked));
    }

    focus_menu_item(&mut h, Role::MenuItemCheckBox, "Custom…");
    h.key_press(Key::Enter);
    h.run_steps(6);
    assert!(h.state().dialog_open());
    assert!(
        h.query_all_by_role(Role::SpinButton)
            .any(|node| { node.accesskit_node().label().is_some_and(|label| label.trim_end_matches(':') == "Pixel Length") && node.is_focused() }),
        "the Measurement Scale dialog receives keyboard focus"
    );
}
