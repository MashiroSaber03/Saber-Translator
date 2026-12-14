//! The Stack Mode flyout reports the active Smart Object's stored mode in automation and AccessKit.

use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, PointerButton};
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::StackMode;
use photocraft_engine::Session;
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::control::{ControlRequest, Reply};
use crate::shortcut_dispatch::tests::app_harness;
use crate::{PhotocraftApp, Services};

const PREFIX: &str = "layer.smartObjects.stackMode.";
const NONE: &str = "layer.smartObjects.stackMode.none";

fn smart_object() -> Session {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
    session.execute("layer.new.layer", json!({})).unwrap();
    session
        .edit("paint", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 10, 8), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    session.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    session
}

fn assert_listed_mode(app: &mut PhotocraftApp, current: Option<StackMode>, enabled: bool) {
    let (request, _reply) = ControlRequest::new("ui.menu.list", json!({}));
    let ctx = app.ctx().clone();
    let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else { panic!("expected an immediate menu response") };
    let rows = reply["result"].as_array().expect("ui.menu.list returns rows");
    let find = |id: &str| rows.iter().find(|row| row["id"] == id).unwrap_or_else(|| panic!("missing row {id}"));
    for mode in StackMode::ALL {
        let row = find(&format!("{PREFIX}{}", mode.id()));
        assert_eq!(row["checked"], Some(mode) == current, "{row}");
        assert_eq!(row["enabled"], enabled, "{row}");
    }
    assert_eq!(find(NONE)["checked"], Value::Null, "None remains a plain command");
    assert_eq!(find(NONE)["enabled"], enabled);
}

#[test]
fn menu_list_checks_only_the_active_smart_objects_current_mode() {
    let mut app = PhotocraftApp::new(smart_object(), Services::default());
    let smart = app.session.active().unwrap().active_layer.unwrap();
    assert_listed_mode(&mut app, None, true);

    app.session.execute("layer.smartObjects.stackMode.median", json!({})).unwrap();
    assert_listed_mode(&mut app, Some(StackMode::Median), true);

    app.session.execute("layer.smartObjects.stackMode.standardDeviation", json!({})).unwrap();
    assert_listed_mode(&mut app, Some(StackMode::StandardDeviation), true);

    app.session.execute("layer.new.layer", json!({})).unwrap();
    assert_listed_mode(&mut app, None, false);
    app.session.select_layer(smart).unwrap();
    assert_listed_mode(&mut app, Some(StackMode::StandardDeviation), true);

    app.session.execute(NONE, json!({})).unwrap();
    assert_listed_mode(&mut app, None, true);
}

#[test]
fn the_stack_mode_flyout_exposes_its_check_in_the_accessibility_tree() {
    let mut session = smart_object();
    session.execute("layer.smartObjects.stackMode.median", json!({})).unwrap();

    // Use the in-window bar even on hosts that ordinarily use a native menu bar.
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame, overridden: None, desktop }, None);
    let mut h = app_harness(PhotocraftApp::with_context(ctx, session, Services::default()));

    let at = h.get_by_role_and_label(Role::MenuItem, "Layer").rect().center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(6);
    for submenu in ["Smart Objects", "Stack Mode"] {
        let at = h.get_by_role_and_label(Role::MenuItem, submenu).rect().center();
        h.event(Event::PointerMoved(at));
        h.run_steps(6);
    }

    let median = h.get_by_role_and_label(Role::MenuItemCheckBox, "Median");
    assert_eq!(median.accesskit_node().toggled(), Some(Toggled::True));
    let mean = h.get_by_role_and_label(Role::MenuItemCheckBox, "Mean");
    assert_eq!(mean.accesskit_node().toggled(), Some(Toggled::False));
    let none = h.get_by_role_and_label(Role::MenuItem, "None");
    assert_eq!(none.accesskit_node().toggled(), None);
}
