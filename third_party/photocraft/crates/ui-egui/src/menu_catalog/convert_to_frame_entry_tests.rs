//! #17326: the live Layer > New menu exposes the existing frame dialog after Frame from Layers.

use craft::menu::{MenuBar, Node};
use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::Role;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;

fn new_menu(bar: &MenuBar) -> &[Node] {
    let layer = bar.menus.iter().find(|menu| menu.title == "Layer").unwrap();
    layer
        .children
        .iter()
        .find_map(|node| match node {
            Node::Submenu { label, children, .. } if label == "New" => Some(children.as_slice()),
            _ => None,
        })
        .unwrap()
}

#[test]
fn the_live_new_menu_keeps_the_frame_entries_before_the_copy_separator() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    let bar = crate::menus::fresh_bar(&app);
    assert!(
        new_menu(&bar)
            .iter()
            .filter_map(|node| match node {
                Node::Item(row) => Some(row),
                _ => None,
            })
            .all(|row| !row.enabled)
    );

    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    let bar = crate::menus::fresh_bar(&app);
    let nodes = new_menu(&bar);
    let entries: Vec<_> = nodes
        .iter()
        .map(|node| match node {
            Node::Item(row) => row.label.as_str(),
            Node::Separator => "---",
            _ => "<unexpected>",
        })
        .collect();
    assert!(entries.windows(4).any(|rows| rows == ["Frame from Layers…", "Convert to Frame", "---", "Layer Via Copy"]), "{entries:?}");
    for node in nodes {
        if let Node::Item(row) = node
            && matches!(row.command.id.as_str(), "layer.new.frameFromLayers" | "layer.frame.convert")
        {
            assert!(row.shortcut.is_none());
        }
    }
}

#[test]
fn choosing_convert_in_the_new_menu_opens_the_existing_layer_dialog_without_editing() {
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame, overridden: None, desktop }, None);
    let mut app = PhotocraftApp::with_context(ctx, Session::new(), Default::default());
    app.run("file.new", json!({"width": 600, "height": 400})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [200,60,80,60], "fill": "#e07020"})).unwrap();
    let st = app.session.active().unwrap();
    let layer = st.active_layer.unwrap();
    let history = st.history.past_len();
    let rows = crate::panels::layer_menu_ui::entries(st.doc.layer(layer).unwrap(), false, false);
    let context_command = rows.iter().flatten().find(|(_, id)| *id == "layer.frame.convert").unwrap().1;
    let menu_command =
        crate::menus::menu_rows(&app).into_iter().find(|row| row.path == ["Layer", "New"] && row.label == "Convert to Frame").unwrap().command.id;
    assert_eq!(menu_command, context_command, "both menus use the same dialog command");

    let mut h = crate::shortcut_dispatch::tests::app_harness(app);
    h.get_by_role_and_label(Role::MenuItem, "Layer").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::MenuItem, "New").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::MenuItem, "Convert to Frame").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Dialog, "Add Frame to Layer");
    let st = h.state().session.active().unwrap();
    assert_eq!(st.active_layer, Some(layer));
    assert_eq!(st.history.past_len(), history);
    assert!(st.doc.layer(layer).unwrap().frame.is_none(), "opening the dialog does not convert immediately");
    h.get_by_role_and_label(Role::Button, "Cancel").click();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.is_empty());
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
}
