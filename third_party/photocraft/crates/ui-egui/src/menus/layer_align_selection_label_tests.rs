use craft::menu::{MenuBar, Node};
use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcut_dispatch::tests::app_harness;

use super::fresh_bar;

const ALIGN_COMMANDS: [&str; 7] = [
    "layer.align.topEdges",
    "layer.align.verticalCenters",
    "layer.align.bottomEdges",
    "---",
    "layer.align.leftEdges",
    "layer.align.horizontalCenters",
    "layer.align.rightEdges",
];

fn align_rows<'a>(bar: &'a MenuBar, title: &str) -> Result<Vec<(&'a str, bool)>, String> {
    let layer = bar.menus.iter().find(|menu| menu.title == "Layer").ok_or("Layer menu missing")?;
    let children = layer
        .children
        .iter()
        .find_map(|node| match node {
            Node::Submenu { label, children, .. } if label == title => Some(children),
            _ => None,
        })
        .ok_or_else(|| format!("{title} submenu missing"))?;
    children
        .iter()
        .map(|node| match node {
            Node::Item(item) => Ok((item.command.id.as_str(), item.enabled)),
            Node::Separator => Ok(("---", false)),
            _ => Err(format!("unexpected row in {title}: {node:?}")),
        })
        .collect()
}

#[test]
fn the_title_changes_without_changing_the_alignment_commands() -> Result<(), String> {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    let bar = fresh_bar(&app);
    let rows = align_rows(&bar, "Align")?;
    assert_eq!(rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(), ALIGN_COMMANDS);
    assert!(rows.iter().all(|(_, enabled)| !enabled), "no document: all commands are greyed");

    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 16})).unwrap();
    let bar = fresh_bar(&app);
    let rows = align_rows(&bar, "Align Layers to Selection")?;
    assert_eq!(rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(), ALIGN_COMMANDS);
    assert!(rows.iter().filter(|(id, _)| *id != "---").all(|(_, enabled)| *enabled));

    app.run("select.deselect", json!({})).unwrap();
    let bar = fresh_bar(&app);
    assert_eq!(align_rows(&bar, "Align")?.iter().map(|(id, _)| *id).collect::<Vec<_>>(), ALIGN_COMMANDS);
    Ok(())
}

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn assert_accessible_title(h: &mut AppHarness, title: &str) {
    let at = h.get_by_role_and_label(Role::MenuItem, "Layer").rect().center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(6);
    assert_eq!(h.get_by_role_and_label(Role::MenuItem, title).accesskit_node().role(), Role::MenuItem);
    h.key_press(Key::Escape);
    h.run_steps(4);
}

#[test]
fn the_rendered_menu_exposes_the_current_title_to_accessibility() {
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame, overridden: None, desktop }, None);
    let mut app = PhotocraftApp::with_context(ctx, Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    let mut h = app_harness(app);

    assert_accessible_title(&mut h, "Align");
    h.state_mut().run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 16})).unwrap();
    h.run_steps(4);
    assert_accessible_title(&mut h, "Align Layers to Selection");
    h.state_mut().run("select.deselect", json!({})).unwrap();
    h.run_steps(4);
    assert_accessible_title(&mut h, "Align");
}
