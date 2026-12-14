//! The Curves graph's point keys in PhotoCraft (#14438): with a point selected, Ctrl+Tab and Ctrl+Shift+Tab step
//! through the points instead of switching documents, and Delete on an end point deselects it. The stepping itself
//! is the framework's (`CurveGraph::tab_steps`, craft-libs `curve_point_keys`); these check that the Curves dialog
//! and Properties turn it on and that the app's Next / Previous Document gives way to it only while a point is
//! selected.

use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;

/// The whole app with two documents, the second one active; `curves_layer` gives it a Curves adjustment layer with
/// points at 0, 64, 192 and 255, shown in Properties.
fn app(curves_layer: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut s = photocraft_engine::Session::new();
        for _ in 0..2 {
            s.execute("file.new", json!({"width": 96, "height": 64})).unwrap();
        }
        if curves_layer {
            s.execute("layer.newAdjustmentLayer.curves", json!({"points": [[0, 0], [64, 64], [192, 192], [255, 255]]})).unwrap();
        }
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default());
        // Room for the whole Curves editor in Properties without scrolling.
        crate::panel_docking::apply(&mut app, vec![craft::behavior::dock::Action::resize_group("properties".to_owned(), Some(560.0))]).unwrap();
        app
    });
    let ctx = h.ctx.clone();
    let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color"]}}));
    crate::control::handle(h.state_mut(), &ctx, &request);
    h.run_steps(8);
    h
}

/// What a Ctrl press reports: on Windows and Linux Ctrl is also the command key, on macOS it isn't.
fn ctrl() -> Modifiers {
    Modifiers { ctrl: true, command: !cfg!(target_os = "macos"), ..Modifiers::NONE }
}

fn key(h: &mut Harness<'_, Box<PhotocraftApp>>, key: Key, mods: Modifiers) {
    h.event(egui::Event::ModifiersChanged(mods));
    for pressed in [true, false] {
        h.event(egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: mods });
    }
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

/// Clicks the graph's point `name` ("Point 2 of 4"), which selects it and focuses the graph.
fn click_point(h: &mut Harness<'_, Box<PhotocraftApp>>, name: &str) {
    let at = h.get_by_label(name).rect().center();
    h.hover_at(at);
    h.run_steps(1);
    h.drag_at(at);
    h.run_steps(1);
    h.drop_at(at);
    h.run_steps(3);
}

/// The selected point's input level, as the Input field shows it; `None` while no point is selected (the field is
/// greyed then).
fn input(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<String> {
    h.query_by_label("Input").filter(|n| !n.accesskit_node().is_disabled()).and_then(|n| n.accesskit_node().value())
}

fn active(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<usize> {
    h.state().session.active_index()
}

/// Image › Adjustments › Curves: Ctrl+Tab steps through the points and wraps, Ctrl+Shift+Tab steps back, and Delete
/// on an end point keeps it and deselects it.
#[test]
fn ctrl_tab_steps_through_the_points_and_delete_deselects_an_end_point_in_the_dialog() {
    let mut h = app(false);
    let points = json!({"points": [[0, 0], [64, 64], [192, 192], [255, 255]]});
    crate::dialogs::adjust_dialog::open_with_params(h.state_mut(), "image.adjustments.curves", &points).expect("the Curves dialog opens");
    h.run_steps(4);
    click_point(&mut h, "Point 2 of 4");
    assert_eq!(input(&h).as_deref(), Some("64"), "the click selects 64");
    for (mods, expected) in [(ctrl(), "192"), (ctrl(), "255"), (ctrl(), "0"), (ctrl() | Modifiers::SHIFT, "255")] {
        key(&mut h, Key::Tab, mods);
        assert_eq!(input(&h).as_deref(), Some(expected), "{mods:?}");
    }
    assert_eq!(active(&h), Some(1), "Ctrl+Tab in the graph doesn't switch documents");
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert!(h.query_by_label("Point 4 of 4").is_some(), "an end point stays");
    assert_eq!(input(&h), None, "and is deselected");

    // Ctrl+Tab and Delete in one frame act in the order pressed: the step to 192, then its deletion.
    click_point(&mut h, "Point 2 of 4");
    for (k, mods) in [(Key::Tab, ctrl()), (Key::Delete, Modifiers::NONE)] {
        h.event(egui::Event::ModifiersChanged(mods));
        for pressed in [true, false] {
            h.event(egui::Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers: mods });
        }
    }
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    assert!(h.query_by_label("Point 3 of 3").is_some(), "one point went");
    assert_eq!((input(&h), active(&h)), (None, Some(1)), "the deleted point leaves nothing selected");
    click_point(&mut h, "Point 2 of 3");
    assert_eq!(input(&h).as_deref(), Some("64"), "64 stayed, so 192 was the one deleted");
}

/// Properties, where no dialog holds back the shortcuts: with a point selected Ctrl+Tab is the graph's; once Delete
/// has deselected an end point, or in pencil mode, it switches documents again.
#[test]
fn ctrl_tab_in_the_properties_graph_steps_points_only_while_one_is_selected() {
    let mut h = app(true);
    let layer = h.state().session.active().unwrap().active_layer;
    click_point(&mut h, "Point 2 of 4");
    key(&mut h, Key::Tab, ctrl());
    assert_eq!((input(&h).as_deref(), active(&h)), (Some("192"), Some(1)), "Ctrl+Tab selects 192 and keeps the document");
    for _ in 0..2 {
        key(&mut h, Key::Tab, ctrl() | Modifiers::SHIFT);
    }
    assert_eq!((input(&h).as_deref(), active(&h)), (Some("0"), Some(1)), "Ctrl+Shift+Tab goes back to the black point");
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(input(&h), None, "Delete deselects the end point");
    assert_eq!(h.state().session.active().unwrap().active_layer, layer, "Delete in the focused graph doesn't delete the layer");
    key(&mut h, Key::Tab, ctrl());
    assert_eq!(active(&h), Some(0), "with no point selected Ctrl+Tab switches documents");

    // Back on the Curves layer, a point selected and the graph in pencil mode: Ctrl+Tab is the documents' again.
    key(&mut h, Key::Tab, ctrl());
    assert_eq!(active(&h), Some(1));
    click_point(&mut h, "Point 2 of 4");
    h.get_by_label("Draw to modify the curve").click();
    h.run_steps(3);
    key(&mut h, Key::Tab, ctrl());
    assert_eq!(active(&h), Some(0), "in pencil mode Ctrl+Tab switches documents");
}
