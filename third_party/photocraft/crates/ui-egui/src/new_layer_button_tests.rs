//! The New Layer shortcut: ⇧⌘N asks first, ⌥⇧⌘N makes the layer at once (#4794).

use craft::ui::dialog::StackDialog as _;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::Modifiers;
use egui_kittest::kittest::Queryable as _;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;

fn panel() -> egui_kittest::Harness<'static, Box<PhotocraftApp>> {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    h.run_steps(4);
    h
}

fn layers(h: &egui_kittest::Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().doc.layers.len()
}

fn dialog_open(h: &egui_kittest::Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.state().framework.dialogs.get::<HostedParamDialog>().is_some_and(|d| d.key().is_some_and(crate::new_layer_ui::owns))
}

#[test]
fn shortcut_asks_first_and_alt_shortcut_makes_a_layer_at_once() {
    let mut h = panel();
    h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, egui::Key::N);
    h.run_steps(4);
    assert_eq!(layers(&h), 1, "⇧⌘N asks first");
    assert!(dialog_open(&h), "the New Layer dialog");

    let mut h = panel();
    h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT | Modifiers::ALT, egui::Key::N);
    h.run_steps(4);
    assert_eq!(layers(&h), 2, "⌥⇧⌘N makes the layer");
    assert!(!dialog_open(&h));
    h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT | Modifiers::ALT, egui::Key::N);
    h.run_steps(4);
    assert_eq!(layers(&h), 3, "once per press");
}

fn collapsed_board(h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>) -> LayerId {
    let board = LayerId(h.state_mut().run("layer.new.artboard", json!({"rect":[0,0,8,8]})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().run("layer.setExpanded", json!({"layer":board.0,"expanded":false})).unwrap();
    h.state_mut().run("layer.select", json!({"layer":board.0})).unwrap();
    h.run_steps(3);
    board
}
fn confirm_new_layer(h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>) {
    assert!(dialog_open(h));
    let id = crate::new_layer_ui::testing::top(h.state());
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
}
fn alt_footer(h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>) {
    footer_click(h, Modifiers::ALT);
}

/// Clicks the footer's New Layer button holding `mods` (Alt among them), which opens the dialog.
fn footer_click(h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) {
    h.event(egui::Event::ModifiersChanged(mods));
    h.run_steps(1);
    let point = h.get_by_role_and_label(egui::accesskit::Role::Button, "Create a new layer").rect().center();
    for event in [
        egui::Event::PointerMoved(point),
        egui::Event::PointerButton { pos: point, button: egui::PointerButton::Primary, pressed: true, modifiers: mods },
        egui::Event::PointerButton { pos: point, button: egui::PointerButton::Primary, pressed: false, modifiers: mods },
    ] {
        h.event(event);
        h.run_steps(1);
    }
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    assert!(dialog_open(h));
}
#[test]
fn collapsed_artboard_menu_and_shortcuts_create_above_the_board() {
    for source in ["menu", "dialog shortcut", "immediate shortcut"] {
        let mut h = panel();
        let board = collapsed_board(&mut h);
        let before = h.state().session.active().unwrap().history.past_len();
        match source {
            "menu" => {
                let ctx = h.ctx.clone();
                crate::menus::invoke(h.state_mut(), &ctx, "layer.new.layer", json!({})).unwrap();
            }
            "dialog shortcut" => h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, egui::Key::N),
            _ => h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT | Modifiers::ALT, egui::Key::N),
        }
        h.run_steps(3);
        if source != "immediate shortcut" {
            confirm_new_layer(&mut h);
        } else {
            assert!(!dialog_open(&h));
        }
        let state = h.state().session.active().unwrap();
        let new = state.active_layer.unwrap();
        assert_eq!(state.doc.artboard_of(new), None, "{source}");
        let board_index = state.doc.layers.iter().position(|layer| layer.id == board).unwrap();
        assert_eq!(state.doc.layers[board_index + 1].id, new, "{source}: directly above the board");
        assert_eq!(state.history.past_len(), before + 1);
        assert_eq!(state.history.undo_label(), Some("New Layer"));
    }
}
#[test]
fn alt_footer_places_above_a_collapsed_artboard_as_the_menu_does() {
    let mut h = panel();
    let board = collapsed_board(&mut h);
    alt_footer(&mut h);
    confirm_new_layer(&mut h);
    let state = h.state().session.active().unwrap();
    let new = state.active_layer.unwrap();
    // #20886: directly above the board at the top level, as Layer › New › Layer... puts it.
    assert_eq!(state.doc.artboard_of(new), None);
    let board_index = state.doc.layers.iter().position(|layer| layer.id == board).unwrap();
    assert_eq!(state.doc.layers[board_index + 1].id, new);
    assert_eq!(h.state().session.journal.iter().rev().find(|(id, _)| id == "layer.new.layer").unwrap().1[photocraft_engine::new_layer::FOOTER_ORIGIN], true);
    h.state_mut().run("layer.select", json!({"layer":board.0})).unwrap();
    h.run_steps(2);
    alt_footer(&mut h);
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(!dialog_open(&h));
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "layer.new.layer", json!({})).unwrap();
    confirm_new_layer(&mut h);
    let state = h.state().session.active().unwrap();
    assert_eq!(state.doc.artboard_of(state.active_layer.unwrap()), None, "the menu after the footer");
}

#[test]
fn ctrl_alt_footer_keeps_its_earlier_placement_inside_a_collapsed_artboard() {
    // Not measured by #20886 (Ctrl with Alt): OK still puts the layer inside the collapsed active
    // board, where Alt alone and the menu now put it above.
    let mut h = panel();
    let board = collapsed_board(&mut h);
    footer_click(&mut h, Modifiers::ALT | Modifiers::COMMAND);
    confirm_new_layer(&mut h);
    let state = h.state().session.active().unwrap();
    assert_eq!(state.doc.artboard_of(state.active_layer.unwrap()), Some(board));
}
