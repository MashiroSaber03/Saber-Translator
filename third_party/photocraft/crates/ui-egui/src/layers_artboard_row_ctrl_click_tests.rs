//! #20363: Ctrl+click on an artboard row where a thumbnail would be toggles the artboard in the selected layers, as a
//! Ctrl+click on its name does: no pixel selection, no history step. A group's folder icon keeps loading nothing
//! (#16785, `panels/layers_group_ctrl_click_tests.rs`).

use craft::layers::ui::tree::LayerPart;
use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{click, layer_id, row, thumb};

type H = Harness<'static, Box<PhotocraftApp>>;

/// The app with `s` open and the Layers panel showing.
fn harness(s: Session) -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    let ctx = h.ctx.clone();
    let (r, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &r);
    h.run_steps(8);
    h
}

/// 800 × 500: the artboard "Board" holds "Inner"; "Background" below. With `mask`, the artboard has a layer mask, so
/// its row keeps a thumbnail.
fn boarded(mask: bool) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 800, "height": 500})).unwrap();
    let board = s.execute("layer.new.artboard", json!({"rect": [0, 0, 400, 400]})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"layer": board, "name": "Board"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Inner"})).unwrap();
    if mask {
        s.execute("layer.select", json!({"layer": "Board", "mode": "replace"})).unwrap();
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 50, "height": 50})).unwrap();
        s.execute("layer.layerMask.revealSelection", json!({})).unwrap();
        // Revealing the selection may already have used it up.
        let _ = s.execute("select.deselect", json!({}));
    }
    s
}

/// The panel over `boarded(mask)` with "Background" alone selected.
fn ready(mask: bool) -> H {
    let mut h = harness(boarded(mask));
    h.state_mut().run("layer.select", json!({"layer": "Background", "mode": "replace"})).unwrap();
    h.run_steps(2);
    h
}

/// The selected layers' names.
fn selected(h: &H) -> Vec<String> {
    let st = h.state().session.active().unwrap();
    st.selected_layers().iter().map(|id| st.doc.layer(*id).unwrap().name.clone()).collect()
}

/// The number of undoable steps.
fn steps(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

/// A point on `name`'s row just past its disclosure arrow, where a thumbnail would be.
fn glyph_point(h: &H, name: &str) -> egui::Pos2 {
    let arrow = h.get_by_role_and_label(Role::Button, &format!("Collapse {name}")).rect();
    egui::pos2(arrow.right() + 8.0, row(h, name).center().y)
}

/// Ctrl+click at `at` adds "Board" to the selected layers, and a second one takes it out again, with no pixel
/// selection and no history step either time.
fn toggles_board(mut h: H, at: impl Fn(&H) -> egui::Pos2, what: &str) {
    let before = (selected(&h), steps(&h));
    assert!(!before.0.contains(&"Board".to_string()), "{what}: {:?}", before.0);
    let p = at(&h);
    click(&mut h, p, Modifiers::COMMAND);
    assert!(selected(&h).contains(&"Board".to_string()), "{what}: Ctrl+click adds the artboard: {}", h.state().ui.status);
    assert!(selected(&h).len() > before.0.len(), "{what}: the other selected layers stay");
    assert!(h.state().session.active().unwrap().doc.selection.is_none(), "{what}: no pixel selection");
    assert_eq!(steps(&h), before.1, "{what}: no history step");
    // Past the double-click interval, so the second click is a click of its own.
    h.run_steps(60);
    let p = at(&h);
    click(&mut h, p, Modifiers::COMMAND);
    assert_eq!(selected(&h), before.0, "{what}: a second Ctrl+click takes the artboard out");
}

#[test]
fn a_ctrl_click_where_an_artboards_thumbnail_would_be_toggles_it_as_its_name_does() {
    toggles_board(ready(false), |h| row(h, "Board").center(), "the name");
    toggles_board(ready(false), |h| glyph_point(h, "Board"), "the glyph");
}

#[test]
fn a_ctrl_click_on_a_masked_artboards_tile_toggles_it_and_its_mask_still_loads() {
    let h = ready(true);
    let board = layer_id(h.state(), "Board");
    assert!(h.state().session.active().unwrap().doc.layer(board).is_some_and(|l| l.mask.is_some()), "the artboard has a mask");
    toggles_board(h, |h| thumb(h, "Board", LayerPart::Pixels).center(), "the tile");

    let mut h = ready(true);
    let at = thumb(&h, "Board", LayerPart::LayerMask).center();
    click(&mut h, at, Modifiers::COMMAND);
    assert!(h.state().session.active().unwrap().doc.selection.is_some(), "the artboard's mask loads: {}", h.state().ui.status);
}
