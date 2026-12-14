//! The Layers panel's rows and their named parts in a kittest harness, for tests that drive the
//! real panel (craft-layers' `LayersPanel`): a row is named after its layer, its parts after the
//! panel's words (`Visibility {row}`, `Unlock {row}`, `Collapse effects {layer}`, …). Thumbnails
//! and the fx badge have no node of their own: craft-layers' testing helpers read their rects
//! from the row's node.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::{LayerPart, LayerRowKey, LayerTree};
use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The real window in a kittest harness.
pub(crate) type H = Harness<'static, Box<PhotocraftApp>>;

/// The real window at 1440 x 900 on `s`, with the Color, Properties, History and Navigator panels
/// collapsed so the Layers panel has room for its rows.
pub(crate) fn harness(s: Session) -> H {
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

/// The real window on a 64 x 64 document with a Background and a layer at 70 % opacity and fill,
/// that layer active, and the Move tool, for the Layers panel's Opacity and Fill fields.
pub(crate) fn opacity_fill_harness() -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        app.run("layer.setProps", json!({"opacity": 0.7, "fill": 0.7})).unwrap();
        app.ui.tool = Tool::Move;
        app
    });
    h.run_steps(8);
    h
}

/// A right-click at `at`: hover, press, release over separate passes, then the menu's passes.
pub(crate) fn right_click(h: &mut H, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// The centre of the open menu's item (plain or check box) labelled `label`.
pub(crate) fn menu_item(h: &H, label: &str) -> Option<Pos2> {
    [Role::MenuItem, Role::MenuItemCheckBox]
        .into_iter()
        .flat_map(|role| h.query_all_by_role(role))
        .find(|node| node.accesskit_node().label().as_deref() == Some(label))
        .map(|node| node.rect().center())
}

/// A new layer named `name` with a 20 x 12 rectangle at (4, 4) filled, left active; its id.
pub(crate) fn painted_layer(app: &mut PhotocraftApp, name: &str) -> LayerId {
    app.run("layer.new.layer", json!({"name": name})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 12})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.session.active().unwrap().active_layer.unwrap()
}

/// The right-click menu of the row of layer `id` as (value, enabled); a separator is `None`.
pub(crate) fn row_menu_values(app: &PhotocraftApp, id: LayerId) -> Vec<Option<(String, bool)>> {
    let st = app.session.active().unwrap();
    let tree = crate::panels::layers_tree::PhotoLayers::new(app, st, &Default::default(), false, None);
    crate::panels::layers_tree::row_menu(app, &tree, &MenuTarget::new(Some(LayerRowKey::Layer(id))))
        .iter()
        .map(|e| if e.is_separator() { None } else { e.value().map(|v| (v.clone(), e.is_enabled())) })
        .collect()
}

/// The position of the entry that runs `id` in a [`row_menu_values`] menu.
pub(crate) fn menu_position(menu: &[Option<(String, bool)>], id: &str) -> usize {
    menu.iter().position(|e| e.as_ref().is_some_and(|(v, _)| v == id)).unwrap_or_else(|| panic!("missing {id} in {menu:?}"))
}

/// The rect of the row of the layer, effect or Smart Filter named `name`.
pub(crate) fn row<S>(h: &Harness<'_, S>, name: &str) -> Rect {
    h.query_all_by_label(name)
        .find(|n| matches!(n.accesskit_node().role(), Role::TreeItem | Role::ListItem | Role::ListBoxOption))
        .unwrap_or_else(|| panic!("no Layers panel row named {name:?}"))
        .rect()
}

/// Whether the panel drew a row named `name` (a closed group's layers and rows out of view have
/// no node).
pub(crate) fn row_drawn<S>(h: &Harness<'_, S>, name: &str) -> bool {
    h.query_all_by_label(name).any(|n| n.accesskit_node().role() == Role::TreeItem)
}

/// The active document's layer named `name`.
pub(crate) fn layer_id(app: &PhotocraftApp, name: &str) -> LayerId {
    let st = app.session.active().expect("a document");
    st.doc.walk().into_iter().find(|(_, _, l)| l.name == name).map(|(_, _, l)| l.id).unwrap_or_else(|| panic!("no layer named {name:?}"))
}

/// The rect of the thumbnail that shows `part` of the layer named `name` on the row named
/// `row_name`, as the row drew it last pass; `None` when the row shows no such thumbnail. A Smart
/// Filter mask's thumbnail is on the layer's Smart Filters row; every other one on the layer's row.
pub(crate) fn thumb_on(h: &Harness<'_, Box<PhotocraftApp>>, name: &str, row_name: &str, part: LayerPart) -> Option<Rect> {
    let app = h.state();
    let st = app.session.active().expect("a document");
    let filter = &app.ui.layer_filter;
    let info = crate::panels::layers_tree::PhotoLayers::new(app, st, filter, false, None).info(&layer_id(app, name));
    let node = h.get_by_role_and_label(Role::TreeItem, row_name).accesskit_node().locate().0;
    craft::layers::testing::thumb_rect(&h.ctx, node, &info, part)
}

/// The rect of the thumbnail that shows `part` of the layer named `name`.
pub(crate) fn thumb(h: &Harness<'_, Box<PhotocraftApp>>, name: &str, part: LayerPart) -> Rect {
    thumb_on(h, name, name, part).unwrap_or_else(|| panic!("{name:?} shows no {part:?} thumbnail"))
}

/// A point on the name of the row of the layer named `name`, past its thumbnails: a press there
/// takes the row itself, where one on a thumbnail is the thumbnail's.
pub(crate) fn name_point(h: &Harness<'_, Box<PhotocraftApp>>, name: &str) -> Pos2 {
    let at = row(h, name);
    let parts = [LayerPart::Pixels, LayerPart::LayerMask, LayerPart::VectorMask, LayerPart::FrameShape, LayerPart::FrameContent];
    let past = parts.into_iter().filter_map(|part| thumb_on(h, name, name, part)).map(|thumb| thumb.right()).fold(at.left(), f32::max);
    Pos2::new(past + 16.0, at.center().y)
}

/// A click at `at` with `mods` held: hover, press, release, as a hand does over separate passes.
pub(crate) fn click<S>(h: &mut Harness<'_, S>, at: Pos2, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: mods });
        h.step();
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

/// A drag from `from` to `to` with `mods` held: press, a move past the drag threshold, the move
/// to `to`, release there.
pub(crate) fn drag<S>(h: &mut Harness<'_, S>, from: Pos2, to: Pos2, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: mods });
    h.step();
    for at in [from + egui::vec2(0.0, 8.0), to, to] {
        h.event(Event::PointerMoved(at));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: mods });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}
