//! #19575: the right-click menu while editing type lists the reference application's rows in its
//! order, without the layer rows, with one Convert row for the edited text's shape and a Clear
//! row that deletes the selected characters. The Type Mask edit keeps its own rows.

use serde_json::json;

use photocraft_doc::{LayerContent, LayerId};

use super::tests::open_here;
use super::{CanvasToolMenu, EDIT_CLEAR, MenuKind, Tool, available, choose, rows};
use crate::PhotocraftApp;

/// A document with `params`' type layer being edited by `tool`, and the edit menu opened on it.
fn editing(tool: Tool, params: serde_json::Value) -> (Box<PhotocraftApp>, CanvasToolMenu, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
    app.ui.tool = tool;
    let layer = app.run("type.create", params).unwrap()["layer"].as_u64().unwrap();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "type.editText", json!({})).unwrap();
    assert!(app.ui.text_edit.is_some(), "an edit is running");
    assert!(open_here(&mut app, tool, [150.0, 110.0]));
    let menu = app.ui.canvas_tool_menu.clone().expect("the edit menu opened");
    assert!(matches!(menu.kind, MenuKind::TypeEdit { .. }), "the type edit menu, got {:?}", menu.kind);
    (app, menu, layer)
}

fn point() -> serde_json::Value {
    json!({"text": "Hello", "size": 14, "x": 4, "y": 22})
}

fn ids(menu: &CanvasToolMenu) -> Vec<&'static str> {
    rows(menu).iter().flatten().map(|(_, id)| *id).collect()
}

/// The ids of each separator-delimited group, in menu order.
fn groups(menu: &CanvasToolMenu) -> Vec<Vec<&'static str>> {
    rows(menu).split(Option::is_none).map(|g| g.iter().flatten().map(|(_, id)| *id).collect()).collect()
}

fn text_of(app: &PhotocraftApp, id: u64) -> String {
    match &app.session.active().unwrap().doc.layer(LayerId(id)).unwrap().content {
        LayerContent::Text(t) => t.text.clone(),
        other => panic!("not type: {other:?}"),
    }
}

#[test]
fn the_edit_menu_groups_follow_the_reference_order() {
    for tool in [Tool::Type, Tool::VerticalType] {
        let (_app, menu, _) = editing(tool, point());
        let groups = groups(&menu);
        let position = |id: &str| groups.iter().position(|g| g.contains(&id)).unwrap_or_else(|| panic!("{tool:?}: {id} is listed: {groups:?}"));
        // Each group comes after the one the reference lists before it, and stays apart from it.
        let order = ["select.all", EDIT_CLEAR, "edit.checkSpelling", "type.antiAlias.none", super::FAUX_BOLD, "type.convertToParagraphText", "type.warpText"];
        for pair in order.windows(2) {
            assert!(position(pair[0]) < position(pair[1]), "{tool:?}: {} comes before {}, in its own group: {groups:?}", pair[0], pair[1]);
        }
        let clip = &groups[position(EDIT_CLEAR)];
        assert_eq!(clip.iter().position(|id| *id == EDIT_CLEAR), Some(clip.len() - 1), "{tool:?}: Clear ends the clipboard group: {clip:?}");
        assert!(["edit.cut", "edit.copy", "edit.paste"].iter().all(|id| clip.contains(id)), "{tool:?}: the clipboard rows share Clear's group: {clip:?}");
        let listed = ids(&menu);
        for gone in
            ["edit.undo", "type.rasterizeTypeLayer", "type.createWorkPath", "type.convertToShape", "type.orientation.horizontal", "type.orientation.vertical"]
        {
            assert!(!listed.contains(&gone), "{tool:?}: {gone} is not in the edit menu: {listed:?}");
        }
    }
}

#[test]
fn only_the_convert_row_the_shape_allows_is_listed() {
    let (_app, menu, _) = editing(Tool::Type, point());
    let listed = ids(&menu);
    assert!(listed.contains(&"type.convertToParagraphText") && !listed.contains(&"type.convertToPointText"), "point text: {listed:?}");
    let (_app, menu, _) = editing(Tool::Type, json!({"text": "Hello", "size": 14, "box": [4, 4, 120, 60]}));
    let listed = ids(&menu);
    assert!(listed.contains(&"type.convertToPointText") && !listed.contains(&"type.convertToParagraphText"), "paragraph text: {listed:?}");
}

#[test]
fn clear_deletes_the_selected_characters_and_greys_at_a_caret() {
    let (mut app, menu, layer) = editing(Tool::Type, point());
    let before = text_of(&app, layer);
    if let Some(edit) = app.ui.text_edit.as_mut() {
        edit.anchor = 0;
        edit.caret = 0;
    }
    assert!(!available(&app, &menu, EDIT_CLEAR), "greyed with only a caret");
    if let Some(edit) = app.ui.text_edit.as_mut() {
        edit.caret = 2;
    }
    assert!(available(&app, &menu, EDIT_CLEAR), "enabled with selected characters");
    let ctx = app.ctx().clone();
    choose(&mut app, &ctx, EDIT_CLEAR);
    let after = text_of(&app, layer);
    assert!(after.chars().count() < before.chars().count() && before.ends_with(&after), "the selected characters went: {before:?} -> {after:?}");
    assert!(app.ui.text_edit.is_some(), "the edit stays live");
    assert!(app.session.active().unwrap().doc.layer(LayerId(layer)).is_some(), "the layer stays");
}

#[test]
fn the_type_mask_edit_keeps_its_own_rows() {
    let (_app, menu, _) = editing(Tool::VerticalTypeMask, point());
    let listed = ids(&menu);
    assert!(listed.contains(&"edit.undo") && listed.contains(&"type.rasterizeTypeLayer"), "the mask edit's rows stay: {listed:?}");
    assert!(!listed.contains(&EDIT_CLEAR), "Clear was measured for type edits only: {listed:?}");
}
