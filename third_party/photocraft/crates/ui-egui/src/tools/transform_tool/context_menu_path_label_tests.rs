//! #16730: only the resolved shape/path box names its first row Free Transform Path.

use super::*;
use crate::state::Tool;
use craft::draw::ui::transform::{TransformChoice, TransformMenuWords};
use craft::ui::runtime::env::Words;
use serde_json::json;

fn app(kind: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100})).unwrap();
    match kind {
        "shape" => {
            app.run("shape.create", json!({"kind": "rect", "rect": [20, 20, 80, 40], "fill": "#000000"})).unwrap();
        }
        "path" => {
            app.run("path.set", json!({"name": "work", "path": {"subpaths": [{"closed": true, "knots": [[20, 20], [80, 20], [80, 60], [20, 60]]}]}})).unwrap();
            app.ui.tool = Tool::PathSelection;
        }
        "type" => {
            app.run("type.create", json!({"x": 20, "y": 60, "text": "AB", "size": 24})).unwrap();
        }
        _ => {
            app.run("layer.new.layer", json!({})).unwrap();
            app.run("edit.fill", json!({"color": "#000000"})).unwrap();
            if kind == "group" {
                app.run("layer.new.groupFromLayers", json!({})).unwrap();
            }
        }
    }
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "edit.freeTransform", json!({})).unwrap();
    app
}

fn assert_menu(app: &PhotocraftApp, label: &str) {
    let t = app.ui.transform.as_ref().unwrap();
    let pv = app.transform_preview.as_ref().unwrap();
    let inherited = Words::english();
    let words = box_menu_words(t, &pv.doc).map_or_else(|| inherited.clone(), |rows| inherited.overlay(&rows));
    let actual = t.session.menu(&words.set::<TransformMenuWords>());
    let before = t.session.menu(&inherited.set::<TransformMenuWords>());
    assert_eq!(actual.len(), before.len());
    for (index, (actual, before)) in actual.iter().zip(&before).enumerate() {
        assert_eq!(actual.label().as_str(), if index == 0 { label } else { before.label().as_str() });
        assert_eq!(actual.value(), before.value(), "same action at row {index}");
        assert_eq!(actual.is_enabled(), before.is_enabled(), "same enabled state at row {index}");
    }
    assert!(matches!(actual.first().and_then(|entry| entry.value()), Some(TransformChoice::Mode(_))));
}

#[test]
fn shape_and_selected_path_change_only_the_first_label() {
    for kind in ["shape", "path"] {
        assert_menu(&app(kind), "Free Transform Path");
    }
}

#[test]
fn pixel_type_group_and_transform_selection_keep_their_menu() {
    for kind in ["pixel", "type", "group"] {
        assert_menu(&app(kind), "Free Transform");
    }
    let mut app = app("pixel");
    cancel(&mut app);
    app.run("select.rect", json!({"x": 20, "y": 20, "width": 80, "height": 40})).unwrap();
    let ctx = app.ctx().clone();
    begin::begin_selection(&mut app, &ctx).unwrap();
    assert_menu(&app, "Free Transform");
}

#[test]
fn menu_uses_the_session_target_even_if_tool_or_active_layer_changes() {
    let mut shape = app("shape");
    shape.ui.tool = Tool::Brush;
    shape.session.execute("layer.new.layer", json!({"name": "Free Transform"})).unwrap();
    assert_menu(&shape, "Free Transform Path");
    let mut pixel = app("pixel");
    pixel.ui.tool = Tool::PathSelection;
    pixel.session.execute("shape.create", json!({"kind": "rect", "rect": [20, 20, 80, 40], "fill": "#000000"})).unwrap();
    assert_menu(&pixel, "Free Transform");
}

#[test]
fn shape_scopes_do_not_relabel_mask_selection_or_multiple_layer_boxes() {
    let mut app = app("shape");
    let t = app.ui.transform.as_mut().unwrap();
    t.target = Some(json!("mask"));
    assert_menu(&app, "Free Transform");
    let t = app.ui.transform.as_mut().unwrap();
    t.target = None;
    t.selection = true;
    assert_menu(&app, "Free Transform");
    let t = app.ui.transform.as_mut().unwrap();
    t.selection = false;
    t.layers = vec![t.layer];
    assert_menu(&app, "Free Transform");
}

#[test]
fn word_override_is_local_to_the_box_and_preserves_other_translations() {
    use craft::ui::runtime::env::Env;
    let app = app("shape");
    let rows = box_menu_words(app.ui.transform.as_ref().unwrap(), &app.transform_preview.as_ref().unwrap().doc).unwrap();
    let inherited = std::sync::Arc::new(Words::new(|word| match word.id {
        "transformMenu.freeTransform" => Some("Inherited transform".into()),
        "transformMenu.rotate" => Some("Inherited rotate".into()),
        _ => None,
    }));
    let mut fixture = craft::ui::testing::Fixture::new(move |ui| {
        with_env(
            ui,
            |set| set.words = Some(WordsOverride::Replace(inherited.clone())),
            |ui| {
                assert_eq!(Env::of(ui).words::<TransformMenuWords>().free_transform.as_str(), "Inherited transform");
                with_env(
                    ui,
                    |set| set.words = Some(WordsOverride::Overlay(rows.clone())),
                    |ui| {
                        let words = Env::of(ui).words::<TransformMenuWords>();
                        assert_eq!(words.free_transform.as_str(), "Free Transform Path");
                        assert_eq!(words.rotate.as_str(), "Inherited rotate");
                    },
                );
                assert_eq!(Env::of(ui).words::<TransformMenuWords>().free_transform.as_str(), "Inherited transform");
            },
        );
    });
    fixture.settle();
}
