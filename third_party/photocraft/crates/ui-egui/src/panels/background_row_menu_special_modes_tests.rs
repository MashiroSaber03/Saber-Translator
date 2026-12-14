//! #18165: the Background row has a short menu in Bitmap and Multichannel only.
use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::{LayerPart, LayerRowKey, LayerTree as _};
use craft::ui::contract::Entry;
use photocraft_doc::{ColorMode, Layer, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, row_menu};

const QUICK: &str = "layer.quickExportAsPng";
const EXPORT: &str = "layer.exportAs";
const ARTBOARD: &str = "layer.new.artboardFromLayers";

fn app(mode: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24, "mode": mode, "background": "white"})).unwrap();
    app
}

fn background(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().doc.background().expect("a structural Background").id
}

fn target(id: LayerId) -> MenuTarget<LayerId> {
    MenuTarget::new(Some(LayerRowKey::Layer(id)))
}

fn menu(app: &PhotocraftApp, target: &MenuTarget<LayerId>) -> Vec<Entry<String>> {
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, target)
}

fn values(menu: &[Entry<String>]) -> Vec<Option<&str>> {
    menu.iter().map(|entry| entry.value().map(String::as_str)).collect()
}

fn label_colors(app: &PhotocraftApp, target: &MenuTarget<LayerId>) -> bool {
    let st = app.session.active().unwrap();
    PhotoLayers::new(app, st, &Default::default(), false, None).label_colors_in_menu(target)
}

fn assert_bitmap_menu(app: &PhotocraftApp) {
    let target = target(background(app));
    let entries = menu(app, &target);
    assert_eq!(values(&entries), [Some(QUICK), Some(EXPORT), None, Some(ARTBOARD)]);
    assert!(!label_colors(app, &target));
    for (entry, id) in entries.iter().filter(|entry| entry.is_item()).zip([QUICK, EXPORT, ARTBOARD]) {
        assert_eq!(entry.is_enabled(), crate::menus::is_enabled(app, id), "existing command rules: {id}");
    }
    assert_eq!(entries[0].label().as_str(), crate::shortcuts::command_label(app, "Quick Export as PNG", QUICK));
    assert_eq!(entries[1].label().as_str(), crate::shortcuts::command_label(app, "Export As…", EXPORT));
    assert!(entries[0].label().as_str().ends_with(&crate::shortcuts::pretty("Cmd+Shift+'")));
    assert!(entries[1].label().as_str().ends_with(&crate::shortcuts::pretty("Cmd+Alt+Shift+'")));
}

#[test]
fn a_new_bitmap_background_has_only_export_shortcuts_and_artboard() {
    assert_bitmap_menu(&app("bitmap"));
}

#[test]
fn a_background_converted_to_bitmap_uses_the_same_short_menu() {
    let mut app = app("rgb");
    app.run("image.mode.grayscale", json!({})).unwrap();
    app.run("image.mode.bitmap", json!({})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.mode, ColorMode::Bitmap);
    assert_bitmap_menu(&app);
}

#[test]
fn bitmap_export_labels_follow_changed_and_removed_shortcuts() {
    let mut app = app("bitmap");
    app.session.prefs.edit(|prefs| {
        prefs.shortcuts.insert(QUICK.into(), "Cmd+Alt+K".into());
        prefs.shortcuts.insert(EXPORT.into(), String::new());
    });
    let entries = menu(&app, &target(background(&app)));
    assert_eq!(entries[0].label().as_str(), crate::shortcuts::command_label(&app, "Quick Export as PNG", QUICK));
    assert!(entries[0].label().as_str().ends_with(&crate::shortcuts::pretty("Cmd+Alt+K")));
    assert_eq!(entries[1].label().as_str(), "Export As…");
}

/// Image › Mode › Multichannel keeps the Background row (#18164).
fn multichannel_background() -> Box<PhotocraftApp> {
    let mut app = app("cmyk");
    app.run("image.mode.multichannel", json!({})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.mode, ColorMode::Multichannel);
    app
}

#[test]
fn a_structural_multichannel_background_has_only_artboard() {
    let mut app = multichannel_background();
    let id = background(&app);
    let target = target(id);
    assert_eq!(values(&menu(&app, &target)), [Some(ARTBOARD)]);
    assert!(!label_colors(&app, &target));
    assert_eq!(menu(&app, &target)[0].is_enabled(), crate::menus::is_enabled(&app, ARTBOARD));
    app.session
        .edit("rename fixture", |doc, _| {
            doc.layer_mut(id).unwrap().name = "背景".into();
            Ok(())
        })
        .unwrap();
    assert_eq!(values(&menu(&app, &target)), [Some(ARTBOARD)], "the Background is structural");
}

#[test]
fn ordinary_background_modes_keep_the_existing_entries() {
    let app = app("rgb");
    let state = app.session.active().unwrap();
    let layer = state.doc.background().unwrap();
    for mode in [ColorMode::Rgb, ColorMode::Grayscale, ColorMode::Indexed, ColorMode::Cmyk, ColorMode::Lab, ColorMode::Duotone] {
        let actual = super::row_entries(layer, false, false, true, false, mode, false);
        let mut expected = vec![Some(("Layer from Background…", "layer.new.layerFromBackground")), None];
        expected.extend(super::entries(layer, false, false));
        assert_eq!(actual, expected, "{mode:?}");
    }
    let target = target(layer.id);
    let rows = menu(&app, &target);
    assert!(rows.iter().any(|entry| entry.label().as_str() == "Rename Layer…"));
    // The Background's name menu has no colour rows (#18482).
    assert!(!label_colors(&app, &target));
    assert_eq!(rows.iter().find(|entry| entry.value().is_some_and(|id| id == QUICK)).unwrap().label().as_str(), "Quick Export as PNG");
}

#[test]
fn non_background_rows_and_multi_selections_keep_their_menus() {
    for mut app in [app("bitmap"), multichannel_background()] {
        let background = background(&app);
        let other = app
            .session
            .edit("ordinary row fixture", |doc, active| {
                let mut row = Layer::raster("Background", doc.pixel_format());
                row.locks.transparency = true;
                row.locks.position = true;
                let id = row.id;
                doc.layers.push(row);
                *active = Some(id);
                Ok(id)
            })
            .unwrap();
        let state = app.session.active().unwrap();
        let row = state.doc.layer(other).unwrap();
        assert!(!state.doc.is_background(other));
        assert_eq!(super::row_entries(row, false, false, false, false, state.doc.mode, false), super::entries(row, false, false));
        let target_other = target(other);
        assert!(menu(&app, &target_other).iter().any(|entry| entry.label().as_str() == "Rename Layer…"));
        assert!(label_colors(&app, &target_other));
        let mut multi = target(background);
        multi.on_selection = true;
        assert!(values(&menu(&app, &multi)).contains(&Some("layer.duplicate")));
        assert!(menu(&app, &multi).iter().any(|entry| entry.label().as_str() == "Rename Layer…"));
        assert!(label_colors(&app, &multi));
        let mut thumbnail = target(background);
        thumbnail.part = Some(LayerPart::Pixels);
        assert!(label_colors(&app, &thumbnail), "thumbnail menu is unchanged");
    }
}
