//! Ordinary horizontal point Type uses the mask presentation only in the measured document modes.

use craft::layers::ui::tree::LayerTree;
use egui::Modifiers;
use photocraft_doc::{ColorMode, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{ToolEvent, tool_event};
use crate::panels::layers_tree;
use crate::state::Tool;

use super::host::type_text;
use super::mask_replace_selection_tests::{click, selection};

fn app(mode: ColorMode, tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 400, "height": 240, "background": "white"})).unwrap();
    match mode {
        ColorMode::Indexed => {
            app.run("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
        }
        ColorMode::Bitmap => {
            app.run("image.mode.grayscale", json!({})).unwrap();
            app.run("image.mode.bitmap", json!({"method": "threshold", "frequency": 12, "shape": "diamond"})).unwrap();
        }
        ColorMode::Multichannel => {
            app.run("image.mode.multichannel", json!({})).unwrap();
        }
        _ => assert_eq!(mode, ColorMode::Rgb, "the fixture creates RGB directly"),
    }
    assert_eq!(app.session.active().unwrap().doc.mode, mode);
    app.run("select.rect", json!({"x": 270, "y": 150, "width": 40, "height": 30})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool_options.type_size = 48.0;
    app.ui.tool = tool;
    app
}

fn visible_rows(app: &PhotocraftApp) -> Vec<LayerId> {
    let st = app.session.active_tracked().unwrap();
    let model = layers_tree::model(app, st, &app.ui.layer_filter, false, None);
    model.as_ref().as_ref().unwrap().children(None)
}

#[test]
fn point_type_mask_preview_keeps_the_selection_and_hides_only_the_working_row() {
    for mode in [ColorMode::Indexed, ColorMode::Bitmap, ColorMode::Multichannel] {
        let mut app = app(mode, Tool::Type);
        let rows = visible_rows(&app);
        let before = selection(&app);
        let foreground = app.session.tools.foreground;
        click(&mut app, 80.0, 120.0, Modifiers::NONE);
        type_text(&mut app, "Hi");

        let ed = app.ui.text_edit.as_ref().unwrap();
        let id = LayerId(ed.layer);
        assert!(!ed.mask, "ordinary Type keeps its own commit path");
        assert_eq!(super::special_mode_mask_layer(&app, 0), Some(id), "{mode:?}");
        let doc = &app.session.active().unwrap().doc;
        assert!(doc.layer(id).unwrap().visible, "preview does not change document visibility");
        assert!(super::text_layer(doc, id).unwrap().cache.as_ref().is_some_and(|s| !s.content_bounds().is_empty()));
        let (shown, key) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(key, 0);
        assert!(!shown.layer(id).unwrap().visible);
        assert_eq!(visible_rows(&app), rows, "{mode:?}: the working row stays out of the Layers model");
        assert!(selection(&app) == before, "{mode:?}: the existing selection stays present");
        assert_eq!(app.session.tools.foreground, foreground);

        super::commit(&mut app);
        let (after, key) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(key, 0);
        assert!(after.layer(id).is_none(), "{mode:?}: the commit removes the working type layer");
    }
}

#[test]
fn rgb_vertical_type_and_paragraph_type_keep_their_editing_display() {
    for (mode, tool, paragraph) in
        [(ColorMode::Rgb, Tool::Type, false), (ColorMode::Indexed, Tool::VerticalType, false), (ColorMode::Indexed, Tool::Type, true)]
    {
        let mut app = app(mode, tool);
        if paragraph {
            tool_event(&mut app, ToolEvent::Down { x: 80.0, y: 120.0, pressure: 1.0 }, Modifiers::NONE);
            tool_event(&mut app, ToolEvent::Move { x: 250.0, y: 200.0, pressure: 1.0 }, Modifiers::NONE);
            tool_event(&mut app, ToolEvent::Up { x: 250.0, y: 200.0 }, Modifiers::NONE);
        } else {
            click(&mut app, 80.0, 120.0, Modifiers::NONE);
        }
        let id = LayerId(app.ui.text_edit.as_ref().unwrap().layer);
        assert_eq!(super::special_mode_mask_layer(&app, 0), None);
        let (shown, key) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(key, 0);
        assert!(shown.layer(id).unwrap().visible);
        assert!(visible_rows(&app).contains(&id));
    }
}
