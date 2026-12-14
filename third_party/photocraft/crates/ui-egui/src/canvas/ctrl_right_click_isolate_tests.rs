use egui::Modifiers;
use serde_json::json;

use super::ISOLATE;
use crate::{PhotocraftApp, canvas::testing, canvas_tool_menu, state::Tool};

const HIT: [f64; 2] = [30.0, 25.0];
const TOOLS: [Tool; 7] =
    [Tool::RectMarquee, Tool::EllipseMarquee, Tool::SingleRowMarquee, Tool::SingleColumnMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso];

fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 80, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Red"})).unwrap();
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 50, "height": 40})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    app
}

fn rows(app: &PhotocraftApp) -> Vec<craft::ui::contract::Entry<String>> {
    let menu = app.ui.canvas_tool_menu.as_ref().expect("the layer picker opens");
    assert!(matches!(menu.kind, canvas_tool_menu::MenuKind::Layers { .. }));
    canvas_tool_menu::entries(app, menu)
}

#[test]
fn marquee_and_lasso_command_right_click_adds_isolate_after_the_hit_layers() {
    for (i, tool) in TOOLS.into_iter().enumerate() {
        let mut app = app(tool);
        let mods = if i % 2 == 0 { Modifiers::COMMAND } else { Modifiers::COMMAND | Modifiers::SHIFT };
        testing::secondary_click(&mut app, HIT, mods);
        let items = rows(&app);
        assert_eq!(items.len(), 4, "{tool:?}");
        assert_eq!(items[0].label().as_str(), "Red", "{tool:?}");
        assert_eq!(items[1].label().as_str(), "Background", "{tool:?}");
        assert!(items[2].is_separator(), "{tool:?}");
        assert_eq!(items[3].label().as_str(), "Isolate Layers", "{tool:?}");
        let command = items[3].value().unwrap();
        assert_eq!(command, ISOLATE);
        assert!(app.session.active().unwrap().isolated_layers.is_empty());
        let ctx = app.ctx().clone();
        canvas_tool_menu::choose(&mut app, &ctx, command);
        assert!(app.ui.canvas_tool_menu.is_none(), "{tool:?}");
        let doc = app.session.active().unwrap();
        assert!(!doc.isolated_layers.is_empty(), "{tool:?}");
        assert_eq!(doc.isolated_layers, doc.selected_layers(), "{tool:?}");
    }
}

#[test]
fn selection_isolate_preserves_frame_move_and_unmodified_selection_menus() {
    for (tool, mods, isolate) in [(Tool::Frame, Modifiers::NONE, true), (Tool::Move, Modifiers::NONE, false), (Tool::QuickSelection, Modifiers::COMMAND, false)]
    {
        let mut app = app(tool);
        testing::secondary_click(&mut app, HIT, mods);
        let items = rows(&app);
        assert_eq!(items[0].label().as_str(), "Red", "{tool:?}");
        assert_eq!(items.iter().any(|item| item.value().is_some_and(|id| id == ISOLATE)), isolate, "{tool:?}");
    }
    let mut app = app(Tool::RectMarquee);
    testing::secondary_click(&mut app, HIT, Modifiers::NONE);
    assert!(matches!(app.ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind), Some(canvas_tool_menu::MenuKind::Tool)));
}
