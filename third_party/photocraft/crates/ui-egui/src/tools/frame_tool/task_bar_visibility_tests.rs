//! When the frame's contextual task bar shows (#19677), as measured in the reference on an 800 x 600 document with a
//! pixel layer "Red", an empty frame and a frame holding Red: with one rectangle frame active the bar shows with every
//! tool but Crop, also for a hidden frame; two layers selected, the frame's content active or a selection active take
//! it away. The real app window checks that the bar is on screen; the rule itself is checked through `wanted`.

use super::wanted;
use crate::PhotocraftApp;
use crate::state::Tool;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{Layer, LayerId};
use photocraft_geom::Rect;
use serde_json::json;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

/// The measured document: "Red" (a red rectangle), an empty frame and a frame holding Red.
struct Scene {
    empty: LayerId,
    filled: LayerId,
    content: LayerId,
}

fn build(app: &mut PhotocraftApp) -> Scene {
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    let content = app
        .session
        .edit("Red", |doc, active| {
            let mut red = Layer::raster("Red", doc.pixel_format());
            red.surface_mut().unwrap().fill_rect(Rect::new(100, 100, 400, 300), &[1., 0., 0., 1.]);
            let id = red.id;
            doc.layers.push(red);
            *active = Some(id);
            Ok(id)
        })
        .unwrap();
    let empty = app.run("layer.new.frame", json!({"x": 450, "y": 100, "width": 250, "height": 200})).unwrap();
    let filled = app.run("layer.new.frame", json!({"x": 80, "y": 320, "width": 300, "height": 220, "layer": content.0})).unwrap();
    app.sync_views();
    Scene { empty: layer_of(&empty), filled: layer_of(&filled), content }
}

fn layer_of(v: &serde_json::Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

fn hide(app: &mut PhotocraftApp, id: LayerId, hidden: bool) {
    app.session
        .edit("Visibility", |doc, _| {
            doc.layer_mut(id).unwrap().visible = !hidden;
            Ok(())
        })
        .unwrap();
}

fn app() -> (Box<PhotocraftApp>, Scene) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let scene = build(&mut app);
    (app, scene)
}

fn select(app: &mut PhotocraftApp, id: LayerId) {
    app.run("layer.select", json!({"layer": id.0})).unwrap();
}

fn bar(app: &PhotocraftApp) -> Option<LayerId> {
    wanted(app).map(|l| l.id)
}

const MEASURED_TOOLS: [Tool; 5] = [Tool::Move, Tool::Brush, Tool::RectMarquee, Tool::Type, Tool::Frame];

#[test]
fn one_active_frame_has_its_bar_with_every_measured_tool_but_crop() {
    let (mut app, s) = app();
    for frame in [s.empty, s.filled] {
        select(&mut app, frame);
        for tool in MEASURED_TOOLS {
            app.ui.tool = tool;
            assert_eq!(bar(&app), Some(frame), "{tool:?}");
        }
        app.ui.tool = Tool::Crop;
        assert_eq!(bar(&app), None, "Crop keeps its own bar");
    }
}

#[test]
fn a_hidden_frame_keeps_its_bar() {
    let (mut app, s) = app();
    for frame in [s.empty, s.filled] {
        hide(&mut app, frame, true);
        select(&mut app, frame);
        for tool in MEASURED_TOOLS {
            app.ui.tool = tool;
            assert_eq!(bar(&app), Some(frame), "{tool:?}");
        }
    }
}

#[test]
fn two_selected_layers_take_the_bar_away() {
    let (mut app, s) = app();
    for tool in MEASURED_TOOLS {
        app.ui.tool = tool;
        select(&mut app, s.empty);
        app.run("layer.select", json!({"layer": s.filled.0, "mode": "add"})).unwrap();
        assert_eq!(app.session.active().unwrap().selected_layers().len(), 2);
        assert_eq!(bar(&app), None, "{tool:?}");
    }
}

#[test]
fn the_frames_content_active_takes_the_bar_away() {
    let (mut app, s) = app();
    select(&mut app, s.content);
    for tool in MEASURED_TOOLS {
        app.ui.tool = tool;
        assert_eq!(bar(&app), None, "{tool:?}");
    }
}

#[test]
fn an_active_selection_takes_the_bar_away() {
    let (mut app, s) = app();
    select(&mut app, s.empty);
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 40, "height": 40})).unwrap();
    for tool in MEASURED_TOOLS {
        app.ui.tool = tool;
        assert_eq!(bar(&app), None, "{tool:?}");
    }
    app.run("select.deselect", json!({})).unwrap();
    assert_eq!(bar(&app), Some(s.empty), "Deselect brings it back");
}

/// Not measured: an ellipse frame and a frame inside a group keep the earlier rule (the Frame tool, a visible frame).
#[test]
fn unmeasured_frames_keep_the_frame_tool_and_visible_rule() {
    let (mut app, _) = app();
    let ellipse = app.run("layer.new.frame", json!({"x": 20, "y": 20, "width": 100, "height": 80, "shape": "ellipse"})).unwrap();
    let ellipse = layer_of(&ellipse);
    let grouped = app.run("layer.new.frame", json!({"x": 600, "y": 400, "width": 100, "height": 80})).unwrap();
    let grouped = layer_of(&grouped);
    select(&mut app, grouped);
    app.run("layer.groupLayers", json!({})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.path_of(grouped).map(|p| p.len()), Some(2), "the frame sits in a group");
    for frame in [ellipse, grouped] {
        hide(&mut app, frame, false);
        select(&mut app, frame);
        app.ui.tool = Tool::Frame;
        assert_eq!(bar(&app), Some(frame), "{frame:?} with the Frame tool");
        app.ui.tool = Tool::Move;
        assert_eq!(bar(&app), None, "{frame:?} with the Move tool");
        app.ui.tool = Tool::Frame;
        hide(&mut app, frame, true);
        assert_eq!(bar(&app), None, "{frame:?} hidden");
    }
}

/// The real app window: the frame bar is on screen with the Move and Brush tools, and goes with two layers selected.
#[test]
fn the_bar_is_on_screen_with_the_move_and_brush_tools() {
    let mut s = None;
    let mut h: AppHarness = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        let theme = crate::theme::AppTheme::pro();
        PhotocraftApp::setup_context(&cc.egui_ctx, theme.clone());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.save_theme(&theme).unwrap();
        s = Some(build(&mut app));
        app
    });
    let s = s.unwrap();
    for tool in [Tool::Move, Tool::Brush] {
        select(h.state_mut(), s.filled);
        h.state_mut().ui.tool = tool;
        h.run_steps(4);
        assert!(h.query_by_label("Move bar").is_some(), "{tool:?}: the frame bar shows");
        h.state_mut().run("layer.select", json!({"layer": s.empty.0, "mode": "add"})).unwrap();
        h.run_steps(4);
        assert!(h.query_by_label("Move bar").is_none(), "{tool:?}: two layers selected, no frame bar");
    }
}
