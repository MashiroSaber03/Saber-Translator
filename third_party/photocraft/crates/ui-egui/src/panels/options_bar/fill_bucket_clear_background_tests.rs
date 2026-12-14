use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{BlendMode, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::brush_mode_menu::{self, Item};
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn app(behind: bool) -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let background = app.session.active().unwrap().active_layer.unwrap();
    let top = LayerId(app.run("layer.new.layer", json!({"name": "Top"})).unwrap()["layer"].as_u64().unwrap());
    app.session
        .edit("fixture", |doc, _| {
            doc.layer_mut(top).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(100, 100, 200, 200), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.run("tools.setColors", json!({"foreground": "#00ff00"})).unwrap();
    app.ui.tool = Tool::PaintBucket;
    app.ui.remember_group_tool(Tool::PaintBucket);
    app.ui.tool_options.bucket_clear = !behind;
    app.ui.tool_options.bucket_behind = behind;
    app.sync_views();
    (app, background, top)
}

fn select(app: &mut PhotocraftApp, layer: LayerId) {
    app.run("layer.select", json!({"layer": layer.0})).unwrap();
}

fn stored(app: &PhotocraftApp, behind: bool) {
    assert_eq!(app.ui.tool_options.bucket_clear, !behind);
    assert_eq!(app.ui.tool_options.bucket_behind, behind);
}

#[test]
fn background_shows_normal_and_returning_to_top_recovers_the_stored_mode() {
    for behind in [false, true] {
        let (mut app, background, top) = app(behind);
        let wanted = if behind { Item::Behind } else { Item::Clear };
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(wanted));
        select(&mut app, background);
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(Item::Blend(BlendMode::Normal)));
        stored(&app, behind);
        let entries = super::mode_entries(Tool::PaintBucket, false, false);
        for mode in [super::PaintMode::Clear, super::PaintMode::Behind] {
            assert!(!entries.iter().find(|entry| entry.value() == Some(&mode)).unwrap().is_enabled());
        }
        select(&mut app, top);
        stored(&app, behind);
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(wanted));
    }
}

#[test]
fn background_click_uses_normal_and_adds_one_paint_bucket_state_without_storing_it() {
    for behind in [false, true] {
        let (mut app, background, top) = app(behind);
        select(&mut app, background);
        let before = app.session.active().unwrap().history.past_len();
        tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, egui::Modifiers::NONE);
        tool_event(&mut app, ToolEvent::Up { x: 20.0, y: 20.0 }, egui::Modifiers::NONE);
        let state = app.session.active().unwrap();
        assert_eq!(state.doc.layer(background).unwrap().surface().unwrap().rgba(20, 20), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(state.history.past_len(), before + 1);
        assert_eq!(app.session.journal.last().unwrap().0, "paint.bucket");
        assert_eq!(app.session.journal.last().unwrap().1["mode"], "Normal");
        stored(&app, behind);
        select(&mut app, top);
        stored(&app, behind);
    }
}

#[test]
fn a_normal_pick_keeps_the_stored_mode_and_multiply_replaces_it() {
    for behind in [false, true] {
        let (mut app, background, _) = app(behind);
        select(&mut app, background);
        brush_mode_menu::choose(&mut app, Item::Blend(BlendMode::Normal));
        stored(&app, behind);
        brush_mode_menu::choose(&mut app, Item::Blend(BlendMode::Multiply));
        assert!(!app.ui.tool_options.bucket_clear && !app.ui.tool_options.bucket_behind);
        assert_eq!(app.ui.tool_options.bucket_blend_mode, BlendMode::Multiply);
    }
}

#[test]
fn tool_switch_commits_shown_normal_only_while_the_background_is_active() {
    for behind in [false, true] {
        for background_active in [false, true] {
            let (mut app, background, _) = app(behind);
            if background_active {
                select(&mut app, background);
            }
            crate::tool_memory::select(&mut app, Tool::Brush);
            crate::tool_memory::select(&mut app, Tool::PaintBucket);
            if background_active {
                assert!(!app.ui.tool_options.bucket_clear && !app.ui.tool_options.bucket_behind);
                assert_eq!(app.ui.tool_options.bucket_blend_mode, BlendMode::Normal);
            } else {
                stored(&app, behind);
            }
        }
    }
}

#[test]
fn a_hidden_background_preserves_the_bucket_mode_on_tool_switch_and_close() {
    for behind in [false, true] {
        let (mut app, _, _) = app(behind);
        app.run("file.new", json!({"width": 200, "height": 150, "background": "white"})).unwrap();
        let background = app.session.active().unwrap().active_layer.unwrap();
        assert!(super::bucket_background_normal(&app), "the visible Background qualifies");
        app.run("layer.setProps", json!({"layer": background.0, "visible": false})).unwrap();
        assert!(!super::bucket_background_normal(&app));
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(if behind { Item::Behind } else { Item::Clear }));

        crate::tool_memory::select(&mut app, Tool::Brush);
        stored(&app, behind);
        crate::tool_memory::select(&mut app, Tool::PaintBucket);
        app.run("file.close", json!({"save": "discard"})).unwrap();
        assert_eq!(app.session.documents().len(), 1);
        stored(&app, behind);
    }
}

#[test]
fn keyboard_tool_switch_commits_the_background_mode() {
    let (mut app, background, _) = app(false);
    select(&mut app, background);
    crate::canvas::testing::key(&mut app, egui::Key::B, egui::Modifiers::NONE);
    assert_eq!(app.ui.tool, Tool::Brush);
    crate::canvas::testing::key(&mut app, egui::Key::G, egui::Modifiers::NONE);
    assert_eq!(app.ui.tool, Tool::PaintBucket);
    assert!(!app.ui.tool_options.bucket_clear && !app.ui.tool_options.bucket_behind);
}

#[test]
fn document_activation_keeps_the_mode_and_closing_the_active_background_document_commits_it() {
    for behind in [false, true] {
        let (mut app, _, _) = app(behind);
        app.run("file.new", json!({"width": 200, "height": 150, "background": "white"})).unwrap();
        assert!(super::bucket_background_normal(&app));
        stored(&app, behind);
        app.run("document.activate", json!({"document": 0})).unwrap();
        stored(&app, behind);
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(if behind { Item::Behind } else { Item::Clear }));
        app.run("document.activate", json!({"document": 1})).unwrap();
        app.run("file.close", json!({"document": 1})).unwrap();
        assert_eq!(app.session.documents().len(), 1);
        assert!(!app.ui.tool_options.bucket_clear && !app.ui.tool_options.bucket_behind);
        assert_eq!(app.ui.tool_options.bucket_blend_mode, BlendMode::Normal);
    }
}

#[test]
fn closing_an_inactive_background_document_keeps_the_stored_mode() {
    let (mut app, _, _) = app(false);
    app.run("file.new", json!({"width": 200, "height": 150, "background": "white"})).unwrap();
    app.run("document.activate", json!({"document": 0})).unwrap();
    app.run("file.close", json!({"document": 1})).unwrap();
    stored(&app, false);
}

#[test]
fn the_options_bar_shows_normal_and_picking_it_keeps_clear() {
    let (mut app, background, _) = app(false);
    select(&mut app, background);
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut harness = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1800.0, 300.0)).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
        },
        app,
    );
    harness.run_steps(4);
    harness.query_all_by_role(Role::ComboBox).find(|node| node.value().as_deref() == Some("Normal")).unwrap().click();
    harness.run_steps(2);
    harness.get_by_label("Normal").click();
    harness.run_steps(3);
    stored(harness.state(), false);
    assert!(harness.query_all_by_role(Role::ComboBox).any(|node| node.value().as_deref() == Some("Normal")));
}

#[test]
fn unmeasured_modes_depths_and_mask_targets_keep_the_previous_display() {
    for (mode, depth) in [("rgb", 16), ("rgb", 32), ("grayscale", 8)] {
        let (mut app, _, _) = app(false);
        app.run("file.new", json!({"width": 40, "height": 30, "mode": mode, "depth": depth, "background": "white"})).unwrap();
        assert!(!super::bucket_background_normal(&app));
        assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(Item::Clear));
        crate::tool_memory::select(&mut app, Tool::Brush);
        stored(&app, false);
    }
    let (mut app, background, _) = app(false);
    select(&mut app, background);
    app.session
        .edit("mask fixture", |doc, _| {
            doc.layer_mut(background).unwrap().mask = Some(photocraft_doc::LayerMask::reveal_all());
            Ok(())
        })
        .unwrap();
    app.ui.mask_target = true;
    assert_eq!(crate::canvas::paint_target(&app), json!("mask"));
    assert!(!super::bucket_background_normal(&app));
    assert_eq!(brush_mode_menu::current(&app, Tool::PaintBucket), Some(Item::Clear));
    crate::tool_memory::select(&mut app, Tool::Brush);
    stored(&app, false);
}

#[test]
fn analysis_tool_commands_commit_the_shown_bucket_mode_only_on_the_background() {
    for behind in [false, true] {
        for background_active in [false, true] {
            for (command, tool) in [("image.analysis.rulerTool", Tool::Ruler), ("image.analysis.countTool", Tool::Count)] {
                let (mut app, background, _) = app(behind);
                if background_active {
                    select(&mut app, background);
                }
                let ctx = app.ctx().clone();
                crate::menus::invoke(&mut app, &ctx, command, json!({})).unwrap();
                assert_eq!(app.ui.tool, tool);
                if background_active {
                    assert!(!app.ui.tool_options.bucket_clear && !app.ui.tool_options.bucket_behind, "{command}");
                    assert_eq!(app.ui.tool_options.bucket_blend_mode, BlendMode::Normal);
                } else {
                    stored(&app, behind);
                }
            }
        }
    }
}
