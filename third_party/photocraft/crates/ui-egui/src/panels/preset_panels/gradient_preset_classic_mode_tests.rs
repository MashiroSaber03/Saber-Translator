//! #17494: a Gradient tool preset neither stores nor changes the Gradient / Classic gradient mode, as in the
//! reference application, and still restores the tool's other options. Reset Tool and Reset All Tools still
//! put the mode back to Gradient.

use photocraft_engine::presets::PresetsExt;
use serde_json::{Value, json};

use super::{new_params, select};
use crate::PhotocraftApp;
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Gradient;
    app
}

/// The + button's preset, made from the current Gradient tool options; its name and stored options.
fn save(app: &mut PhotocraftApp) -> (String, serde_json::Map<String, Value>) {
    let name = app.run("tool.presets.new", new_params(app, Tool::Gradient)).unwrap()["name"].as_str().unwrap().to_string();
    let stored = app.session.presets().tool_presets.iter().find(|t| t.name == name).unwrap().options["toolOptions"].as_object().unwrap().clone();
    (name, stored)
}

#[test]
fn a_new_gradient_preset_does_not_store_the_mode() {
    for classic in [false, true] {
        let mut app = app();
        app.ui.tool_options.gradient_classic = classic;
        let (_, stored) = save(&mut app);
        assert!(!stored.contains_key("gradient_classic"), "classic {classic}: {stored:?}");
        assert!(stored.contains_key("gradient_style"), "the tool's own options are still stored: {stored:?}");
    }
}

/// Both ways: made in one mode, chosen in the other, the mode stays.
#[test]
fn choosing_a_gradient_preset_keeps_the_mode() {
    for made_classic in [false, true] {
        let mut app = app();
        app.ui.tool_options.gradient_classic = made_classic;
        let (name, _) = save(&mut app);
        app.ui.tool_options.gradient_classic = !made_classic;
        select(&mut app, &name);
        assert_eq!(app.ui.tool, Tool::Gradient);
        assert_eq!(app.ui.tool_options.gradient_classic, !made_classic, "a preset made with classic {made_classic} changed the mode");
    }
}

/// A preset saved by an older build still holds the key: choosing it leaves the mode alone too.
#[test]
fn an_older_preset_holding_the_mode_leaves_it_alone() {
    for stored_classic in [false, true] {
        let mut app = app();
        app.run(
            "tool.presets.new",
            json!({"name": "Old", "tool": "gradient", "options": {"toolOptions": {"gradient_classic": stored_classic, "gradient_style": "radial"}}}),
        )
        .unwrap();
        app.ui.tool_options.gradient_classic = !stored_classic;
        select(&mut app, "Old");
        assert_eq!(app.ui.tool_options.gradient_classic, !stored_classic, "an old preset with classic {stored_classic} changed the mode");
        assert_eq!(app.ui.tool_options.gradient_style, "radial", "its other options still apply");
    }
}

#[test]
fn choosing_a_gradient_preset_restores_the_other_options() {
    let mut app = app();
    let o = &mut app.ui.tool_options;
    o.gradient_style = "radial".into();
    o.gradient_reverse = !o.gradient_reverse;
    o.gradient_dither = !o.gradient_dither;
    o.gradient_blend_mode = photocraft_color::BlendMode::Multiply;
    o.fill_opacity = 50.0;
    let made = (*app.ui.tool_options).clone();
    let (name, _) = save(&mut app);

    let o = &mut app.ui.tool_options;
    o.gradient_style = "linear".into();
    o.gradient_reverse = !made.gradient_reverse;
    o.gradient_dither = !made.gradient_dither;
    o.gradient_blend_mode = photocraft_color::BlendMode::Normal;
    o.fill_opacity = 100.0;
    select(&mut app, &name);
    let o = &app.ui.tool_options;
    assert_eq!(o.gradient_style, made.gradient_style);
    assert_eq!(o.gradient_reverse, made.gradient_reverse);
    assert_eq!(o.gradient_dither, made.gradient_dither);
    assert_eq!(o.gradient_blend_mode, made.gradient_blend_mode);
    assert_eq!(o.fill_opacity, made.fill_opacity);
}

/// Reset Tool with the Gradient tool and Reset All Tools still put the mode back to Gradient; Reset Tool on
/// another tool leaves it.
#[test]
fn reset_still_resets_the_mode() {
    let mut app = app();
    let ctx = app.ctx().clone();
    app.ui.tool_options.gradient_classic = true;
    app.ui.tool = Tool::Brush;
    crate::menus::invoke(&mut app, &ctx, crate::tool_reset::RESET, json!({})).unwrap();
    assert!(app.ui.tool_options.gradient_classic, "the Brush's Reset Tool is not the Gradient tool's");

    app.ui.tool = Tool::Gradient;
    crate::menus::invoke(&mut app, &ctx, crate::tool_reset::RESET, json!({})).unwrap();
    assert!(!app.ui.tool_options.gradient_classic);

    app.ui.tool_options.gradient_classic = true;
    crate::menus::invoke(&mut app, &ctx, crate::tool_reset::RESET_ALL, json!({"confirmed": true})).unwrap();
    assert!(!app.ui.tool_options.gradient_classic);
}
