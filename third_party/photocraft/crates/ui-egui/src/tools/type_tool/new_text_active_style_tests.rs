//! #17913: with a point text layer active, new text the Type tool starts with a click or a
//! Shift+click takes that layer's font family, style and size, as the options bar shows for it,
//! instead of the tool's stored options. A pixel layer active keeps the tool's options, the colour
//! stays the foreground colour, and the stored options are not changed.
//!
//! The issue's *not measured* rows keep today's behaviour, pinned here: a paragraph (box) drag and
//! an active text layer inside a group.

use egui::Modifiers;
use photocraft_doc::LayerId;
use serde_json::json;

use super::super::mask_replace_selection_tests::{click, new_app};
use super::super::text_layer;
use crate::PhotocraftApp;
use crate::canvas::testing::{ToolEvent, tool_event};
use crate::state::Tool;

const TOOL: (&str, &str, f32) = ("Tool Font", "Regular", 48.0);

/// The family, style and size of the layer's first character run.
fn style(app: &PhotocraftApp, id: LayerId) -> (String, String, f32) {
    let t = text_layer(&app.session.active().unwrap().doc, id).expect("a type layer");
    let c = t.char_runs().into_iter().next().expect("a first character run").style;
    (c.font_family, c.font_style, c.size_pt)
}

/// The layer the open Type tool session made.
fn new_layer(app: &PhotocraftApp) -> LayerId {
    let ed = app.ui.text_edit.as_ref().expect("an open type session");
    assert!(ed.created && !ed.mask, "a new type layer");
    LayerId(ed.layer)
}

fn tool_options(app: &PhotocraftApp) -> (String, String, f32) {
    let o = &app.ui.tool_options;
    (o.type_font.clone(), o.type_style.clone(), o.type_size)
}

/// A document whose active layer is the point text `Alpha` (Inter Bold 60 pt, blue), with the
/// Type tool selected and its own options set apart from the layer's.
fn alpha_active() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = new_app();
    let id = app.run("type.create", json!({"text": "Alpha", "x": 60, "y": 120, "font": "Inter", "fontStyle": "Bold", "size": 60, "color": "#0000ff"})).unwrap()
        ["layer"]
        .as_u64()
        .unwrap();
    app.ui.tool = Tool::Type;
    app.ui.tool_options.type_font = TOOL.0.into();
    app.ui.tool_options.type_style = TOOL.1.into();
    app.ui.tool_options.type_size = TOOL.2;
    (app, LayerId(id))
}

fn tool() -> (String, String, f32) {
    (TOOL.0.into(), TOOL.1.into(), TOOL.2)
}

#[test]
fn a_click_on_empty_canvas_takes_the_active_layers_font_style_and_size() {
    let (mut app, alpha) = alpha_active();
    click(&mut app, 60.0, 320.0, Modifiers::NONE);
    let id = new_layer(&app);
    assert_ne!(id, alpha);
    assert_eq!(style(&app, id), style(&app, alpha), "the active layer's family, style and size");
}

#[test]
fn type_and_type_mask_inherit_an_active_layers_postscript_only_face() {
    for tool in [Tool::Type, Tool::HorizontalTypeMask] {
        let (mut app, _) = alpha_active();
        let active = LayerId(app.run("type.create", json!({"text": "Face", "font": "Inter-SemiBold", "size": 60})).unwrap()["layer"].as_u64().unwrap());
        let original = text_layer(&app.session.active().unwrap().doc, active).unwrap().char_runs()[0].style.clone();
        assert!(original.font_style.is_empty(), "the active face has only a PostScript identity");
        assert_eq!(original.postscript_name.as_deref(), Some("Inter-SemiBold"));
        assert_eq!(crate::type_tool::selected_style(&original), "SemiBold");
        app.ui.tool = tool;

        click(&mut app, 60.0, 320.0, Modifiers::NONE);

        let edit = app.ui.text_edit.as_ref().expect("a new type session");
        assert!(edit.created);
        assert_eq!(edit.mask, tool == Tool::HorizontalTypeMask);
        let layer = text_layer(&app.session.active().unwrap().doc, LayerId(edit.layer)).unwrap();
        let face = &layer.char_runs()[0].style;
        assert_eq!(face.postscript_name, original.postscript_name);
        assert_eq!((face.weight, face.italic), (original.weight, original.italic));
    }
}

/// A Shift+click on the active layer itself, and on another text layer that is not active, both
/// start new text in the active layer's settings.
#[test]
fn a_shift_click_on_a_text_layer_takes_the_active_layers_style() {
    let (mut app, alpha) = alpha_active();
    click(&mut app, 80.0, 100.0, Modifiers::SHIFT);
    let on_alpha = new_layer(&app);
    assert_ne!(on_alpha, alpha, "Shift+click starts new text over Alpha");
    assert_eq!(style(&app, on_alpha), style(&app, alpha));

    let (mut app, alpha) = alpha_active();
    app.run("type.create", json!({"text": "Bravo", "x": 400, "y": 120, "font": "Inter", "fontStyle": "Regular", "size": 20})).unwrap();
    app.run("layer.select", json!({"layer": alpha.0})).unwrap();
    click(&mut app, 410.0, 112.0, Modifiers::SHIFT);
    assert_eq!(style(&app, new_layer(&app)), style(&app, alpha), "Alpha's settings, not Bravo's");
}

#[test]
fn a_pixel_layer_active_keeps_the_tools_options() {
    let (mut app, _) = alpha_active();
    app.run("layer.new.layer", json!({})).unwrap();
    click(&mut app, 60.0, 320.0, Modifiers::NONE);
    assert_eq!(style(&app, new_layer(&app)), tool());
}

/// The new text is in the foreground colour, not the active layer's blue, and the tool's stored
/// options are what they were.
#[test]
fn the_colour_and_the_stored_options_are_unchanged() {
    let (mut app, _) = alpha_active();
    app.run("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    click(&mut app, 60.0, 320.0, Modifiers::NONE);
    let id = new_layer(&app);
    let t = text_layer(&app.session.active().unwrap().doc, id).unwrap();
    let c = t.char_runs().into_iter().next().unwrap().style.color.to_rgb();
    assert!(c[0] > 0.9 && c[1] < 0.1 && c[2] < 0.1, "the foreground red: {c:?}");
    assert_eq!(tool_options(&app), tool());
}

#[test]
fn a_box_drag_and_a_text_layer_in_a_group_keep_the_tools_options() {
    let (mut app, _) = alpha_active();
    tool_event(&mut app, ToolEvent::Down { x: 60.0, y: 250.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 300.0, y: 350.0 }, Modifiers::NONE);
    assert_eq!(style(&app, new_layer(&app)), tool(), "a paragraph box");

    let (mut app, alpha) = alpha_active();
    app.run("layer.groupLayers", json!({"layer": alpha.0})).unwrap();
    app.run("layer.select", json!({"layer": alpha.0})).unwrap();
    click(&mut app, 60.0, 320.0, Modifiers::NONE);
    assert_eq!(style(&app, new_layer(&app)), tool(), "Alpha inside a group");
}
