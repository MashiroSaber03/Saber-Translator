//! Generated flat RGB fills exercise the Eyedropper clipboard commands at each document depth.

use craft::keymap::Mods;
use serde_json::json;

use super::{EYEDROPPER_COPY_HEX, EYEDROPPER_COPY_HTML, choose, open_at};
use crate::{PhotocraftApp, state::Tool};

fn copied(app: &mut PhotocraftApp, command: &str) -> Vec<String> {
    assert!(open_at(app, Tool::Eyedropper, Mods::NONE, egui::pos2(2.0, 2.0), [3.0, 3.0], None));
    let ctx = app.ctx().clone();
    let mut output = ctx.run_ui(egui::RawInput::default(), |ui| choose(app, ui.ctx(), command));
    output.textures_delta.clear();
    output
        .platform_output
        .commands
        .into_iter()
        .filter_map(|command| match command {
            egui::OutputCommand::CopyText(text) => Some(text),
            _ => None,
        })
        .collect()
}

#[test]
fn eyedropper_copy_preserves_integer_codes_and_uses_linear_float_codes() {
    for (color, linear) in [("808080", "373737"), ("ff8000", "ff3700"), ("0000ff", "0000ff")] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 8, "height": 8, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": format!("#{color}")})).unwrap();
        app.ui.tool = Tool::Eyedropper;

        for (depth, expected) in [("image.mode.bits8", color), ("image.mode.bits16", color), ("image.mode.bits32", linear)] {
            app.run(depth, json!({})).unwrap();
            assert_eq!(copied(&mut app, EYEDROPPER_COPY_HEX), [expected], "{color}, {depth}");
            assert_eq!(copied(&mut app, EYEDROPPER_COPY_HTML), [format!("color=\"#{expected}\"")], "{color}, {depth}");
        }
    }
}

#[test]
fn eyedropper_copy_uses_stored_linear_components_and_clamps_hdr_for_clipboard_text() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 8, "height": 8, "mode": "rgb", "depth": 32, "background": "transparent"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("Seed linear RGB", |doc, active| {
            let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            surface.fill_rect(photocraft_geom::Rect::new(0, 0, 8, 8), &[1.5, 0.21586, 0.0, 1.0]);
            assert_eq!(surface.rgba(3, 3)[0], 1.5, "the source retains its HDR red channel");
            Ok(())
        })
        .unwrap();
    app.ui.tool = Tool::Eyedropper;

    assert_eq!(copied(&mut app, EYEDROPPER_COPY_HEX), ["ff3700"]);
    assert_eq!(copied(&mut app, EYEDROPPER_COPY_HTML), ["color=\"#ff3700\""]);
}
