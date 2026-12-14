//! #19715: while the foreground or background Color Picker is open, a right-click on the image opens the Eyedropper's
//! menu. The right-click does not sample, a size row sets the Eyedropper's Sample Size, and the copy rows copy the
//! pixel under the right-click; the picker stays open with its colour.

use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::canvas_tool_menu::{self, EYEDROPPER_COPY_HEX, EYEDROPPER_COPY_HTML, EYEDROPPER_MENU};
use crate::canvas::testing;
use crate::state::Tool;

/// An orange block on the left half of the image, white on the right.
const ORANGE: [f64; 2] = [16.0, 32.0];
const WHITE: [f64; 2] = [48.0, 32.0];

/// A 64 × 64 image with an orange left half, the Brush as the tool, and the `target` picker open: its Eyedropper is
/// armed and has replaced the Brush.
fn open_picker(target: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64, "background": "white"})).expect("create the image");
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 32, "height": 64})).expect("select the left half");
    app.run("edit.fill", json!({"contents": "color", "color": "#ff8000"})).expect("fill it orange");
    app.run("select.deselect", json!({})).expect("deselect");
    app.run("tools.setColors", json!({"foreground": "#123456", "background": "#123456"})).expect("set the opening colours");
    app.ui.tool = Tool::Brush;
    app.sync_views();
    testing::window(&mut app, egui::vec2(1200.0, 800.0));
    let reply = testing::control(&mut app, "ui.dialog.open", json!({"kind": "colorPicker", "target": target}));
    assert_eq!(reply["ok"], true, "{reply}");
    testing::frame(&mut app);
    assert_eq!(app.ui.tool, Tool::Eyedropper, "{target}: the picker samples with the Eyedropper");
    assert_eq!(picker_color(&mut app), "#123456");
    app
}

fn picker_color(app: &mut PhotocraftApp) -> Value {
    let report = testing::control(app, "ui.inspect", json!({}));
    let dialogs = report["result"]["dialogs"].as_array().expect("inspect reports the open dialog stack");
    dialogs.last().expect("the Color Picker is still open")["fields"]["color"].clone()
}

fn right_click(app: &mut PhotocraftApp, at: [f64; 2]) {
    testing::clear_of_dialogs(app, at);
    testing::secondary_click(app, at, Modifiers::NONE);
}

/// Picks `command` in the open menu and returns what it put on the clipboard.
fn choose(app: &mut PhotocraftApp, command: &str) -> Vec<String> {
    let ctx = app.ctx().clone();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| canvas_tool_menu::choose(app, ui.ctx(), command));
    out.textures_delta.clear();
    out.platform_output.commands.iter().filter_map(|c| if let egui::OutputCommand::CopyText(t) = c { Some(t.clone()) } else { None }).collect()
}

#[test]
fn a_right_click_on_the_image_opens_the_eyedropper_menu_without_sampling() {
    for target in ["foreground", "background"] {
        let mut app = open_picker(target);
        app.ui.tool_options.eyedropper.size = craft::color_ui::ui::SampleSize::from_pixels(5).expect("a listed size");
        right_click(&mut app, ORANGE);
        let menu = app.ui.canvas_tool_menu.clone().unwrap_or_else(|| panic!("{target}: the right-click opens a menu"));
        assert_eq!(canvas_tool_menu::rows(&menu), EYEDROPPER_MENU, "{target}");
        let checked: Vec<&str> = EYEDROPPER_MENU.iter().flatten().map(|(_, id)| *id).filter(|id| canvas_tool_menu::mode_checked(&app, &menu, id)).collect();
        assert_eq!(checked, ["canvasMenu.eyedropper.size.5"], "{target}: the current Sample Size is checked");
        assert_eq!(picker_color(&mut app), "#123456", "{target}: the right-click does not sample");
    }
}

#[test]
fn a_size_row_sets_the_sample_size_and_keeps_the_picker() {
    let mut app = open_picker("foreground");
    let before = app.ui.tool_options.eyedropper.size.pixels();
    right_click(&mut app, ORANGE);
    let size = if before == 31 { 51 } else { 31 };
    choose(&mut app, &format!("canvasMenu.eyedropper.size.{size}"));
    assert_eq!(app.ui.tool_options.eyedropper.size.pixels(), size);
    assert_eq!(picker_color(&mut app), "#123456", "the picker stays open with its colour");
    // Later sampling uses it: the picker's next click on the image still samples.
    testing::clear_of_dialogs(&mut app, WHITE);
    testing::click(&mut app, WHITE, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#ffffff");
}

#[test]
fn the_copy_rows_copy_the_pixel_under_the_right_click_not_the_picker_colour() {
    let mut app = open_picker("background");
    right_click(&mut app, ORANGE);
    assert_eq!(choose(&mut app, EYEDROPPER_COPY_HEX), ["ff8000"]);
    right_click(&mut app, ORANGE);
    assert_eq!(choose(&mut app, EYEDROPPER_COPY_HTML), ["color=\"#ff8000\""]);
    assert_eq!(picker_color(&mut app), "#123456", "the picker stays open with its colour");
}

/// A dialog's picker (Fill) is not measured: its right-click keeps today's behaviour and opens no menu.
#[test]
fn a_dialog_picker_keeps_the_right_click_blocked() {
    let mut app = open_picker("foreground");
    let id = crate::color_picker_ui::find(&app, |_| true).expect("the picker is open").0;
    app.color_targets.insert(id, crate::color_picker_ui::PickTarget::Command { command: "edit.fill".into(), params: json!({}), document: None });
    right_click(&mut app, ORANGE);
    assert!(app.ui.canvas_tool_menu.is_none());
}
