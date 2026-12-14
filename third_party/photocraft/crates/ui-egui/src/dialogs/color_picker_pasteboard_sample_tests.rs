use craft::ui::style::{StyleCx, SurroundLook};
use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::{canvas_tool_menu, testing};
use crate::dialogs::canvas_input::{self, DialogPick};
use crate::state::Tool;

const PASTEBOARD: [f64; 2] = [-24.0, 32.0];
const IMAGE: [f64; 2] = [32.0, 32.0];

fn open_picker(preferences: Value) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 64, "height": 64, "background": "white"})).expect("create the small image inside the pasteboard");
    app.session.execute("tools.setColors", json!({"foreground": "#123456"})).expect("set the picker's opening foreground color");
    app.run("prefs.set", json!({"values": preferences})).expect("set the fixture's theme and canvas preferences");
    app.ui.tool = Tool::Eyedropper;
    app.sync_views();
    testing::window(&mut app, egui::vec2(1200.0, 800.0));
    let reply = testing::control(&mut app, "ui.dialog.open", json!({"kind": "colorPicker", "target": "foreground"}));
    assert_eq!(reply["ok"], true, "{reply}");
    testing::frame(&mut app);
    assert_eq!(canvas_input::armed(&app), Some(DialogPick::Color));
    assert_eq!(picker_color(&mut app), "#123456");
    app
}

fn picker_color(app: &mut PhotocraftApp) -> Value {
    let report = testing::control(app, "ui.inspect", json!({}));
    let dialogs = report["result"]["dialogs"].as_array().expect("inspect reports the open dialog stack");
    dialogs.last().expect("the Color Picker is still open")["fields"]["color"].clone()
}

#[test]
fn primary_click_samples_the_current_theme_surround() {
    let mut actual = Vec::new();
    for mode in ["dark", "light"] {
        let mut app = open_picker(json!({"interface.appearanceMode": mode, "interface.darkTheme": "studio", "interface.lightTheme": "classic"}));
        let fill = StyleCx::with_root(app.ctx(), |style| SurroundLook::of(style.tokens).fill);
        let expected = format!("#{:02x}{:02x}{:02x}", fill.r(), fill.g(), fill.b());
        testing::clear_of_dialogs(&mut app, PASTEBOARD);
        testing::click(&mut app, PASTEBOARD, Modifiers::NONE);
        assert_eq!(picker_color(&mut app), expected);
        actual.push(fill);
    }
    assert_ne!(actual[0], actual[1], "the two themes use different surrounds");
}

#[test]
fn a_primary_drag_started_on_the_pasteboard_resamples_on_the_image() {
    let mut app = open_picker(json!({"interface.canvasColor": "custom", "interface.canvasCustomColor": "#526474"}));
    let image = [8.0, PASTEBOARD[1]];
    testing::clear_of_dialogs(&mut app, PASTEBOARD);
    testing::press(&mut app, PASTEBOARD, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#526474", "the press samples the pasteboard");
    testing::move_to(&mut app, image, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#ffffff", "the held pointer then samples the white image");
    testing::release(&mut app, image, Modifiers::NONE);
}

#[test]
fn a_primary_drag_from_the_image_samples_the_pasteboard_and_then_the_image_again() {
    let mut app = open_picker(json!({"interface.canvasColor": "custom", "interface.canvasCustomColor": "#526474"}));
    let image = [8.0, PASTEBOARD[1]];
    testing::clear_of_dialogs(&mut app, PASTEBOARD);
    testing::press(&mut app, image, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#ffffff", "the press samples the white image");
    testing::move_to(&mut app, PASTEBOARD, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#526474", "the held pointer samples the pasteboard");
    testing::move_to(&mut app, image, Modifiers::NONE);
    assert_eq!(picker_color(&mut app), "#ffffff", "the held pointer returns to image sampling");
    testing::release(&mut app, image, Modifiers::NONE);
}

#[test]
fn secondary_pasteboard_press_samples_the_custom_fill_and_image_press_opens_the_menu() {
    let mut app = open_picker(json!({"interface.canvasColor": "custom", "interface.canvasCustomColor": "#526474"}));
    testing::clear_of_dialogs(&mut app, PASTEBOARD);
    testing::secondary_click(&mut app, PASTEBOARD, Modifiers::NONE);
    assert!(app.ui.canvas_tool_menu.is_none());
    assert_eq!(picker_color(&mut app), "#526474");

    testing::clear_of_dialogs(&mut app, IMAGE);
    testing::secondary_click(&mut app, IMAGE, Modifiers::NONE);
    let menu = app.ui.canvas_tool_menu.as_ref().expect("the image still opens the context menu");
    assert_eq!(canvas_tool_menu::rows(menu), canvas_tool_menu::EYEDROPPER_MENU);
}

#[test]
fn secondary_press_on_the_image_opens_no_menu_of_another_tool_under_the_picker() {
    let mut app = open_picker(json!({"interface.canvasColor": "custom", "interface.canvasCustomColor": "#526474"}));
    app.ui.tool = Tool::Move;
    testing::frame(&mut app);
    testing::clear_of_dialogs(&mut app, IMAGE);
    testing::secondary_click(&mut app, IMAGE, Modifiers::NONE);
    assert!(app.ui.canvas_tool_menu.is_none(), "the modal picker blocks the Move tool's menu");
    assert_eq!(picker_color(&mut app), "#123456");
}

#[test]
fn document_tab_strip_presses_do_not_sample_the_canvas_surround() {
    let mut app = open_picker(json!({"interface.canvasColor": "custom", "interface.canvasCustomColor": "#526474"}));
    let view = testing::view(&app).unwrap();
    let strip = app.dock_drop_rect.expect("the document tab strip has been laid out");
    let pos = strip.center();
    assert!(app.ctx().content_rect().contains(pos));
    assert!(!view.rect.contains(pos));
    let at = view.to_doc(pos);
    testing::secondary_click(&mut app, [at.x, at.y], Modifiers::NONE);
    assert!(app.ui.canvas_tool_menu.is_none());
    assert_eq!(picker_color(&mut app), "#123456");
}
