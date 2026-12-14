//! A double click on a colour stop of the canvas's gradient widget opens the Color Picker under its plain title,
//! "Color Picker", as in Photoshop (#17505). The Properties panel's stop picker keeps "Color Picker (Stop Color)"
//! (not measured, so unchanged).

use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::testing::{double_click, frame, press, release};
use crate::state::Tool;
use photocraft_doc::LayerId;
use photocraft_engine::gradient_fill_cmds as cmds;

/// A 200×120 document with a Gradient Fill layer drawn from (20, 60) to (180, 60) and a third stop added on the
/// line a third of the way along; returns the app and that stop's point.
fn app_with_three_stops() -> (Box<PhotocraftApp>, [f64; 2]) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
    app.ui.tool = Tool::Gradient;
    let m = Modifiers::NONE;
    press(&mut app, [20.0, 60.0], m);
    release(&mut app, [180.0, 60.0], m);
    // A click a third of the way along adds a stop (half-way is the midpoint diamond's).
    let on_line = [20.0 + 160.0 / 3.0, 60.0];
    press(&mut app, on_line, m);
    release(&mut app, on_line, m);
    assert_eq!(get(&mut app)["stops"].as_array().unwrap().len(), 3, "the click added a stop");
    // Past the double-click time, so the next press is a fresh click.
    for _ in 0..60 {
        frame(&mut app);
    }
    (app, on_line)
}

fn get(app: &mut PhotocraftApp) -> Value {
    app.run(cmds::GET, json!({})).unwrap()
}

/// The texts the last frame painted.
fn painted(app: &mut PhotocraftApp) -> Vec<String> {
    frame(app);
    app.canvas_tools.frames.as_ref().expect("the frames ran").texts().iter().map(|t| t.text.clone()).collect()
}

#[test]
fn a_double_click_on_a_canvas_stop_opens_the_picker_titled_color_picker() {
    let (mut app, stop) = app_with_three_stops();
    double_click(&mut app, stop, Modifiers::NONE);
    let dialog = crate::color_picker_ui::top(&app).expect("the double click opens the Color Picker");
    let texts = painted(&mut app);
    assert!(texts.iter().any(|t| t == "Color Picker"), "the picker is titled \"Color Picker\": {texts:?}");
    assert!(!texts.iter().any(|t| t == "Color Picker (Stop Color)"), "no stop suffix on the canvas picker: {texts:?}");

    // OK still gives the stop the picked colour.
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, dialog, "color", json!("#ff0000")).unwrap();
    crate::dialogs::testing::confirm(&mut app, dialog).unwrap();
    let g = get(&mut app);
    let stops = g["stops"].as_array().unwrap();
    assert!(stops.iter().any(|s| s.to_string().contains("ff0000")), "OK sets the stop's colour: {g}");
}

#[test]
fn the_properties_panel_stop_picker_keeps_its_title() {
    let (mut app, _) = app_with_three_stops();
    let layer: LayerId = app.session.active().unwrap().active_layer.expect("the fill layer is active");
    crate::gradient_ui::edit_stop_color(&mut app, layer, 0);
    assert!(crate::color_picker_ui::top(&app).is_some(), "the Properties panel's stop opens the Color Picker");
    let texts = painted(&mut app);
    assert!(texts.iter().any(|t| t == "Color Picker (Stop Color)"), "the Properties panel's picker keeps its title: {texts:?}");
}

#[test]
fn gradient_stop_picker_titles_are_translated_in_french() {
    use crate::i18n::{fixture_lang, with_language};

    const CATALOG: &str = "\tColor Picker\tSélecteur de couleurs\n\
                           \tColor Picker ({name})\tSélecteur de couleurs ({name})\n\
                           \tStop Color\tCouleur du point\n";
    type OpenStop = fn(&mut PhotocraftApp, LayerId, usize);
    let fr = fixture_lang("fr", CATALOG);
    let cases: [(OpenStop, &str); 2] =
        [(super::edit_canvas_stop_color, "Sélecteur de couleurs"), (super::edit_stop_color, "Sélecteur de couleurs (Couleur du point)")];
    for (open, title) in cases {
        let (mut app, _) = app_with_three_stops();
        app.ctx().enable_accesskit();
        let layer = app.session.active().unwrap().active_layer.unwrap();
        with_language(fr, || open(&mut app, layer, 0));
        assert!(crate::color_picker_ui::top(&app).is_some(), "the stop opens the picker");
        let texts = painted(&mut app);
        assert!(texts.iter().any(|t| t == title), "expected the translated title {title:?}: {texts:?}");
        let tree = app.canvas_tools.frames.as_mut().expect("the frames ran").tree();
        assert!(
            tree.update().nodes.iter().any(|(_, node)| node.role() == egui::accesskit::Role::Dialog && node.label() == Some(title)),
            "expected the translated accessible dialog name {title:?}"
        );
    }
}
