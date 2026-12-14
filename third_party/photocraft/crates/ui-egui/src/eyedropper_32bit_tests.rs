//! The Eyedropper in 32-bit documents (#11754): the reference application puts the pixel's stored
//! linear-light value into the swatch as it is, so red 220,30,30 converted from 8 bit picks
//! 182,3,3 and grey 115 picks 44, while 8 and 16 bit pick the colour unchanged.
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use serde_json::json;

const RED: [f32; 3] = [220. / 255., 30. / 255., 30. / 255.];
const GREY: [f32; 3] = [115. / 255.; 3];

/// An 8-bit RGB document with red on the left, grey on the right, converted to `depth` bits.
fn chart(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":16,"height":8,"mode":"rgb","depth":8,"background":"white"})).unwrap();
    app.session
        .edit("chart", |doc, _| {
            let surface = doc.layers[0].surface_mut().unwrap();
            surface.fill_rect(photocraft_geom::Rect::new(0, 0, 8, 8), &[RED[0], RED[1], RED[2], 1.]);
            surface.fill_rect(photocraft_geom::Rect::new(8, 0, 16, 8), &[GREY[0], GREY[1], GREY[2], 1.]);
            Ok(())
        })
        .unwrap();
    if depth != 8 {
        app.run(&format!("image.mode.bits{depth}"), json!({})).unwrap();
    }
    app.ui.tool = Tool::Eyedropper;
    app.sync_views();
    app
}

fn click(app: &mut PhotocraftApp, x: f64, mods: egui::Modifiers) {
    tool_event(app, ToolEvent::Down { x, y: 3., pressure: 1. }, mods);
    tool_event(app, ToolEvent::Up { x, y: 3. }, mods);
}

fn levels(c: [f32; 4]) -> [f32; 3] {
    [c[0] * 255., c[1] * 255., c[2] * 255.]
}

fn near(got: [f32; 3], want: [f32; 3]) -> bool {
    got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1.0)
}

#[test]
fn a_32_bit_click_picks_the_stored_linear_value_into_either_swatch() {
    let mut app = chart(32);
    let before = app.session.active().unwrap().doc.layers[0].surface().unwrap().pixel(3, 3);
    click(&mut app, 3., egui::Modifiers::NONE);
    let fg = levels(app.session.tools.foreground);
    assert!(near(fg, [182., 3., 3.]), "red at 32 bit: {fg:?}");
    click(&mut app, 11., egui::Modifiers::ALT);
    let bg = levels(app.session.tools.background);
    assert!(near(bg, [44.; 3]), "grey at 32 bit (Alt): {bg:?}");
    // Only the picked colour differs: the document keeps its pixels.
    assert_eq!(app.session.active().unwrap().doc.layers[0].surface().unwrap().pixel(3, 3), before);
}

#[test]
fn integer_depths_pick_the_colour_unchanged() {
    for depth in [8, 16] {
        let mut app = chart(depth);
        click(&mut app, 3., egui::Modifiers::NONE);
        click(&mut app, 11., egui::Modifiers::ALT);
        let (fg, bg) = (levels(app.session.tools.foreground), levels(app.session.tools.background));
        assert!(near(fg, [220., 30., 30.]), "{depth} bit red: {fg:?}");
        assert!(near(bg, [115.; 3]), "{depth} bit grey: {bg:?}");
    }
}
