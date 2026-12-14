//! #17567: with exactly one colour channel targeted, the toolbar chips draw the grey of each stored colour
//! (measured: 0,0,255 as 40; 255,255,0 as 233; 220,30,30 as 110). The stored colours keep their RGB values.
//! The composite and two targeted channels (not measured) keep drawing the stored colours.

use serde_json::json;

use super::chip_colors;
use crate::PhotocraftApp;

fn app_with(fg: [f32; 3], bg: [f32; 3]) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 8, "height": 8, "mode": "rgb"})).unwrap();
    app.session.tools.foreground = [fg[0], fg[1], fg[2], 1.0];
    app.session.tools.background = [bg[0], bg[1], bg[2], 1.0];
    app
}

fn level(c: [f32; 4]) -> f32 {
    assert!((c[0] - c[1]).abs() < 0.002 && (c[1] - c[2]).abs() < 0.002, "a grey, got {c:?}");
    c[0] * 255.0
}

#[test]
fn one_colour_channel_draws_both_chips_as_greys() {
    for channel in ["red", "green", "blue"] {
        let mut app = app_with([0.0, 0.0, 1.0], [1.0, 1.0, 0.0]);
        app.run("channel.target", json!({"channel": channel})).unwrap();
        let [fg, bg] = chip_colors(&app);
        assert!((level(fg) - 40.0).abs() <= 1.5, "{channel}: foreground {fg:?}");
        assert!((level(bg) - 233.0).abs() <= 1.5, "{channel}: background {bg:?}");
        assert_eq!(app.session.tools.foreground, [0.0, 0.0, 1.0, 1.0], "the stored foreground keeps its RGB");
        assert_eq!(app.session.tools.background, [1.0, 1.0, 0.0, 1.0], "the stored background keeps its RGB");
    }
    let mut app = app_with([220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0], [1.0, 1.0, 0.0]);
    app.run("channel.target", json!({"channel": "red"})).unwrap();
    assert!((level(chip_colors(&app)[0]) - 110.0).abs() <= 1.5);
}

#[test]
fn the_composite_and_two_channels_draw_the_stored_colours() {
    let mut app = app_with([0.0, 0.0, 1.0], [1.0, 1.0, 0.0]);
    let stored = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]];
    assert_eq!(chip_colors(&app), stored, "composite");
    app.run("channel.target", json!({"channel": "red"})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(chip_colors(&app), stored, "back on the composite");
    app.session.active_mut().unwrap().channel_view.selected_colors = vec![0, 1];
    assert_eq!(chip_colors(&app), stored, "two colour channels");
}
