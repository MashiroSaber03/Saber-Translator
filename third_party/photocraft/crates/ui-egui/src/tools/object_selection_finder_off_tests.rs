//! #12864: with Object Finder off, an Object Selection click (and a drag under 2 px) selects
//! nothing, adds no History state and shows no status-bar message: no Quick Selection dab.
//! Rectangle drags with the option off, and clicks and rectangles with it on, keep today's behaviour.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::cam_no_pixels_alert_tests::{drag, selected, steps};
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A click at `at` with `mods` held.
fn click(app: &mut PhotocraftApp, at: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: at[0], y: at[1] }, mods);
}

/// The issue's document: 800 x 600 white Background and the active pixel layer Shapes with a red
/// rectangle 100,100-300,250, a blue disc (centre 500,175, radius 75) and a grey ramp at y
/// 350-450, transparent elsewhere. Object Selection, Sample All Layers off; `finder` sets the
/// Object Finder option.
fn app(finder: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Shapes"})).unwrap();
    app.session
        .edit("paint", |doc, a| {
            let s = doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
            s.fill_rect(photocraft_geom::Rect::new(100, 100, 300, 250), &[220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0]);
            for y in 100..250 {
                for x in 425..575 {
                    let (dx, dy) = (x as f32 + 0.5 - 500.0, y as f32 + 0.5 - 175.0);
                    if dx * dx + dy * dy <= 75.0 * 75.0 {
                        s.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &[30.0 / 255.0, 30.0 / 255.0, 220.0 / 255.0, 1.0]);
                    }
                }
            }
            for x in 0..800 {
                let v = x as f32 / 799.0;
                s.fill_rect(photocraft_geom::Rect::new(x, 350, x + 1, 450), &[v, v, v, 1.0]);
            }
            Ok(())
        })
        .unwrap();
    app.ui.tool = Tool::ObjectSelection;
    app.ui.tool_options.object_finder = finder;
    app.ui.tool_options.sample_all.object_selection = false;
    app
}

/// The centre of the blue disc.
const ON_DISC: [f64; 2] = [500.0, 175.0];
/// A point on the white Background where Shapes has no pixels.
const OVER_WHITE: [f64; 2] = [700.0, 50.0];
/// A rectangle around the blue disc, with white Background all around it.
const DISC_BOX: &[[f64; 2]] = &[[400.0, 80.0], [600.0, 270.0]];

#[test]
fn a_click_on_the_disc_with_finder_off_changes_nothing() {
    let mut app = app(false);
    let before = steps(&app);
    click(&mut app, ON_DISC, Modifiers::NONE);
    assert!(!selected(&app), "a click with Object Finder off selects nothing");
    assert_eq!(steps(&app), before, "no History state");
    assert!(app.ui.status.is_empty(), "no status-bar message: {}", app.ui.status);
}

#[test]
fn a_sub_2_px_drag_with_finder_off_changes_nothing() {
    let mut app = app(false);
    let before = steps(&app);
    drag(&mut app, &[[500.0, 175.0], [501.0, 175.5]]);
    assert!(!selected(&app), "a drag under 2 px selects nothing");
    assert_eq!(steps(&app), before, "no History state");
    assert!(app.ui.status.is_empty(), "no status-bar message: {}", app.ui.status);
}

#[test]
fn a_click_on_empty_white_with_finder_off_stays_silent() {
    let mut app = app(false);
    let before = steps(&app);
    click(&mut app, OVER_WHITE, Modifiers::NONE);
    assert!(!selected(&app), "nothing selected");
    assert_eq!(steps(&app), before, "no History state");
    assert!(app.ui.status.is_empty(), "no \"found nothing\" message: {}", app.ui.status);
}

#[test]
fn shift_or_alt_click_with_finder_off_keeps_the_selection_as_it_is() {
    // Not measured in the issue: treated like the plain click, so no dab and the selection stays.
    for (name, mods) in [("Shift", Modifiers::SHIFT), ("Alt", Modifiers::ALT)] {
        let mut app = app(false);
        drag(&mut app, DISC_BOX);
        assert!(selected(&app), "{name}: the rectangle selected the disc");
        let before = steps(&app);
        click(&mut app, ON_DISC, mods);
        assert!(selected(&app), "{name}: the selection stays");
        assert_eq!(steps(&app), before, "{name}: no History state");
        assert!(app.ui.status.is_empty(), "{name}: no status-bar message: {}", app.ui.status);
    }
}

#[test]
fn a_rectangle_with_finder_off_still_selects_the_disc() {
    let mut app = app(false);
    let before = steps(&app);
    drag(&mut app, DISC_BOX);
    assert!(selected(&app), "the rectangle selected something");
    assert_eq!(steps(&app), before + 1, "one History state");
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Object Selection"));
}

#[test]
fn a_click_with_finder_on_still_selects_the_disc() {
    let mut app = app(true);
    let before = steps(&app);
    click(&mut app, ON_DISC, Modifiers::NONE);
    assert!(selected(&app), "the click selected the object under the pointer");
    assert_eq!(steps(&app), before + 1, "one History state");
}

#[test]
fn a_rectangle_with_finder_on_still_selects_the_disc() {
    let mut app = app(true);
    let before = steps(&app);
    drag(&mut app, DISC_BOX);
    assert!(selected(&app), "the rectangle selected something");
    assert_eq!(steps(&app), before + 1, "one History state");
}
