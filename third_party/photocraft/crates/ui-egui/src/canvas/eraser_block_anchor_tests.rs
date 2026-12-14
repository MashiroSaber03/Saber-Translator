//! #17667: the Eraser's Block square is the 16 screen pixels around the pointer, from 7 before the pointer's
//! screen pixel to 8 after it, mapped to document pixels with each edge rounded on its own.
//!
//! The pointer is on screen pixel `s` of a view at `zoom` whose document origin lies on a screen-pixel edge: its
//! document point is `s / zoom`, and the 1 px Pencil pixel `p` at that screen point is the document pixel under the
//! screen pixel's centre, as the reference was measured.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// An opaque 240 × 240 layer with the Eraser in Block mode.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 240, "height": 240, "background": "transparent"})).unwrap();
    app.run("edit.fill", json!({"color": "#0000ff"})).unwrap();
    app.ui.tool = Tool::Eraser;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.ui.tool_options.eraser_mode = "block".into();
    app
}

/// The first and last erased column and row, after checking that every pixel is erased or untouched.
fn erased_span(app: &PhotocraftApp) -> ([i32; 2], [i32; 2]) {
    let st = app.session.active().unwrap();
    let s = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().clone();
    let (mut xs, mut ys) = ([i32::MAX, i32::MIN], [i32::MAX, i32::MIN]);
    for y in 0..240 {
        for x in 0..240 {
            let a = s.rgba(x, y)[3];
            assert!(a == 0.0 || a == 1.0, "partial alpha {a} at ({x},{y})");
            if a == 0.0 {
                xs = [xs[0].min(x), xs[1].max(x)];
                ys = [ys[0].min(y), ys[1].max(y)];
            }
        }
    }
    (xs, ys)
}

/// The span a Block click on screen pixel `s` (both axes) erases at `zoom`, and the Pencil pixel `p` there.
fn click(zoom: f64, s: i32) -> ([i32; 2], [i32; 2], i32) {
    let mut app = app();
    let at = f64::from(s) / zoom;
    app.run("paint.pencil", json!({"points": [[at, at]], "erase": true, "block": true, "zoom": zoom})).unwrap();
    let (xs, ys) = erased_span(&app);
    (xs, ys, ((f64::from(s) + 0.5) / zoom).floor() as i32)
}

/// Four screen points one screen pixel apart near document pixel 100.
fn points(zoom: f64) -> std::ops::Range<i32> {
    let s0 = (100.0 * zoom).round() as i32;
    s0..s0 + 4
}

#[test]
fn the_square_reaches_the_measured_pixels_before_and_after_the_pointer() {
    for (zoom, before, after) in [(0.25, 30, 33), (0.5, 15, 16), (1.0, 7, 8), (2.0, 3, 4)] {
        for s in points(zoom) {
            let (xs, ys, p) = click(zoom, s);
            assert_eq!(xs, [p - before, p + after], "columns at {zoom} zoom, screen pixel {s}, Pencil pixel {p}");
            assert_eq!(ys, xs, "rows match columns at {zoom} zoom, screen pixel {s}");
        }
    }
}

#[test]
fn a_click_on_pixel_100_at_100_percent_erases_93_to_108() {
    let mut app = app();
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 100.0, y: 100.0 }, Modifiers::NONE);
    assert_eq!(app.session.journal.last().map(|(id, _)| id.as_str()), Some("paint.pencil"));
    assert_eq!(erased_span(&app), ([93, 108], [93, 108]));
}

/// Where 16 screen pixels are not whole document pixels, the square's width follows the pointer's sub-pixel
/// position, and it always holds the Pencil pixel.
#[test]
fn the_width_follows_the_pointer_where_16_screen_pixels_are_not_whole_pixels() {
    let widths = |zoom: f64| {
        points(zoom)
            .map(|s| {
                let (xs, _, p) = click(zoom, s);
                assert!(xs[0] <= p && p <= xs[1], "the square at {zoom} zoom, screen pixel {s}, holds Pencil pixel {p}: {xs:?}");
                xs[1] - xs[0] + 1
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(widths(3.0), [5, 6].into(), "300 %");
    assert_eq!(widths(4.0), [4].into(), "400 %");
}

/// On a display scaled to 125 %, the square is 16 logical pixels: 20 document pixels at 100 % zoom and 10 at 200 %
/// (point zooms 0.8 and 1.6), wherever the pointer is.
#[test]
fn a_scaled_display_keeps_16_logical_pixels() {
    for (point_zoom, width) in [(0.8, 20), (1.6, 10)] {
        for s in points(point_zoom) {
            let (xs, ys, p) = click(point_zoom, s);
            assert_eq!((xs[1] - xs[0] + 1, ys[1] - ys[0] + 1), (width, width), "point zoom {point_zoom}, screen pixel {s}");
            assert!(xs[0] <= p && p <= xs[1], "point zoom {point_zoom}, screen pixel {s}: {xs:?} holds {p}");
        }
    }
}
