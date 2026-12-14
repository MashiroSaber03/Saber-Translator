//! The Zoom tool's zoom-out click at the document's minimum zoom (#17923): it steps up to the first ladder stop above
//! the minimum and the next zoom-out click returns, while View > Zoom Out and Zoom In clicks keep their own rules.

use craft::behavior::canvas::ZoomScheme;
use craft::behavior::kurbo::Size;
use egui::{Event, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The app on a `size` document with the Zoom tool in `zoom_in` mode, Scrubby Zoom `scrubby`, no animation and the
/// view at the document's minimum zoom.
fn at_minimum(size: [u32; 2], zoom_in: bool, scrubby: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1000.0, 700.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": size[0], "height": size[1]})).unwrap();
        app.run("prefs.set", json!({"values": {"general.animatedZoom": false, "tools.zoomClickedPointToCenter": false}})).unwrap();
        app.ui.tool = Tool::Zoom;
        app.ui.tool_options.zoom_in = zoom_in;
        app.ui.tool_options.zoom_scrubby = scrubby;
        app
    });
    h.run_steps(4);
    zoom_out_command(&mut h, 40);
    h
}

/// Runs View > Zoom Out `times` times; the canvas runs each in its next pass.
fn zoom_out_command(h: &mut Harness<'static, Box<PhotocraftApp>>, times: usize) {
    for _ in 0..times {
        h.state_mut().run("view.zoomOut", json!({})).unwrap();
        h.run_steps(2);
    }
}

fn click(h: &mut Harness<'static, Box<PhotocraftApp>>, p: Pos2, alt: bool) {
    let m = Modifiers { alt, ..Default::default() };
    h.event(Event::ModifiersChanged(m));
    h.event(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: m });
        h.step();
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

fn history_len(app: &PhotocraftApp) -> usize {
    app.session.active().map_or(0, |state| state.history.past_len())
}

fn near(zoom: f32, want: f64) -> bool {
    (f64::from(zoom) / want - 1.0).abs() < 1e-4
}

/// Zoom Out mode clicks and Alt+clicks in Zoom In mode, with Scrubby Zoom on and off, alternate between the minimum and
/// the first stop above it, on the pasteboard away from the image, and add no History state.
#[test]
fn zoom_out_clicks_at_the_minimum_alternate_with_the_next_stop() {
    for size in [[3000, 2000], [4, 4]] {
        let doc = Size::new(f64::from(size[0]), f64::from(size[1]));
        let minimum = ZoomScheme::PHOTOSHOP.min(doc);
        let next = ZoomScheme::PHOTOSHOP.step(minimum, 1, doc);
        assert!(next > minimum);
        for (zoom_in, scrubby) in [(false, true), (false, false), (true, true), (true, false)] {
            let case = format!("{size:?}, Zoom In mode {zoom_in}, Scrubby Zoom {scrubby}");
            let mut h = at_minimum(size, zoom_in, scrubby);
            assert!(near(h.state().current_zoom(), minimum), "{case}: starts at the minimum, {}", h.state().current_zoom());
            let history = history_len(h.state());
            // On the pasteboard, well away from the image at the canvas centre.
            let p = h.state().last_canvas_rect.center() + vec2(150.0, -90.0);
            for want in [next, minimum, next, minimum] {
                click(&mut h, p, zoom_in);
                assert!(near(h.state().current_zoom(), want), "{case}: {} vs {want}", h.state().current_zoom());
            }
            assert_eq!(history_len(h.state()), history, "{case}: no new History state");
        }
    }
}

/// View > Zoom Out stays at the minimum, and a Zoom In click there steps up as before.
#[test]
fn the_zoom_out_command_stays_and_zoom_in_clicks_step_up() {
    let size = [3000, 2000];
    let doc = Size::new(3000.0, 2000.0);
    let minimum = ZoomScheme::PHOTOSHOP.min(doc);
    let mut h = at_minimum(size, true, true);
    zoom_out_command(&mut h, 3);
    assert!(near(h.state().current_zoom(), minimum), "View > Zoom Out stays at the minimum");
    let p = h.state().last_canvas_rect.center();
    let mut want = minimum;
    for _ in 0..3 {
        want = ZoomScheme::PHOTOSHOP.step(want, 1, doc);
        click(&mut h, p, false);
        assert!(near(h.state().current_zoom(), want), "Zoom In click: {} vs {want}", h.state().current_zoom());
    }
}
