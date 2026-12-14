use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

fn art_history_brush() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.ui.tool = Tool::ArtHistoryBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, crate::tool_reset::RESET, json!({})).unwrap();
    assert_eq!(app.session.tools.brush.opacity, 1.0);
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 0.5}})).unwrap();
    app.sync_views();
    testing::on_a_mac(&app);
    app
}

fn readout(app: &mut PhotocraftApp, host: &WindowHost) -> Vec<(String, String)> {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return app
                .canvas_tools
                .last_response
                .take()
                .and_then(|response| response.readout)
                .map(|readout| readout.rows.into_iter().map(|(name, value)| (name.as_str().to_owned(), value)).collect())
                .unwrap_or_default();
        }
    }
    panic!("brush-resize input was not delivered");
}

#[test]
fn both_resize_chords_show_the_current_art_history_brush_opacity() {
    for (button, ctrl, opacity, value) in [(PointerButton::Primary, true, 1.0_f32, "100%"), (PointerButton::Secondary, false, 0.4, "40%")] {
        let mut app = art_history_brush();
        if opacity != 1.0 {
            app.run("tools.setBrush", json!({"brush": {"opacity": opacity}})).unwrap();
        }
        testing::shown(&mut app);
        let (doc, steps) = {
            let state = app.session.active().unwrap();
            (state.doc.clone(), state.history.past_len())
        };
        let host = WindowHost::of(&testing::ctx(&app));
        let mods = Mods { alt: true, ctrl, ..Default::default() };
        let viewport = egui::ViewportId::ROOT;
        let start = testing::to_screen(&app, [100.0, 50.0]);
        host.inject_click(viewport, start, button, 1, mods, true);
        let first = readout(&mut app, &host);
        assert_eq!(
            first.iter().map(|(name, text)| (name.as_str(), text.as_str())).collect::<Vec<_>>(),
            [("Diameter:", "40 px"), ("Hardness:", "50%"), ("Opacity:", value)]
        );

        let end = testing::to_screen(&app, [130.0, 70.0]);
        host.inject_move(viewport, end, mods, 0.0);
        let dragged = readout(&mut app, &host);
        assert_eq!(dragged.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["Diameter:", "Hardness:", "Opacity:"]);
        assert_ne!(dragged[0].1, first[0].1);
        assert_ne!(dragged[1].1, first[1].1);
        assert_eq!(dragged[2].1, value);

        host.inject_release(viewport, Some(end), Released::Button(button));
        let _ = readout(&mut app, &host);
        assert_eq!(app.session.tools.brush.opacity, opacity);
        let state = app.session.active().unwrap();
        assert!(std::sync::Arc::ptr_eq(&doc, &state.doc), "the gesture paints nothing");
        assert_eq!(state.history.past_len(), steps, "no history step");
    }
}

#[test]
fn opacity_as_the_resize_level_does_not_get_a_duplicate_row() {
    let mut app = art_history_brush();
    app.run("tools.setBrush", json!({"brush": {"opacity": 0.4}})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": false})).unwrap();
    testing::shown(&mut app);
    let host = WindowHost::of(&testing::ctx(&app));
    let mods = Mods { ctrl: true, alt: true, ..Default::default() };
    let viewport = egui::ViewportId::ROOT;
    let point = testing::to_screen(&app, [100.0, 50.0]);
    host.inject_click(viewport, point, PointerButton::Primary, 1, mods, true);
    let rows = readout(&mut app, &host);
    assert_eq!(rows.iter().map(|(name, text)| (name.as_str(), text.as_str())).collect::<Vec<_>>(), [("Diameter:", "40 px"), ("Opacity:", "40%")]);
    host.inject_release(viewport, Some(point), Released::Button(PointerButton::Primary));
    let _ = readout(&mut app, &host);
}
