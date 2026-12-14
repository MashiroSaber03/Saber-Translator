use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

fn mixer_brush(varies_hardness: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.ui.tool = Tool::MixerBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": varies_hardness})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 0.5}})).unwrap();
    app.sync_views();
    testing::on_a_mac(&app);
    testing::shown(&mut app);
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
fn mixer_round_tip_resize_shows_stored_opacity_without_changing_it() {
    for (opacity, value) in [(1.0_f32, "100%"), (0.426, "43%")] {
        let mut app = mixer_brush(true);
        assert_eq!(app.session.tools.brush.opacity, 1.0);
        assert!(app.session.tools.brush.tip.bitmap().is_none());
        if opacity != 1.0 {
            app.run("tools.setBrush", json!({"brush": {"opacity": opacity}})).unwrap();
        }

        let host = WindowHost::of(&testing::ctx(&app));
        let mods = Mods { alt: true, ..Default::default() };
        let viewport = egui::ViewportId::ROOT;
        let start = testing::to_screen(&app, [100.0, 50.0]);
        host.inject_click(viewport, start, PointerButton::Secondary, 1, mods, true);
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

        host.inject_release(viewport, Some(end), Released::Button(PointerButton::Secondary));
        let _ = readout(&mut app, &host);
        assert_eq!(app.session.tools.brush.opacity, opacity);
    }
}

#[test]
fn mixer_opacity_resize_has_no_second_opacity_row() {
    let mut app = mixer_brush(false);
    let host = WindowHost::of(&testing::ctx(&app));
    let mods = Mods { alt: true, ..Default::default() };
    let viewport = egui::ViewportId::ROOT;
    let point = testing::to_screen(&app, [100.0, 50.0]);
    host.inject_click(viewport, point, PointerButton::Secondary, 1, mods, true);
    let rows = readout(&mut app, &host);
    assert_eq!(rows.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["Diameter:", "Opacity:"]);
    host.inject_release(viewport, Some(point), Released::Button(PointerButton::Secondary));
    let _ = readout(&mut app, &host);
}
