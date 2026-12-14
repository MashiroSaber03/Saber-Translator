use super::{frame, menu};
use crate::{PhotocraftApp, Services};
use photocraft_engine::Session;
use serde_json::json;

#[test]
fn print_size_uses_whole_screen_ppi_without_rounding_the_document() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 320, "height": 240})).unwrap();
    let ctx = app.ctx().clone();

    for (screen_ppi, document_ppi, expected_zoom) in [
        (72.5, 72.0, 1.0),
        (72.5, 1.0, 72.0),
        (72.5, 10.0, 7.2),
        (1.5, 72.0, 1.0 / 72.0),
        (1.5, 1.0, 1.0),
        (96.0, 72.0, 96.0 / 72.0),
        (72.0, 72.5, 72.0 / 72.5),
        (9999.0, 72.0, 128.0),
    ] {
        app.run("image.imageSize", json!({"resolution": document_ppi, "resample": "none"})).unwrap();
        app.run("prefs.set", json!({"path": "unitsAndRulers.screenResolution", "value": screen_ppi})).unwrap();
        frame(&mut app, &ctx);
        let center = app.ui.views[0].center;
        let history_len = app.session.active().unwrap().history.entries().len();

        menu(&mut app, &ctx, "view.printSize", json!({})).unwrap();
        frame(&mut app, &ctx);

        let zoom = app.ui.views[0].zoom;
        assert!((zoom - expected_zoom).abs() < 1e-5, "{screen_ppi} screen ppi / {document_ppi} document ppi: expected zoom {expected_zoom}, got {zoom}");
        assert_eq!(app.ui.views[0].center, center);
        assert_eq!(app.session.active().unwrap().history.entries().len(), history_len);
        assert_eq!(app.session.prefs().units_and_rulers.screen_resolution, screen_ppi);
    }
}
