use super::actual_size::{apply, backing_mode_ppi, edid_size, monitor_registry_path, oriented_width, physical_ppi};
use crate::{PhotocraftApp, Services};
use photocraft_engine::Session;
use serde_json::json;

#[test]
fn actual_size_uses_whole_physical_ppi_and_keeps_the_document() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 3000, "height": 2000})).unwrap();
    app.sync_views();
    for (document_ppi, expected) in [(72.0, 95.0 / 72.0), (300.0, 95.0 / 300.0), (150.0, 95.0 / 150.0), (96.0, 95.0 / 96.0), (36.0, 95.0 / 36.0)] {
        app.run("image.imageSize", json!({"resolution": document_ppi, "resample": "none"})).unwrap();
        for screen_ppi in [72.0, 96.0] {
            app.run("prefs.set", json!({"path": "unitsAndRulers.screenResolution", "value": screen_ppi})).unwrap();
            app.ui.views[0].center = [126.75, 636.25];
            let before = app.session.active().unwrap().doc.clone();
            let history = app.session.active().unwrap().history.entries().len();
            let dirty = app.session.active().unwrap().is_dirty();
            let result = apply(&mut app, physical_ppi(1920.0, 509.0), &json!({})).unwrap();
            assert!((app.ui.views[0].zoom - expected).abs() < 1e-6);
            assert_eq!(app.ui.views[0].center, [126.75, 636.25]);
            assert_eq!(result["fallback"], false);
            assert_eq!(result["screenPpi"], 95.0);
            assert_eq!(app.session.active().unwrap().doc, before);
            assert_eq!(app.session.active().unwrap().history.entries().len(), history);
            assert_eq!(app.session.active().unwrap().is_dirty(), dirty);
        }
    }
}

#[test]
fn actual_size_fallback_is_reported_by_menu_and_automation() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    let ctx = app.ctx().clone();
    assert!(!crate::menus::is_enabled(&app, "view.actualSize"));
    assert!(crate::menus::invoke(&mut app, &ctx, "view.actualSize", json!({})).is_err());
    app.run("file.new", json!({"width": 320, "height": 240})).unwrap();
    app.run("prefs.set", json!({"path": "unitsAndRulers.screenResolution", "value": 96.5})).unwrap();
    assert!(crate::menus::is_live("view.actualSize"));
    assert!(crate::menus::is_enabled(&app, "view.actualSize"));
    assert_eq!(super::checked(&app, "view.actualSize"), None);
    let result = crate::menus::invoke(&mut app, &ctx, "view.actualSize", json!({})).unwrap();
    assert_eq!(result["fallback"], true, "a headless context has no physical monitor");
    assert_eq!(result["screenPpi"], 96.0);
    assert!((app.ui.views[0].zoom - 96.0 / 72.0).abs() < 1e-6);
    assert_eq!(result["status"], app.ui.status);
    assert!(app.ui.status.contains("Screen Resolution"));
    let (request, _receiver) = crate::control::ControlRequest::new("engine.execute", json!({"command": "view.actualSize", "params": {}}));
    match crate::control::handle(&mut app, &ctx, &request) {
        crate::control::Reply::Done(reply) => {
            assert_eq!(reply["result"]["fallback"], true);
            assert_eq!(reply["result"]["status"], app.ui.status);
        }
        _ => panic!("Actual Size should return its fallback result immediately"),
    }
    let rows = crate::menus::menu_rows(&app);
    let positions: Vec<_> =
        ["view.printSize", "view.actualSize", "view.flipHorizontal"].map(|id| rows.iter().position(|row| row.command.id == id).unwrap()).into();
    assert!(positions[0] < positions[1] && positions[1] < positions[2]);
    let registration = crate::menus::UI_COMMANDS.iter().find(|row| row.0 == "view.actualSize").unwrap();
    assert_eq!(registration.3, None);
}

#[test]
fn actual_size_rejects_bad_parameters_and_unusable_metrics() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    for params in [json!(null), json!([]), json!({"ppi": 95})] {
        assert!(apply(&mut app, Some(95.0), &params).is_err());
    }
    for (pixels, mm) in [(0.0, 509.0), (1920.0, 0.0), (f64::NAN, 509.0), (1920.0, f64::INFINITY), (1920.0, 0.001)] {
        assert_eq!(physical_ppi(pixels, mm), None);
    }
    for ppi in [None, Some(f64::NAN), Some(-1.0)] {
        assert_eq!(apply(&mut app, ppi, &json!({})).unwrap()["fallback"], true);
    }
}

#[test]
fn actual_size_remains_unsnapped_on_the_canvas_then_uses_the_next_zoom_rung() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 3000, "height": 2000})).unwrap();
    crate::canvas::testing::frame(&mut app);
    app.ui.views[0].center = [1500.0, 1000.0];
    apply(&mut app, Some(95.8), &json!({})).unwrap();
    crate::canvas::testing::frame(&mut app);
    assert!((app.ui.views[0].zoom - 95.0 / 72.0).abs() < 1e-6);
    assert_eq!(app.ui.views[0].center, [1500.0, 1000.0]);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "view.zoomIn", json!({})).unwrap();
    crate::canvas::testing::frame(&mut app);
    assert_eq!(app.ui.views[0].zoom, 2.0);
}

#[test]
fn actual_size_reads_validated_edid_physical_dimensions() {
    let mut edid = [0u8; 128];
    edid[..8].copy_from_slice(&[0, 255, 255, 255, 255, 255, 255, 0]);
    edid[21] = 51;
    edid[22] = 29;
    edid[54] = 1;
    edid[66] = 253;
    edid[67] = 30;
    edid[68] = 0x11;
    edid[127] = 0u8.wrapping_sub(edid.iter().copied().fold(0u8, u8::wrapping_add));
    assert_eq!(edid_size(&edid), Some([509.0, 286.0]));
    assert_eq!(physical_ppi(1920.0, oriented_width(edid_size(&edid).unwrap(), 0).unwrap()), Some(95.0));
    for length in 0..128 {
        assert_eq!(edid_size(&edid[..length]), None);
    }
    edid[54] = 0;
    edid[127] = edid[127].wrapping_add(1);
    assert_eq!(edid_size(&edid), Some([510.0, 290.0]), "centimetres when detailed dimensions are absent");
    edid[21] = 0;
    edid[127] = edid[127].wrapping_add(51);
    assert_eq!(edid_size(&edid), None, "an aspect ratio has no physical width");
    edid[1] = 0;
    assert_eq!(edid_size(&edid), None, "corrupt headers are unavailable");
}

#[test]
fn actual_size_matches_the_edid_axis_to_all_four_windows_orientations() {
    let size = [600.0, 337.0];
    for (orientation, pixels, millimeters) in [(0, 1920.0, 600.0), (1, 1080.0, 337.0), (2, 1920.0, 600.0), (3, 1080.0, 337.0)] {
        let width = oriented_width(size, orientation).unwrap();
        assert_eq!(width, millimeters);
        assert_eq!(physical_ppi(pixels, width), Some(81.0));
    }
    assert_eq!(oriented_width(size, 4), None);
    for invalid in [[0.0, 337.0], [600.0, f64::NAN], [f64::INFINITY, 337.0]] {
        assert_eq!(oriented_width(invalid, 1), None);
    }
}

#[test]
fn actual_size_uses_backing_mode_pixels_and_falls_back_without_a_usable_mode() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 640, "height": 480})).unwrap();
    let physical = backing_mode_ppi(Some(3024), 344.0);
    assert_eq!(physical, Some(223.0), "backing width rather than a 1512-point logical mode");
    assert_eq!(physical_ppi(1512.0, 344.0), Some(111.0));
    assert_eq!(apply(&mut app, physical, &json!({})).unwrap()["fallback"], false);
    for mode in [None, Some(0)] {
        let missing = backing_mode_ppi(mode, 344.0);
        assert_eq!(missing, None);
        let fallback = apply(&mut app, missing, &json!({})).unwrap();
        assert_eq!(fallback["fallback"], true);
        assert!(fallback["status"].as_str().unwrap().contains("Screen Resolution"));
    }
}

#[test]
fn actual_size_maps_only_recognized_monitor_interfaces_to_edid_keys() {
    assert_eq!(
        monitor_registry_path(r"\\?\DISPLAY#MODEL01#5&0000&0&UID1#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}"),
        Some(r"SYSTEM\CurrentControlSet\Enum\DISPLAY\MODEL01\5&0000&0&UID1\Device Parameters".into())
    );
    for interface in [
        "",
        r"\\?\DISPLAY#MODEL01",
        r"\\?\OTHER#MODEL01#INSTANCE#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}",
        r"\\?\DISPLAY#..\MODEL01#INSTANCE#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}",
    ] {
        assert_eq!(monitor_registry_path(interface), None);
    }
}
