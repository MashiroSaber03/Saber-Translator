//! #18088: synthetic descriptors on the real binary Load, Play and Save Actions routes.

use super::*;
use crate::actions_cmds::ActionsExt;
use crate::perspective_crop_cmds::CMD;

const EVENT: &str = "perspectiveCrop";
const RECT: [[f64; 2]; 4] = [[30.5, 20.5], [90.5, 20.5], [90.5, 60.5], [30.5, 60.5]];
const CENTER: [f64; 2] = [60.5, 40.5];

fn unit(code: &[u8; 4], value: f64) -> D {
    D::UnitFloat { unit: *code, value }
}

fn recorded(center: [f64; 2], corners: [[f64; 2]; 4], coordinate: impl Fn(f64) -> D) -> Descriptor {
    let point = |class, [x, y]: [f64; 2]| D::Descriptor(Descriptor::new(class).with("Hrzn", coordinate(x)).with("Vrtc", coordinate(y)));
    let mut q = Descriptor::new("quadrilateral").with("Cntr", point("Pnt ", center));
    for (key, xy) in ["quadCorner0", "quadCorner1", "quadCorner2", "quadCorner3"].into_iter().zip(corners) {
        q = q.with(key, point("Ofst", xy));
    }
    Descriptor::new("null").with("T   ", D::Descriptor(q))
}

fn load(d: Descriptor) -> (Session, Value) {
    let item = AtnItem { event: AtnEvent::name(EVENT), dictionary: b"Perspective Crop".to_vec(), descriptor: Some(d), ..Default::default() };
    let file = AtnFile {
        name: UnicodeString::new_nul("Crops"),
        actions: vec![AtnAction { name: UnicodeString::new_nul("A"), items: vec![item], ..Default::default() }],
        ..Default::default()
    };
    let mut s = crate::session();
    let data = crate::paint::tile::b64_encode(&atn::write(&file).unwrap());
    let result = s.execute("actions.load", json!({"data": data})).unwrap();
    (s, result)
}

fn saved(s: &mut Session) -> Descriptor {
    let result = s.execute("actions.save", json!({"action": "A"})).unwrap();
    assert_eq!(result["skipped"], json!([]), "{result}");
    let bytes = crate::paint::tile::b64_decode(result["data"].as_str().unwrap()).unwrap();
    let item = atn::parse(&bytes).unwrap().actions.remove(0).items.remove(0);
    assert_eq!(item.event, AtnEvent::name(EVENT));
    assert_eq!(item.dictionary, b"Perspective Crop");
    item.descriptor.unwrap()
}

fn new_document(s: &mut Session, width: u32, height: u32, resolution: u32) {
    s.execute("file.new", json!({"width": width, "height": height, "background": "white", "resolution": resolution})).unwrap();
}

fn readback(s: &Session) -> (u32, u32, f32) {
    let d = &s.active().unwrap().doc;
    (d.size.width, d.size.height, d.resolution_dpi)
}

fn play(s: &mut Session) {
    let result = s.execute("actions.play", json!({"action": "A"})).unwrap();
    assert!(result.get("failed").is_none(), "{result}");
}

#[test]
fn perspective_crop_atn_preserves_coordinates_and_optical_center_across_documents() {
    let q = [[100.0, 50.0], [700.0, 80.0], [760.0, 450.0], [40.0, 420.0]];
    let d = recorded([400.0, 250.0], q, |n| unit(b"#Pxl", n));
    let (mut s, result) = load(d.clone());
    assert_eq!(result["unsupported"], json!([]), "{result}");
    assert_eq!(s.actions().list.actions()[0].steps[0].command, CMD);
    new_document(&mut s, 1600, 1000, 72);
    play(&mut s);
    let (w, h, _) = readback(&s);
    assert!(w.abs_diff(732) <= 1 && h.abs_diff(588) <= 1, "{w} x {h}");
    assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());

    for d in [recorded(CENTER, RECT, D::Double), recorded(CENTER, RECT, |n| unit(b"#Prc", n))] {
        let (mut s, result) = load(d.clone());
        assert_eq!(result["unsupported"], json!([]), "{result}");
        new_document(&mut s, 180, 120, 144);
        play(&mut s);
        assert_eq!(readback(&s), (60, 40, 144.0));
        assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());
    }
}

#[test]
fn perspective_crop_atn_uses_source_dpi_for_geometry_and_output_dpi_for_relative_sizes() {
    let d = recorded(CENTER, RECT, |n| unit(b"#Rlt", n));
    let (mut s, result) = load(d.clone());
    assert_eq!(result["unsupported"], json!([]), "{result}");
    for (dpi, dimensions) in [(72, (60, 40, 72.0)), (144, (120, 80, 144.0))] {
        new_document(&mut s, 220, 160, dpi);
        play(&mut s);
        assert_eq!(readback(&s), dimensions);
    }
    assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());

    let d = d.with("Wdth", unit(b"#Rlt", 283.4646)).with("Hght", D::Double(19.75)).with("Rslt", D::Double(144.0));
    let (mut s, result) = load(d.clone());
    assert_eq!(result["unsupported"], json!([]), "{result}");
    new_document(&mut s, 220, 160, 96);
    play(&mut s);
    assert_eq!(readback(&s), (567, 20, 144.0));
    assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());
}

#[test]
fn perspective_crop_atn_normalizes_sizes_and_resolution_without_relaxing_the_direct_command() {
    for (d, expected) in [
        (recorded(CENTER, RECT, D::Double).with("Wdth", unit(b"#Pxl", 0.0)).with("Rslt", unit(b"#Rsl", 0.0)), (60, 40, 120.0)),
        (
            recorded(CENTER, RECT, D::Double).with("Wdth", unit(b"#Pxl", -17.0)).with("Hght", unit(b"#Pxl", 4.5)).with("Rslt", unit(b"#Rsl", 50_000.0)),
            (1, 5, 32_768.0),
        ),
    ] {
        let (mut s, result) = load(d.clone());
        assert_eq!(result["unsupported"], json!([]), "{result}");
        new_document(&mut s, 180, 120, 120);
        let imported = s.actions().list.actions()[0].steps[0].params.clone();
        assert!(s.execute(CMD, imported).is_err(), "raw ATN settings are only for action playback");
        play(&mut s);
        assert_eq!(readback(&s), expected);
        assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());
    }

    let mut s = crate::session();
    new_document(&mut s, 180, 120, 120);
    let before = s.active().unwrap().doc.clone();
    for params in [json!({"corners": RECT, "width": -17}), json!({"corners": RECT, "resolution": 32_768})] {
        assert!(s.execute(CMD, params).is_err());
        assert!(std::sync::Arc::ptr_eq(&before, &s.active().unwrap().doc));
    }
}

#[test]
fn perspective_crop_atn_keeps_unsupported_descriptors_and_normal_crop_guards() {
    let absent_center = {
        let mut d = recorded(CENTER, RECT, D::Double);
        let D::Descriptor(quad) = &mut d.items[0].1 else { panic!("the recorded fixture must contain a quadrilateral descriptor") };
        quad.items.remove(0);
        d
    };
    for d in [
        absent_center,
        recorded(CENTER, RECT, D::Double).with("Wdth", unit(b"#Prc", 2.0)),
        recorded(CENTER, RECT, D::Double).with("Hght", unit(b"#Rlt", 2.0)),
        recorded(CENTER, RECT, D::Double).with("Rslt", unit(b"#Rsl", -1.0)),
    ] {
        let (mut s, r) = load(d.clone());
        assert_eq!(r["unsupported"][0]["event"], EVENT, "{r}");
        assert_eq!(s.actions().list.actions()[0].steps[0].command, PHOTOSHOP_STEP);
        assert_eq!(saved(&mut s).to_bytes(), d.to_bytes());
    }
    for (d, failure) in
        [(recorded(CENTER, RECT, D::Double).with("Wdth", D::Double(300_001.0)), "300000"), (recorded(CENTER, [RECT[0]; 4], D::Double), "convex quadrilateral")]
    {
        let (mut s, r) = load(d);
        assert_eq!(r["unsupported"], json!([]), "{r}");
        new_document(&mut s, 180, 120, 72);
        let before = s.active().unwrap().doc.clone();
        let r = s.execute("actions.play", json!({"action": "A"})).unwrap();
        assert!(r["failed"]["error"].as_str().is_some_and(|err| err.contains(failure)), "{r}");
        assert!(std::sync::Arc::ptr_eq(&before, &s.active().unwrap().doc));
    }
    let (mut s, _) = load(recorded(CENTER, RECT, D::Double));
    s.execute("file.new", json!({"width": 180, "height": 120, "mode": "bitmap", "background": "white"})).unwrap();
    let before = s.active().unwrap().doc.clone();
    let r = s.execute("actions.play", json!({"action": "A"})).unwrap();
    assert!(r["failed"]["error"].as_str().is_some_and(|err| err.contains(crate::perspective_crop_cmds::BITMAP_MODE_ERROR)), "{r}");
    assert!(std::sync::Arc::ptr_eq(&before, &s.active().unwrap().doc));
}

#[test]
fn perspective_crop_atn_exports_the_real_center_and_only_recorded_fields() {
    for (request, expected) in [
        (json!({"corners": RECT}), recorded([90.5, 60.5], RECT, |n| unit(b"#Pxl", n))),
        (
            json!({"corners": RECT, "width": 37, "resolution": 144}),
            recorded([90.5, 60.5], RECT, |n| unit(b"#Pxl", n)).with("Wdth", unit(b"#Pxl", 37.0)).with("Rslt", unit(b"#Rsl", 144.0)),
        ),
        (json!({"corners": RECT, "center": CENTER, "height": 19}), recorded(CENTER, RECT, |n| unit(b"#Pxl", n)).with("Hght", unit(b"#Pxl", 19.0))),
    ] {
        let mut s = crate::session();
        new_document(&mut s, 181, 121, 72);
        s.execute("actions.record", json!({"name": "A"})).unwrap();
        s.execute(CMD, request).unwrap();
        s.execute("actions.stop", json!({})).unwrap();
        assert_eq!(saved(&mut s).to_bytes(), expected.to_bytes());
    }
    assert!(export_item(CMD, &json!({"corners": RECT}), "Crops").is_none());
    assert!(export_item(CMD, &json!({"corners": RECT, "center": CENTER, "interpolation": "nearest"}), "Crops").is_none());
}
