//! #17603: synthetic indexed palettes exclude the transparent slot's RGB from Brush paint.

use super::*;
use photocraft_doc::ColorTable;

fn session(slot: [u8; 3], transparent: bool) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 24, "height": 16, "background": "transparent"})).unwrap();
    s.edit("test indexed palette", |doc, _| {
        doc.mode = photocraft_color::ColorMode::Indexed;
        doc.color_table = Some(ColorTable { colors: vec![[0, 0, 255], [255, 0, 0], slot], transparent: transparent.then_some(2) });
        Ok(())
    })
    .unwrap();
    s
}

fn surface(s: &Session) -> Surface {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().clone()
}

fn stroke(color: &str, opacity: f32) -> Value {
    json!({"points": [[12, 8]], "size": 6, "color": color,
        "brush": {"hardness": 1, "opacity": opacity, "flow": 1, "pressureSize": false}, "smoothing": 0})
}

#[test]
fn opaque_brush_excludes_transparent_rgb_and_round_trips_the_canvas() {
    for slot in [[0, 255, 0], [255, 255, 255]] {
        for color in ["#00ff00", "#ffffff", "#000000"] {
            let mut s = session(slot, true);
            let params = stroke(color, 1.0);
            let live = LiveStroke::begin(&s, &params).unwrap();
            let id = s.active().unwrap().active_layer.unwrap();
            let shown = live.doc.layer(id).unwrap().surface().unwrap().clone();
            s.execute("paint.stroke", params).unwrap();
            let canvas = surface(&s);
            assert_eq!(canvas.rgba(12, 8), [0.0, 0.0, 1.0, 1.0], "slot={slot:?}, foreground={color}");
            for y in 0..16 {
                for x in 0..24 {
                    let pixel = canvas.rgba(x, y);
                    assert!(pixel[3] == 0.0 || pixel == [0.0, 0.0, 1.0, 1.0], "only opaque blue or transparency: {pixel:?}");
                    assert_eq!(shown.rgba(x, y), pixel, "live Brush preview agrees with the command");
                }
            }
            let doc = &s.active().unwrap().doc;
            let bytes = photocraft_io::export(doc, "test.psd", &Default::default()).unwrap().bytes;
            let reopened = photocraft_io::import("test.psd", &bytes).unwrap().document;
            assert_eq!(reopened.color_table, doc.color_table);
            let back = reopened.layers[0].surface().unwrap();
            for y in 0..16 {
                for x in 0..24 {
                    let (actual, expected) = (back.rgba(x, y), canvas.rgba(x, y));
                    assert_eq!(actual[3], expected[3], "PSD reopening preserves transparency");
                    // Indexed PSD retains the slot's RGB under alpha zero; it has no visible
                    // contribution. Every painted opaque pixel must retain its actual colour.
                    if expected[3] > 0.0 {
                        assert_eq!(actual, expected, "PSD reopening agrees with the painted canvas");
                    }
                }
            }
            let table = doc.color_table.as_ref().unwrap();
            for rgb in [[0.0, 1.0, 0.0, 1.0], [1.0; 4], [0.0, 0.0, 0.0, 1.0]] {
                assert_eq!(table_color(table, rgb), [0.0, 0.0, 1.0, 1.0]);
            }
        }
    }
}

#[test]
fn excluding_the_slot_keeps_the_alpha_threshold_and_opaque_palettes() {
    let mut transparent = session([0, 255, 0], true);
    let before = surface(&transparent);
    transparent.execute("paint.stroke", stroke("#00ff00", 0.4)).unwrap();
    assert_eq!(surface(&transparent).read_region(Rect::new(0, 0, 24, 16)), before.read_region(Rect::new(0, 0, 24, 16)));
    let table = transparent.active().unwrap().doc.color_table.as_ref().unwrap();
    assert_eq!(table_color(table, [0.0, 1.0, 0.0, 0.4]), [0.0; 4]);

    for (slot, color) in [([0, 255, 0], "#00ff00"), ([255, 255, 255], "#ffffff")] {
        let mut opaque = session(slot, false);
        opaque.execute("paint.stroke", stroke(color, 1.0)).unwrap();
        let rgb = slot.map(|v| f32::from(v) / 255.0);
        assert_eq!(surface(&opaque).rgba(12, 8), [rgb[0], rgb[1], rgb[2], 1.0]);
        let table = opaque.active().unwrap().doc.color_table.as_ref().unwrap();
        assert_eq!(table_color(table, [rgb[0], rgb[1], rgb[2], 0.4]), [rgb[0], rgb[1], rgb[2], 0.4]);
        let mut partial = session(slot, false);
        partial.execute("paint.stroke", stroke(color, 0.4)).unwrap();
        let alpha = surface(&partial).rgba(12, 8)[3];
        // #17602: Indexed paints nothing below 50 % opacity (threshold, no blending), with or without a transparent index.
        assert!(alpha == 0.0, "Indexed Brush below 50 % opacity paints nothing (#17602)");
    }
}

#[test]
fn an_all_transparent_palette_cannot_introduce_paint() {
    let mut s = session([0, 255, 0], true);
    s.edit("test transparency-only palette", |doc, _| {
        doc.color_table = Some(ColorTable { colors: vec![[0, 255, 0]], transparent: Some(0) });
        Ok(())
    })
    .unwrap();
    let before = surface(&s);
    s.execute("paint.stroke", stroke("#00ff00", 1.0)).unwrap();
    assert_eq!(surface(&s).read_region(Rect::new(0, 0, 24, 16)), before.read_region(Rect::new(0, 0, 24, 16)));
    assert_eq!(table_color(s.active().unwrap().doc.color_table.as_ref().unwrap(), [0.0, 1.0, 0.0, 1.0]), [0.0; 4]);
}
