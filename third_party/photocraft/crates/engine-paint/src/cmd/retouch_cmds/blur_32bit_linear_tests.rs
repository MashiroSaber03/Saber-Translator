//! #12641: a Blur click in a 32-bit document blurs the linear values it stores, so the edge
//! pixels read back brighter on screen than in 8- and 16-bit documents. The reference values are
//! the issue's, measured on an 800 × 600 RGB document, black for x 0..399 and white for
//! x 400..799, one click with a 40 px hard tip at Strength 100 %, read as 8-bit sRGB.

use photocraft_color::convert::linear_to_srgb;
use serde_json::json;

use crate::Session;

fn edge(depth: u64) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "depth": depth, "mode": "rgb"})).unwrap();
    s.edit("setup", |doc, active| {
        let b = doc.bounds();
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let mut data = Vec::new();
        for _ in b.y0..b.y1 {
            for x in b.x0..b.x1 {
                let v = if x < 400 { 0.0 } else { 1.0 };
                data.extend(photocraft_raster::from_rgba(&fmt, [v, v, v, 1.0]));
            }
        }
        surf.write_region(b, &data);
        Ok(())
    })
    .unwrap();
    s
}

/// Red of row `y` over `xs`, as 8-bit display values: a 32-bit document stores linear light, the
/// others store display values.
fn reds(s: &Session, depth: u64, xs: std::ops::Range<i32>, y: i32) -> Vec<i32> {
    let d = s.active().unwrap();
    let surf = d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap();
    xs.map(|x| {
        let v = surf.rgba(x, y)[0];
        let v = if depth == 32 { linear_to_srgb(v) } else { v };
        (v.clamp(0.0, 1.0) * 255.0).round() as i32
    })
    .collect()
}

fn click(depth: u64) -> Vec<i32> {
    let mut s = edge(depth);
    s.execute("paint.blur", json!({"points": [[400, 300]], "size": 40, "hardness": 100, "strength": 100})).unwrap();
    reds(&s, depth, 397..403, 300)
}

fn close(got: &[i32], want: &[i32], tol: i32) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() <= tol)
}

#[test]
fn a_click_on_the_edge_blurs_linear_light_in_32_bit() {
    let row = click(32);
    assert!(close(&row[2..4], &[137, 225], 2), "x 399 / 400 = {:?}", &row[2..4]);
    assert!(close(&row, &[0, 0, 137, 225, 255, 255], 2), "x 397..402 = {row:?}");
}

#[test]
fn eight_and_sixteen_bit_keep_the_display_value_step() {
    for depth in [8, 16] {
        let row = click(depth);
        assert!(close(&row[2..4], &[64, 191], 2), "{depth}-bit: x 399 / 400 = {:?}", &row[2..4]);
        assert!(close(&row, &[0, 0, 64, 191, 255, 255], 2), "{depth}-bit: x 397..402 = {row:?}");
    }
}
