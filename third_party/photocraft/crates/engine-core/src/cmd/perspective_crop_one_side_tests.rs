//! #18080: with only W or only H, a Perspective Crop takes the other side from the proportions of
//! the size it would take with neither (the rectangle the quad shows in perspective), not from the
//! quad's mean edges. The expected sizes are the reference application's measurements from the issue.

use serde_json::{Value, json};

const SKEWED: [[f64; 2]; 4] = [[100.0, 50.0], [700.0, 80.0], [760.0, 450.0], [40.0, 420.0]];
const RECTANGLE: [[f64; 2]; 4] = [[100.0, 50.0], [700.0, 50.0], [700.0, 450.0], [100.0, 450.0]];

/// The size an 800 x 500 document commits to.
fn commit(corners: [[f64; 2]; 4], options: Value) -> (u32, u32) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 500, "background": "white"})).unwrap();
    let mut p = json!({"corners": corners});
    p.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
    s.execute("image.perspectiveCrop", p).unwrap();
    let size = s.active().unwrap().doc.size;
    (size.width, size.height)
}

fn assert_near((w, h): (u32, u32), (want_w, want_h): (u32, u32)) {
    assert!(w.abs_diff(want_w) <= 1 && h.abs_diff(want_h) <= 1, "{w} x {h}, want {want_w} x {want_h} (within 1 px)");
}

#[test]
fn width_alone_follows_the_perspective_proportions() {
    assert_near(commit(SKEWED, json!({"width": 400})), (400, 321));
}

#[test]
fn height_alone_follows_the_perspective_proportions() {
    assert_near(commit(SKEWED, json!({"height": 300})), (374, 300));
}

#[test]
fn a_rectangular_quad_keeps_its_own_proportions() {
    assert_eq!(commit(RECTANGLE, json!({"width": 300})), (300, 200));
    assert_eq!(commit(RECTANGLE, json!({"height": 100})), (150, 100));
}
