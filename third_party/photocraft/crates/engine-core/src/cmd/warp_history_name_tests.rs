//! #17579: a warp committed from a Free Transform session (its warp toggle) is one History step
//! named "Free Transform"; Edit › Transform › Warp stays "Warp". `edit.transform.warp` takes the
//! name as `stepName`, which accepts only those two names.

use super::*;

/// A pixel layer with a filled square, as the warp's content.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 160})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("fill", |doc, active| {
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surface.format(), [1.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(Rect::new(40, 40, 120, 120), &px);
        Ok(())
    })
    .unwrap();
    s
}

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

fn pixels(s: &Session) -> Vec<f32> {
    let st = s.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..160).flat_map(|y| (0..200).flat_map(move |x| surface.pixel(x, y))).collect()
}

/// A mesh drag: the 1×1 grid over the square with its top-right corner pulled out.
fn dragged_warp() -> Value {
    let rect = [40.0, 40.0, 120.0, 120.0];
    let mut mesh = BezierMesh::identity(rect, 1, 1);
    // Row-major: the top row's last point is the top-right corner.
    let i = mesh.nx() - 1;
    mesh.points[i] = [mesh.points[i][0] + 20.0, mesh.points[i][1] - 15.0];
    serde_json::to_value(Warp::custom(mesh, rect)).unwrap()
}

/// Runs a warp with `extra` params and returns the name of the one History step it added.
fn step(s: &mut Session, extra: Value) -> String {
    let before = history(s);
    let mut p = json!({"rect": [40, 40, 120, 120], "warp": dragged_warp()});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute("edit.transform.warp", p).unwrap();
    let after = history(s);
    assert_eq!(after.len(), before.len() + 1, "one History step: {after:?}");
    after.last().cloned().unwrap()
}

#[test]
fn free_transform_warp_is_a_free_transform_step() {
    let mut s = session();
    assert_eq!(step(&mut s, json!({"stepName": "Free Transform"})), "Free Transform");
}

#[test]
fn menu_warp_stays_warp() {
    let mut s = session();
    assert_eq!(step(&mut s, json!({})), "Warp");
    let mut s = session();
    assert_eq!(step(&mut s, json!({"stepName": "Warp"})), "Warp");
    let mut s = session();
    assert_eq!(step(&mut s, json!({"stepName": null})), "Warp");
}

/// The name is the only difference: both warps paint the same pixels.
#[test]
fn the_step_name_does_not_change_the_pixels() {
    let mut a = session();
    step(&mut a, json!({}));
    let mut b = session();
    step(&mut b, json!({"stepName": "Free Transform"}));
    assert_eq!(pixels(&a), pixels(&b));
}

#[test]
fn other_step_names_are_refused_and_change_nothing() {
    let mut s = session();
    let (before, px) = (history(&s), pixels(&s));
    for name in [json!("Transform Path"), json!("free transform"), json!(""), json!(3), json!(true), json!(["Warp"])] {
        let r = s.execute("edit.transform.warp", json!({"rect": [40, 40, 120, 120], "warp": dragged_warp(), "stepName": name}));
        assert!(r.is_err(), "{name} is refused");
    }
    assert_eq!(history(&s), before);
    assert_eq!(pixels(&s), px);
}
