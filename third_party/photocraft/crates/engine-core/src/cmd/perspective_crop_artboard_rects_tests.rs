use photocraft_geom::Point;

use super::*;

fn artboards() -> (Session, [LayerId; 2]) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1100, "height": 400, "background": "transparent"})).unwrap();
    let ids = [("AB1", 0), ("AB2", 600)].map(|(name, x)| {
        let out = s.execute("layer.new.artboard", json!({"rect": [x, 0, 500, 400], "name": name})).unwrap();
        LayerId(out["layer"].as_u64().unwrap())
    });
    (s, ids)
}

fn frames(s: &Session, ids: [LayerId; 2]) -> [Rect; 2] {
    let doc = &s.active().unwrap().doc;
    ids.map(|id| doc.layer(id).unwrap().artboard().unwrap().rect)
}

#[test]
fn a_skewed_perspective_crop_bounds_each_artboard_with_the_pixel_map() {
    let (mut s, ids) = artboards();
    let before = frames(&s, ids);
    let child = s
        .edit("Paint inside AB1", |doc, _| {
            let mut l = Layer::raster("Red", doc.pixel_format());
            l.surface_mut().unwrap().fill_rect(Rect::new(240, 160, 260, 180), &[1.0, 0.0, 0.0, 1.0]);
            l.effects.reference = Some((250.0, 170.0));
            let id = l.id;
            doc.layer_mut(ids[0]).unwrap().children_mut().unwrap().push(l);
            Ok(id)
        })
        .unwrap();
    let history = s.active().unwrap().history.past_len();
    let quad = [[100.0, 50.0], [400.0, 80.0], [450.0, 350.0], [60.0, 320.0]];
    s.execute(CMD, json!({"corners": quad, "width": 404, "height": 810, "interpolation": "nearest"})).unwrap();

    // Independent 404 × 810 homography results, with the same integer edge rounding as affine artboards.
    let [a, b] = frames(&s, ids);
    assert_eq!(a, Rect::new(-144, -401, 586, 989));
    assert_eq!(b, Rect::new(554, -772, 1712, 899));
    assert!(b.width() > a.width() && !a.intersect(&b).is_empty());

    let state = s.active().unwrap();
    let layer = state.doc.layer(ids[0]).unwrap().children().unwrap().iter().find(|l| l.id == child).unwrap();
    let (x, y) = quad_to_rect(&quad, 404.0, 810.0).unwrap().apply(250.0, 170.0);
    assert_eq!(layer.surface().unwrap().rgba(x.floor() as i32, y.floor() as i32), [1.0, 0.0, 0.0, 1.0]);
    let affine = nearest_affine(&quad, 404.0, 810.0).apply(Point::new(250.0, 170.0));
    assert_eq!(layer.effects.reference, Some((affine.x, affine.y)));
    assert_eq!(state.history.past_len(), history + 1);
    s.undo();
    assert_eq!(frames(&s, ids), before);
}

#[test]
fn an_axis_aligned_perspective_crop_keeps_artboard_size_and_spacing() {
    let (mut s, ids) = artboards();
    let q = [[100, 50], [400, 50], [400, 350], [100, 350]];
    s.execute(CMD, json!({"corners": q, "width": 300, "height": 300, "interpolation": "nearest"})).unwrap();
    assert_eq!(frames(&s, ids), [Rect::new(-100, -50, 400, 350), Rect::new(500, -50, 1000, 350)]);
}

#[test]
fn an_artboard_crossing_a_projective_horizon_keeps_the_affine_fit() {
    let (mut s, ids) = artboards();
    let h = Homography([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.005, 0.0, -1.0]);
    s.edit("Apply crop geometry", |doc, _| {
        crate::canvas_geom::transform_perspective_crop_geometry(doc, &Affine::translate(10.0, 20.0), &h);
        Ok(())
    })
    .unwrap();
    assert_eq!(frames(&s, ids)[0], Rect::new(10, 20, 510, 420));
}
