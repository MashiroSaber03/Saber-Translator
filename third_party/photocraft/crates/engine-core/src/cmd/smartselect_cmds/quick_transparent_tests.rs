//! #12918: with Sample All Layers off, a Quick Selection stroke never selects the active layer's
//! fully transparent pixels. A click there selects nothing (and still adds its history step); a
//! drag across them selects only the shapes it reaches.
//!
//! The document is the one the issue measured against the reference application.

use super::*;

const W: u32 = 800;
const H: u32 = 600;
const RED1: [i32; 4] = [100, 100, 300, 250];
const RED2: [i32; 4] = [500, 100, 600, 200];

fn inside([x0, y0, x1, y1]: [i32; 4], x: i32, y: i32) -> bool {
    (x0..x1).contains(&x) && (y0..y1).contains(&y)
}

/// White Background, then the active pixel layer "Shapes": red (220,30,30) rectangles red 1 and
/// red 2 (not touching) on transparency.
fn issue_document() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "depth": 8})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Shapes"})).unwrap();
    s.edit("paint", |doc, _| {
        let Some(surf) = doc.layers.last_mut().and_then(Layer::surface_mut) else {
            return Err(EngineError::Other("the new layer has no surface".into()));
        };
        let mut data = Vec::with_capacity((W * H) as usize * surf.channels());
        for y in 0..H as i32 {
            for x in 0..W as i32 {
                let red = inside(RED1, x, y) || inside(RED2, x, y);
                data.extend_from_slice(&if red { [220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0] } else { [0.0; 4] });
            }
        }
        surf.write_region(Rect::new(0, 0, W as i32, H as i32), &data);
        Ok(())
    })
    .unwrap();
    s
}

fn stroke(s: &mut Session, points: &[[f32; 2]], extra: Value) -> Value {
    let mut p = json!({"points": points, "size": 30, "mode": "add"});
    if let (Some(p), Some(extra)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(extra.clone());
    }
    s.execute("select.quick", p).unwrap()
}

fn at(s: &Session, x: i32, y: i32) -> f32 {
    s.active().unwrap().doc.selection.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0))
}

/// Selected pixels (any amount) outside both red rectangles, where Shapes is transparent.
fn on_transparency(s: &Session) -> usize {
    let mut n = 0;
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            if !inside(RED1, x, y) && !inside(RED2, x, y) && at(s, x, y) > 0.0 {
                n += 1;
            }
        }
    }
    n
}

/// Fully selected pixels of `rect`.
fn full_in(s: &Session, [x0, y0, x1, y1]: [i32; 4]) -> usize {
    (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).filter(|(x, y)| at(s, *x, *y) >= 0.999).count()
}

fn history(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

#[test]
fn a_click_on_transparency_selects_nothing_but_adds_its_step() {
    for at_px in [[400.0, 100.0], [650.0, 400.0]] {
        let mut s = issue_document();
        let before = history(&s);
        let out = stroke(&mut s, &[at_px], json!({}));
        assert!(s.active().unwrap().doc.selection.is_none(), "a click at {at_px:?} selects nothing");
        assert_eq!(out["selected"], json!(false));
        assert!(out["bounds"].is_null(), "no bounds for a stroke that kept nothing: {out}");
        assert_eq!(history(&s), before + 1, "one step");
        assert_eq!(s.active().unwrap().history.undo_label(), Some("Quick Selection"));
    }
}

#[test]
fn a_click_on_transparency_leaves_an_opaque_selection_as_it_is() {
    let mut s = issue_document();
    s.execute("select.rect", json!({"x": 150, "y": 150, "width": 50, "height": 50})).unwrap();
    stroke(&mut s, &[[400.0, 100.0]], json!({}));
    assert_eq!(full_in(&s, [150, 150, 200, 200]), 50 * 50, "the marquee inside red 1 stays");
    assert_eq!(on_transparency(&s), 0, "the click added nothing");
}

#[test]
fn a_drag_from_transparency_into_red_2_selects_red_2_alone() {
    let mut s = issue_document();
    let out = stroke(&mut s, &[[322.0, 70.0], [522.0, 120.0]], json!({}));
    assert_eq!(on_transparency(&s), 0, "nothing of the transparent strip");
    assert_eq!(full_in(&s, RED1), 0, "red 1 is not reached");
    assert!(full_in(&s, RED2) >= 9000, "red 2 is selected");
    let b: Vec<i64> = out["bounds"].as_array().unwrap().iter().filter_map(Value::as_i64).collect();
    let [x0, y0, w, h] = [b[0], b[1], b[2], b[3]];
    assert!(x0 >= 500 && y0 >= 100 && x0 + w <= 600 && y0 + h <= 200, "the reported bounds lie inside red 2: {b:?}");
}

#[test]
fn a_drag_from_red_1_to_red_2_selects_both_and_nothing_between() {
    let mut s = issue_document();
    stroke(&mut s, &[[200.0, 175.0], [550.0, 150.0]], json!({}));
    assert_eq!(on_transparency(&s), 0, "no pixel between them");
    assert!(full_in(&s, RED1) >= 27000 && full_in(&s, RED2) >= 9000, "both reds");
}

#[test]
fn a_drag_from_the_pasteboard_into_red_1_selects_red_1_alone() {
    let mut s = issue_document();
    stroke(&mut s, &[[-40.0, 175.0], [200.0, 175.0]], json!({}));
    assert_eq!(on_transparency(&s), 0);
    assert!(full_in(&s, RED1) >= 27000);
    assert_eq!(full_in(&s, RED2), 0);
}

#[test]
fn enhance_edge_on_transparency_selects_nothing() {
    let mut s = issue_document();
    stroke(&mut s, &[[400.0, 100.0]], json!({"enhanceEdge": true}));
    assert!(s.active().unwrap().doc.selection.is_none());
}

#[test]
fn a_type_layers_transparent_area_selects_nothing() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "depth": 8})).unwrap();
    s.execute("type.create", json!({"x": 20, "y": 120, "text": "W", "size": 96})).unwrap();
    let before = history(&s);
    stroke(&mut s, &[[350.0, 250.0]], json!({}));
    assert!(s.active().unwrap().doc.selection.is_none(), "the empty corner of the type layer selects nothing");
    assert_eq!(history(&s), before + 1);
}

#[test]
fn sample_all_layers_still_selects_the_white_behind() {
    let mut s = issue_document();
    stroke(&mut s, &[[400.0, 100.0]], json!({"sampleAllLayers": true}));
    assert!(at(&s, 400, 100) >= 0.999, "the composite's white is selected");
}

#[test]
fn the_background_still_selects_its_white() {
    let mut s = issue_document();
    let d = s.active_mut().unwrap();
    d.set_active_layer(Some(d.doc.layers[0].id));
    stroke(&mut s, &[[400.0, 100.0]], json!({}));
    assert!(at(&s, 400, 100) >= 0.999);
}
