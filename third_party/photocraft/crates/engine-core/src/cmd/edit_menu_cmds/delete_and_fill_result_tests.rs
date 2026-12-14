//! #19570: one-click removal samples layer content, commits pixels and deselection together.
use super::*;

const COMMAND: &str = "edit.deleteAndFillSelection";

fn fixture(width: u32, height: u32, depth: u32, painted: Rect, alpha: f32) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": width, "height": height, "depth": depth, "background": "white"})).unwrap();
    let background = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({"name": "Pixels"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("Synthetic red content", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(painted, &[1.0, 0.0, 0.0, alpha]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.hideLayers", json!({"layer": background.0})).unwrap();
    (s, id)
}

fn select(s: &mut Session, rect: Rect) {
    s.execute("select.rect", json!({"x": rect.x0, "y": rect.y0, "width": rect.width(), "height": rect.height()})).unwrap();
}

fn surface(s: &Session, id: LayerId) -> &Surface {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap()
}

#[test]
fn measured_sparse_layer_is_filled_and_deselected_in_one_undoable_step() {
    let canvas = Rect::new(0, 0, 800, 600);
    let painted = Rect::new(100, 100, 300, 250);
    let selection = Rect::new(150, 150, 450, 400);
    let (mut s, id) = fixture(800, 600, 8, painted, 1.0);
    select(&mut s, selection);
    let before = surface(&s, id).read_region(canvas);
    let old_selection = s.active().unwrap().doc.selection.as_ref().unwrap().read_region(canvas);
    let steps = s.active().unwrap().history.past_len();
    let layers = s.active().unwrap().doc.layers.len();

    let result = s.execute(COMMAND, json!({})).unwrap();
    assert_eq!(result["layer"], json!(id.0));
    assert!(result["filled"].as_u64().unwrap() > 0);
    let st = s.active().unwrap();
    assert_eq!(st.active_layer, Some(id));
    assert_eq!(st.doc.layers.len(), layers);
    assert!(st.doc.selection.is_none());
    assert_eq!(st.history.past_len(), steps + 1);
    assert_eq!(st.history.undo_label(), Some("Delete and fill Selection"));
    let filled = surface(&s, id);
    assert_eq!(filled.content_bounds().intersect(&selection), selection, "the layer now covers the selection");
    let pixels = filled.read_region(selection);
    let (pixels, remainder) = pixels.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert!(pixels.iter().all(|pixel| pixel[3] > 0.99), "the selected layer itself is opaque, without Background");
    for (x, y) in [(200, 200), (400, 300)] {
        assert!(filled.pixel(x, y)[3] > 0.99);
    }
    assert_eq!(filled.pixel(110, 110), vec![1.0, 0.0, 0.0, 1.0], "unselected content is retained");
    for (i, (after, before)) in filled.read_region(canvas).as_chunks::<4>().0.iter().zip(before.as_chunks::<4>().0).enumerate() {
        if !selection.contains((i % 800) as i32, (i / 800) as i32) {
            assert_eq!(after, before, "unselected pixel {i}");
        }
    }

    assert!(s.undo());
    assert_eq!(surface(&s, id).read_region(canvas), before);
    assert_eq!(surface(&s, id).content_bounds(), painted);
    assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().read_region(canvas), old_selection);
    assert!(s.redo());
    assert!(s.active().unwrap().doc.selection.is_none());
    assert!(surface(&s, id).pixel(400, 300)[3] > 0.99);
}

#[test]
fn no_usable_surrounding_content_refuses_without_changing_pixels_selection_or_history() {
    let canvas = Rect::new(0, 0, 24, 20);
    let (mut s, id) = fixture(24, 20, 8, Rect::new(8, 8, 16, 12), 1.0);
    select(&mut s, Rect::new(6, 6, 18, 14));
    let before = surface(&s, id).read_region(canvas);
    let selection = s.active().unwrap().doc.selection.as_ref().unwrap().read_region(canvas);
    let steps = s.active().unwrap().history.past_len();
    assert!(s.execute(COMMAND, json!({})).unwrap_err().to_string().contains("nothing to sample from"));
    assert_eq!(surface(&s, id).read_region(canvas), before);
    assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().read_region(canvas), selection);
    assert_eq!(s.active().unwrap().history.past_len(), steps);
}

#[test]
fn partially_transparent_surroundings_remain_usable_at_supported_depths() {
    for depth in [8, 16, 32] {
        for coverage in [1.0, 0.5] {
            let (mut s, id) = fixture(24, 20, depth, Rect::new(0, 0, 24, 20), 0.5);
            let area = Rect::new(8, 8, 16, 12);
            select(&mut s, area);
            s.edit("Synthetic partial selection", |doc, _| {
                doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(area, &[0.0; 4]);
                doc.selection.as_mut().unwrap().fill_rect(area, &[coverage]);
                Ok(())
            })
            .unwrap();
            s.execute(COMMAND, json!({})).unwrap();
            assert!((surface(&s, id).pixel(10, 10)[3] - 0.5 * coverage).abs() < 0.01, "depth {depth}: partial source alpha and coverage");
            assert!(s.active().unwrap().doc.selection.is_none());
        }
    }
}

#[test]
fn ordinary_content_aware_fill_still_keeps_the_selection() {
    let (mut s, _) = fixture(24, 20, 8, Rect::new(0, 0, 24, 20), 1.0);
    select(&mut s, Rect::new(8, 8, 16, 12));
    s.execute("edit.contentAwareFill", json!({"sampling": "rectangular"})).unwrap();
    assert!(s.active().unwrap().doc.selection.is_some());
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Content-Aware Fill"));
}

#[test]
fn mixed_alpha_surroundings_keep_the_existing_fill_algorithm() {
    let mut outputs = Vec::new();
    for command in [COMMAND, "edit.contentAwareFill"] {
        let (mut s, id) = fixture(24, 20, 8, Rect::new(0, 0, 24, 20), 0.5);
        s.edit("Synthetic mixed coverage", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(12, 0, 24, 20), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
        select(&mut s, Rect::new(8, 8, 16, 12));
        let params = if command == COMMAND { json!({}) } else { json!({"sampling": "rectangular"}) };
        s.execute(command, params).unwrap();
        outputs.push(surface(&s, id).read_region(Rect::new(0, 0, 24, 20)));
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn pixel_and_transparency_locks_are_respected() {
    for lock in ["all", "pixels", "transparency"] {
        let canvas = Rect::new(0, 0, 24, 20);
        let (mut s, id) = fixture(24, 20, 8, Rect::new(0, 0, 12, 20), 1.0);
        select(&mut s, Rect::new(8, 8, 16, 12));
        s.edit("Synthetic layer protection", |doc, _| {
            let locks = &mut doc.layer_mut(id).unwrap().locks;
            match lock {
                "all" => locks.all = true,
                "pixels" => locks.pixels = true,
                _ => locks.transparency = true,
            }
            Ok(())
        })
        .unwrap();
        let before = surface(&s, id).read_region(canvas);
        let steps = s.active().unwrap().history.past_len();
        let result = s.execute(COMMAND, json!({}));
        if lock == "transparency" {
            result.unwrap();
            let after = surface(&s, id).read_region(canvas);
            assert!(after.as_chunks::<4>().0.iter().zip(before.as_chunks::<4>().0).all(|(a, b)| a[3] == b[3]));
        } else {
            assert!(result.is_err());
            assert_eq!(surface(&s, id).read_region(canvas), before);
            assert_eq!(s.active().unwrap().history.past_len(), steps);
            assert!(s.active().unwrap().doc.selection.is_some());
        }
    }
}
