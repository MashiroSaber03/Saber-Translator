//! #17602: Indexed and Bitmap Brush paints fully at opacity ≥ 50 % and nothing below; flow and softness ignored.

use serde_json::json;

use crate::Session;

/// A tile in the top-left corner that the dabs of these tests never reach; `changed_pixels` leaves it out.
const CORNER: i32 = 8;

/// "Red on white": an Indexed Color document whose colour table holds exactly white and red (the corner tile is
/// red), so red paint stays red and a half-covered pixel can only snap to one of the two. The paint goes on the
/// Background.
fn indexed() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 80, "background": "white"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("red corner", |doc, _| {
        let fmt = doc.pixel_format();
        doc.layer_mut(id)
            .unwrap()
            .surface_mut()
            .unwrap()
            .fill_rect(photocraft_geom::Rect::new(0, 0, 4, 4), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
        Ok(())
    })
    .unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
    s
}

fn bitmap() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 80, "mode": "grayscale", "background": "white"})).unwrap();
    s.execute("image.mode.bitmap", json!({})).unwrap();
    s
}

fn paint(s: &mut Session, opacity: f32, flow: f32, hardness: f32, size: f32) {
    paint_at(s, [40.0, 40.0], opacity, flow, hardness, size);
}

/// One dab centred on `at`; a tip of odd size centred on a pixel centre (x.5) covers exactly `size` pixels.
fn paint_at(s: &mut Session, at: [f32; 2], opacity: f32, flow: f32, hardness: f32, size: f32) {
    s.execute(
        "paint.stroke",
        json!({
            "points": [at],
            "size": size,
            "hardness": hardness,
            "opacity": opacity,
            "flow": flow,
            "color": "#ff0000",
            "spacing": 1.0,
            "spacingEnabled": false,
        }),
    )
    .unwrap();
}

fn changed_pixels(s: &Session) -> usize {
    let st = s.active().unwrap();
    let id = st.active_layer.unwrap();
    let layer = st.doc.layer(id).unwrap();
    let surf = layer.surface().unwrap();
    let b = surf.content_bounds();
    let mut n = 0;
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            let c = surf.rgba(x, y);
            // Count painted pixels: not the white background, not the corner tile.
            if (x >= CORNER || y >= CORNER) && c[3] > 0.0 && (c[0] + c[1] + c[2]) < 2.9 {
                n += 1;
            }
        }
    }
    n
}

/// Horizontal extent in pixels of what is not the white background on row 40, the middle row of the dab.
fn painted_width(s: &Session) -> i32 {
    let st = s.active().unwrap();
    let id = st.active_layer.unwrap();
    let surf = st.doc.layer(id).unwrap().surface().unwrap();
    let painted: Vec<i32> = (0..80).filter(|&x| surf.rgba(x, 40).iter().take(3).sum::<f32>() < 2.9 && surf.rgba(x, 40)[3] > 0.0).collect();
    match (painted.first(), painted.last()) {
        (Some(first), Some(last)) => last - first + 1,
        _ => 0,
    }
}

#[test]
fn indexed_opacity_threshold_at_fifty_percent() {
    for (opacity, expect_paint) in [(1.0, true), (0.75, true), (0.51, true), (0.50, true), (0.49, false), (0.25, false), (0.01, false)] {
        let mut s = indexed();
        paint(&mut s, opacity, 1.0, 1.0, 21.0);
        let n = changed_pixels(&s);
        assert_eq!(n > 0, expect_paint, "opacity {opacity}: changed={n}");
    }
}

#[test]
fn indexed_flow_is_ignored_at_full_opacity() {
    for flow in [0.5, 0.49, 0.01] {
        let mut s = indexed();
        paint(&mut s, 1.0, flow, 1.0, 21.0);
        assert!(changed_pixels(&s) > 0, "flow {flow} at opacity 100% still paints");
    }
}

#[test]
fn soft_tip_becomes_a_full_hard_disc() {
    let mut soft = indexed();
    paint(&mut soft, 1.0, 1.0, 0.0, 21.0);
    let soft_n = changed_pixels(&soft);
    let mut hard = indexed();
    paint(&mut hard, 1.0, 1.0, 1.0, 21.0);
    let hard_n = changed_pixels(&hard);
    assert_eq!(soft_n, hard_n, "hardness 0 and 100 paint the same disc width");
    assert!(soft_n > 100, "a 21 px tip covers a disc of that size: {soft_n}");
}

/// A soft tip paints a disc of its full diameter, as wide as the hard one: 21 px for a 21 px tip and 61 px for a
/// soft 61 px tip (#17602).
#[test]
fn soft_tip_paints_the_full_diameter_in_indexed_and_bitmap() {
    for size in [21.0_f32, 61.0] {
        for hardness in [0.0_f32, 1.0] {
            let mut s = indexed();
            paint_at(&mut s, [40.5, 40.5], 1.0, 1.0, hardness, size);
            assert_eq!(painted_width(&s), size as i32, "Indexed, hardness {hardness}, {size} px tip");
        }
    }
    let mut s = bitmap();
    s.execute(
        "paint.stroke",
        json!({
            "points": [[40.5, 40.5]],
            "size": 61.0,
            "hardness": 0.0,
            "opacity": 1.0,
            "flow": 0.01,
            "color": "#000000",
            "spacing": 1.0,
            "spacingEnabled": false,
        }),
    )
    .unwrap();
    assert_eq!(painted_width(&s), 61, "Bitmap, soft 61 px tip at flow 1 %");
}

#[test]
fn live_preview_matches_indexed_threshold_commit() {
    for opacity in [0.6, 0.49] {
        let mut s = indexed();
        let params = json!({
            "points": [[20, 40], [60, 40]],
            "size": 7.0,
            "hardness": 0.0,
            "opacity": opacity,
            "color": "#ff0000",
            "smoothing": 0.0,
            "seed": 1,
        });
        let preview = super::LiveStroke::begin(&s, &params).unwrap();
        s.execute("paint.stroke", params).unwrap();
        let id = s.active().unwrap().active_layer.unwrap();
        let live = preview.doc.layer(id).unwrap().surface().unwrap();
        let committed = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap();
        for y in 30..50 {
            for x in 12..68 {
                assert_eq!(live.rgba(x, y), committed.rgba(x, y), "opacity {opacity} at ({x},{y})");
            }
        }
    }
}

#[test]
fn bitmap_opacity_threshold() {
    for (opacity, expect_paint) in [(0.51, true), (0.50, true), (0.49, false)] {
        let mut s = bitmap();
        s.execute(
            "paint.stroke",
            json!({
                "points": [[40, 40]],
                "size": 21.0,
                "hardness": 1.0,
                "opacity": opacity,
                "flow": 1.0,
                "color": "#000000",
                "spacing": 1.0,
                "spacingEnabled": false,
            }),
        )
        .unwrap();
        let n = changed_pixels(&s);
        assert_eq!(n > 0, expect_paint, "bitmap opacity {opacity}: changed={n}");
    }
}

#[test]
fn rgb_keeps_partial_opacity() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 80, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    paint(&mut s, 0.25, 1.0, 1.0, 21.0);
    assert!(changed_pixels(&s) > 0, "RGB still paints at 25% opacity");
}

/// A Bitmap dab has only black and white pixels: the soft edge leaves no grey ring.
#[test]
fn bitmap_dab_leaves_no_grey_pixels() {
    let mut s = bitmap();
    paint_at(&mut s, [40.5, 40.5], 1.0, 0.01, 0.0, 61.0);
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    for x in 0..80 {
        let v = surf.rgba(x, 40)[0];
        assert!(v == 0.0 || v == 1.0, "pixel {x} is {v}");
    }
}

/// A stroke into a selection of colour channels paints a gray plane, as a mask does: no Threshold.
#[test]
fn colour_channel_targets_are_not_thresholded() {
    let s = indexed();
    assert!(super::threshold_mode(&s, &json!({})).is_some(), "the composite target paints by Threshold");
    for target in [json!({"color": 0}), json!({"colors": [0, 1]})] {
        assert_eq!(super::threshold_mode(&s, &json!({ "target": target })), None, "target {target}");
    }
}

/// `fill: true` follows the same switch: a soft-edged fill in Bitmap is only black and white, full
/// at 75 % and nothing at 49 %, also when sent with Multiply.
#[test]
fn bitmap_fill_paints_by_the_threshold() {
    for (opacity, paints) in [(0.75, true), (0.49, false)] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 80, "height": 80, "mode": "bitmap", "depth": 1, "background": "black"})).unwrap();
        s.execute(
            "paint.stroke",
            json!({"points": [[10, 10], [70, 10], [70, 70], [10, 70]], "fill": true, "mode": "multiply", "opacity": opacity, "hardness": 0.3, "size": 20, "color": "#ffffff"}),
        )
        .unwrap();
        let st = s.active().unwrap();
        let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
        for x in 0..80 {
            let v = surf.rgba(x, 40)[0];
            assert!(v == 0.0 || v == 1.0, "opacity {opacity}: pixel {x} is {v}");
        }
        assert_eq!(surf.rgba(40, 40)[0] == 1.0, paints, "opacity {opacity}");
    }
}

/// An Indexed fill keeps to the table: a soft edge leaves no blend of red and white.
#[test]
fn indexed_fill_stays_in_the_table() {
    let mut s = indexed();
    s.execute(
        "paint.stroke",
        json!({"points": [[20, 20], [60, 20], [60, 60], [20, 60]], "fill": true, "opacity": 0.6, "hardness": 0.0, "size": 20, "color": "#ff0000"}),
    )
    .unwrap();
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    for x in 0..80 {
        let c = surf.rgba(x, 40);
        assert!(c[0] == 1.0 && (c[1] == c[2]) && (c[1] == 0.0 || c[1] == 1.0), "pixel {x} is {c:?}");
    }
    assert_eq!(surf.rgba(40, 40)[1], 0.0, "the middle is red");
}

/// A fill with a blend mode it keeps still ends inside the table: red Difference over white gives
/// cyan, which the table lacks.
#[test]
fn indexed_fill_with_a_kept_mode_stays_in_the_table() {
    let mut s = indexed();
    s.execute(
        "paint.stroke",
        json!({"points": [[20, 20], [60, 20], [60, 60], [20, 60]], "fill": true, "mode": "difference", "opacity": 1.0, "hardness": 1.0, "size": 20, "color": "#ff0000"}),
    )
    .unwrap();
    let st = s.active().unwrap();
    let surf = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    for x in 0..80 {
        let c = surf.rgba(x, 40);
        let in_table = c[0] == 1.0 && c[1] == c[2] && (c[1] == 0.0 || c[1] == 1.0);
        assert!(in_table, "pixel {x} is {c:?}");
    }
}

/// With locked transparency an Indexed fill recolours a partly transparent pixel and keeps its
/// alpha, also when the table has a transparent entry that would take a mostly clear pixel.
#[test]
fn locked_indexed_fill_keeps_partial_alpha() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 80, "background": "white"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none", "transparency": true})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("faint square", |doc, _| {
        let fmt = doc.pixel_format();
        doc.layer_mut(id)
            .unwrap()
            .surface_mut()
            .unwrap()
            .fill_rect(photocraft_geom::Rect::new(30, 30, 50, 50), &photocraft_raster::from_rgba(&fmt, [1.0, 1.0, 1.0, 0.25]));
        Ok(())
    })
    .unwrap();
    s.execute("layer.lockLayers", json!({"transparency": true})).unwrap();
    s.execute(
        "paint.stroke",
        json!({"points": [[20, 20], [60, 20], [60, 60], [20, 60]], "fill": true, "opacity": 1.0, "hardness": 1.0, "size": 20, "color": "#ff0000"}),
    )
    .unwrap();
    let st = s.active().unwrap();
    let c = st.doc.layer(id).unwrap().surface().unwrap().rgba(40, 40);
    assert!(c[3] > 0.0 && c[3] < 0.5, "the pixel keeps its partial alpha: {c:?}");
    assert!(c[0] > 0.9 && c[1] < 0.1, "and turns red: {c:?}");
}

/// A locked fill picks its colour from the paintable entries only: with a black transparent entry,
/// red Difference over red (black) stays red, not the transparent entry's stored black.
#[test]
fn locked_indexed_fill_never_paints_the_transparent_entry() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 80, "background": "white"})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none", "transparency": true})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("table and faint red square", |doc, _| {
        doc.color_table = Some(photocraft_doc::ColorTable { colors: vec![[255, 255, 255], [255, 0, 0], [0, 0, 0]], transparent: Some(2) });
        let fmt = doc.pixel_format();
        doc.layer_mut(id)
            .unwrap()
            .surface_mut()
            .unwrap()
            .fill_rect(photocraft_geom::Rect::new(30, 30, 50, 50), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 0.25]));
        Ok(())
    })
    .unwrap();
    s.execute("layer.lockLayers", json!({"transparency": true})).unwrap();
    s.execute(
        "paint.stroke",
        json!({"points": [[20, 20], [60, 20], [60, 60], [20, 60]], "fill": true, "mode": "difference", "opacity": 1.0, "hardness": 1.0, "size": 20, "color": "#ff0000"}),
    )
    .unwrap();
    let c = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().rgba(40, 40);
    assert!(c[0] > 0.9 && c[3] > 0.0 && c[3] < 0.5, "red at its partial alpha, not the transparent entry's black: {c:?}");
}
