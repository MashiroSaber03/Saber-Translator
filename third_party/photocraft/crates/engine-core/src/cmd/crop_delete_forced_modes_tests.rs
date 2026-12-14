//! Delete Cropped Pixels in Indexed, Bitmap and Multichannel documents, measured against the reference
//! application (#17676).
//!
//! There the option is greyed and checked, and a crop with it off gives the same result as with it on: the
//! Background stays a Background and an expanded border is filled, also under a turned frame. The mode decides,
//! not the layer count: RGB, CMYK, Grayscale and Lab keep Delete off turning the Background into Layer 0 (#10867).

use super::*;

/// A 40 x 30 white document of `mode` at `depth` bits with a dark block on its Background, converted to `to` when
/// given (`image.mode.<to>`), and magenta as the background colour.
fn session(mode: &str, depth: u32, to: Option<(&str, Value)>) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s.edit("paint", |doc, _| {
        let surface = doc.background_mut().unwrap().surface_mut().unwrap();
        // Zero in every colour channel, opaque: black in RGB and Grayscale, white in CMYK.
        let mut px = vec![0.0; surface.channels()];
        if let Some(alpha) = px.last_mut() {
            *alpha = 1.0;
        }
        surface.fill_rect(Rect::new(5, 5, 20, 15), &px);
        Ok(())
    })
    .unwrap();
    if let Some((to, p)) = to {
        s.execute(&format!("image.mode.{to}"), p).unwrap();
    }
    s.tools.background = [1.0, 0.0, 1.0, 1.0];
    s
}

/// The modes that force Delete Cropped Pixels, as documents.
fn forced() -> Vec<(ColorMode, Session)> {
    vec![
        (ColorMode::Indexed, session("rgb", 8, Some(("indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false}))))),
        (ColorMode::Bitmap, session("grayscale", 8, Some(("bitmap", json!({"method": "threshold"}))))),
        (ColorMode::Multichannel, session("rgb", 8, Some(("multichannel", json!({}))))),
    ]
}

type Plane = (String, bool, Rect, Vec<[f32; 4]>);

/// What a crop left: the canvas size, then per layer and per channel (Multichannel keeps its inks there) its name,
/// whether it is the Background, its content bounds and its pixels on a grid over the canvas.
fn snapshot(s: &Session) -> (Size, Vec<Plane>) {
    let doc = &s.active().unwrap().doc;
    let size = doc.size;
    let plane = |name: &str, background: bool, surface: &photocraft_raster::Surface| -> Plane {
        let grid = (0..size.height as i32).step_by(3).flat_map(|y| (0..size.width as i32).step_by(3).map(move |x| (x, y)));
        (name.to_string(), background, surface.content_bounds(), grid.map(|(x, y)| surface.rgba(x, y)).collect())
    };
    let layers = doc.layers.iter().map(|l| plane(&l.name, doc.is_background(l.id), l.surface().unwrap()));
    let channels = doc.channels.iter().map(|c| plane(&c.name, false, &c.surface));
    (size, layers.chain(channels).collect())
}

fn entries(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

/// An expanding crop and a 10 degree turned crop over the full canvas.
fn crops() -> [Value; 2] {
    [json!({"x": -6, "y": -4, "width": 50, "height": 40}), json!({"x": 0, "y": 0, "width": 40, "height": 30, "angle": 10.0})]
}

#[test]
fn delete_off_crops_as_delete_on_in_the_forced_modes() {
    for crop in crops() {
        for ((mode, mut off), (_, mut on)) in forced().into_iter().zip(forced()) {
            assert_eq!(off.active().unwrap().doc.mode, mode);
            let before = entries(&off);
            let had_background = off.active().unwrap().doc.background().is_some();
            if mode == ColorMode::Bitmap && crop.get("angle").is_some() {
                // #17678: a turned crop is refused in Bitmap whatever Delete says (crop_bitmap_turn_tests.rs).
                for (s, delete) in [(&mut off, false), (&mut on, true)] {
                    let mut p = crop.clone();
                    p["deleteCroppedPixels"] = json!(delete);
                    assert!(s.execute("image.crop", p).is_err(), "Bitmap {crop}: a turned crop is refused");
                }
                continue;
            }
            let mut p = crop.clone();
            p["deleteCroppedPixels"] = json!(false);
            off.execute("image.crop", p).unwrap();
            let mut p = crop.clone();
            p["deleteCroppedPixels"] = json!(true);
            on.execute("image.crop", p).unwrap();
            let what = format!("{mode:?} {crop}");
            // Every forced mode starts from a Background, Multichannel too (its conversion keeps the Background row).
            assert!(had_background, "{what}");
            assert_eq!(off.active().unwrap().doc.background().is_some(), had_background, "{what}: the Background stays a Background");
            assert_eq!(snapshot(&off), snapshot(&on), "{what}: Delete off crops as Delete on");
            let after = entries(&off);
            assert_eq!(after.len(), before.len() + 1, "{what}: one history step");
            assert_eq!(after.last().map(String::as_str), Some("Crop"), "{what}");
        }
    }
}

#[test]
fn other_modes_keep_delete_off() {
    let cases =
        [("rgb", 8), ("rgb", 16), ("rgb", 32), ("cmyk", 8), ("cmyk", 16), ("grayscale", 8), ("grayscale", 16), ("grayscale", 32), ("lab", 8), ("lab", 16)];
    for (mode, depth) in cases {
        for crop in crops() {
            // A single Background, as the flattened reference document: the mode decides, not the layer count.
            let mut s = session(mode, depth, None);
            assert_eq!(s.active().unwrap().doc.layers.len(), 1);
            assert!(!crop_deletes_always(s.active().unwrap().doc.mode), "{mode} {depth}-bit");
            let mut p = crop.clone();
            p["deleteCroppedPixels"] = json!(false);
            s.execute("image.crop", p).unwrap();
            assert!(s.active().unwrap().doc.background().is_none(), "{mode} {depth}-bit {crop}: Delete off still unlocks the Background");
        }
    }
}
