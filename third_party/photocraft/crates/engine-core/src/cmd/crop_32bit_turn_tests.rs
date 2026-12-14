//! A turned crop of a 32-bit document resamples bicubic in float, where nothing clips the kernel's
//! overshoot as 8 and 16 bit storage does (#17681). Colour edges must stay within the values on
//! either side; values above 1.0 (HDR) away from edges keep their values.

use super::*;

/// A 400 x 300 RGB 32-bit document whose Background is white with the measured red, green, blue
/// and yellow quadrants (100 x 75 each, together 100,75..300,225), drawn by `paint`.
fn session(paint: impl FnOnce(&mut Document)) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "mode": "rgb", "depth": 32, "background": "white"})).unwrap();
    s.edit("paint", |doc, _| {
        paint(doc);
        Ok(())
    })
    .unwrap();
    s
}

const QUADRANTS: [([f32; 3], (i32, i32)); 4] =
    [([1.0, 0.0, 0.0], (100, 75)), ([0.0, 1.0, 0.0], (200, 75)), ([0.0, 0.0, 1.0], (100, 150)), ([1.0, 1.0, 0.0], (200, 150))];

/// Fills `r` of `surface` with `rgb`, opaque.
fn fill(surface: &mut Surface, r: Rect, rgb: [f32; 3]) {
    let mut px = vec![1.0; surface.channels()];
    px[..3].copy_from_slice(&rgb);
    surface.fill_rect(r, &px);
}

fn quadrants(surface: &mut Surface) {
    for (rgb, (x, y)) in QUADRANTS {
        fill(surface, Rect::from_xywh(x, y, 100, 75), rgb);
    }
}

/// The measured turned crop.
fn turned_crop(s: &mut Session) {
    s.execute("image.crop", json!({"x": 50, "y": 50, "width": 300, "height": 200, "angle": 10})).unwrap();
}

/// The lowest and highest colour channel value of the opaque pixels of `surface`.
fn colour_range(surface: &Surface, size: Size) -> (f32, f32) {
    let n = surface.channels();
    let alpha = surface.format().alpha;
    let px = surface.read_region(Rect::from_size(size));
    px.chunks_exact(n)
        .filter(|p| !alpha || p[n - 1] >= 1.0)
        .flat_map(|p| p[..n - usize::from(alpha)].iter().copied())
        .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

#[test]
fn turned_crop_of_32bit_quadrants_stays_within_0_and_1() {
    let mut s = session(|doc| quadrants(doc.background_mut().unwrap().surface_mut().unwrap()));
    turned_crop(&mut s);
    let doc = &s.active().unwrap().doc;
    let (lo, hi) = colour_range(doc.background().unwrap().surface().unwrap(), doc.size);
    assert!(lo >= 0.0 && hi <= 1.0, "colour values {lo}..{hi}");
}

#[test]
fn turned_crop_of_a_32bit_pixel_layer_stays_within_0_and_1() {
    let mut s = session(|doc| {
        let mut layer = Layer::raster("quadrants", PixelFormat::new(ColorMode::Rgb, SampleType::F32, true));
        quadrants(layer.surface_mut().unwrap());
        doc.layers.push(layer);
    });
    turned_crop(&mut s);
    let doc = &s.active().unwrap().doc;
    let layer = doc.layers.iter().find(|l| l.name == "quadrants").unwrap();
    let (lo, hi) = colour_range(layer.surface().unwrap(), doc.size);
    assert!(lo >= 0.0 && hi <= 1.0, "colour values {lo}..{hi}");
}

#[test]
fn turned_32bit_edge_between_two_greys_stays_between_them() {
    // Neither grey is 0 or 1, so clipping to 0..1 alone would still let the edge ring.
    let mut s = session(|doc| {
        let size = doc.size;
        let bg = doc.background_mut().unwrap().surface_mut().unwrap();
        fill(bg, Rect::from_size(size), [0.2; 3]);
        fill(bg, Rect::from_xywh(200, 0, 200, 300), [0.6; 3]);
    });
    turned_crop(&mut s);
    let doc = &s.active().unwrap().doc;
    let (lo, hi) = colour_range(doc.background().unwrap().surface().unwrap(), doc.size);
    assert!(lo >= 0.2 && hi <= 0.6, "colour values {lo}..{hi}");
}

#[test]
fn turned_32bit_crop_keeps_hdr_values_away_from_edges() {
    let mut s = session(|doc| {
        let bg = doc.background_mut().unwrap().surface_mut().unwrap();
        quadrants(bg);
        fill(bg, Rect::from_xywh(150, 110, 100, 80), [4.0, 2.5, 0.0]);
    });
    turned_crop(&mut s);
    let doc = &s.active().unwrap().doc;
    let surface = doc.background().unwrap().surface().unwrap();
    let (lo, hi) = colour_range(surface, doc.size);
    assert!(lo >= 0.0 && hi <= 4.0, "colour values {lo}..{hi}");
    let n = surface.channels();
    let px = surface.read_region(Rect::from_size(doc.size));
    let kept = px.chunks_exact(n).filter(|p| (p[0] - 4.0).abs() < 1e-4 && (p[1] - 2.5).abs() < 1e-4).count();
    // The block's inside, a few pixels in from its edges, keeps its values.
    assert!(kept > 80 * 60, "{kept} pixels kept the HDR value");
}
