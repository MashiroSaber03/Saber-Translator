//! Zoomed in, the settings whose stages read the whole frame (Dehaze, Shadows and Highlights, Clarity, Texture,
//! Whites and Blacks, the vignette and grain) also develop only the part on screen, with the whole develop's pixels
//! there (#21857).

use super::*;
use photocraft_color::PixelFormat;

/// A 320 × 200 frame off the document origin with a gradient, a bright corner and a one-pixel grid, so every stage
/// changes it and differs from part to part.
fn frame() -> (Surface, PixelRect) {
    let area = PixelRect::new(-20, 10, 300, 210);
    let (w, h) = (area.width() as usize, area.height() as usize);
    let mut source = Surface::new(PixelFormat::RGBA16);
    let mut values = vec![0.0; w * h * 4];
    for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let base = 0.15 + 0.6 * x as f32 / w as f32;
        let v = if x % 9 == 0 || y % 7 == 0 {
            base * 0.4
        } else if x > 250 && y < 40 {
            0.97
        } else {
            base
        };
        p.copy_from_slice(&[v, v * 0.9 + 0.05 * y as f32 / h as f32, v * 0.7, 1.0]);
    }
    source.write_region(area, &values);
    (source, area)
}

fn inputs() -> DevelopInputs {
    DevelopInputs { pixel_scale: 1.0, seed: 7, ..Default::default() }
}

fn settings(f: impl FnOnce(&mut CameraRaw)) -> CameraRaw {
    let mut s = CameraRaw::default();
    s.exposure = 0.2;
    f(&mut s);
    s
}

/// Refreshes `preview` until the part on screen is refined.
fn wait_ready(preview: &mut DetailPreview) {
    for _ in 0..12_000 {
        preview.refresh();
        if preview.ready {
            return;
        }
        assert!(preview.error.is_none(), "{:?}", preview.error);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the part on screen was never refined");
}

/// The largest difference between `rect` of the refined parts and of `whole`.
fn largest_difference(preview: &DetailPreview, whole: &Surface, rect: PixelRect) -> f32 {
    let tile = preview.shown_tiles().iter().find(|t| t.rect.contains_rect(&rect)).expect("one refined part holds the rect");
    let n = (rect.width() * rect.height()) as usize;
    let (mut a, mut b) = (vec![[0.0f32; 4]; n], vec![[0.0f32; 4]; n]);
    tile.surface.read_rgba_into(rect, &mut a);
    whole.read_rgba_into(rect, &mut b);
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn each_frame_wide_stage_refines_only_the_part_on_screen_as_the_whole_develop_does() {
    let cases: [(&str, CameraRaw); 11] = [
        ("Dehaze", settings(|s| s.dehaze = 45.0)),
        ("negative Dehaze", settings(|s| s.dehaze = -35.0)),
        ("Shadows", settings(|s| s.shadows = 70.0)),
        ("Highlights", settings(|s| s.highlights = -70.0)),
        ("Clarity", settings(|s| s.clarity = 60.0)),
        ("Texture", settings(|s| s.texture = 60.0)),
        ("Whites", settings(|s| s.whites = 50.0)),
        ("Blacks", settings(|s| s.blacks = -50.0)),
        ("vignette", settings(|s| s.vignette_amount = -50.0)),
        ("grain", settings(|s| (s.grain_amount, s.grain_size) = (60.0, 40.0))),
        ("all together", settings(|s| (s.dehaze, s.shadows, s.clarity, s.texture, s.whites, s.blacks) = (20.0, 30.0, 40.0, 30.0, 25.0, -20.0))),
    ];
    let (source, area) = frame();
    let visible = PixelRect::new(90, 70, 190, 150);
    let ctx = Context::default();
    for (order, (name, params)) in cases.into_iter().enumerate() {
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        preview.want(&ctx, order as u64 + 1, &params, &inputs(), visible);
        let developing = preview.developing().unwrap_or_else(|| panic!("{name}: a refinement started"));
        assert!(developing.contains_rect(&visible), "{name}: the refinement covers the part on screen: {developing:?}");
        assert!(
            u64::from(developing.width()) * u64::from(developing.height()) * 4 < u64::from(area.width()) * u64::from(area.height()),
            "{name}: and not the whole area: {developing:?} of {area:?}"
        );
        wait_ready(&mut preview);
        assert!(preview.refined().iter().all(|r| *r != area), "{name}: the part landed, not a develop of the whole area: {:?}", preview.refined());
        let whole = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
        assert!(largest_difference(&preview, &whole, visible) < 1e-4, "{name}: the refined part differs from the whole develop");
        let changed = (visible.x0..visible.x1).any(|x| whole.rgba(x, 100) != source.rgba(x, 100));
        assert!(changed, "{name}: the setting changes the part, so the comparison means something");
    }
}

/// A pan with the same frame-wide settings measures the frame once: the next part uses the measurements kept, and
/// only what came into view is developed.
#[test]
fn a_pan_reuses_the_frames_measurements() {
    let (source, area) = frame();
    let params = settings(|s| (s.dehaze, s.whites) = (40.0, 30.0));
    let ctx = Context::default();
    let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
    preview.want(&ctx, 1, &params, &inputs(), PixelRect::new(0, 50, 100, 150));
    wait_ready(&mut preview);
    let measured = preview.prepared.lock().unwrap().as_ref().map(|(_, frame)| frame.clone()).expect("the frame was measured");
    let panned = PixelRect::new(60, 50, 160, 150);
    preview.want(&ctx, 1, &params, &inputs(), panned);
    let strip = preview.developing().expect("what came into view is refined");
    assert!(!strip.contains_rect(&PixelRect::new(0, 50, 100, 150)), "what was refined is not developed again: {strip:?}");
    wait_ready(&mut preview);
    let kept = preview.prepared.lock().unwrap().as_ref().map(|(_, frame)| frame.clone()).expect("the measurements stay");
    assert!(Arc::ptr_eq(&measured, &kept), "the pan measured the frame again");
    let whole = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
    assert!(largest_difference(&preview, &whole, PixelRect::new(100, 50, 160, 150)) < 1e-4, "the strip differs from the whole develop");
    // New settings measure the frame again.
    preview.want(&ctx, 2, &settings(|s| s.dehaze = -20.0), &inputs(), panned);
    wait_ready(&mut preview);
    let new = preview.prepared.lock().unwrap().as_ref().map(|(_, frame)| frame.clone()).expect("the new settings are measured");
    assert!(!Arc::ptr_eq(&measured, &new));
}

/// The 64-megapixel guard counts what the develop reads, the part and its filters' reach: a part within the limit
/// whose Clarity reach takes the read past it keeps the proxy; without Clarity the same part reads only itself.
#[test]
fn the_size_guard_counts_the_filters_reach() {
    let area = PixelRect::new(0, 0, 40_000, 20_000);
    let part = PixelRect::new(16_000, 6_000, 23_900, 14_000);
    let pixels = |r: PixelRect| u64::from(r.width()) * u64::from(r.height());
    assert!(pixels(part) <= MAX_DEVELOP_PIXELS, "the part alone is within the limit");
    let clarity = settings(|s| s.clarity = 60.0);
    let read = photocraft_engine::lens_cmds::camera_raw_region_read(area, part, &clarity, &inputs(), None).expect("the part develops on its own");
    assert!(pixels(read) > MAX_DEVELOP_PIXELS, "with its reach it is not: {read:?}");
    let mut preview = DetailPreview::new(Surface::new(PixelFormat::RGBA8), area, Coverage::None);
    preview.request(&Context::default(), 1, &clarity, &inputs(), part);
    assert!(!preview.pending() && preview.error.as_deref().is_some_and(|e| e.contains("64 megapixels")), "{:?}", preview.error);
    // Without Clarity the read is the part itself, within the limit (not started here: it would develop 63 MP).
    assert_eq!(develop_read(area, part, &settings(|_| {}), &inputs()), part);
}
