//! Read every mip, rather than only level zero: a clean 100% view does not prove that
//! reduced previews are valid. Keep all cases on one device (some drivers dislike concurrent
//! test devices), and use synthetic pixels instead of event photographs.

use super::*;
use photocraft_compose::Buffer;
use photocraft_doc::SampleType;
use photocraft_geom::Rect;

fn read_mips(gpu: &GpuCanvas, key: u64) -> Vec<Vec<[f32; 4]>> {
    let renderer = gpu.rs.renderer.read();
    let doc = &renderer.callback_resources.get::<Resources>().unwrap().docs[&key];
    assert_eq!(doc.tiles.len(), 1);
    let tile = &doc.tiles[0];
    let (device, queue) = (&gpu.rs.device, &gpu.rs.queue);
    let bpp = texel_bytes(doc.format) as usize;
    // Each level starts after a whole number of padded rows, so each copy offset has
    // room for its own texels and meets the copy alignment for both canvas formats.
    let mut size = 0;
    let levels: Vec<_> = (0..tile.levels.len())
        .map(|level| {
            let (w, h) = ((doc.size[0] >> level).max(1), (doc.size[1] >> level).max(1));
            let row = (w as usize * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
            let offset = size;
            size += row * h as usize;
            (w, h, row, offset)
        })
        .collect();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mip_test_readback"),
        size: size as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for (level, &(w, h, row, offset)) in levels.iter().enumerate() {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tile.texture, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: offset as u64, bytes_per_row: Some(row as u32), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }
    let submission = queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map mip readback"));
    assert!(gpu.health.wait_idle(device, Some(submission)));
    let data = slice.get_mapped_range().expect("read mip snapshot");
    levels
        .into_iter()
        .map(|(w, h, row, offset)| {
            data[offset..offset + row * h as usize]
                .chunks_exact(row)
                .flat_map(|line| line[..w as usize * bpp].chunks_exact(bpp))
                .map(|texel| texel_to_f32(doc.format, texel))
                .collect()
        })
        .collect()
}

#[test]
fn canvas_mips_preserve_opaque_pixels_and_partial_updates() {
    let _gpu = photocraft_testkit::gpu_lock();
    let rs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| egui_kittest::wgpu::create_render_state(wgpu_setup(), Default::default())));
    let Ok(rs) = rs else {
        eprintln!("skipping mip readback: no GPU adapter");
        return;
    };
    eprintln!("mip readback adapter: {:?}", rs.adapter.get_info());
    let gpu = GpuCanvas::new(&rs);
    // Both mip paths: straight into the level, and the DX12 scratch-texture workaround.
    for separate in [false, true] {
        gpu.rs.renderer.write().callback_resources.get_mut::<Resources>().unwrap().separate_mip_targets = separate;
        check_mips(&gpu);
        odd_sides_average_every_texel(&gpu);
    }
    // On the same device (see the top of the file).
    canvas_textures_the_gpu_refuses_leave_it_working(&gpu);
    background_compositor_switch_preserves_pixels(&gpu);
    refused_viewport_page_work_is_caught(&gpu);
}

/// #5332 review: viewport page uploads run their texture, buffer and bind group creation and
/// their write inside the same error scopes as a texture set, so an error the GPU raises there
/// (out of memory, in use) is returned instead of disabling the GPU for the session. A texture
/// wider than the device allows is refused the same way, synchronously, on any adapter.
fn refused_viewport_page_work_is_caught(gpu: &GpuCanvas) {
    let device = &gpu.rs.device;
    let max = device.limits().max_texture_dimension_2d;
    let (texture, error) = super::doc_textures::catch_gpu_errors(device, || {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("too_wide_page"),
            size: wgpu::Extent3d { width: max + 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    drop(texture);
    assert!(error.is_some(), "the refusal is caught");
    assert!(gpu.health.is_ok(), "{:?}", gpu.fault());
    // A page the GPU accepts is stored as before.
    let buf = Buffer::filled(Rect::from_xywh(0, 0, 64, 64), [0.5, 0.5, 0.5, 1.0]);
    let core = Rect::new(1, 1, 63, 63);
    assert!(gpu.upload_page(PageUpload { key: 9, page: 1, size: [64, 64], depth: SampleType::U8, factor: 1, core, buf: &buf }));
    assert_eq!(gpu.pages(9).0, vec![1]);
    assert!(gpu.health.is_ok(), "{:?}", gpu.fault());
}

/// #4017: a 3 GP canvas's 16 GB of textures failed with Out of Memory, and the uncaptured error
/// disabled the GPU for the session. A refused set is now caught: nothing is kept, the budget
/// drops below it (that canvas goes to the CPU canvas) and the device stays usable. A texture
/// wider than the device allows is refused the same way, synchronously, on any adapter.
fn canvas_textures_the_gpu_refuses_leave_it_working(gpu: &GpuCanvas) {
    let max = gpu.rs.device.limits().max_texture_dimension_2d;
    let (size, tile) = ([max + 1, 1], max + 1);
    let bytes = canvas_texture_bytes(size, tile, texel_bytes(FORMAT));
    {
        let mut renderer = gpu.rs.renderer.write();
        let res = renderer.callback_resources.get_mut::<Resources>().unwrap();
        res.canvas_budget.store(u64::MAX, Ordering::Relaxed);
        assert!(DocTextures::new(&gpu.rs.device, res, size, tile, FORMAT).is_none());
        let budget = res.canvas_budget.load(Ordering::Relaxed);
        assert!(budget < bytes, "{budget} >= {bytes}");
    }
    assert!(gpu.health.is_ok(), "{:?}", gpu.fault());
    // Smaller canvases still get GPU textures.
    gpu.upload_buffer_full(3, &Buffer::filled(Rect::from_xywh(0, 0, 64, 64), [0.5, 0.5, 0.5, 1.0]), SampleType::U8);
    assert!(gpu.rs.renderer.read().callback_resources.get::<Resources>().unwrap().docs.contains_key(&3));
    assert!(gpu.health.is_ok(), "{:?}", gpu.fault());
}

fn check_mips(gpu: &GpuCanvas) {
    use SampleType::{F32, U8, U16};
    // 519 is odd and still gives two damage-redrawn levels above WHOLE_MIP_SIDE
    // (259 and 129), followed by whole levels. Both stored formats use this path
    // on each backend, and the thin horizontal and vertical cases reach 1 × 1.
    // U16 and F32 use the same float texture and mip pipeline for these values.
    let depths_and_sizes: &[(SampleType, u32, u32)] = if photocraft_testkit::full_sweep() {
        &[(U8, 767, 431), (U8, 513, 1), (U8, 1, 513), (U16, 767, 431), (U16, 513, 1), (U16, 1, 513), (F32, 767, 431), (F32, 513, 1), (F32, 1, 513)]
    } else {
        &[(U8, 519, 267), (U16, 519, 267), (F32, 1, 513), (U8, 513, 1)]
    };
    for &(depth, w, h) in depths_and_sizes {
        let mut full = Buffer::filled(Rect::from_xywh(0, 0, w, h), [0.25, 0.5, 0.75, 1.0]);
        // Reusing the key also covers replacing textures after a size or depth change.
        gpu.upload_buffer_full(1, &full, depth);
        for (level, pixels) in read_mips(gpu, 1).iter().enumerate() {
            for pixel in pixels {
                assert!((pixel[3] - 1.0).abs() < 0.001, "{depth:?} {w}x{h} mip {level}: {pixel:?}");
                for (actual, expected) in pixel.iter().zip([0.25, 0.5, 0.75, 1.0]) {
                    assert!((actual - expected).abs() < 0.005, "{depth:?} {w}x{h} mip {level}: {pixel:?}");
                }
            }
        }
        let patch = Rect::from_xywh((w / 2) as i32, (h / 2) as i32, (w / 3).max(1), (h / 3).max(1));
        let changed = Buffer::filled(patch, [1.0, 0.0, 0.0, 1.0]);
        assert!(gpu.upload_buffer_rect(1, &changed));
        for y in patch.y0..patch.y1 {
            for x in patch.x0..patch.x1 {
                full.px[y as usize * w as usize + x as usize] = [1.0, 0.0, 0.0, 1.0];
            }
        }
        gpu.upload_buffer_full(2, &full, depth);
        let partial = read_mips(gpu, 1);
        let rebuilt = read_mips(gpu, 2);
        for (level, (actual, expected)) in partial.iter().zip(&rebuilt).enumerate() {
            for (a, b) in actual.iter().zip(expected) {
                assert!((a[3] - 1.0).abs() < 0.001, "partial {depth:?} mip {level}: {a:?}");
                for (a, b) in a.iter().zip(b) {
                    assert!((a - b).abs() < 0.005, "partial/full mismatch {depth:?} {w}x{h} mip {level}: {a} != {b}");
                }
            }
        }
    }
}

/// #17425: a level after an odd side averages the texels it covers. One bilinear tap at the texel centre drifted
/// onto a single source texel across the middle of such a level, so 1 px stripes came out as solid 0 or 1 there
/// (a zoomed-out view aliased). Red stripes across x, green across y; both sides odd down the chain (767, 383, 191,
/// 95 and 431, 215, 107, 53). An area average of the stripes stays between 1/3 (three texels, two dark) and 2/3.
fn odd_sides_average_every_texel(gpu: &GpuCanvas) {
    let (w, h) = (767u32, 431u32);
    let mut stripes = Buffer::filled(Rect::from_xywh(0, 0, w, h), [0.0, 0.0, 0.5, 1.0]);
    for (i, px) in stripes.px.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        px[0] = (x % 2) as f32;
        px[1] = (y % 2) as f32;
    }
    for depth in [SampleType::U8, SampleType::F32] {
        gpu.upload_buffer_full(1, &stripes, depth);
        for (level, pixels) in read_mips(gpu, 1).iter().enumerate().skip(1) {
            let lw = (w >> level).max(1) as usize;
            for (i, p) in pixels.iter().enumerate() {
                assert!(
                    (0.3..=0.7).contains(&p[0]) && (0.3..=0.7).contains(&p[1]),
                    "{depth:?} mip {level} at ({}, {}) is not the stripes' average: {p:?}",
                    i % lw,
                    i / lw
                );
            }
        }
    }
}

/// #6418: on AMD's Vulkan driver, a pass that drew only part of a small mip level corrupted texels
/// outside its scissor, at the level's top-left (RX 6900 XT, driver 26.8.1). Whether a texture is
/// hit depends on where the driver placed it, so this paints dabs on canvases of several sizes at
/// both depths and compares every level with a full rebuild of the same pixels.
#[test]
fn partial_updates_match_a_full_rebuild_at_every_mip_level() {
    let _gpu = photocraft_testkit::gpu_lock();
    let rs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| egui_kittest::wgpu::create_render_state(wgpu_setup(), Default::default())));
    let Ok(rs) = rs else {
        eprintln!("skipping mip rebuild comparison: no GPU adapter");
        return;
    };
    let gpu = GpuCanvas::new(&rs);
    let adapter = rs.adapter.get_info();
    // Keep the allocation/layout sweep on physical Vulkan devices, where the
    // scissor regression was observed, and in the full sweep. Software adapters
    // still exercise both texture formats, whole and partial redraws, and both dabs.
    let sizes: &[(SampleType, u32, u32)] =
        if photocraft_testkit::full_sweep() || (adapter.backend == wgpu::Backend::Vulkan && adapter.device_type != wgpu::DeviceType::Cpu) {
            &[(SampleType::U8, 255, 255), (SampleType::U8, 1024, 768), (SampleType::F32, 512, 512), (SampleType::F32, 1791, 1083)]
        } else {
            &[(SampleType::U8, 255, 255), (SampleType::F32, 519, 267)]
        };
    for &(depth, w, h) in sizes {
        let mut full = Buffer::filled(Rect::from_xywh(0, 0, w, h), [0.0; 4]);
        for (i, px) in full.px.iter_mut().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            *px = [x as f32 / w as f32, y as f32 / h as f32, ((x + y) % 7) as f32 / 7.0, 1.0];
        }
        gpu.upload_buffer_full(1, &full, depth);
        let dabs = [Rect::from_xywh((w / 2) as i32, (h / 2) as i32, w / 3, h / 3), Rect::from_xywh(w as i32 - 1, h as i32 - 1, 1, 1)];
        for (dab, color) in dabs.into_iter().zip([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]) {
            assert!(gpu.upload_buffer_rect(1, &Buffer::filled(dab, color)));
            for y in dab.y0..dab.y1 {
                for x in dab.x0..dab.x1 {
                    full.px[y as usize * w as usize + x as usize] = color;
                }
            }
            gpu.upload_buffer_full(2, &full, depth);
            for (level, (partial, rebuilt)) in read_mips(&gpu, 1).iter().zip(&read_mips(&gpu, 2)).enumerate() {
                let lw = (w >> level).max(1) as usize;
                for (i, (a, b)) in partial.iter().zip(rebuilt).enumerate() {
                    assert!(
                        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.005),
                        "{depth:?} {w}x{h} dab {dab:?} mip {level} at ({}, {}): {a:?} != {b:?}",
                        i % lw,
                        i / lw
                    );
                }
            }
        }
    }
}

/// #9561: on an Intel Arc 140V (DX12, driver 32.0.101.9150) a texture copy into a mip level that
/// follows an odd-width level landed 16 texels to the left, so zoomed out, a 6466 px wide canvas
/// was drawn shifted with a transparent strip at its right edge. A flat colour can't show a
/// shift; this fills the canvas with a sawtooth across x and compares every level's middle row
/// with the same area averages (#17425) computed on the CPU, on both mip paths and at every depth.
#[test]
fn mip_levels_after_an_odd_width_stay_in_place() {
    let _gpu = photocraft_testkit::gpu_lock();
    let rs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| egui_kittest::wgpu::create_render_state(wgpu_setup(), Default::default())));
    let Ok(rs) = rs else {
        eprintln!("skipping mip placement check: no GPU adapter");
        return;
    };
    let gpu = GpuCanvas::new(&rs);
    let (w, h) = (6466u32, 64u32);
    if gpu.tile < w {
        // `read_mips` reads one tile; a smaller tile (`PHOTOCRAFT_GPU_TILE`) splits this canvas.
        eprintln!("skipping mip placement check: a {}-px tile splits the {w}-px canvas", gpu.tile);
        return;
    }
    let tooth = |x: u32| (x % 256) as f64 / 255.0;
    let mut full = Buffer::filled(Rect::from_xywh(0, 0, w, h), [0.0; 4]);
    for (i, px) in full.px.iter_mut().enumerate() {
        *px = [tooth(i as u32 % w) as f32, 0.0, 0.0, 1.0];
    }
    for (separate, depth) in [false, true].into_iter().flat_map(|s| [SampleType::U8, SampleType::U16, SampleType::F32].map(|d| (s, d))) {
        gpu.rs.renderer.write().callback_resources.get_mut::<Resources>().unwrap().separate_mip_targets = separate;
        gpu.upload_buffer_full(1, &full, depth);
        let mips = read_mips(&gpu, 1);
        // The red channel of one row through the chain, as the mip shader averages it: each
        // texel is the area average of the span [x·sw/lw, (x+1)·sw/lw) of the level above.
        let mut row: Vec<f64> = (0..w).map(tooth).collect();
        for (level, pixels) in mips.iter().enumerate().take(6).skip(1) {
            let (sw, lw, lh) = (row.len(), (w >> level).max(1) as usize, (h >> level).max(1) as usize);
            row = (0..lw)
                .map(|x| {
                    let (a, b) = (x as f64 * sw as f64 / lw as f64, (x + 1) as f64 * sw as f64 / lw as f64);
                    let span = a.floor() as usize..(b.ceil() as usize).min(sw);
                    let sum: f64 = span.map(|k| row[k] * ((b.min(k as f64 + 1.0) - a.max(k as f64)).max(0.0))).sum();
                    sum / (b - a)
                })
                .collect();
            let mid = &pixels[(lh / 2) * lw..(lh / 2 + 1) * lw];
            for (x, (pixel, expected)) in mid.iter().zip(&row).enumerate() {
                assert!(
                    (pixel[3] - 1.0).abs() < 0.001 && (f64::from(pixel[0]) - expected).abs() < 0.02,
                    "separate {separate}, {depth:?}: mip {level} ({lw} wide) at x {x}: {pixel:?}, expected red {expected:.3}"
                );
            }
        }
    }
}

/// A CPU-created texture stays valid when a newly built compositor updates only a damage rect.
fn background_compositor_switch_preserves_pixels(gpu: &GpuCanvas) {
    use photocraft_doc::{ColorMode, Document, Layer, LayerContent};
    let mut doc = Document::new("background build", photocraft_geom::Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
    let mut layer = Layer::raster("pixels", doc.pixel_format());
    if let LayerContent::Raster(surface) = &mut layer.content {
        surface.fill_rect(Rect::new(0, 0, 64, 64), &[0.2, 0.4, 0.6, 1.0]);
    }
    doc.layers.push(layer);
    let key = doc.id.0;
    *gpu.compositor_build.lock().unwrap() = compositor_build::BuildState::Building;
    let first = gpu.refresh(key, &doc, None, None);
    assert_eq!(first.kind, "full");
    assert_eq!(first.fallback, Some(CpuReason::CompositorBuilding));
    assert!(gpu.compositor_failed().is_none());
    let built = photocraft_gpu::Compositor::try_new_with_format(&gpu.rs.device, photocraft_gpu::Compositor::preferred_acc_format(&gpu.rs.adapter));
    let Ok(comp) = built else { return };
    *gpu.compositor_build.lock().unwrap() = compositor_build::BuildState::Ready(Box::new(comp));
    let damage = Rect::new(8, 8, 16, 16);
    if let LayerContent::Raster(surface) = &mut doc.layers[0].content {
        surface.fill_rect(damage, &[0.8, 0.2, 0.1, 1.0]);
    }
    let second = gpu.refresh(key, &doc, Some(damage), None);
    assert_eq!(second.kind, "gpu-rect", "{:?}", second.fallback);
    let (_, _, actual) = gpu.read_texels(key).expect("read updated canvas");
    let expected = photocraft_compose::render(&doc, doc.bounds());
    assert_eq!(actual.len(), expected.px.len());
    for (got, want) in actual.iter().zip(expected.px.iter()) {
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 0.02, "{got:?} != {want:?}");
        }
    }
}
