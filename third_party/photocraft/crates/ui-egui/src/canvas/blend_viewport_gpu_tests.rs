use super::*;
use photocraft_color::BlendMode;
use serde_json::json;

fn render_state() -> Option<eframe::egui_wgpu::RenderState> {
    match std::panic::catch_unwind(|| egui_kittest::wgpu::create_render_state(crate::gpu_canvas::wgpu_setup(), Default::default())) {
        Ok(rs) => Some(rs),
        Err(error) => {
            if std::env::var_os("PHOTOCRAFT_REQUIRE_GPU_TESTS").is_some() {
                std::panic::resume_unwind(error);
            }
            eprintln!("skipping blend viewport regression: no GPU adapter");
            None
        }
    }
}

#[test]
fn blend_hover_refresh_is_limited_to_visible_canvas() {
    check_blend_viewport(false, false);
}

#[test]
fn blend_hover_cpu_fallback_refresh_tracks_visible_canvas() {
    check_blend_viewport(true, false);
}

#[test]
fn blend_hover_multiple_layers_tracks_visible_canvas() {
    check_blend_viewport(false, true);
}

#[test]
fn blend_hover_pattern_tiles_and_multiple_views_reuse_current_pixels() {
    let _guard = photocraft_testkit::gpu_lock();
    let Some(rs) = render_state() else { return };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.set_wgpu(rs);
    // One view crosses the right edge; the other sits apart from it. The
    // intervening pixels still have to be refreshed when Pattern Preview opens.
    app.run("file.new", json!({"width":256,"height":192,"background":"#336699"})).unwrap();
    let layer = app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    app.run("edit.fill", json!({"color":"#cc8844"})).unwrap();
    let ctx = app.ctx().clone();
    let a = DRect::new(181, 50, 331, 125);
    let b = DRect::new(0, 50, 75, 125);
    assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
    app.ui.view.pattern_preview = true;
    crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], Some(BlendMode::Multiply));
    assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
    let bounds = app.session.active().unwrap().doc.bounds();
    assert_visible_pixels(&mut app, &[bounds]);
    crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], None);
    assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
    assert_visible_pixels(&mut app, &[bounds]);

    app.ui.view.pattern_preview = false;
    for mode in [BlendMode::Multiply, BlendMode::Screen] {
        crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], Some(mode));
        assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
        assert!(ensure_gpu(&mut app, &ctx, 0, b, None, 1.0));
        for visible in [a, b, a, b] {
            app.perf.last_refresh_px = 0;
            assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
            assert_eq!(app.perf.last_refresh_px, 0, "unchanged views must retain coverage together");
            assert_visible_pixels(&mut app, &[visible.intersect(&bounds)]);
        }
    }
    // Enabling periodic display during an existing hover must catch up the unseen gap too.
    app.ui.view.pattern_preview = true;
    assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
    assert_visible_pixels(&mut app, &[bounds]);
    crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], None);
    assert!(ensure_gpu(&mut app, &ctx, 0, a, None, 1.0));
    assert_visible_pixels(&mut app, &[bounds]);
}

#[test]
fn blend_hover_during_background_redraw_restores_committed_pixels() {
    let _guard = photocraft_testkit::gpu_lock();
    let Some(rs) = render_state() else { return };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.set_wgpu(rs);
    app.background_jobs = true;
    app.run("file.new", json!({"width":2600,"height":1700,"background":"#336699"})).unwrap();
    let layer = app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    app.run("edit.fill", json!({"color":"#cc8844"})).unwrap();
    app.run("layer.layerStyle.stroke", json!({"size": 2, "color": "#ff0000", "position": "inside"})).unwrap();
    app.run("layer.layerStyle.bevelEmboss", json!({"style": "stroke", "size": 6, "depth": 200})).unwrap();
    let ctx = app.ctx().clone();
    let visible = DRect::new(256, 256, 512, 512);
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert!(!app.redraws.is_empty(), "fixture must start a deferred full redraw");
    crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], Some(BlendMode::Multiply));
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    let panned = DRect::new(2048, 1024, 2304, 1280);
    assert!(ensure_gpu(&mut app, &ctx, 0, panned, None, 1.0));
    settle_redraw(&mut app);
    assert_visible_pixels(&mut app, &[panned]);
    crate::blend_preview::hover(&mut app, &[photocraft_doc::LayerId(layer)], None);
    assert!(ensure_gpu(&mut app, &ctx, 0, panned, None, 1.0));
    settle_redraw(&mut app);
    let bounds = app.session.active().unwrap().doc.bounds();
    assert_visible_pixels(&mut app, &[bounds]);
}

fn settle_redraw(app: &mut PhotocraftApp) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let gpu = app.gpu.clone().unwrap();
    let id = app.session.active().unwrap().doc.id;
    while !app.redraws.is_empty() {
        crate::background_redraw::poll(app, &gpu, id);
        assert!(std::time::Instant::now() < deadline, "background redraw did not finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn assert_visible_pixels(app: &mut PhotocraftApp, regions: &[DRect]) {
    let (doc, _) = display_doc(app, 0);
    let gpu = app.gpu.clone().unwrap();
    let (display, _) = canvas_display(app, &doc, None);
    let format = eframe::wgpu::TextureFormat::Rgba8Unorm;
    // Prepare the CPU reference while the GPU can still be drawing. Each requested
    // region is compared to the same captured canvas texture.
    let references: Vec<_> = regions
        .iter()
        .map(|&region| {
            assert!(doc.bounds().contains_rect(&region));
            let reference = photocraft_compose::render(&doc, region);
            (region, gpu_canvas::display_texels(format, display.as_deref(), &reference))
        })
        .collect();
    let (actual_format, size, shown) = gpu.read_texels(doc.id.0).expect("read visible canvas");
    assert_eq!(actual_format, format);
    assert_eq!(size, [doc.size.width, doc.size.height]);
    for (region, expected) in references {
        let expected = expected.as_chunks::<4>().0;
        for y in region.y0..region.y1 {
            for x in region.x0..region.x1 {
                let actual = shown[y as usize * size[0] as usize + x as usize];
                let index = ((y - region.y0) as usize) * region.width() as usize + (x - region.x0) as usize;
                for (channel, (actual, expected)) in actual.into_iter().zip(expected[index]).enumerate() {
                    assert!((actual - f32::from(expected) / 255.0).abs() <= 2.0 / 255.0, "preview differs at ({x},{y}) channel {channel}");
                }
            }
        }
    }
}

fn check_blend_viewport(cpu_fallback: bool, multiple_layers: bool) {
    let _guard = photocraft_testkit::gpu_lock();
    let Some(rs) = render_state() else { return };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.set_wgpu(rs);
    // View clipping and catch-up use rectangles at any size. The visible,
    // expanded and disjoint views below still require different refreshes.
    app.run("file.new", json!({"width":256,"height":192,"background":"#336699"})).unwrap();
    let layer = app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    app.run("edit.fill", json!({"color":"#cc8844"})).unwrap();
    if cpu_fallback {
        app.run("layer.layerStyle.stroke", json!({"size": 2, "color": "#ff0000", "position": "inside"})).unwrap();
        app.run("layer.layerStyle.bevelEmboss", json!({"style": "stroke", "size": 6, "depth": 200})).unwrap();
    }
    let mut layers = vec![photocraft_doc::LayerId(layer)];
    if multiple_layers {
        let other = app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
        app.run("edit.fill", json!({"color": "#4488cc"})).unwrap();
        app.run("layer.setProps", json!({"layer": other, "opacity": 0.5})).unwrap();
        layers.push(photocraft_doc::LayerId(other));
    }
    let ctx = app.ctx().clone();
    let visible = DRect::new(64, 64, 128, 128);
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert!(app.redraws.is_empty(), "small fixture must finish synchronously");
    if cpu_fallback {
        assert!(!app.perf.last_refresh.starts_with("gpu"), "fixture must exercise CPU composition fallback");
    }
    let id = app.session.active().unwrap().doc.id;
    let gpu = app.gpu.clone().unwrap();
    let original = gpu.read_texels(id.0).unwrap();
    crate::blend_preview::hover(&mut app, &layers, Some(BlendMode::Multiply));
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    println!("BLEND_VIEWPORT kind={} pixels={} expected={} adapter={:?}", app.perf.last_refresh, app.perf.last_refresh_px, 64 * 64, app.perf.gpu_info);
    assert_eq!(app.perf.last_refresh_px, 64 * 64, "hover must not recomposite offscreen pixels of a full-canvas layer");
    assert_visible_pixels(&mut app, &[visible]);
    app.perf.last_refresh_px = 0;
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert_eq!(app.perf.last_refresh_px, 0, "unchanged view and mode must reuse the texture");
    let zoomed_out = DRect::new(32, 32, 160, 160);
    assert!(ensure_gpu(&mut app, &ctx, 0, zoomed_out, None, 1.0));
    assert_eq!(app.perf.last_refresh_px, 128 * 128, "zooming out catches up the larger visible area");
    let panned = DRect::new(160, 64, 224, 128);
    assert!(ensure_gpu(&mut app, &ctx, 0, panned, None, 1.0));
    assert_eq!(app.perf.last_refresh_px, 64 * 64, "newly exposed pixels must catch up without a mode change");
    crate::blend_preview::hover(&mut app, &layers, Some(BlendMode::Screen));
    assert!(ensure_gpu(&mut app, &ctx, 0, panned, None, 1.0));
    assert_eq!(app.perf.last_refresh_px, 64 * 64);
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert_eq!(app.perf.last_refresh_px, 64 * 64, "returning view must show the current mode");
    assert_visible_pixels(&mut app, &[visible, panned]);
    crate::blend_preview::hover(&mut app, &layers, None);
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert_eq!(gpu.read_texels(id.0).unwrap(), original, "cancel must restore the whole texture, including previously previewed offscreen pixels");
    crate::blend_preview::hover(&mut app, &layers, Some(BlendMode::Multiply));
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    app.run("layer.setProps", json!({"layer":layer,"blend":"Multiply"})).unwrap();
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    let bounds = app.session.active().unwrap().doc.bounds();
    assert_visible_pixels(&mut app, &[bounds]);
    app.run("file.new", json!({"width":256,"height":192,"background":"white"})).unwrap();
    assert!(ensure_gpu(&mut app, &ctx, 1, visible, None, 1.0));
    app.session.set_active(0);
    app.sync_views();
    assert!(ensure_gpu(&mut app, &ctx, 0, visible, None, 1.0));
    assert_visible_pixels(&mut app, &[bounds]);
}
