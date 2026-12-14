//! Background full CPU redraws (#4024) on a device: the GPU tests skip when there is no adapter.

use super::*;
use photocraft_engine::color_cmds::ColorExt;
use serde_json::json;

struct Gpu {
    harness: egui_kittest::Harness<'static, Box<PhotocraftApp>>,
    observer: GpuCanvas,
}

/// The app on a real device with background jobs, or `None` without a GPU adapter.
fn gpu_app() -> Option<Gpu> {
    let observer = Arc::new(std::sync::Mutex::new(None));
    let observer_out = observer.clone();
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        egui_kittest::Harness::builder()
            .with_size(egui::vec2(1000.0, 700.0))
            .with_pixels_per_point(1.0)
            .with_max_steps(64)
            .wgpu_setup(crate::gpu_canvas::wgpu_setup())
            .build_eframe(move |cc| {
                PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
                let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
                if let Some(rs) = cc.wgpu_render_state.as_ref() {
                    *observer_out.lock().expect("observer") = Some(GpuCanvas::new(rs));
                    app.set_wgpu(rs.clone());
                }
                app.background_jobs = true;
                app
            })
    }));
    let Ok(harness) = built else {
        eprintln!("skipping: no GPU adapter");
        return None;
    };
    let observer = observer.lock().expect("observer").take()?;
    Some(Gpu { harness, observer })
}

/// A document the wgpu compositor leaves to the CPU: its top layer has a Stroke and a Stroke Emboss
/// effect, and also Blend If.
fn cpu_only_document(app: &mut PhotocraftApp, w: u32, h: u32) -> DocId {
    app.run("file.new", json!({"width": w, "height": h, "background": "#336699"})).expect("new");
    app.run("layer.new.layer", json!({})).expect("layer");
    app.run("edit.fill", json!({"color": "#cc8844"})).expect("fill");
    app.run("layer.layerStyle.stroke", json!({"size": 2, "color": "#ff0000", "position": "inside"})).expect("stroke");
    app.run("layer.layerStyle.bevelEmboss", json!({"style": "stroke", "size": 6, "depth": 200})).expect("stroke emboss");
    app.run("layer.layerStyle.blendingOptions", json!({"opacity": 60, "blendIf": {"channel": "gray", "underlying": [0, 10, 245, 255]}}))
        .expect("blending options");
    app.session.active().expect("document").doc.id
}

/// The thresholds a small-document test sets on its own canvas (#15370). `SMALL_DEFER_PX` sits
/// under the 786 k px of the document below, so a full refresh of it still reaches the deferred
/// branch, and `SMALL_BLOCK` cuts it into the same 4 × 3 = 12 blocks the 4096 × 3072 ones had at
/// [`BLOCK`]: still more than [`BATCH`], so the held worker really does have blocks left to draw
/// when an edit lands. 256 px is a whole render tile and a power of two, as [`BLOCK`] is, so the
/// blocks here have the shape production draws rather than sub-tile rects. And the 230 × 170 corner
/// edit damages one 256 px tile (65 k px), under `SMALL_DEFER_PX`, so it is still an edit drawn at
/// once. Production canvases keep [`DEFER_PX`] and [`BLOCK`] - see
/// [`redraw_thresholds_belong_to_one_canvas`] and the tests that keep their megabyte documents.
/// `pub(super)` because the block geometry these numbers assume is pinned in `tests`, where it
/// runs on every machine; the canvas parts of them only run here, when an adapter exists (#15430).
pub(super) const SMALL_DEFER_PX: u64 = 100_000;
pub(super) const SMALL_BLOCK: i32 = 256;

/// The document the tests below use: 1024 × 768 = 786 k px, a fifth of the 4.19 MP that the
/// production [`DEFER_PX`] forces, with [`SMALL_DEFER_PX`] and [`SMALL_BLOCK`] on their canvas.
pub(super) const SMALL_W: u32 = 1024;
pub(super) const SMALL_H: u32 = 768;

/// [`gpu_app`] with the deferred-redraw thresholds lowered on the app's own canvas, so its
/// documents can be a megabyte across instead of four (#15370).
fn small_gpu_app() -> Option<Gpu> {
    let g = gpu_app()?;
    let gpu = g.harness.state().gpu.clone().expect("the app's GPU canvas");
    gpu.set_defer_px(SMALL_DEFER_PX);
    gpu.set_redraw_block(SMALL_BLOCK);
    Some(g)
}

/// The thresholds belong to one canvas (#15370): a canvas nobody lowered still defers at
/// [`DEFER_PX`] and cuts at [`BLOCK`], so a test that lowers its own can't move the defer decision
/// of a test running beside it, and no production canvas is affected. The rest of what those
/// numbers assume - the production constants and the block grid they cut the documents into - is
/// pinned in `tests::the_small_test_documents_keep_the_production_block_geometry`, which needs no
/// adapter and so runs everywhere (#15430).
#[test]
fn redraw_thresholds_belong_to_one_canvas() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(g) = small_gpu_app() else { return };
    let app_gpu = g.harness.state().gpu.clone().expect("the app's GPU canvas");
    assert_eq!(app_gpu.defer_px(), SMALL_DEFER_PX, "the test asked for a lower threshold");
    assert_eq!(app_gpu.redraw_block(), SMALL_BLOCK, "and a smaller block");
    assert_eq!(g.observer.defer_px(), crate::gpu_canvas::DEFER_PX, "another canvas on the same device keeps the production threshold");
    assert_eq!(g.observer.redraw_block(), BLOCK, "and the production block side");
}

/// Frames until no redraw is running.
fn settle(g: &mut Gpu) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        g.harness.step();
        if g.harness.state().redraws.is_empty() {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "the redraw didn't finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Run the frame that starts `doc`'s redraw with its worker held before the first batch, and wait
/// until that very worker reaches the hold: the redraw runs, every block still to draw, until the
/// returned guard drops. Without it a test that needs the redraw still running at its next frame
/// races the worker: a fast machine draws the document first, and so does a slow frame (a
/// software adapter's uploads) that keeps taking blocks as they land until the last one.
fn start_held_redraw(g: &mut Gpu, doc: DocId) -> HoldRedraws {
    let held = hold_redraws();
    g.harness.step();
    let generation = g.harness.state().redraws.get(&doc).expect("the frame started a redraw").worker_generation;
    assert!(wait_for_held_redraw(g.harness.state(), doc, generation, std::time::Duration::from_secs(10)), "the redraw worker never reached the pre-batch hold");
    held
}

/// The canvas texture of `doc` against the synchronous CPU refresh of the current document.
fn assert_matches_synchronous(g: &mut Gpu, doc: DocId) {
    let app = g.harness.state_mut();
    let d = app.session.active().expect("document").doc.clone();
    let (display, _) = crate::canvas::canvas_display(app, &d, None);
    let reference = doc.0 ^ (1u64 << 60);
    g.observer.upload_composite(reference, &d, display.as_deref());
    let (_, size, shown) = g.observer.read_texels(doc.0).expect("canvas texture");
    let (_, _, want) = g.observer.read_texels(reference).expect("reference texture");
    assert_eq!(size, [d.size.width, d.size.height]);
    let differ = shown.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} texels differ from the synchronous refresh");
}

/// The one background-redraw test that keeps today's thresholds: 2600 × 1700 is just over
/// [`DEFER_PX`] (4.19 MP), so this is the production defer decision and the production [`BLOCK`]
/// grid (3 × 2 = 6 blocks, over [`BATCH`]) - a raised constant would stop the frame deferring here
/// (#15370). `kept_composites_go_when_a_small_edit_grows_the_document_past_the_cap` pins the other
/// side of the same default: 2 MP of new pixels does not defer.
#[test]
fn a_full_cpu_refresh_draws_in_the_background_with_the_synchronous_pixels() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), 2600, 1700);
    // Held, so the frame's later runs can't see the redraw already finished.
    let held = hold_redraws();
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "the frame started a redraw instead of compositing inline");
    drop(held);
    settle(&mut g);
    let app = g.harness.state();
    assert_eq!(app.perf.last_refresh, "background");
    assert!(app.perf.gpu_fallback.as_deref().is_some_and(|f| f.contains("Stroke Emboss")), "{:?}", app.perf.gpu_fallback);
    assert_matches_synchronous(&mut g, doc);
}

#[test]
fn an_edit_during_a_redraw_is_not_overwritten_by_blocks_drawn_before_it() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    // Hold the worker before its first batch and wait until this very worker acknowledges that
    // hold: when the fill lands, all 12 blocks of this 4×3 document are still to draw by it.
    // Without the hold a fast machine finishes them before the next frame, so the edit never
    // races the worker and this test only checked a completed redraw; without the per-worker
    // acknowledgement an edit could beat the worker to the hold, and its restarted replacement
    // would satisfy the checks.
    let held = hold_redraws();
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    g.harness.step();
    let generation = g.harness.state().redraws.get(&doc).expect("the frame started a redraw").worker_generation;
    assert!(
        wait_for_held_redraw(g.harness.state(), doc, generation, std::time::Duration::from_secs(10)),
        "the redraw worker never reached the pre-batch hold; an edit would race an unstarted redraw"
    );
    // A corner, drawn last (farthest from the view's centre), changes on a layer of its own while
    // the redraw runs: a small edit, drawn at once.
    g.harness.state_mut().run("layer.new.layer", json!({})).expect("layer");
    g.harness.step();
    g.harness.state_mut().run("select.rect", json!({"x": 780, "y": 580, "width": 230, "height": 170})).expect("select");
    g.harness.step();
    g.harness.state_mut().run("edit.fill", json!({"color": "#22ee22"})).expect("fill");
    g.harness.step();
    assert_eq!(g.harness.state().perf.last_refresh, "rect", "the fill's damage was drawn synchronously");
    // Still running with blocks to draw, and drawing the edited document, not the state before it.
    let current = g.harness.state().session.active().expect("document").doc.clone();
    let r = g.harness.state().redraws.get(&doc).expect("the redraw goes on");
    assert!(r.pending.iter().any(|p| *p), "blocks are still to draw");
    assert!(Arc::ptr_eq(&r.doc, &current) || *r.doc == *current, "the blocks left draw the edit");
    drop(held);
    settle(&mut g);
    assert_matches_synchronous(&mut g, doc);
}

#[test]
fn an_edit_damaging_most_of_a_large_document_is_drawn_in_the_background_too() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    settle(&mut g);
    // Filling most of the Blend If layer touches tiles all over it: the whole canvas (a fill of a
    // small part damages only its own tiles, #9329).
    g.harness.state_mut().run("select.rect", json!({"x": 10, "y": 10, "width": 1000, "height": 740})).expect("select");
    g.harness.step();
    g.harness.state_mut().run("edit.fill", json!({"color": "#22ee22"})).expect("fill");
    assert_eq!(g.harness.state().session.active().expect("document").last_damage, Some(Rect::new(0, 0, SMALL_W as i32, SMALL_H as i32)));
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "not composited inline: {}", g.harness.state().perf.last_refresh);
    settle(&mut g);
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    assert_matches_synchronous(&mut g, doc);
}

#[test]
fn showing_a_hidden_layer_again_reuses_the_redraw_from_before_it_was_hidden() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let layer = g.harness.state().session.active().and_then(|st| st.active_layer).expect("layer");
    settle(&mut g);
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": false})).expect("hide");
    settle(&mut g);
    // Back to the state drawn before: its blocks come back, nothing is composited.
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": true})).expect("show");
    g.harness.step();
    assert!(g.harness.state().redraws.is_empty(), "no redraw: {}", g.harness.state().perf.last_refresh);
    assert_eq!(g.harness.state().perf.last_refresh, KEPT);
    assert_matches_synchronous(&mut g, doc);
    // A real change composites again. `last_refresh` is only set when that redraw finishes, so
    // check that one started, then that it was a composite rather than kept blocks.
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "opacity": 0.3})).expect("opacity");
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "not served from kept blocks: {}", g.harness.state().perf.last_refresh);
    settle(&mut g);
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    assert_matches_synchronous(&mut g, doc);
}

/// #6533: over the wgpu compositor, an edit at the top of the stack redraws from the CPU
/// compositor's prefix cache, which the redraw before it filled, with the synchronous pixels.
#[test]
fn an_edit_at_the_top_of_the_stack_redraws_from_the_cached_composite_below_it() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    g.harness.state_mut().run("layer.newAdjustmentLayer.levels", json!({"gamma": 1.2})).expect("levels");
    let levels = g.harness.state().session.active().and_then(|st| st.active_layer).expect("layer");
    settle(&mut g);
    assert_matches_synchronous(&mut g, doc);
    let hits = |g: &Gpu| g.harness.state().gpu.as_ref().expect("gpu canvas").cpu_prefix().hits();
    let before = hits(&g);
    for gamma in [0.8, 1.4] {
        g.harness.state_mut().run("layer.setAdjustment", json!({"layer": levels.0, "gamma": gamma})).expect("settings");
        g.harness.step();
        assert!(g.harness.state().redraws.contains_key(&doc), "a redraw: {}", g.harness.state().perf.last_refresh);
        settle(&mut g);
        assert_matches_synchronous(&mut g, doc);
    }
    // Each redraw's blocks are whole render tiles, every one resumed from its composite below the
    // levels layer.
    let tiles = u64::from(SMALL_W.div_ceil(256) * SMALL_H.div_ceil(256));
    let served = hits(&g) - before;
    assert!(served >= 2 * tiles, "{served} tiles came from the cache");
}

/// Memory Usage lowered while a redraw runs: the finished composite is kept within what it leaves
/// now, not what it left when the redraw began.
#[test]
fn a_redraw_finishing_after_memory_usage_drops_keeps_nothing_over_it() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let held = start_held_redraw(&mut g, doc);
    // Less than the document's memory_bytes (layers plus history: 6 MB for this 1024x768
    // document): nothing is left for kept composites.
    g.harness.state_mut().session.edit_prefs(|p| p.performance.memory_usage_mb = 1);
    drop(held);
    settle(&mut g);
    assert!(g.harness.state().kept.entries.is_empty(), "a composite was kept over the current cap");
}

/// #10126: the CPU compositor's prefix cache stays within what Memory Usage leaves, as kept
/// composites do, rather than a fixed amount for the document's life.
#[test]
fn the_prefix_cache_holds_nothing_when_memory_usage_leaves_nothing() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    g.harness.state_mut().run("layer.newAdjustmentLayer.levels", json!({"gamma": 1.2})).expect("levels");
    settle(&mut g);
    let bytes = |g: &Gpu| g.harness.state().gpu.as_ref().expect("gpu canvas").cpu_prefix().bytes();
    assert!(bytes(&g) > 0, "the redraw filled the cache");
    // Less than the document's memory_bytes: nothing is left beside its pixels and History.
    g.harness.state_mut().session.edit_prefs(|p| p.performance.memory_usage_mb = 1);
    let levels = g.harness.state().session.active().and_then(|st| st.active_layer).expect("layer");
    g.harness.state_mut().run("layer.setAdjustment", json!({"layer": levels.0, "gamma": 0.8})).expect("settings");
    settle(&mut g);
    assert_matches_synchronous(&mut g, doc);
    assert_eq!(bytes(&g), 0, "composites cached over Memory Usage");
}

/// Color Settings › "Blend Text Colors Using Gamma" isn't part of the document, but type layers
/// composite with it: a state drawn before it changed is composited again, not uploaded from
/// blocks drawn with the old gamma. Only the session's setting changes here, not the process-wide
/// gamma compose reads, so tests compositing type layers at the same time aren't affected.
#[test]
fn a_state_drawn_before_the_text_gamma_changed_is_composited_again() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let layer = g.harness.state().session.active().and_then(|st| st.active_layer).expect("layer");
    settle(&mut g);
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": false})).expect("hide");
    settle(&mut g);
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = 1.0;
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": true})).expect("show");
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "served from blocks of the old gamma: {}", g.harness.state().perf.last_refresh);
    settle(&mut g);
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    assert_matches_synchronous(&mut g, doc);
}

/// The text gamma changing while a redraw runs: its blocks were drawn with both, so it isn't kept.
#[test]
fn a_redraw_across_a_text_gamma_change_is_not_kept() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let held = start_held_redraw(&mut g, doc);
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = 1.0;
    drop(held);
    settle(&mut g);
    assert!(g.harness.state().kept.entries.is_empty(), "a composite of two gammas was kept");
}

/// Changed and changed back while a redraw runs: blocks drawn in between still mix both.
#[test]
fn a_redraw_across_a_text_gamma_change_and_back_is_not_kept() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let gamma = g.harness.state().session.color().settings.blend_text_gamma;
    let held = start_held_redraw(&mut g, doc);
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = 1.0;
    g.harness.step();
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = gamma;
    assert!(g.harness.state().redraws.contains_key(&doc), "the redraw finished before the change back");
    drop(held);
    settle(&mut g);
    assert!(g.harness.state().kept.entries.is_empty(), "a composite of two gammas was kept");
}

/// The same while another document is shown: its redraw goes on without being polled, so the
/// change is seen every frame, not only when it shows again.
#[test]
fn a_hidden_documents_redraw_across_a_text_gamma_change_and_back_is_not_kept() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let gamma = g.harness.state().session.color().settings.blend_text_gamma;
    let held = start_held_redraw(&mut g, doc);
    g.harness.state_mut().run("file.new", json!({"width": 64, "height": 64})).expect("another document");
    g.harness.step();
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = 1.0;
    g.harness.step();
    g.harness.state_mut().session.color_mut().settings.blend_text_gamma = gamma;
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "the hidden document's redraw stopped");
    let i = g.harness.state().session.documents().iter().position(|st| st.doc.id == doc).expect("document");
    g.harness.state_mut().session.set_active(i);
    drop(held);
    settle(&mut g);
    assert!(g.harness.state().kept.entries.iter().all(|k| k.id != doc), "a composite of two gammas was kept");
}

/// Memory Usage lowered with no redraw running: the kept composites go at the next frame, not
/// only when the next redraw starts.
#[test]
fn kept_composites_go_when_memory_usage_drops_between_redraws() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    settle(&mut g);
    assert!(!g.harness.state().kept.entries.is_empty(), "the finished redraw is kept");
    g.harness.state_mut().session.edit_prefs(|p| p.performance.memory_usage_mb = 1);
    g.harness.step();
    assert!(g.harness.state().redraws.is_empty());
    assert!(g.harness.state().kept.entries.is_empty(), "kept over the current cap");
}

/// An edit too small for a background redraw that grows the document past what Memory Usage
/// leaves: the kept composite goes at the next frame. The test holds the kept state itself, so
/// only the cap can drop it, not History letting go of the state. It keeps today's thresholds and
/// its 2600 × 1700 document: Memory Usage is a whole number of megabytes, so the growth past the
/// cap has to be megabytes of pixels, which is also what keeps it under [`DEFER_PX`] (#15370).
#[test]
fn kept_composites_go_when_a_small_edit_grows_the_document_past_the_cap() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    cpu_only_document(g.harness.state_mut(), 2600, 1700);
    settle(&mut g);
    let app = g.harness.state_mut();
    let st = app.session.active().expect("document");
    let held = st.doc.clone();
    let (used, kept) = (st.memory_bytes() as u64, app.kept.bytes());
    assert!(kept > 0, "the finished redraw is kept");
    // Room for the kept composite and 2-3 MB more.
    let mb = (used + kept).div_ceil(1 << 20) + 2;
    app.session.edit_prefs(|p| p.performance.memory_usage_mb = mb as _);
    g.harness.step();
    assert_eq!(g.harness.state().kept.entries.len(), 1, "still within the cap");
    // 2 MP of new pixels (8 MB): under the size that redraws in the background.
    for (cmd, p) in
        [("layer.new.layer", json!({})), ("select.rect", json!({"x": 0, "y": 0, "width": 2000, "height": 1000})), ("edit.fill", json!({"color": "#cc2244"}))]
    {
        g.harness.state_mut().run(cmd, p).expect(cmd);
        g.harness.step();
        assert!(g.harness.state().redraws.is_empty(), "{cmd} redrew in the background");
    }
    assert!(g.harness.state().kept.entries.is_empty(), "kept over the cap after the edit");
    drop(held);
}

/// The same for an older kept composite of another document: every kept document's edits count,
/// not only the newest one's.
#[test]
fn an_older_kept_composite_goes_when_its_document_grows_past_the_cap() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    let a = cpu_only_document(g.harness.state_mut(), 2600, 1700);
    settle(&mut g);
    let b = cpu_only_document(g.harness.state_mut(), 2600, 1700);
    settle(&mut g);
    let app = g.harness.state_mut();
    let held: Vec<_> = app.session.documents().iter().map(|st| st.doc.clone()).collect();
    assert_eq!(app.kept.entries.iter().map(|k| k.id).collect::<Vec<_>>(), [b, a], "both kept, the second newest");
    let used = app.session.documents().iter().map(|st| st.memory_bytes() as u64).max().unwrap_or(0);
    let mb = (used + app.kept.bytes()).div_ceil(1 << 20) + 2;
    app.session.edit_prefs(|p| p.performance.memory_usage_mb = mb as _);
    let i = app.session.documents().iter().position(|st| st.doc.id == a).expect("document");
    app.session.set_active(i);
    g.harness.step();
    assert_eq!(g.harness.state().kept.entries.len(), 2, "still within the cap");
    for (cmd, p) in
        [("layer.new.layer", json!({})), ("select.rect", json!({"x": 0, "y": 0, "width": 2000, "height": 1000})), ("edit.fill", json!({"color": "#cc2244"}))]
    {
        g.harness.state_mut().run(cmd, p).expect(cmd);
        g.harness.step();
        assert!(g.harness.state().redraws.is_empty(), "{cmd} redrew in the background");
    }
    assert!(g.harness.state().kept.entries.len() < 2, "kept over the cap after the older document grew");
    drop(held);
}

/// A kept state History no longer holds goes at the next frame: its texels aren't held until
/// some later redraw.
#[test]
fn a_kept_state_history_purged_goes_at_the_next_frame() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    let layer = g.harness.state().session.active().and_then(|st| st.active_layer).expect("layer");
    settle(&mut g);
    // Hidden, the document is drawn on the GPU: the kept state is the one before, in History.
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": false})).expect("hide");
    settle(&mut g);
    assert_eq!(g.harness.state().kept.entries.len(), 1, "the state before hiding is kept");
    g.harness.state_mut().run("edit.purge.histories", json!({})).expect("purge");
    g.harness.step();
    assert!(g.harness.state().redraws.is_empty());
    assert!(g.harness.state().kept.entries.is_empty(), "the purged state's composite is still held");
}

#[test]
fn closing_the_document_stops_its_redraw() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    let doc = cpu_only_document(g.harness.state_mut(), SMALL_W, SMALL_H);
    // Held: the close lands while the redraw runs, and a cancelled worker leaves the hold.
    let _held = start_held_redraw(&mut g, doc);
    g.harness.state_mut().run("file.close", json!({"save": false})).expect("close");
    g.harness.step();
    assert!(g.harness.state().redraws.is_empty());
}

#[test]
fn hiding_a_large_layer_over_the_gpu_budget_redraws_in_the_background() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    // A layer covering most, but not all, of the document: hiding it damages a large rect that
    // isn't the whole canvas.
    let app = g.harness.state_mut();
    app.run("file.new", json!({"width": 5000, "height": 2000, "background": "#336699"})).expect("new");
    app.run("layer.new.layer", json!({})).expect("layer");
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 4800, "height": 1800})).expect("select");
    app.run("edit.fill", json!({"color": "#cc8844"})).expect("fill");
    app.run("select.deselect", json!({})).expect("deselect");
    let (doc, layer) = {
        let st = app.session.active().expect("document");
        (st.doc.id, st.active_layer.expect("layer"))
    };
    settle(&mut g);
    assert!(g.harness.state().perf.last_refresh.starts_with("gpu"), "the document fits the GPU: {}", g.harness.state().perf.last_refresh);
    // A budget the pages of one 2048 px page cell fit (about 33 MB here) but not those of the
    // whole width (80 MB), as on a multi-gigabyte PSB. Damage refreshes keep it: `gpu_budget`
    // recomputes it for full ones only. A small edit still draws on the GPU at once.
    g.harness.state_mut().run("layer.new.layer", json!({})).expect("layer");
    g.harness.step();
    g.harness.state_mut().run("select.rect", json!({"x": 100, "y": 100, "width": 64, "height": 64})).expect("select");
    g.harness.step();
    g.observer.set_memory_budget(48 << 20);
    g.harness.state_mut().run("edit.fill", json!({"color": "#22ee22"})).expect("fill");
    g.harness.step();
    assert_eq!(g.harness.state().perf.last_refresh, "gpu-rect", "{:?}", g.harness.state().perf.gpu_fallback);
    g.harness.state_mut().run("select.deselect", json!({})).expect("deselect");
    g.harness.step();
    assert!(g.harness.state().redraws.is_empty());
    g.observer.set_memory_budget(48 << 20);
    g.harness.state_mut().run("layer.setProps", json!({"layer": layer.0, "visible": false})).expect("hide");
    let damage = g.harness.state().session.active().expect("document").last_damage.expect("damage");
    assert!(damage != Rect::new(0, 0, 5000, 2000) && damage.width() as u64 * damage.height() as u64 >= crate::gpu_canvas::DEFER_PX, "{damage:?}");
    g.harness.step();
    assert!(g.harness.state().redraws.contains_key(&doc), "not composited inline: {}", g.harness.state().perf.last_refresh);
    settle(&mut g);
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    let app = g.harness.state();
    assert!(matches!(app.render_path.current(doc.0), Some(crate::render_path::CpuReason::OverBudget { .. })), "{:?}", app.perf.gpu_fallback);
    assert_matches_synchronous(&mut g, doc);
}

/// The active document's render path: its reason's kind.
fn render_path_of(g: &Gpu) -> Option<&'static str> {
    let app = g.harness.state();
    let doc = app.session.active().expect("document").doc.id.0;
    app.render_path.current(doc).map(crate::render_path::CpuReason::kind)
}

/// On the GPU canvas: no reason, or only a software adapter's (CI's runners have one).
fn on_gpu_canvas(g: &Gpu) -> bool {
    matches!(render_path_of(g), None | Some("softwareAdapter"))
}

#[test]
fn gpu_fallback_reason_is_shown_in_the_status_bar() {
    use egui_kittest::kittest::Queryable;
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    cpu_only_document(g.harness.state_mut(), 800, 600);
    g.harness.step();
    settle(&mut g);
    g.harness.run_steps(2);
    assert_eq!(render_path_of(&g), Some("unsupported"));
    // PLAN: assumes the status bar's CPU Rendering message exposes its tooltip text to kittest after a hover (panels-w19).
    g.harness.get_by_label("CPU Rendering").hover();
    g.harness.run_steps(40);
    assert!(g.harness.query_by_label_contains("Stroke Emboss").is_some(), "the tooltip names the cause");
}

#[test]
fn completed_compositor_build_refreshes_an_unchanged_cached_document() {
    let _gpu = photocraft_testkit::gpu_lock();
    for success in [true, false] {
        let Some(mut g) = gpu_app() else { return };
        let gpu = g.harness.state().gpu.as_ref().expect("GPU canvas").clone();
        gpu.simulate_compositor_build();
        g.harness.state_mut().run("file.new", json!({"width": 400, "height": 300, "background": "#336699"})).expect("new");
        g.harness.step();
        settle(&mut g);
        let doc = g.harness.state().session.active().expect("document").doc.id;
        let revision = g.harness.state().session.active().expect("document").revision;
        assert_eq!(render_path_of(&g), Some("compositorBuilding"));
        assert!(gpu.simulate_compositor_completion(success), "test compositor must build");
        g.harness.step();
        settle(&mut g);
        g.harness.run_steps(2);
        assert_eq!(g.harness.state().session.active().expect("document").revision, revision);
        if success {
            assert!(on_gpu_canvas(&g), "successful build should replace the temporary reason: {:?}", render_path_of(&g));
        } else {
            assert_eq!(render_path_of(&g), Some("compositorBuild"));
            assert!(g.harness.state().perf.gpu_fallback.as_deref().is_some_and(|s| s.contains("simulated build failure")));
            assert_matches_synchronous(&mut g, doc);
        }
    }
}

#[test]
fn a_canvas_over_the_texture_budget_records_its_reason() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    // The app's canvas, not the observer: each `GpuCanvas::new` shares a new budget.
    g.harness.state().gpu.as_ref().expect("gpu canvas").set_canvas_budget(1);
    g.harness.state_mut().run("file.new", json!({"width": 400, "height": 300, "background": "#336699"})).expect("new");
    g.harness.run_steps(3);
    assert_eq!(render_path_of(&g), Some("canvasTooLarge"));
    let doc = g.harness.state().session.active().expect("document").doc.id.0;
    assert_eq!(g.harness.state().render_path.history().filter(|c| c.doc == doc).count(), 1, "once, not every frame");
}

/// Frames until the active document's viewport pages are all rendered exactly and uploaded.
fn settle_pages(g: &mut Gpu) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        g.harness.step();
        let app = g.harness.state();
        let id = app.session.active().expect("document").doc.id;
        // Exact and current, not only held: a quick preview held with no work outstanding is
        // replaced by its exact page once a worker is free (runs 46638880944, 46939677017).
        if app.streams.get(&id).is_some_and(|s| s.stats.wanted > 0 && s.settled()) {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "the viewport pages didn't finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// The screen pixel at the window's centre.
fn centre_pixel(g: &mut Gpu) -> [u8; 4] {
    let img = g.harness.render().expect("render");
    let p = img.get_pixel(img.width() / 2, img.height() / 2);
    p.0
}

/// #5332: a document whose texture set doesn't fit the canvas budget stays on the GPU canvas,
/// drawn from the pages in view instead of the CPU canvas, with the same pixels; an edit
/// re-renders only the pages, and closing it frees them.
#[test]
fn a_canvas_over_the_texture_budget_draws_its_viewport_pages_on_the_gpu() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    g.harness.state_mut().run("file.new", json!({"width": 3000, "height": 2000, "background": "#336699"})).expect("new");
    g.harness.run_steps(3);
    assert!(on_gpu_canvas(&g));
    let whole = centre_pixel(&mut g);
    let gpu = g.harness.state().gpu.clone().expect("gpu canvas");
    let doc = g.harness.state().session.active().expect("document").doc.clone();
    let key = crate::canvas::viewport_pages::stream_key(doc.id.0);
    // Room for pages (half the budget), not for the document's texture set.
    let (set, _) = gpu.canvas_fit(&doc).expect("fit");
    gpu.set_canvas_budget(set - 1);
    settle_pages(&mut g);
    assert!(on_gpu_canvas(&g), "{:?}", render_path_of(&g));
    assert!(gpu.texture_info(doc.id.0).is_none(), "no texture set");
    let (pages, bytes) = gpu.pages(key);
    let stats = g.harness.state().streams[&doc.id].stats.clone();
    assert_eq!(pages.len(), stats.resident);
    assert!(stats.wanted > 0 && stats.last_error.is_none(), "{stats:?}");
    assert!(bytes <= (set - 1) / 2, "pages stay within half the budget: {bytes}");
    let shown = centre_pixel(&mut g);
    assert!((0..3).all(|i| shown[i].abs_diff(whole[i]) <= 2), "pages {shown:?}, texture set {whole:?}");
    // An edit re-renders the pages it reaches.
    let uploads = stats.uploads;
    g.harness.state_mut().run("edit.fill", json!({"color": "#cc8844"})).expect("fill");
    settle_pages(&mut g);
    let stats = g.harness.state().streams[&doc.id].stats.clone();
    assert!(stats.dirtied > 0 && stats.uploads > uploads, "{stats:?}");
    let filled = centre_pixel(&mut g);
    assert!(filled[0] > 0xb0 && filled[2] < 0x60, "the fill is shown: {filled:?}");
    // A small edit re-renders only the part of each page it reaches, into the page held.
    let (held, partial) = (gpu.pages(key).0.len(), stats.partial);
    // (A frame between the steps, as in use: the edit's damage is known one revision at a time.)
    g.harness.state_mut().run("select.rect", json!({"x": 1400, "y": 900, "width": 200, "height": 200})).expect("select");
    settle_pages(&mut g);
    g.harness.state_mut().run("edit.fill", json!({"color": "#22aa22"})).expect("small fill");
    settle_pages(&mut g);
    let stats = g.harness.state().streams[&doc.id].stats.clone();
    assert!(stats.partial > partial, "{stats:?}");
    assert_eq!(gpu.pages(key).0.len(), held, "no new page textures");
    // Just its square is shown: 200 px at about 20% zoom, some 40 screen pixels a side.
    let img = g.harness.render().expect("render");
    let green = img.pixels().filter(|p| p.0[1] > 0x90 && p.0[0] < 0x50 && p.0[2] < 0x50).count();
    assert!((1000..2500).contains(&green), "the small fill is shown: {green} pixels");
    // A budget too small for one page draws it on the CPU canvas, as before.
    gpu.set_canvas_budget(1);
    g.harness.run_steps(3);
    assert_eq!(render_path_of(&g), Some("canvasTooLarge"));
    // Its pages and their work are freed meanwhile (#5332 review).
    assert!(gpu.pages(key).0.is_empty(), "pages freed");
    assert!(!g.harness.state().streams.contains_key(&doc.id), "stream dropped");
    gpu.set_canvas_budget(set - 1);
    settle_pages(&mut g);
    // Closing the document cancels its work and frees its pages.
    g.harness.state_mut().run("file.close", json!({"save": false})).expect("close");
    g.harness.run_steps(3);
    assert!(g.harness.state().streams.is_empty());
    assert!(gpu.pages(key).0.is_empty());
}

/// Runs a Window › Arrange command, as its menu item does, and lets the layout settle.
fn arrange(g: &mut Gpu, command: &str) {
    let ctx = g.harness.ctx.clone();
    crate::menus::invoke(g.harness.state_mut(), &ctx, command, json!({})).expect("arrange");
    g.harness.run_steps(3);
}

/// Wait for both side-by-side documents without changing which document has focus.
fn settle_shown_pages(g: &mut Gpu, shown: [DocId; 2]) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        g.harness.step();
        let app = g.harness.state();
        if shown.iter().all(|id| app.streams.get(id).is_some_and(|s| s.stats.wanted > 0 && s.settled())) {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "the shown viewport pages didn't finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// #5332 review: the open documents share one texture budget rather than each having all of
/// it. A document alone on screen keeps the whole budget; one in a background tab gives its
/// textures up when the shown one needs the room; and documents shown side by side split it,
/// a document over its share drawing from viewport pages.
#[test]
fn open_documents_share_one_texture_budget_with_the_shown_ones_first() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    let gpu = g.harness.state().gpu.clone().expect("gpu canvas");
    let new = |g: &mut Gpu| {
        g.harness.state_mut().run("file.new", json!({"width": 3000, "height": 2000, "background": "#336699"})).expect("new");
        g.harness.run_steps(3);
        assert!(on_gpu_canvas(g), "{:?}", render_path_of(g));
        g.harness.state().session.active().expect("document").doc.clone()
    };
    let a = new(&mut g);
    let (set, _) = gpu.canvas_fit(&a).expect("fit");
    // Room for one texture set and a half: a document alone on screen has all of it.
    let budget = set + set / 2;
    gpu.set_canvas_budget(budget);
    assert_eq!(gpu.canvas_fit(&a), Some((set, budget)), "alone, the whole budget");
    assert!(gpu.texture_info(a.id.0).is_some());
    // A second tab: the shown document's texture set takes the room of the background one's.
    let b = new(&mut g);
    assert_eq!(gpu.canvas_fit(&b), Some((set, budget)));
    assert!(gpu.texture_info(b.id.0).is_some());
    assert!(gpu.texture_info(a.id.0).is_none(), "the background document's textures are freed");
    // Back to the first tab: it gets its texture set back and the other gives its up.
    g.harness.state_mut().session.set_active(0);
    g.harness.run_steps(3);
    assert!(on_gpu_canvas(&g), "{:?}", render_path_of(&g));
    assert!(gpu.texture_info(a.id.0).is_some());
    assert!(gpu.texture_info(b.id.0).is_none());
    // Side by side, they split the budget: neither set fits its half, so both draw from pages.
    arrange(&mut g, "window.arrange.twoUpVertical");
    assert_eq!(gpu.canvas_fit(&a), Some((set, budget / 2)));
    assert_eq!(gpu.canvas_fit(&b), Some((set, budget - budget / 2)));
    let shown = [a.id, b.id];
    settle_shown_pages(&mut g, shown);
    assert!(on_gpu_canvas(&g), "{:?}", render_path_of(&g));
    let streams = &g.harness.state().streams;
    assert!(streams.contains_key(&a.id) && streams.contains_key(&b.id), "both on pages");
    assert!(gpu.texture_info(a.id.0).is_none() && gpu.texture_info(b.id.0).is_none());
    // Once both documents have exact pages, focus alone must not replace or re-upload them.
    // The same pages stay held; the tile order they are listed in may change.
    let resident = |g: &Gpu| {
        shown.map(|id| {
            let (mut ids, rest) = gpu.pages(crate::canvas::viewport_pages::stream_key(id.0));
            ids.sort_unstable();
            ((ids, rest), g.harness.state().streams[&id].stats.uploads)
        })
    };
    let held = resident(&g);
    g.harness.state_mut().session.set_active(1);
    g.harness.run_steps(3);
    settle_shown_pages(&mut g, shown);
    assert_eq!(gpu.canvas_fit(&a), Some((set, budget / 2)));
    assert_eq!(resident(&g), held, "no churn in either document on a switch");
    // Back to tabs: the shown document has the whole budget, and its texture set, again.
    arrange(&mut g, "window.arrange.consolidateAllToTabs");
    assert_eq!(gpu.canvas_fit(&b), Some((set, budget)));
    assert!(on_gpu_canvas(&g), "{:?}", render_path_of(&g));
    assert!(gpu.texture_info(b.id.0).is_some());
}

#[test]
fn a_flipped_view_records_why_it_draws_on_the_cpu() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = gpu_app() else { return };
    g.harness.state_mut().run("file.new", json!({"width": 400, "height": 300, "background": "#336699"})).expect("new");
    g.harness.run_steps(3);
    assert!(on_gpu_canvas(&g));
    g.harness.state_mut().ui.view.flip_horizontal = true;
    g.harness.run_steps(3);
    assert_eq!(render_path_of(&g), Some("viewTransform"));
    g.harness.state_mut().ui.view.flip_horizontal = false;
    g.harness.run_steps(3);
    assert!(on_gpu_canvas(&g), "back on the GPU");
}

/// [`cpu_only_document`] at [`SMALL_W`] × [`SMALL_H`], its view at `zoom` over the whole document
/// instead of fitted.
fn zoomed_out_document(g: &mut Gpu, zoom: f32) -> DocId {
    let app = g.harness.state_mut();
    let doc = cpu_only_document(app, SMALL_W, SMALL_H);
    app.sync_views();
    let idx = app.session.active_index().expect("document");
    let view = &mut app.ui.views[idx];
    (view.zoom, view.center) = (zoom, [SMALL_W as f32 / 2.0, SMALL_H as f32 / 2.0]);
    view.pending.clear();
    doc
}

/// Frames until `doc`'s reduced first picture has landed; its mip level.
fn land_reduced_picture(g: &mut Gpu, doc: DocId) -> u32 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let r = g.harness.state().redraws.get(&doc).expect("the redraw runs");
        if let Some((level, _, _)) = &r.shown {
            return *level;
        }
        assert!(r.preview.is_some(), "the redraw has a reduced first picture");
        assert!(std::time::Instant::now() < deadline, "the reduced picture didn't land");
        std::thread::sleep(std::time::Duration::from_millis(2));
        g.harness.step();
    }
}

#[test]
fn a_zoomed_out_redraw_shows_a_reduced_picture_before_its_blocks() {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    // 4×3 blocks shown at 20%: level 2.
    let doc = zoomed_out_document(&mut g, 0.2);
    // The worker draws the reduced picture, then is held before its first batch of blocks.
    let held = start_held_redraw(&mut g, doc);
    let level = land_reduced_picture(&mut g, doc);
    assert_eq!(level, 2);
    let r = g.harness.state().redraws.get(&doc).expect("the redraw runs");
    assert_eq!(r.left, r.blocks.len(), "the reduced picture came before every block");
    let (_, size, early) = g.observer.read_level(doc.0, level).expect("level");
    assert_eq!(size, [SMALL_W >> level, SMALL_H >> level]);
    drop(held);
    settle(&mut g);
    let (_, _, done) = g.observer.read_level(doc.0, level).expect("level");
    // Inside the layer's edge effects the document is flat colour, so there the reduced picture
    // is already the finished level (the texture starts out transparent). The stroke and bevel
    // along the canvas edge are drawn at the reduced scale and may differ there.
    assert!(done.iter().all(|t| t[3] > 0.99), "the finished level is opaque");
    let (w, h) = (size[0] as usize, size[1] as usize);
    let inside = |i: usize| (4..w - 4).contains(&(i % w)) && (4..h - 4).contains(&(i / w));
    let differ = early.iter().zip(&done).enumerate().filter(|&(i, (a, b))| inside(i) && a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 2.0 / 255.0)).count();
    assert_eq!(differ, 0, "{differ} texels of the reduced picture differ from the finished level");
    assert_eq!(g.harness.state().perf.last_refresh, "background");
    assert_matches_synchronous(&mut g, doc);
}

#[test]
fn a_finished_block_leaves_the_reduced_picture_of_its_pending_neighbours_alone() {
    pending_blocks_keep_the_reduced_picture(false);
}

#[test]
fn a_redraw_continued_on_the_same_state_keeps_putting_its_reduced_picture_back() {
    // Started again on the same document (#5561 review): the landed picture went with the old
    // redraw, so finished blocks' mip rebuilds left seams in their pending neighbours.
    pending_blocks_keep_the_reduced_picture(true);
}

/// Each block landing after the reduced picture leaves the picture whole under every pending
/// block; with `continued`, the redraw is first started again on the same state once it is in.
/// The test hands the blocks over itself, one a frame, so every frame has finished and pending
/// blocks however fast the machine composites them.
fn pending_blocks_keep_the_reduced_picture(continued: bool) {
    let _gpu = photocraft_testkit::gpu_lock();
    let Some(mut g) = small_gpu_app() else { return };
    // Flat colour: the reduced picture is opaque everywhere, and the texture starts transparent.
    let doc = zoomed_out_document(&mut g, 0.2);
    let held = start_held_redraw(&mut g, doc);
    let level = land_reduced_picture(&mut g, doc);
    let k = 1 << level;
    let ctx = g.harness.ctx.clone();
    let app = g.harness.state_mut();
    let d = app.session.active().expect("document").doc.clone();
    let (display, _) = crate::canvas::canvas_display(app, &d, None);
    if continued {
        // The app's own canvas: its block side is the one the running redraw was cut with.
        let gpu = app.gpu.clone().expect("the app's GPU canvas");
        start(app, &ctx, &gpu, d.clone(), display.clone(), d.bounds(), 1.0, d.bounds(), None, 0.0);
        assert!(app.redraws.get(&doc).is_some_and(|r| r.shown.is_some()), "the continued redraw keeps the landed picture");
    }
    // The held worker stops; the blocks come from here instead.
    let r = app.redraws.get_mut(&doc).expect("the redraw runs");
    r.stop.store(true, Ordering::Relaxed);
    let (tx, rx) = std::sync::mpsc::channel();
    r.rx = rx;
    let (format, blocks) = (r.format, r.blocks.clone());
    assert!(r.pending.iter().all(|p| *p), "no block landed before the reduced picture");
    drop(held);
    for (i, b) in blocks.iter().enumerate() {
        let texels = crate::gpu_canvas::display_texels(format, display.as_deref(), &photocraft_compose::render(&d, *b));
        tx.send(Piece::Block { block: i, texels }).expect("the redraw takes blocks");
        g.harness.step();
        let r = g.harness.state().redraws.get(&doc).expect("the redraw runs until its channel closes");
        assert_eq!(r.left, blocks.len() - i - 1, "block {i} landed");
        // Every pending block's part of the level is still the opaque reduced picture, edges included.
        let (_, size, texels) = g.observer.read_level(doc.0, level).expect("level");
        for p in r.blocks.iter().zip(&r.pending).filter(|(_, p)| **p).map(|(b, _)| reduce(*b, k)) {
            let clear = (p.y0..p.y1)
                .flat_map(|y| (p.x0..p.x1).map(move |x| (x, y)))
                .filter(|&(x, y)| texels[y as usize * size[0] as usize + x as usize][3] < 0.99)
                .count();
            assert_eq!(clear, 0, "after block {i}: {clear} texels of pending block {p:?} (level {level}) lost the reduced picture");
        }
    }
    drop(tx);
    settle(&mut g);
    assert_matches_synchronous(&mut g, doc);
}
