use super::*;
use GpuBackend::*;

const NVIDIA: u32 = 0x10de;
const AMD: u32 = 0x1002;
const WARP: u32 = 0x1414;

fn crashed(backend: &str, adapter_backend: &str) -> Marker {
    Marker { backend: backend.into(), adapter: "Intel(R) UHD Graphics".into(), adapter_backend: adapter_backend.into(), ..Default::default() }
}

/// Writes `json` as the settings folder `dir`'s older preferences file (no `config.toml`), and
/// returns Performance as the launch reads it (`services::saved_prefs`).
fn launch_performance(dir: &Path, json: &str) -> photocraft_engine::prefs::Performance {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(photocraft_engine::prefs::LEGACY_PREFS_FILE), json).unwrap();
    photocraft_engine::prefs::read_saved(Some(dir)).prefs.performance
}

/// Performance without a settings folder.
fn default_performance() -> photocraft_engine::prefs::Performance {
    photocraft_engine::prefs::read_saved(None).prefs.performance
}

#[test]
fn low_latency_drawing_is_read_before_the_window_opens_and_defaults_off() {
    let dir = temp_dir("low-latency");
    let read = |json: &str| launch_performance(&dir, json).low_latency_drawing;
    assert!(read(r#"{"performance":{"lowLatencyDrawing":true}}"#));
    assert!(!read(r#"{"performance":{"lowLatencyDrawing":false}}"#));
    assert!(!read(r#"{"performance":{"lowLatencyDrawing":"nope"}}"#), "garbage keeps the default (off)");
    assert!(!read("not json"));
    assert!(!default_performance().low_latency_drawing, "no settings folder: the default (off)");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn display_server_preference_is_read_before_the_window_opens() {
    use photocraft_engine::prefs::LinuxDisplayServer;
    let dir = temp_dir("display-server");
    let read = |json: &str| launch_performance(&dir, json).linux_display_server;
    assert_eq!(read(r#"{"performance":{"linuxDisplayServer":"x11"}}"#), LinuxDisplayServer::X11);
    assert_eq!(read(r#"{"performance":{"linuxDisplayServer":"auto","gpuBackend":"vulkan"}}"#), LinuxDisplayServer::Auto);
    // Unknown values, other types, broken JSON and no settings folder all start as Auto.
    assert_eq!(read(r#"{"performance":{"linuxDisplayServer":"wayland"}}"#), LinuxDisplayServer::Auto);
    assert_eq!(read(r#"{"performance":{"linuxDisplayServer":11}}"#), LinuxDisplayServer::Auto);
    // A bad value beside it resets only itself, as when the app loads the file (#6611).
    assert_eq!(read(r#"{"performance":{"linuxDisplayServer":"x11","cacheLevels":"four"}}"#), LinuxDisplayServer::X11);
    assert_eq!(read("{not json"), LinuxDisplayServer::Auto);
    assert_eq!(default_performance().linux_display_server, LinuxDisplayServer::Auto);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cpu_policy_ignores_hardware_backend_override() {
    let p = plan_with_mode(Vulkan, RenderingMode::Cpu, None, Some("vulkan"), false, Os::Windows);
    assert_eq!(p.backend, Cpu);
    assert!(p.env.is_none());
    assert_eq!(plan_with_mode(Vulkan, RenderingMode::Cpu, Some(&crashed("vulkan", "vulkan")), None, false, Os::Windows).backend, Cpu);
    let p = plan_with_mode(Auto, RenderingMode::Gpu, None, Some("vulkan"), true, Os::Windows);
    assert_eq!(p.backend, Cpu);
    assert!(p.env.is_none());
}

#[test]
fn no_marker_uses_the_preference() {
    for os in [Os::Windows, Os::Mac, Os::Other] {
        let p = plan(Auto, None, None, false, os);
        assert_eq!(p, Plan { backend: Auto, env: None, reason: None, remember: false });
    }
    assert_eq!(plan(Dx12, None, None, false, Os::Windows).backend, Dx12);
    assert_eq!(plan(Gl, None, None, false, Os::Other).backend, Gl);
    // A backend the platform lacks is `auto`.
    assert_eq!(plan(Metal, None, None, false, Os::Windows).backend, Auto);
    assert_eq!(plan(Dx12, None, None, false, Os::Mac).backend, Auto);
    assert_eq!(plan(Dx12, None, None, false, Os::Other).backend, Auto);
}

#[test]
fn a_crash_moves_down_each_chain_and_is_remembered() {
    // Windows: Vulkan → DX12 → CPU.
    let p = plan(Auto, Some(&crashed("auto", "vulkan")), None, false, Os::Windows);
    assert_eq!((p.backend, p.remember), (Dx12, true));
    assert!(p.reason.as_deref().unwrap_or("").contains("vulkan (Intel(R) UHD Graphics)"), "{p:?}");
    assert_eq!(plan(Dx12, Some(&crashed("dx12", "dx12")), None, false, Os::Windows).backend, Cpu);
    // Crashed before the adapter was chosen (enumeration): from `auto`.
    assert_eq!(plan(Auto, Some(&crashed("auto", "")), None, false, Os::Windows).backend, Dx12);
    // `auto` that had already picked DX12 (the Intel default) goes to the CPU.
    assert_eq!(plan(Auto, Some(&crashed("auto", "dx12")), None, false, Os::Windows).backend, Cpu);
    // Linux: Vulkan → GL → CPU.
    assert_eq!(plan(Auto, Some(&crashed("auto", "vulkan")), None, false, Os::Other).backend, Gl);
    assert_eq!(plan(Gl, Some(&crashed("gl", "gl")), None, false, Os::Other).backend, Cpu);
    // macOS: Metal → CPU.
    assert_eq!(plan(Auto, Some(&crashed("auto", "metal")), None, false, Os::Mac).backend, Cpu);
    // The CPU path stays there, and isn't "remembered" again.
    let p = plan(Cpu, Some(&crashed("cpu", "dx12")), None, false, Os::Windows);
    assert_eq!((p.backend, p.remember), (Cpu, false));
    // An unreadable marker still counts as a crash.
    assert_eq!(plan(Auto, Some(&Marker::parse("{garbage")), None, false, Os::Windows).backend, Dx12);
}

#[test]
fn env_override_beats_everything() {
    let p = plan(Cpu, Some(&crashed("auto", "vulkan")), Some("vulkan"), false, Os::Windows);
    assert_eq!(p.env.as_deref(), Some("vulkan"));
    assert_eq!(p.backend, Auto);
    assert!(!p.remember);
    assert_eq!(backends(&p, Os::Windows), None, "egui reads WGPU_BACKEND itself");
    // A crash under the override doesn't count against `auto` later.
    let p = plan(Auto, Some(&Marker { backend: "env:vulkan".into(), ..Default::default() }), None, false, Os::Windows);
    assert_eq!(p.backend, Auto);
    // Empty means unset.
    assert_eq!(plan(Auto, None, Some("  "), false, Os::Windows).env, None);
    // --safe-gpu with the override: CPU canvas, the override's backends.
    assert_eq!(plan(Auto, None, Some("dx12"), true, Os::Windows).backend, Cpu);
}

/// #3483: A temporary CPU recovery must not change the next launch.
#[test]
fn cpu_recovery_requires_explicit_confirmation_to_persist() {
    let gl_crash = crashed("gl", "gl");
    let cpu = plan_with_mode(Auto, RenderingMode::Auto, Some(&gl_crash), None, false, Os::Other);
    assert_eq!((cpu.backend, cpu.remember), (Cpu, true));
    assert_eq!(backend_to_remember(&cpu), None);

    let safe = plan_with_mode(Auto, RenderingMode::Auto, None, None, true, Os::Other);
    assert_eq!(safe.backend, Cpu);
    assert_eq!(backend_to_remember(&safe), None);
    // An unconfirmed fallback leaves the original automatic selection intact.
    assert_eq!(plan_with_mode(Auto, RenderingMode::Auto, None, None, false, Os::Other).backend, Auto);
    // A working hardware fallback can still be remembered.
    let vk_crash = crashed("auto", "vulkan");
    let gl = plan_with_mode(Auto, RenderingMode::Auto, Some(&vk_crash), None, false, Os::Other);
    assert_eq!(backend_to_remember(&gl), Some(Gl));
    // CPU explicitly selected in preferences still works.
    assert_eq!(plan_with_mode(Auto, RenderingMode::Cpu, None, None, false, Os::Other).backend, Cpu);
}

#[test]
fn safe_gpu_forces_the_cpu_for_one_launch() {
    let p = plan(Vulkan, Some(&crashed("vulkan", "vulkan")), None, true, Os::Other);
    assert_eq!((p.backend, p.remember), (Cpu, false));
    assert_eq!(backends(&p, Os::Windows), Some(wgpu::Backends::DX12));
    assert_eq!(backends(&p, Os::Other), Some(wgpu::Backends::GL | wgpu::Backends::VULKAN));
    assert_eq!(backends(&p, Os::Mac), Some(wgpu::Backends::METAL));
}

fn cand(vendor: u32, device_type: wgpu::DeviceType, backend: wgpu::Backend) -> Candidate {
    Candidate { vendor, device_type, backend, surface_ok: true, wanted: false }
}

#[test]
fn a_requested_adapter_beats_the_automatic_ranking() {
    use wgpu::{Backend as B, DeviceType as T};
    // The order Vulkan lists this machine's GPUs in: iGPU, dGPU, eGPU.
    let mut a = [cand(INTEL, T::IntegratedGpu, B::Vulkan), cand(INTEL, T::DiscreteGpu, B::Vulkan), cand(0x10de, T::DiscreteGpu, B::Vulkan)];
    assert_eq!(pick(&a, Auto, Os::Other), Some(1), "automatic takes the first discrete adapter, the Arc");
    a[2].wanted = true;
    assert_eq!(pick(&a, Auto, Os::Other), Some(2));
    a[2].wanted = false;
    a[0].wanted = true;
    assert_eq!(pick(&a, Auto, Os::Other), Some(0), "even the iGPU, when asked for");
    // A wanted adapter that can't present is skipped, not an error.
    a[0].surface_ok = false;
    assert_eq!(pick(&a, Auto, Os::Other), Some(1));
    assert!(wanted_missed(&a, Some("iris")));
    assert!(!wanted_missed(&a, None));
    a[0].surface_ok = true;
    assert!(!wanted_missed(&a, Some("iris")));
    // Among several wanted ones (same GPU on Vulkan and GL) the usual ranking decides.
    let mut gl = [cand(0x10de, T::DiscreteGpu, B::Gl), cand(0x10de, T::DiscreteGpu, B::Vulkan)];
    gl.iter_mut().for_each(|c| c.wanted = true);
    assert_eq!(pick(&gl, Auto, Os::Other), Some(1));
}

#[test]
fn an_adapter_request_applies_on_linux_outside_cpu_mode() {
    let w = || Some("nvidia".to_string());
    assert_eq!(applicable_adapter(w(), Auto, true), w());
    assert_eq!(applicable_adapter(w(), Vulkan, true), w());
    assert_eq!(applicable_adapter(w(), Cpu, true), None);
    assert_eq!(applicable_adapter(w(), Auto, false), None, "Windows and macOS keep their own selection");
    assert_eq!(applicable_adapter(None, Auto, true), None);
}

#[test]
fn an_adapter_override_keeps_its_own_process_only_when_it_applies() {
    let on = |env, mode, linux| adapter_override_is_process_specific(env, mode, linux);
    assert!(on(Some("nvidia"), RenderingMode::Auto, true));
    assert!(on(Some("nvidia"), RenderingMode::Gpu, true));
    assert!(!on(Some("nvidia"), RenderingMode::Cpu, true), "ignored in CPU mode");
    assert!(!on(Some("nvidia"), RenderingMode::Auto, false), "ignored off Linux");
    assert!(!on(Some("  "), RenderingMode::Auto, true));
    assert!(!on(None, RenderingMode::Auto, true));
}

#[test]
fn adapter_names_match_loosely_and_the_environment_wins() {
    assert!(adapter_matches("NVIDIA GeForce RTX 5060 Ti", "nvidia"));
    assert!(adapter_matches("Intel(R) Arc(tm) A370M Graphics (DG2)", " ARC A370M "));
    assert!(!adapter_matches("Intel(R) Iris(R) Xe Graphics (ADL GT2)", "arc"));
    assert!(!adapter_matches("anything", ""));
    assert!(!adapter_matches("anything", "   "));
    assert_eq!(wanted_adapter(None, ""), None);
    assert_eq!(wanted_adapter(Some("  "), "iris"), Some("iris".into()));
    assert_eq!(wanted_adapter(Some("nvidia"), "iris"), Some("nvidia".into()));
    assert_eq!(wanted_adapter(Some(&"x".repeat(1000)), "").map(|w| w.len()), Some(256));
}

#[test]
fn gpu_adapter_is_read_before_the_window_opens() {
    let dir = temp_dir("gpu-adapter");
    let read = |json: &str| gpu_adapter(&launch_performance(&dir, json));
    assert_eq!(read(r#"{"performance":{"gpuAdapter":"nvidia"}}"#), "nvidia");
    assert_eq!(read(r#"{"performance":{"gpuAdapter":7}}"#), "");
    // A bad value beside it resets only itself, as when the app loads the file (#6611).
    assert_eq!(read(r#"{"performance":{"gpuAdapter":"nvidia","cacheLevels":"four"}}"#), "nvidia");
    assert_eq!(read(r#"{"performance":{}}"#), "");
    assert_eq!(read("not json"), "");
    assert_eq!(gpu_adapter(&default_performance()), "");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn intel_on_windows_defaults_to_dx12() {
    use wgpu::{Backend as B, DeviceType as T};
    let intel = [cand(INTEL, T::IntegratedGpu, B::Vulkan), cand(INTEL, T::IntegratedGpu, B::Dx12), cand(INTEL, T::IntegratedGpu, B::Gl)];
    let i = pick(&intel, Auto, Os::Windows).unwrap();
    assert_eq!(intel[i].backend, B::Dx12);
    assert_eq!(dx12_default_applied(&intel, i, Os::Windows, false), Some("Intel"));
    // Elsewhere (and for other vendors) Vulkan stays first.
    assert_eq!(intel[pick(&intel, Auto, Os::Other).unwrap()].backend, B::Vulkan);
    let nv = [cand(0x10de, T::DiscreteGpu, B::Dx12), cand(0x10de, T::DiscreteGpu, B::Vulkan)];
    let i = pick(&nv, Auto, Os::Windows).unwrap();
    assert_eq!(nv[i].backend, B::Vulkan);
    assert_eq!(dx12_default_applied(&nv, i, Os::Windows, false), None);
    // Intel iGPU + discrete GPU: the discrete one wins (high performance), on Vulkan.
    let hybrid = [intel[0], intel[1], nv[1]];
    assert_eq!(pick(&hybrid, Auto, Os::Windows), Some(2));
    // Adapters that can't present lose to ones that can.
    let mut only = [cand(0x10de, T::DiscreteGpu, B::Vulkan), intel[1]];
    only[0].surface_ok = false;
    assert_eq!(pick(&only, Auto, Os::Windows), Some(1));
    assert_eq!(pick(&[], Auto, Os::Windows), None);
}

/// #7537: on Windows on ARM the Adreno Vulkan driver lost the device mid-session and took the
/// window with it; DX12 on the same machine didn't. DXGI and Vulkan report different vendor ids.
#[test]
fn qualcomm_on_windows_defaults_to_dx12() {
    use wgpu::{Backend as B, DeviceType as T};
    let adreno = [cand(QUALCOMM, T::IntegratedGpu, B::Vulkan), cand(QUALCOMM_DXGI, T::IntegratedGpu, B::Dx12)];
    let i = pick(&adreno, Auto, Os::Windows).unwrap();
    assert_eq!(adreno[i].backend, B::Dx12);
    assert_eq!(dx12_default_applied(&adreno, i, Os::Windows, false), Some("Qualcomm"));
    // Only Vulkan offered: still Vulkan, and no note.
    assert_eq!(pick(&adreno[..1], Auto, Os::Windows), Some(0));
    assert_eq!(dx12_default_applied(&adreno, 0, Os::Windows, false), None);
    // An Intel Vulkan adapter doesn't make a Qualcomm DX12 pick "the default".
    let mixed = [cand(INTEL, T::IntegratedGpu, B::Vulkan), adreno[1]];
    assert_eq!(dx12_default_applied(&mixed, 1, Os::Windows, false), None);
    // Vulkan left out of the instance (an Intel adapter was listed) speaks only for Intel.
    assert_eq!(dx12_default_applied(&adreno[1..], 0, Os::Windows, true), None);
    // Elsewhere Vulkan stays first.
    assert_eq!(adreno[pick(&adreno, Auto, Os::Other).unwrap()].backend, B::Vulkan);
}

/// #4: an instance with Vulkan loads the Intel Vulkan driver, which crashed at startup, before
/// the selector picks Intel's DX12 adapter. With an Intel adapter in the DX12 list, `auto` on
/// Windows creates the instance without Vulkan.
#[test]
fn auto_on_windows_with_an_intel_adapter_leaves_vulkan_out_of_the_instance() {
    use wgpu::{Backend as B, DeviceType as T};
    let auto = plan(Auto, None, None, false, Os::Windows);
    let dx12_gl = Some(wgpu::Backends::DX12 | wgpu::Backends::GL);
    assert_eq!(windows_auto_backends(&auto, Os::Windows, || vec![INTEL, WARP]), dx12_gl);
    // Intel iGPU + discrete GPU: the discrete GPU is then used on DX12.
    assert_eq!(windows_auto_backends(&auto, Os::Windows, || vec![NVIDIA, INTEL, WARP]), dx12_gl);
    // No Intel adapter: egui's default backends, Vulkan included.
    assert_eq!(windows_auto_backends(&auto, Os::Windows, || vec![NVIDIA, WARP]), None);
    assert_eq!(windows_auto_backends(&auto, Os::Windows, || vec![AMD]), None);
    assert_eq!(windows_auto_backends(&auto, Os::Windows, Vec::new), None);
    // `WGPU_BACKEND`, `--safe-gpu`, a chosen backend, a crash fallback and other platforms
    // don't list the DX12 adapters at all.
    let not_listed = || -> Vec<u32> { panic!("DX12 adapters listed") };
    for (p, os) in [
        (plan(Auto, None, Some("vulkan"), false, Os::Windows), Os::Windows),
        (plan(Auto, None, None, true, Os::Windows), Os::Windows),
        (plan(Cpu, None, None, false, Os::Windows), Os::Windows),
        (plan(Dx12, None, None, false, Os::Windows), Os::Windows),
        (plan(Vulkan, None, None, false, Os::Windows), Os::Windows),
        (plan(Auto, Some(&crashed("auto", "vulkan")), None, false, Os::Windows), Os::Windows),
        (plan(Auto, None, None, false, Os::Other), Os::Other),
        (plan(Auto, None, None, false, Os::Mac), Os::Mac),
    ] {
        assert_eq!(windows_auto_backends(&p, os, not_listed), None, "{p:?}");
    }
    // Without Vulkan adapters to compare with, System Info still names the Intel default.
    let listed = [cand(INTEL, T::IntegratedGpu, B::Dx12), cand(WARP, T::Cpu, B::Dx12), cand(INTEL, T::IntegratedGpu, B::Gl)];
    let i = pick(&listed, Auto, Os::Windows).unwrap();
    assert_eq!(i, 0);
    assert_eq!(dx12_default_applied(&listed, i, Os::Windows, true), Some("Intel"));
    assert_eq!(dx12_default_applied(&listed, i, Os::Windows, false), None);
}

/// Ruling Intel out requires reading every adapter, including software and Qualcomm entries.
/// An empty successful enumeration also rules Intel out.
#[test]
fn dxgi_scan_rules_out_intel_only_after_all_adapters_are_read() {
    use std::cell::Cell;
    let read = Cell::new(0);
    let vendors = [NVIDIA, AMD, WARP, QUALCOMM_DXGI];
    let scan = vendors.into_iter().map(|vendor| {
        read.set(read.get() + 1);
        Ok::<_, &str>(vendor)
    });
    assert_eq!(has_intel_vendor(scan), Ok(false));
    assert_eq!(read.get(), vendors.len());
    assert_eq!(has_intel_vendor(std::iter::empty::<Result<u32, &str>>()), Ok(false));
}

/// Intel triggers the original probe regardless of adapter ordering. Once found, later
/// adapters cannot change that decision and must not be queried.
#[test]
fn dxgi_scan_finds_intel_alone_or_after_a_discrete_adapter() {
    for vendors in [vec![INTEL], vec![NVIDIA, INTEL], vec![AMD, WARP, INTEL]] {
        let scan = vendors.iter().copied().map(Ok::<_, &str>);
        let after_intel = std::iter::from_fn(|| -> Option<Result<u32, &str>> { panic!("no adapter should be queried after Intel is found") });
        assert_eq!(has_intel_vendor(scan.chain(after_intel)), Ok(true), "vendors: {vendors:?}");
    }
}

/// Enumeration and descriptor errors must propagate even after valid non-Intel adapters;
/// no later entry may hide an inconclusive scan or turn it into a successful partial list.
#[test]
fn dxgi_scan_preserves_errors_instead_of_returning_a_partial_list() {
    for error in ["adapter enumeration", "adapter description"] {
        assert_eq!(has_intel_vendor([Err(error)]), Err(error));
        let scan = [Ok(NVIDIA), Err(error)].into_iter();
        let after_error = std::iter::from_fn(|| -> Option<Result<u32, &str>> { panic!("no adapter should be queried after a detection error") });
        assert_eq!(has_intel_vendor(scan.chain(after_error)), Err(error));
    }
}

/// The non-Intel fast path must never initialize D3D12 or override the automatic backends.
#[test]
fn complete_non_intel_scan_skips_the_d3d12_probe() {
    let auto = plan(Auto, None, None, false, Os::Windows);
    for vendors in [vec![], vec![NVIDIA], vec![AMD, WARP], vec![QUALCOMM_DXGI]] {
        let scan = has_intel_vendor(vendors.iter().copied().map(Ok::<_, &str>));
        let selected =
            windows_auto_backends(&auto, Os::Windows, || dx12_vendors_after_scan(scan, || panic!("a complete non-Intel scan must skip D3D12 initialization")));
        assert_eq!(selected, None, "vendors: {vendors:?}");
    }
}

/// Intel-only and hybrid systems must call the original probe once and preserve its filtered
/// list, including when it rejects a legacy Intel adapter or returns no usable adapters.
#[test]
fn intel_scan_keeps_the_original_d3d12_capability_filter() {
    use std::cell::Cell;
    let auto = plan(Auto, None, None, false, Os::Windows);
    for raw in [vec![INTEL], vec![NVIDIA, INTEL]] {
        // A legacy Intel adapter (e.g. Haswell) can exist in DXGI but be excluded by wgpu.
        // Keep that original answer, rather than treating every DXGI Intel adapter as DX12.
        for filtered in [vec![INTEL, WARP], vec![NVIDIA, WARP], vec![]] {
            let calls = Cell::new(0);
            let selected = windows_auto_backends(&auto, Os::Windows, || {
                let scan = has_intel_vendor(raw.iter().copied().map(Ok::<_, &str>));
                let found = dx12_vendors_after_scan(scan, || {
                    calls.set(calls.get() + 1);
                    filtered.clone()
                });
                assert_eq!(found, filtered, "raw DXGI vendors: {raw:?}");
                found
            });
            assert_eq!(calls.get(), 1, "raw DXGI vendors: {raw:?}");
            let expected = filtered.contains(&INTEL).then_some(wgpu::Backends::DX12 | wgpu::Backends::GL);
            assert_eq!(selected, expected, "raw DXGI vendors: {raw:?}; filtered: {filtered:?}");
        }
    }
}

/// Every detection failure must call the original probe exactly once, whose Intel result
/// alone decides whether Vulkan is excluded, including failures after non-Intel entries.
#[test]
fn detection_errors_keep_the_original_probe_and_its_backend_decision() {
    use std::cell::Cell;
    let auto = plan(Auto, None, None, false, Os::Windows);
    let scans = [
        Err("DXGI factory"),
        has_intel_vendor([Err("adapter enumeration")]),
        has_intel_vendor([Ok(NVIDIA), Err("adapter enumeration")]),
        has_intel_vendor([Ok(AMD), Err("adapter description")]),
    ];
    for scan in scans {
        for filtered in [vec![INTEL], vec![NVIDIA], vec![]] {
            let calls = Cell::new(0);
            let selected = windows_auto_backends(&auto, Os::Windows, || {
                dx12_vendors_after_scan(scan, || {
                    calls.set(calls.get() + 1);
                    filtered.clone()
                })
            });
            assert_eq!(calls.get(), 1, "scan: {scan:?}; filtered: {filtered:?}");
            let expected = filtered.contains(&INTEL).then_some(wgpu::Backends::DX12 | wgpu::Backends::GL);
            assert_eq!(selected, expected, "scan: {scan:?}; filtered: {filtered:?}");
        }
    }
}

/// Compare the guarded and original Intel decisions on real Windows adapters without loading
/// Vulkan. Physical Intel and hybrid configurations still need separate hardware validation.
#[cfg(windows)]
#[test]
fn native_dxgi_fast_path_preserves_the_d3d12_intel_decision() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backend_options.dx12.shader_compiler = dx12_compiler(None, None);
    let original = wgpu_dx12_vendors(&desc);
    let guarded = dx12_vendors(&desc);
    assert_eq!(guarded.contains(&INTEL), original.contains(&INTEL));
}

/// The audited descriptor must match the Windows SDK ABI before GetDesc1 writes into it.
/// Check both pointer widths so the vendor field stays at the documented byte offset.
#[cfg(windows)]
#[test]
fn native_dxgi_adapter_descriptor_matches_the_sdk_layout() {
    use std::mem::{align_of, offset_of, size_of};
    use winsafe::DXGI_ADAPTER_DESC1;
    assert_eq!(offset_of!(DXGI_ADAPTER_DESC1, VendorId), 256);
    assert_eq!(offset_of!(DXGI_ADAPTER_DESC1, DedicatedVideoMemory), 272);
    let (size, alignment, luid, flags) = if size_of::<usize>() == 8 { (312, 8, 296, 304) } else { (296, 4, 284, 292) };
    assert_eq!(size_of::<DXGI_ADAPTER_DESC1>(), size);
    assert_eq!(align_of::<DXGI_ADAPTER_DESC1>(), alignment);
    assert_eq!(offset_of!(DXGI_ADAPTER_DESC1, AdapterLuid), luid);
    assert_eq!(offset_of!(DXGI_ADAPTER_DESC1, flags), flags);
}

#[test]
fn cpu_prefers_software_adapters() {
    use wgpu::{Backend as B, DeviceType as T};
    let a = [cand(INTEL, T::IntegratedGpu, B::Dx12), cand(0x1414, T::Cpu, B::Dx12)];
    assert_eq!(pick(&a, Cpu, Os::Windows), Some(1));
    // No software adapter: still something.
    assert_eq!(pick(&a[..1], Cpu, Os::Windows), Some(0));
}

/// #1337: on Linux with NVIDIA, the only GL adapter (NVIDIA's EGL) can't present, so CPU mode
/// found no adapter and never started. GL still wins whenever it can present.
#[test]
fn cpu_on_linux_falls_back_to_vulkan_only_when_gl_cannot_present() {
    use wgpu::{Backend as B, DeviceType as T};
    const NVIDIA: u32 = 0x10de;
    let llvmpipe = cand(0x10005, T::Cpu, B::Gl);
    let nvidia_gl = cand(NVIDIA, T::DiscreteGpu, B::Gl);
    let nvidia_vk = cand(NVIDIA, T::DiscreteGpu, B::Vulkan);
    let lavapipe = cand(0x10005, T::Cpu, B::Vulkan);
    // GL presents: same choice as GL-only, software first, then hardware GL over any Vulkan.
    assert_eq!(pick(&[nvidia_vk, lavapipe, llvmpipe], Cpu, Os::Other), Some(2));
    assert_eq!(pick(&[nvidia_vk, lavapipe, nvidia_gl], Cpu, Os::Other), Some(2));
    // GL can't present: Vulkan for the window, software first.
    let mut gl = nvidia_gl;
    gl.surface_ok = false;
    assert_eq!(pick(&[gl, nvidia_vk, lavapipe], Cpu, Os::Other), Some(2));
    assert_eq!(pick(&[gl, nvidia_vk], Cpu, Os::Other), Some(1));
    // Other backends rank as before.
    assert_eq!(pick(&[nvidia_gl, nvidia_vk], Auto, Os::Other), Some(1));
}

/// #5191, #1788: a Windows VM offers VMware's SVGA3D over GL (`Other`) and WARP (`Cpu`, DX12).
/// GL drew a black window; WARP works. GL stays the last resort.
#[test]
fn windows_auto_prefers_warp_over_gl() {
    use wgpu::{Backend as B, DeviceType as T};
    let svga_gl = cand(0x15ad, T::Other, B::Gl);
    let warp = cand(0x1414, T::Cpu, B::Dx12);
    assert_eq!(pick(&[svga_gl, warp], Auto, Os::Windows), Some(1));
    assert_eq!(pick(&[cand(INTEL, T::IntegratedGpu, B::Gl), warp], Auto, Os::Windows), Some(1));
    assert_eq!(pick(&[svga_gl], Auto, Os::Windows), Some(0));
    // Elsewhere GL keeps its rank.
    assert_eq!(pick(&[svga_gl, warp], Auto, Os::Other), Some(0));
}

#[test]
fn adapters_must_present_even_when_none_support_the_surface() {
    let mut a = cand(INTEL, wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Dx12);
    a.surface_ok = false;
    assert_eq!(pick(&[a], Auto, Os::Windows), None);
    assert_eq!(pick(&[a], Cpu, Os::Windows), None);
}

#[test]
fn explicit_policy_overrides_legacy_cpu_backend() {
    assert_eq!(plan_with_mode(Cpu, RenderingMode::Gpu, None, None, false, Os::Mac).backend, Auto);
    assert_eq!(plan_with_mode(Metal, RenderingMode::Cpu, None, None, false, Os::Mac).backend, Cpu);
    assert_eq!(plan_with_mode(Auto, RenderingMode::Gpu, None, None, true, Os::Mac).backend, Cpu);
}

#[test]
fn marker_round_trip_and_lenient_parse() {
    let m =
        Marker { backend: "auto".into(), adapter: "A \"quoted\" GPU".into(), adapter_backend: "vulkan".into(), driver: "1.2".into(), version: "0.1".into() };
    assert_eq!(Marker::parse(&m.to_json()), m);
    assert_eq!(Marker::parse(""), Marker::default());
    assert_eq!(Marker::parse("[1,2]").tried(), Some(Auto));
    assert_eq!(Marker::parse(r#"{"backend": 7}"#).tried(), Some(Auto));
    assert_eq!(Marker::parse(r#"{"backend": "env:dx12"}"#).tried(), None);
    let long = format!(r#"{{"adapter": "{}"}}"#, "x".repeat(10_000));
    assert_eq!(Marker::parse(&long).adapter.len(), 256);
}

#[test]
fn a_failed_start_keeps_its_marker_only_when_a_safer_backend_exists() {
    // GPU backends move down the chain on the next start.
    assert!(keep_marker_after_error(&plan(Auto, None, None, false, Os::Other), Os::Other));
    assert!(keep_marker_after_error(&plan(Gl, None, None, false, Os::Other), Os::Other));
    assert!(keep_marker_after_error(&plan(Dx12, None, None, false, Os::Windows), Os::Windows));
    assert!(keep_marker_after_error(&plan(Auto, None, None, false, Os::Mac), Os::Mac));
    // The CPU path is the end of every chain, including the `--safe-gpu` retry.
    for os in [Os::Windows, Os::Mac, Os::Other] {
        assert!(!keep_marker_after_error(&plan(Cpu, None, None, false, os), os));
        assert!(!keep_marker_after_error(&plan(Auto, None, None, true, os), os));
    }
    // `WGPU_BACKEND` is the user's choice; no plan reads its marker.
    assert!(!keep_marker_after_error(&plan(Auto, None, Some("vulkan"), false, Os::Other), Os::Other));
}

/// A failed CPU start (no usable GL adapter under XWayland) left a `cpu` marker, so every
/// later start was planned on CPU and failed the same way until the marker was deleted by hand.
#[test]
fn a_failed_cpu_start_does_not_pin_later_starts() {
    let dir = temp_dir("cpu-error");
    let (_, s) = Sentinel::begin(&dir);
    let mut s = s.expect("sentinel");
    let failed = plan(Auto, None, None, true, Os::Other);
    s.write(Marker { backend: failed.backend.name().into(), ..Default::default() }).unwrap();
    // eframe returned an error: what `main` does with the marker.
    if keep_marker_after_error(&failed, Os::Other) {
        drop(s);
    } else {
        s.finish();
    }
    let (prev, _s) = begin_when_unlocked(&dir);
    assert_eq!(prev, Previous::Clean);
    assert_eq!(plan(Auto, prev.crashed(), None, false, Os::Other).backend, Auto);
    let _ = std::fs::remove_dir_all(&dir);
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("photocraft-gpu-startup-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// `Sentinel::begin`, called again up to 50 times, 10 ms apart, while it returns
/// `Previous::Busy`. Other tests in this binary spawn processes: between fork and exec a child
/// briefly shares the marker's flock, so `begin` can see the lock as busy just after a test
/// drops its sentinel.
fn begin_when_unlocked(dir: &Path) -> (Previous, Option<Sentinel>) {
    let (mut prev, mut s) = Sentinel::begin(dir);
    for _ in 0..50 {
        if prev != Previous::Busy {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        (prev, s) = Sentinel::begin(dir);
    }
    (prev, s)
}

#[test]
fn sentinel_detects_a_crash_and_clears_on_success() {
    let dir = temp_dir("cycle");
    // First launch: nothing left behind.
    let (prev, s) = Sentinel::begin(&dir);
    assert_eq!(prev, Previous::Clean);
    let mut s = s.expect("sentinel");
    s.write(Marker { backend: "auto".into(), ..Default::default() }).unwrap();
    s.write(Marker { backend: "auto".into(), adapter: "GPU".into(), adapter_backend: "vulkan".into(), ..Default::default() }).unwrap();
    // While it is starting, a second instance sees it busy, not crashed.
    let (busy, none) = Sentinel::begin(&dir);
    assert_eq!(busy, Previous::Busy);
    assert!(none.is_none());
    // The process dies in the driver: the lock goes, the marker stays.
    drop(s);
    let (prev, s) = begin_when_unlocked(&dir);
    let m = prev.crashed().cloned().expect("crash detected");
    assert_eq!((m.adapter.as_str(), m.tried()), ("GPU", Some(Vulkan)));
    // This start succeeds: the next one finds nothing.
    let mut s = s.expect("sentinel");
    s.write(Marker { backend: "dx12".into(), ..Default::default() }).unwrap();
    s.finish();
    assert!(!dir.join(MARKER_FILE).exists());
    let (prev, _s) = Sentinel::begin(&dir);
    assert_eq!(prev, Previous::Clean);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn begin_when_unlocked_waits_for_a_briefly_held_lock() {
    let dir = temp_dir("shared-lock");
    let (_, s) = Sentinel::begin(&dir);
    let mut s = s.expect("sentinel");
    s.write(Marker { backend: "vulkan".into(), ..Default::default() }).unwrap();
    // After the start dies, a second handle on the marker holds the lock for 50 ms, as a
    // spawned child's copy of the descriptor does until the child calls exec.
    let held = File::open(dir.join(MARKER_FILE)).unwrap();
    drop(s);
    held.lock().unwrap();
    assert_eq!(Sentinel::begin(&dir).0, Previous::Busy);
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(50));
        held.unlock().unwrap();
    });
    let (prev, s) = begin_when_unlocked(&dir);
    release.join().unwrap();
    assert_eq!(prev.crashed().map(|m| m.backend.as_str()), Some("vulkan"));
    s.expect("sentinel").finish();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn returned_non_graphics_errors_do_not_trigger_backend_recovery() {
    let cases = [
        ("success", Ok(()), false),
        ("app-error", Err(eframe::Error::AppCreation(Box::new(std::io::Error::other("app setup failed")))), false),
        ("gpu-error", Err(eframe::Error::Wgpu(egui_wgpu::WgpuError::CustomNativeAdapterSelectionError("no adapter".into()))), true),
    ];
    for (name, result, keep) in cases {
        let dir = temp_dir(name);
        let (_, s) = Sentinel::begin(&dir);
        let mut s = s.expect("sentinel");
        s.write(Marker { backend: "vulkan".into(), ..Default::default() }).unwrap();
        if keep_marker_after_run(&result) {
            drop(s);
        } else {
            s.finish();
        }
        let (previous, s) = begin_when_unlocked(&dir);
        assert_eq!(previous.crashed().is_some(), keep, "{name}: {result:?}");
        if !keep {
            assert_eq!(plan(Vulkan, previous.crashed(), None, false, Os::Other).backend, Vulkan);
        }
        s.expect("sentinel").finish();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn unwritable_config_dir_is_not_fatal() {
    let dir = temp_dir("file");
    std::fs::create_dir_all(dir.parent().unwrap()).unwrap();
    std::fs::write(&dir, b"not a directory").unwrap();
    let (prev, s) = Sentinel::begin(&dir.join("sub"));
    assert_eq!(prev, Previous::Clean);
    assert!(s.is_none());
    let _ = std::fs::remove_file(&dir);
}

#[test]
fn prefs_are_read_leniently() {
    let dir = temp_dir("prefs");
    let read = |json: &str| rendering_prefs(&launch_performance(&dir, json));
    assert_eq!(rendering_prefs(&default_performance()), (Auto, RenderingMode::Auto));
    assert_eq!(read(r#"{"performance": {"gpuBackend": "dx12", "useGpu": false}, "interface": {}}"#), (Dx12, RenderingMode::Cpu));
    assert_eq!(read(r#"{"performance": {"gpuBackend": "quantum"}}"#), (Auto, RenderingMode::Auto));
    assert_eq!(read(r#"{"performance": {"useGpu": false, "renderingMode": "gpu"}}"#), (Auto, RenderingMode::Gpu));
    assert_eq!(read("{not json"), (Auto, RenderingMode::Auto));
    let _ = std::fs::remove_dir_all(&dir);
}

/// #712: never a `dxcompiler.dll` found through the DLL search path (current directory, PATH).
#[test]
fn dx12_compiler_is_fxc_or_dxc_beside_the_exe() {
    use wgpu::Dx12Compiler as C;
    let dir = temp_dir("dxc");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(matches!(dx12_compiler(None, None), C::Fxc));
    assert!(matches!(dx12_compiler(None, Some(&dir)), C::Fxc));
    std::fs::write(dir.join("dxcompiler.dll"), b"MZ").unwrap();
    let expected = dir.join("dxcompiler.dll");
    assert!(matches!(dx12_compiler(None, Some(&dir)), C::DynamicDxc { dxc_path } if Path::new(&dxc_path) == expected));
    // An explicit WGPU_DX12_COMPILER wins; an unknown value is ignored.
    assert!(matches!(dx12_compiler(Some(" FXC "), Some(&dir)), C::Fxc));
    assert!(matches!(dx12_compiler(Some("dxc"), None), C::DynamicDxc { dxc_path } if dxc_path == "dxcompiler.dll"));
    assert!(matches!(dx12_compiler(Some("quantum"), None), C::Fxc));
    let _ = std::fs::remove_dir_all(&dir);

    // The app's setup replaces wgpu's default (`Auto`: DXC by name from the search path).
    let mut setup = egui_wgpu::WgpuSetup::without_display_handle();
    let plan = plan(Auto, None, None, false, Os::Windows);
    configure(&mut setup, &plan, Os::Windows, None, Arc::new(Mutex::new(None)), Arc::default());
    let egui_wgpu::WgpuSetup::CreateNew(create) = &setup else { panic!("a new instance") };
    if std::env::var_os("WGPU_DX12_COMPILER").is_none() {
        let safe = match &create.instance_descriptor.backend_options.dx12.shader_compiler {
            C::Fxc => true,
            C::DynamicDxc { dxc_path } => Path::new(dxc_path).is_absolute(),
            C::StaticDxc | C::Auto => false,
        };
        assert!(safe, "{:?}", create.instance_descriptor.backend_options.dx12.shader_compiler);
    }
}

#[test]
fn intel_macs_skip_the_indirect_validation_shaders() {
    // Metal's compiler crashed on them on Intel Iris Pro, losing the device in every mode (#3107).
    assert!(skips_indirect_validation(Os::Mac, true));
    // Apple silicon, Windows and Linux keep wgpu's validation.
    for (os, intel) in [(Os::Mac, false), (Os::Windows, true), (Os::Other, true), (Os::Other, false)] {
        assert!(!skips_indirect_validation(os, intel), "{os:?} intel={intel}");
    }
    for (os, safe_gpu) in [(Os::Windows, false), (Os::Other, true), (Os::Other, false)] {
        let mut setup = egui_wgpu::WgpuSetup::without_display_handle();
        let egui_wgpu::WgpuSetup::CreateNew(before) = &setup else { panic!("a new instance") };
        let before = before.instance_descriptor.flags;
        configure(&mut setup, &plan(Auto, None, None, safe_gpu, os), os, None, Arc::new(Mutex::new(None)), Arc::default());
        let egui_wgpu::WgpuSetup::CreateNew(create) = &setup else { panic!("a new instance") };
        assert_eq!(create.instance_descriptor.flags, before, "{os:?}: flags untouched");
    }
    if cfg!(target_arch = "x86_64") && std::env::var_os("WGPU_VALIDATION_INDIRECT_CALL").is_none() {
        let mut setup = egui_wgpu::WgpuSetup::without_display_handle();
        configure(&mut setup, &plan(Auto, None, None, false, Os::Mac), Os::Mac, None, Arc::new(Mutex::new(None)), Arc::default());
        let egui_wgpu::WgpuSetup::CreateNew(create) = &setup else { panic!("a new instance") };
        assert!(!create.instance_descriptor.flags.contains(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL));
    }
}

/// #12401: a start that ends without a driver crash clears its marker, or puts back the one a
/// crashed previous start left, so the next start still steps past that backend.
#[test]
fn a_start_ended_without_a_crash_releases_its_marker() {
    for previous in [None, Some(crashed("auto", "vulkan"))] {
        let dir = temp_dir(if previous.is_some() { "release-previous" } else { "release-clean" });
        let (_, s) = Sentinel::begin(&dir);
        let mut s = s.expect("sentinel");
        s.write(Marker { backend: "gl".into(), ..Default::default() }).unwrap();
        let shared: SharedSentinel = Arc::new(Mutex::new(Some(s)));
        release_without_crash(&shared, previous.as_ref());
        assert!(shared.lock().unwrap().is_none(), "the sentinel is released");
        let (prev, s) = begin_when_unlocked(&dir);
        assert_eq!(prev.crashed(), previous.as_ref(), "not this start's gl marker");
        s.expect("sentinel").finish();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The child process of [`termination_signals_are_not_graphics_crashes`]: with
/// `PHOTOCRAFT_TEST_TERMINATION_DIR` set it starts as the app does (marker written, signals taken
/// over), says so on stdout and waits to be signalled. Without it, it does nothing.
#[cfg(target_os = "linux")]
#[test]
fn termination_child() {
    let Some(dir) = std::env::var_os("PHOTOCRAFT_TEST_TERMINATION_DIR") else { return };
    let dir = PathBuf::from(dir);
    let (previous, s) = Sentinel::begin(&dir);
    let mut s = s.expect("sentinel");
    s.write(Marker { backend: "auto".into(), adapter: "Mesa Intel(R) Iris(R) Graphics 5100".into(), adapter_backend: "gl".into(), ..Default::default() })
        .unwrap();
    let shared: SharedSentinel = Arc::new(Mutex::new(Some(s)));
    let taken = if std::env::var_os("PHOTOCRAFT_TEST_TERMINATION_FAIL_INT").is_some() {
        release_on_termination_with(shared, previous.crashed().cloned(), |signals, signal| {
            if signal == async_signal::Signal::Int {
                return Err(std::io::Error::other("SIGINT registration failed in the test"));
            }
            signals.add_signals([signal])
        })
    } else {
        release_on_termination(shared, previous.crashed().cloned())
    };
    println!("ready taken={taken}");
    std::thread::sleep(std::time::Duration::from_secs(30));
    panic!("not signalled");
}

/// #12401: SIGTERM, SIGINT or SIGHUP before the first frames clear the marker (the process still
/// ends, with 128 + the signal's number), or put back a crashed previous start's; SIGKILL, which
/// can't be caught, still leaves this start's marker as a crash does.
#[cfg(target_os = "linux")]
#[test]
fn termination_signals_are_not_graphics_crashes() {
    use std::io::BufRead;
    /// Kills the child if an assertion fails before it ended.
    struct Reap(std::process::Child);
    impl Drop for Reap {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    // `ignored`: the signals the child starts with ignored, as `nohup` starts it with SIGHUP ignored
    // (kept across `exec`). Returns the child and whether it took the signals over.
    let start_with = |dir: &Path, ignored: &str, fail_int: bool| -> (Reap, bool) {
        let exe = std::env::current_exe().unwrap();
        let args = ["--exact", "gpu_startup::tests::termination_child", "--nocapture", "--test-threads=1"];
        use async_signal::Signal::{Hup, Int, Term};
        let reset = [("HUP", Hup), ("INT", Int), ("TERM", Term)]
            .into_iter()
            .any(|(name, signal)| inherited_ignored(signal) && !ignored.split_ascii_whitespace().any(|ign| ign == name));
        let mut command = if reset {
            // A shell cannot undo signals inherited ignored; GNU env can reset them before exec.
            let mut env = std::process::Command::new("env");
            env.arg("--default-signal=HUP,INT,TERM");
            if !ignored.is_empty() {
                env.arg("sh");
            }
            env
        } else if !ignored.is_empty() {
            std::process::Command::new("sh")
        } else {
            std::process::Command::new(&exe)
        };
        if !ignored.is_empty() {
            command.args(["-c", &format!("trap '' {ignored}; exec \"$0\" \"$@\"")]);
        }
        if reset || !ignored.is_empty() {
            command.arg(exe);
        }
        command.args(args);
        if fail_int {
            command.env("PHOTOCRAFT_TEST_TERMINATION_FAIL_INT", "1");
        } else {
            command.env_remove("PHOTOCRAFT_TEST_TERMINATION_FAIL_INT");
        }
        let child =
            command.env("PHOTOCRAFT_TEST_TERMINATION_DIR", dir).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn().unwrap();
        let mut child = Reap(child);
        let mut out = std::io::BufReader::new(child.0.stdout.take().unwrap());
        let mut line = String::new();
        while out.read_line(&mut line).unwrap() > 0 && !line.contains("ready") {
            line.clear();
        }
        assert!(line.contains("ready"), "the child started");
        (child, line.contains("taken=true"))
    };
    let start = |dir: &Path, ignore_hup: bool| -> Reap {
        let (child, taken) = start_with(dir, if ignore_hup { "HUP" } else { "" }, false);
        assert!(taken, "the signals are taken over");
        child
    };
    let send = |child: &Reap, signal: &str| {
        let sent = std::process::Command::new("kill").args([&format!("-{signal}"), &child.0.id().to_string()]).status().expect("the kill command");
        assert!(sent.success());
    };
    let run = |dir: &Path, signal: &str| -> std::process::ExitStatus {
        let mut child = start(dir, false);
        send(&child, signal);
        child.0.wait().unwrap()
    };
    use std::os::unix::process::ExitStatusExt;
    for (signal, number) in [("TERM", 15), ("INT", 2), ("HUP", 1)] {
        let dir = temp_dir(&format!("signal-{signal}"));
        assert_eq!(run(&dir, signal).code(), Some(128 + number), "SIG{signal} ends the process");
        assert_eq!(begin_when_unlocked(&dir).0, Previous::Clean, "SIG{signal} is not a crash");
        // After a real crash on Vulkan, a signalled start on GL keeps the Vulkan crash on record.
        let (_, s) = Sentinel::begin(&dir);
        let mut s = s.expect("sentinel");
        s.write(crashed("auto", "vulkan")).unwrap();
        drop(s);
        run(&dir, signal);
        assert_eq!(begin_when_unlocked(&dir).0.crashed(), Some(&crashed("auto", "vulkan")), "SIG{signal} after a crash");
        let _ = std::fs::remove_dir_all(&dir);
    }
    // Started with SIGHUP ignored (`nohup`), a closed terminal leaves it running; SIGTERM still
    // releases the marker.
    let dir = temp_dir("signal-nohup");
    let mut child = start(&dir, true);
    send(&child, "HUP");
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(child.0.try_wait().unwrap().is_none(), "an ignored SIGHUP stays ignored");
    send(&child, "TERM");
    assert_eq!(child.0.wait().unwrap().code(), Some(128 + 15));
    assert_eq!(begin_when_unlocked(&dir).0, Previous::Clean, "SIGTERM after an ignored SIGHUP");
    let _ = std::fs::remove_dir_all(&dir);
    // Started with all three ignored, nothing is taken over (reported as such) and none of them
    // ends the process.
    let dir = temp_dir("signal-all-ignored");
    let (child, taken) = start_with(&dir, "HUP INT TERM", false);
    assert!(!taken, "no signal is taken over when all were inherited ignored");
    for signal in ["HUP", "INT", "TERM"] {
        send(&child, signal);
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut child = child;
    assert!(child.0.try_wait().unwrap().is_none(), "ignored signals stay ignored");
    drop(child);
    let _ = std::fs::remove_dir_all(&dir);
    // If adding SIGINT fails after SIGTERM was already registered, SIGTERM still cleans up
    // and SIGINT still has its default disposition.
    for (signal, number) in [("TERM", 15), ("INT", 2)] {
        let dir = temp_dir(&format!("signal-partial-{signal}"));
        let (mut child, taken) = start_with(&dir, "", true);
        assert!(taken, "the successful registrations are kept");
        send(&child, signal);
        let status = child.0.wait().unwrap();
        let (previous, sentinel) = begin_when_unlocked(&dir);
        if signal == "TERM" {
            assert_eq!(status.code(), Some(128 + number));
            assert_eq!(previous, Previous::Clean);
        } else {
            assert_eq!(status.signal(), Some(number));
            assert!(previous.crashed().is_some());
        }
        sentinel.expect("sentinel").finish();
        let _ = std::fs::remove_dir_all(&dir);
    }
    let dir = temp_dir("signal-KILL");
    assert_eq!(run(&dir, "KILL").signal(), Some(9));
    assert_eq!(begin_when_unlocked(&dir).0.crashed().map(|m| m.adapter_backend.as_str()), Some("gl"), "SIGKILL is still a crash");
    let _ = std::fs::remove_dir_all(&dir);
}

/// #12401: the signals a parent left ignored are read from the `SigIgn` mask (bit n - 1 for n).
#[test]
fn ignored_signals_are_read_from_the_status_mask() {
    let status = "Name:\tphotocraft\nSigBlk:\t0000000000000001\nSigIgn:\t0000000000001001\nSigCgt:\t0000000000000000\n";
    assert!(ignored_in_status(status, 1), "SIGHUP");
    assert!(ignored_in_status(status, 13), "SIGPIPE");
    assert!(!ignored_in_status(status, 2) && !ignored_in_status(status, 15), "SIGINT and SIGTERM");
    assert!(!ignored_in_status(status, 0) && !ignored_in_status(status, 65));
    assert!(!ignored_in_status("SigIgn:\tnot hex\n", 1) && !ignored_in_status("", 1));
}
