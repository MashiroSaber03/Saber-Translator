# Development guide

## Prerequisites

- Rust: `rust-toolchain.toml` names the release CI builds with, and rustup installs it with the web target on first use (`rust-version` in Cargo.toml is the oldest release the sources support, 1.95).
- macOS, Windows or Linux. On Linux, install the windowing, GL and GTK development packages:
  - Debian/Ubuntu: `sudo apt install libxkbcommon-dev libwayland-dev libx11-dev libxrandr-dev libxi-dev libgl1-mesa-dev libgtk-3-dev`
  - Fedora/RHEL: `sudo dnf install libxkbcommon-devel wayland-devel libX11-devel libXrandr-devel libXi-devel mesa-libGL-devel gtk3-devel`
  - Arch: `sudo pacman -S libxkbcommon wayland libx11 libxrandr libxi mesa gtk3`
  - openSUSE: `sudo zypper install libxkbcommon-devel wayland-devel libX11-devel libXrandr-devel libXi-devel Mesa-libGL-devel gtk3-devel`

### Windows source builds

Use the Rust MSVC toolchain and install Visual Studio or Microsoft C++ Build Tools with the
**Desktop development with C++** workload (on Windows on ARM64 / `aarch64-pc-windows-msvc`, such
as NVIDIA RTX Spark, also select **C++ Clang Compiler for Windows** or ensure `clang-cl.exe` is on
`PATH`, as `aws-lc-sys` needs it to assemble ARMv8 crypto routines). Follow Microsoft's
[Rust setup guide](https://learn.microsoft.com/en-us/windows/dev-environment/rust/setup),
then open a new terminal and check `cargo --version` and `rustc --version`.

On Windows 11, Smart App Control can block Cargo, rustc or executables generated during a build.
If a build reports `An Application Control policy has blocked this file. (os error 4551)`
([#1585](https://github.com/storytold/photocraft/issues/1585)), check:

- **Windows Security → App & browser control → Smart App Control settings** for its status.
- **Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity →
  Operational** for the blocked executable and policy, especially on managed machines.

This error indicates an application-control restriction; moving `CARGO_TARGET_DIR` or
reinstalling Rust does not establish that the blocked executable is trusted. See Microsoft's
[Smart App Control FAQ](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions)
for the available controls; there is no per-app exception. On a managed device, ask your
administrator about an approved development environment. If you only want to run PhotoCraft,
use the [packaged Windows release](https://github.com/storytold/photocraft/releases) to avoid
building locally; the downloaded app is still subject to Windows application-control checks.

## Build and run

On Linux and FreeBSD, PhotoCraft keeps its integrated client-side decorated title bar by default (#4439), including desktop-matched buttons. Enabling **System Title Bar** in Preferences switches to the system frame at the next launch: on GNOME/Wayland, winit provides font-free Adwaita controls; on X11, the window manager supplies the frame. Explicit saved choices are respected and Windows/macOS defaults are unchanged.

```sh
cargo run --release -p photocraft -- path/to/image.psd      # desktop app
cargo run --release -p photocraft -- --control 7878 --control-token-file .private/control.token \
  --automation-read-root work --automation-write-root work
cargo test --workspace                                     # everything
cargo xtask test                                           # tests (nextest when installed) + doctests
cargo xtask ci                                             # the CI gate: fmt, clippy, layers, scorecard, tests, panic_hunt, doctests, wasm, i18n report
cargo xtask ci lint                                        # only the gate's steps that need no test build (its lint leg)
cargo xtask stats                                          # tests and lines per crate
cargo xtask parity                                         # Photoshop menu coverage -> docs/parity-checklist.md
```

Image code is slow at `opt-level 0`, so the workspace profile builds dependencies at `opt-level 2`. Use `--release` for anything interactive. Test builds compile ui-egui itself at `opt-level 0` (`[profile.test.package.photocraft-ui-egui]` in `Cargo.toml`): it was one of the biggest test-build units, and its tests run no heavy pixel code of their own.

The dev profile builds PhotoCraft's crates with `debug = "line-tables-only"` and dependencies with no debug info: panic backtraces keep file and line in PhotoCraft code, and test binaries link about twice as fast. To inspect local variables in a debugger, build with `CARGO_PROFILE_DEV_DEBUG=true`.

### Faster local builds

Install [sccache](https://github.com/mozilla/sccache) first, with any wrapper you already have turned off: Cargo runs the wrapper for every compile, so a missing or old one also breaks the install. The `--config` override below turns off a wrapper set in a config file; if your environment sets `RUSTC_WRAPPER`, unset it for the command too, because Cargo prefers it.

```sh
cargo --config "build.rustc-wrapper=''" install sccache --locked
```

Then put these settings in your user-level `~/.cargo/config.toml`, not in the repository, so they apply to every checkout on your machine:

```toml
[build]
rustc-wrapper = "sccache"          # compile cache shared by all your target directories

[target.x86_64-pc-windows-msvc]
linker = "rust-lld"                # ships with the toolchain; CI's Windows jobs link with it too
```

- **Compile cache.** sccache reuses compiled dependencies across target directories, branches and worktrees. It does not cache PhotoCraft's own crates in dev builds, because Cargo builds those incrementally. **On Windows, use sccache 0.20.0 or newer.** Since Rust 1.100, Cargo passes one `-L dependency=` path per built crate, so for crates with many dependencies (`craft`, `photocraft-automation`) the compiler command line goes over Windows' 32,767-character limit. Cargo then passes the arguments in a response file, but older sccache versions expand that file and fail with `os error 206` ([#13543](https://github.com/storytold/photocraft/issues/13543)). Check with `sccache --version`, and upgrade with the install command above. To build once without the wrapper, run `cargo --config "build.rustc-wrapper=''" build ...` (the same quoting works in cmd, PowerShell and POSIX shells). With several worktrees or target directories, also list their roots in `SCCACHE_BASEDIRS` (separated by `;` on Windows, `:` elsewhere; sccache 0.21.0 reads it for each compile, while 0.20 reads it only when its server starts, so run `sccache --stop-server` after changing it there), for example in the `[env]` table of the same file. sccache then omits those paths from its cache keys, so one checkout reuses what another compiled. In one measurement, a second target directory got 212 of 212 compiles from the cache with it, and 175 of 212 without.
- **Linker.** On Windows, rust-lld links the large test binaries and the app faster than `link.exe`; a `photocraft-ui-egui` test rebuild took 25 s instead of 32 s on one machine. The delay-load arguments in `.cargo/config.toml` and the apps' `build.rs` are lld-link options too.
- **Short target path on Windows.** Every `-L` path above starts with the target directory, so a short `CARGO_TARGET_DIR` (CI uses `D:\t`) keeps the command line shorter. A short path alone is not enough for `craft`: you still need a recent sccache or no wrapper.
- **Where the time goes.** `cargo build --timings -p photocraft` writes `cargo-timings/cargo-timing.html` in the target directory, with one bar per crate. After a change in a low-layer crate, the chain `photocraft-algo` → `photocraft-engine-core` → `photocraft-ui-egui` → the app usually decides the wall time, and `photocraft-ui-egui` is the largest step. Splitting it is tracked in [#15701](https://github.com/storytold/photocraft/issues/15701).

### Faster test loops

Most of a `cargo test` run is linking test binaries and running them one after another. While iterating:

```sh
cargo test -p <crate> --lib --tests        # skip examples and doctests (ui-egui has 11 examples)
cargo test -p <crate> --test it <module>:: # one integration-test module (tests/it/<module>.rs)
cargo nextest run --workspace              # parallel across binaries (cargo install cargo-nextest --locked)
cargo test --doc --workspace               # nextest does not run doctests
```

[cargo-nextest](https://nexte.st) runs each test in its own process. `.config/nextest.toml` puts the GPU tests (`photocraft-gpu`, and every test in a module named `gpu_tests` or `<name>_gpu_tests`: the tests that build a wgpu device) in a group of at most 4 at a time, because each process opens its own wgpu device and the in-process `gpu_lock()` no longer serializes them. Every other test runs on the CPU canvas at full parallelism, so a new test that needs a device goes in such a module. On a 32-thread Windows machine the full workspace went from 297 s (`cargo test`) to about 120 s (#2204). Ignored tests run with `cargo nextest run --run-ignored only`. The longest sweeps (`photocraft-testkit`'s `Sweep`) run a quarter of their cases, a different quarter each UTC day; `PHOTOCRAFT_FULL_SWEEP=1` runs all of them, and `PHOTOCRAFT_SWEEP_PART=<n>` replays the part a failing run printed. CI runs it with `--profile ci` (fail-fast, a 10-minute hang timeout), plus `cargo test --doc` for the doctests (#6117); `PHOTOCRAFT_FULL_SWEEP=1 cargo test --workspace` stays the final check before a PR.

### Long matrix tests and CI timings

Nextest's `SLOW` line at 60 seconds is a progress warning, not a sleep or a failed test.
The existing ten-minute hang limit and all GPU concurrency limits remain in force.
The PSD file/bytes import equivalence matrix and swept-block reference comparison each expose
four test functions so nextest can schedule their cases independently. Every formerly selected
case still runs once, with the same assertions. The extrude matrix retains the existing daily
sweep selection; splitting it does not sample fewer cases. PSD temporary directories include the
part number so ordinary `cargo test` can also run the parts concurrently in one process.

For a like-for-like timing comparison, use the CI workflow's `full_sweep` manual input, or set
`PHOTOCRAFT_FULL_SWEEP=1` locally. Compare the complete nextest summary and runner wall time,
not only the longest individual test: partitioning adds scheduling opportunities, not less work.
Keep the same runner, feature set, fonts, and warm/cold build state. No speedup should be claimed
from changing the 60-second warning threshold or omitting tests.

### Shortcut capture without a GPU, and native snapshots

The ordinary `shortcut_capture_tests` check modifier capture, conflicts, restored bindings and
visible labels without starting a GPU renderer. `captured_shortcut_gpu_snapshots` repeats the Ctrl+K
capture assertions at 1x and 2x with a native renderer when `PHOTOCRAFT_SHORTCUT_SNAPSHOTS` names
an output directory. Its `gpu` test name selects the existing Nextest GPU group. It also holds
`photocraft_testkit::gpu_lock`, requires successful rendering and
checks physical image dimensions before saving both PNGs. As with the Camera Raw localization
snapshots, pixel appearance is reviewed from the saved images rather than a golden-image test.

On a native host with a working wgpu adapter, capture the two images into a fresh directory:

```sh
(
    set -eu
    shortcut_snapshots="$(mktemp -d)"
    PHOTOCRAFT_SHORTCUT_SNAPSHOTS="$shortcut_snapshots" cargo test -p photocraft-ui-egui --lib \
        prefs::prefs_ui::shortcut_capture_tests::captured_shortcut_gpu_snapshots -- --exact
    test -s "$shortcut_snapshots/ctrl-k-1x.png"
    test -s "$shortcut_snapshots/ctrl-k-2x.png"
    printf 'Review the shortcut row and conflict message in %s\n' "$shortcut_snapshots"
)
```

The file checks intentionally reject a successful zero-test selection. Keep the fresh directory
until both scales have been inspected: the row must show the captured shortcut without a stray ControlLeft
key name, and the conflict message must remain readable. Rendering and file-write failures fail
the opted-in test; an unset variable leaves the ordinary behavior tests available without a GPU.
After review, remove only the two generated PNGs and their owned temporary directory. The same
Rust test and variable work on Windows with the native shell's environment-variable syntax.

**GPU tests without a GPU.** Linux CI uses the shared `craft-common-actions` gate with Mesa's Vulkan driver installed. The gate builds the tests once into a nextest archive (`cargo xtask ci archive`) and runs them in shards from it (`cargo xtask ci tests`). One shard first runs the configured `gpu` group, with `WGPU_BACKEND=vulkan` and the lavapipe ICD explicitly selected by `scripts/ci-test-shard.sh`, and pipes its output through `python3 scripts/ci-gpu-lavapipe.py`; then it runs a smaller share of the remaining tests, which the other shards split. The script reads that output from standard input, requires Vulkan parity evidence in it and rejects authored skips, except the documented software-adapter timing exceptions. xtask reads the group's filter from `.config/nextest.toml`, so no second filter needs maintaining. To run locally on Linux, install `mesa-vulkan-drivers libvulkan1`, build an archive and run `scripts/ci-test-shard.sh --gpu-shard` with `NEXTEST_ARCHIVE_FILE`, `GATE_SHARD=1` and `GATE_SHARDS=2` set, as the gate does. Windows uses WARP; this check does not certify Windows skip coverage.

## Fonts (craft-fonts)

Font assets shared by the Crafting Apps live in [storytold/craft-fonts](https://github.com/storytold/craft-fonts), never in this repo: don't commit font files here (Inter and JetBrains Mono in `assets/fonts/` are the only exceptions; new fonts go to craft-fonts).

craft-fonts is an **optional build input**, never a Cargo dependency:

```sh
git clone https://github.com/storytold/craft-fonts ../craft-fonts
CRAFT_FONTS_DIR="$PWD/../craft-fonts" cargo run --release -p photocraft
CRAFT_FONTS_DIR="$PWD/../craft-fonts" cargo test --workspace     # runs the Japanese font tests too
```

- Use an absolute path (`$PWD/...`): `build.rs` runs in `crates/text`, so a relative `CRAFT_FONTS_DIR` would resolve from there.
- `crates/text/build.rs` reads `$CRAFT_FONTS_DIR/fonts/manifest.txt` and embeds the fonts as `photocraft_text::CRAFT_FONTS` (`crates/text/src/craft_fonts.rs`). Unset, `CRAFT_FONTS` is empty and the build is unchanged. A bad path is a build warning, or an error with `CRAFT_FONTS_REQUIRED=1` (release builds set both).
- **UI:** the Japanese fonts (BIZ UDPGothic Regular first) are the first Japanese fallback in the lazy CJK loader (`crates/ui-egui/src/cjk_fonts.rs`), ahead of the system Japanese fonts and in the same locale script order, appended last to every egui family with the usual baseline alignment.
- **Type tool:** the text engine registers them in `FontDb::new` (so also with no system fonts) and puts them first in the Japanese slot of the locale-ordered fallback list: BIZ UDPGothic for sans runs, Shippori Mincho / BIZ UDMincho for serif runs.
- **Web:** the wasm32 build never embeds craft-fonts, even with `CRAFT_FONTS_DIR` set: measured on 2026-10-06, the UI face alone took the release wasm from 24.19 MB to 28.87 MB, over the 24 MiB gate in `packaging/web/package.sh`. Instead it loads fonts served next to it, on demand: `fonts/manifest.txt` beside `index.html`, in craft-fonts' manifest format (`crates/text/src/served.rs`; hosting: `packaging/web/README.md` › Fonts). `PHOTOCRAFT_WEB_FONTS_DIR="$PWD/../craft-fonts" packaging/web/package.sh` puts craft-fonts there. Served families are in the font menus and are fetched when picked or when a document's text needs them; they aren't in the script fallback list yet, so Japanese text set in a Latin font still needs a Japanese font picked (#1615).
- Tests that need the fonts skip with a message when `CRAFT_FONTS` is empty; CI's Linux gate and Windows test legs build with `CRAFT_FONTS_DIR` set and `CRAFT_FONTS_REQUIRED=1`, so they run there. Desktop releases check out craft-fonts at the commit pinned in `.github/workflows/release.yml` (`CRAFT_FONTS_REF`; ci.yml pins the same commit) and ship each font's `OFL.txt` as `OFL-<family>.txt`.

## Translations (craft-i18n)

The interface catalogs live in [storytold/craft-i18n](https://github.com/storytold/craft-i18n) (`locales/<code>/common.tsv`, shared by the Crafting Apps, and `photocraft.tsv`), never in this repo. Like craft-fonts it is an **optional build input**, never a Cargo dependency; `craft-i18n.rev` pins the commit CI, releases and the flatpak manifests use:

```sh
git clone https://github.com/storytold/craft-i18n ../craft-i18n
git -C ../craft-i18n checkout "$(tr -d '[:space:]' < craft-i18n.rev)"
CRAFT_I18N_DIR="$PWD/../craft-i18n" cargo run --release -p photocraft
```

- Use an absolute path: `crates/ui-egui/build.rs` embeds every locale with a `photocraft.tsv` (and its `common.tsv`) as `CRAFT_I18N`, read through the `craft-i18n` crate (`crates/ui-egui/src/i18n.rs`). Unset, `CRAFT_I18N` is empty and the interface is English only; a bad path is a build warning, or an error with `CRAFT_I18N_REQUIRED=1` (CI and release builds set both, through craft-common-actions' `checkout-craft-i18n`).
- The web build embeds the same catalogs, raw: they ship inside the gzipped wasm parts (`packaging/web/package.sh`), so only the download grows with them.
- Tests that need a translation skip with a note when `CRAFT_I18N` is empty; CI builds with it, so they run there.
- A PR here adds English only; translations are added in craft-i18n and reach PhotoCraft when `craft-i18n.rev` moves (a test keeps both flatpak manifests on the same commit). `cargo xtask i18n-report` lists what each language lacks.

## One instance per user

On Windows and Linux the first PhotoCraft holds an exclusive lock on `instance.lock` in the config directory (0600 on Unix, narrowed on the next start if an earlier version left it readable; the directory is 0700 when single-instance creates it) and listens on a loopback port named in `instance.json` (with a fresh 256-bit token; the file is 0600 on Unix). Inside a Flatpak it listens on a Unix socket instead, `$XDG_RUNTIME_DIR/app/<app id>/instance.sock` (0600), because Flatpak isolates each sandbox's network namespace, loopback included, unless the app is granted `--share=network`, while that runtime directory is shared by all sandboxes of the app (#1540); the lock, token and protocol are the same. A later launch hands its file arguments there and exits, so files opened from Explorer or a file manager become tabs in the running window (#3708). The primary answers `ok` only once its UI has taken the files; a launch that gets anything else (the primary is starting, hung or closing) keeps retrying the lock for up to 10 s, becoming the primary itself once the old one lets go, and then starts a separate instance, so a file is never acknowledged and lost. When the event loop ends (and before the CPU-compatibility relaunch) the primary refuses new files, removes its `instance.json` (only while it still names this process) and then frees the lock. It applies only with the per-user settings folder: a portable copy (`PhotoCraftData` beside the executable) or `PHOTOCRAFT_CONFIG_DIR` may be shared between users, so those launches run separately. So do `--new-instance` (or `PHOTOCRAFT_NEW_INSTANCE=1`), every `--control` launch, and launches given a per-process option (`--safe-gpu`, `--present-mode`, `--frame-latency`, `--stroke-trace`, `--in-window-menus`, `--automation-*-root`). The CPU-compatibility relaunch is the exception: the `--safe-gpu` it adds itself (it also sets `PHOTOCRAFT_GPU_STARTUP_FAILURE`) doesn't count, so the relaunch takes over as the primary from the launch that failed; a `--safe-gpu` a person passes still runs separately. A `cargo run` while an installed PhotoCraft is running forwards to it: pass `--new-instance` or set `PHOTOCRAFT_CONFIG_DIR`. macOS gets the same behaviour from LaunchServices (`apple_events.rs`). On native Wayland the running window can't bring itself forward (that takes the launcher's `XDG_ACTIVATION_TOKEN`, and winit 0.30 can't activate an existing window with one), so it asks for attention instead and the taskbar highlights it; X11, XWayland and Windows bring it to the front. Code: `apps/photocraft/src/single_instance.rs`.

## Graphics startup and device loss

`--safe-gpu` starts with the CPU renderer for one launch (no GPU canvas; a software adapter for the window where the platform has one: WARP on Windows, llvmpipe over GL on Linux). Before creating the wgpu device the app writes and locks `gpu-starting.json` in the config directory; it clears it once the first frames have rendered. A launch that finds an unlocked marker knows the previous start died inside the graphics driver (#4) and uses the next safer backend (Windows: Vulkan → DX12 → CPU; Linux: Vulkan → GL → CPU; macOS: Metal → CPU), remembering a working hardware backend in `performance.gpuBackend` (Preferences › Performance › GPU Backend, with **Reset GPU Backend**). CPU recovery is temporary until **Keep Using CPU** is chosen in the recovery dialog; dismissing the dialog or quitting without a choice preserves the previous GPU preference (#3483). With `auto`, Intel and Qualcomm (Windows on ARM) adapters on Windows use DX12; when DXGI lists an Intel adapter, the app creates its wgpu instance with DX12 and GL only, so the first start doesn't load the Intel Vulkan driver, and a discrete GPU beside the Intel one also runs on DX12. Help › System Info shows the adapter, backend, driver and fallback state.

On Linux, on a machine with several GPUs (say an eGPU, a discrete laptop GPU and an iGPU), `auto` takes the first discrete adapter the driver lists; choose another in Preferences › Performance › Advanced › GPU adapter (`performance.gpuAdapter`, Linux; a case-insensitive piece of the adapter's name, empty is automatic), or for one launch with `PHOTOCRAFT_GPU_ADAPTER=nvidia`. An adapter that is missing or can't present to the window falls back to the automatic choice, with a note in System Info.

On DX12 the shader compiler is FXC (`d3dcompiler_47.dll`, part of Windows), or a `dxcompiler.dll` placed beside `photocraft.exe`, loaded by its full path. wgpu's default looks `dxcompiler.dll` up by name, which reaches the current directory and `PATH` and loaded other programs' incompatible builds (#712).

Handled windowing and app initialization errors clear this launch's startup marker, restoring any
prior crash evidence. For example, a Linux launch without `DISPLAY` or `WAYLAND_DISPLAY` does not
change the next launch's graphics backend. Renderer initialization errors and driver crashes still
keep the marker for recovery.

If the device is lost while running (#243), every GPU entry point checks the device's health flag first, the canvas switches to the CPU compositor for the rest of the session and a notice says "GPU device was lost; using the CPU renderer." `ui.gpu.simulateLoss` triggers this path from the control channel.

The window itself draws with the same device (or, with the CPU canvas, one it watches), and nothing can draw it once wgpu reports that device lost, for example after a driver reset while the PC slept (#3438). A frame with shapes then panicked inside egui-wgpu ("Failed to create staging buffer", #1215). A frame without any froze the window, and the close button opened an unsaved-changes prompt nobody could see. `gpu_status::check_window` polls the device each frame. Once wgpu reports it lost, frames draw nothing, every unsaved document is written to crash recovery (`Services::flush_autosaves` waits for the writes), and the app closes; the next launch reopens them. `ui.gpu.simulateLoss {destroy: true}` destroys the real device to test this path.

Automatic startup on Windows first scans DXGI vendor IDs. A complete scan without Intel skips
the D3D12 capability probe. Finding Intel, or any factory, enumeration or adapter-description
error, retains the original wgpu probe and its capability filtering before deciding whether to
exclude Vulkan. This keeps legacy Intel and mixed-GPU behavior while avoiding device creation
just to identify vendors on other systems.

## Logs

Native pixel residency, RAM limits and scratch failure recovery are described in
[`scratch-disks.md`](scratch-disks.md). Control `ui.inspect` includes `scratch` counters and
the `memory` sample, effective allowances and current working reservations.

The desktop app writes its `log` records to standard error and to `logs/photocraft.log` in the settings directory (Linux `~/.config/photocraft/logs/`, macOS `~/Library/Application Support/Photocraft/logs/`, Windows `%APPDATA%\Photocraft\logs\`, or under `PHOTOCRAFT_CONFIG_DIR` / the portable data folder). A start launched from a desktop menu or the Dock has no terminal, so this file is what to attach to a bug report: GPU startup fallbacks, a lost device and the crash guard's panic report all land there. Each launch moves the previous log to `photocraft.1.log` (and that one to `photocraft.2.log`), so the log of a run that crashed survives the next start. A launch while another PhotoCraft is still running leaves that instance's log where it is and writes its own `photocraft-<pid>.log` next to it (the newest two of those are kept once their instances have exited; the `PhotoCraft <version>, log file <path>` line at startup names the file in use). The file stops growing at 16 MiB. `--version` and command-line errors write no file. A desktop start that fails before any window exists logs the error and, when no terminal, automation client or headless session can report it, shows it in a dialog naming this file (#7643).

By default PhotoCraft's own crates log at `info` and everything else at `warn`. `RUST_LOG` replaces that with env_logger-style directives, for example `RUST_LOG=debug`, `RUST_LOG=warn,photocraft_gpu=trace` or `RUST_LOG=info,wgpu_core=warn`; a directive ending in `*` covers every target starting with it (`photocraft*=debug`). The logger is `apps/photocraft/src/logging.rs`; the web build logs to the browser console instead.

A file dragged in from the desktop logs two lines at `info` (`file_open.rs`; file names are left out): `N file(s) dragged over the window` when the drag reaches the window, and `N file(s) dropped on the window: <target>, pointer known|unknown` when it is released. Neither line means the operating system never offered the files to PhotoCraft: on Windows, a PhotoCraft started with Run as administrator gets nothing from a File Explorer that is not elevated, and a drag from a browser or a zip folder carries no file path. Only the first line means PhotoCraft saw the drag but not the drop. Both lines with no document opened are normal for a drop on the canvas (the file is placed as a layer) and for a preset file (it is imported into its library). A routing or open error also shows as a notice.

## Environment variables

`photocraft --help` lists the desktop app's flags and, beside the control, automation-root and in-window-menu flags, the variable that stands in for each. A flag wins over its variable and an empty variable counts as unset. A bad flag value is a usage error naming the flag (exit status 2), as is an unknown option, a repeated flag or a flag without its value; a bad value in one of those listed variables is a usage error naming the variable. `PHOTOCRAFT_PRESENT_MODE` and `PHOTOCRAFT_FRAME_LATENCY` are not listed: a bad value there is logged and ignored. On Windows, release builds use the GUI subsystem and have no console, so `--help`, `--version` and usage errors print nothing in a terminal; redirect them to see the text (`photocraft --help | more` or `photocraft --help > help.txt`). The exit status is the same either way.

| Variable | Effect |
|---|---|
| `PHOTOCRAFT_GPU=1` (or `=0`) | Headless CLI: prefer GPU composition and flat export (0 to disable, empty to unset). Explicit `--gpu`/`--no-gpu` CLI flags override this variable. `file.export.quickExport` composites and encodes inside the engine, which has no renderer, so it always runs on the CPU; `run --gpu` prints a one-time warning when a step uses it |
| `PHOTOCRAFT_CONTROL_PORT` | Same as `--control <port>`; also the port for `photocraft-cli serve --port` and `mcp --bridge` when the flag is absent. Empty is unset |
| `PHOTOCRAFT_NO_PRINT` | Set to a non-empty value other than `0` (empty counts as unset): `file.print` / `file.printOneCopy` refuse to spool (`dryRun` still works) and `file.print.page` asks no printer driver. CI sets it, with `LPDEST=photocraft-no-such-printer` as a second net; set both when running the panic hunt or fuzzers locally |
| `RUST_LOG` | Log levels for standard error and the log file (see [Logs](#logs)) |
| `PHOTOCRAFT_CONTROL_TOKEN` | 64-hex bearer token for control TCP (avoid on shared systems where environment inspection is possible) |
| `PHOTOCRAFT_CONTROL_TOKEN_FILE` | Read, or create for a server, the control bearer-token file |
| `PHOTOCRAFT_AUTOMATION_READ_ROOT` | Desktop app only: automation read root (`--automation-read-root`). Headless CLI modes require the flag |
| `PHOTOCRAFT_AUTOMATION_WRITE_ROOT` | Desktop app only: automation write root (`--automation-write-root`). Headless CLI modes require the flag |
| `PHOTOCRAFT_IN_WINDOW_MENUS=1` (or `--in-window-menus`) | macOS: keep the menus inside the window instead of the menu bar. `0`, `false`, `no`, `off` or empty is off |
| `PHOTOCRAFT_CPU_CANVAS=1` | Force the CPU canvas path instead of the wgpu shader canvas |
| `PHOTOCRAFT_GPU_ADAPTER=nvidia` | Linux: use the graphics adapter whose name contains this (case-insensitive); overrides `performance.gpuAdapter` for one launch |
| `WGPU_BACKEND=dx12` | Pick the wgpu backend(s) (`vulkan`, `dx12`, `metal`, `gl`); overrides `performance.gpuBackend` and the startup fallback. Tests read it too: on Windows with an Intel GPU, run them with `WGPU_BACKEND=dx12`, since loading the Intel Vulkan driver crashes the test process with `STATUS_ACCESS_VIOLATION` (#4) |
| `WGPU_DX12_COMPILER=fxc` | DX12 shader compiler (`fxc`, `dxc`, `auto`); `dxc` and `auto` look `dxcompiler.dll` up through the DLL search path |
| `PHOTOCRAFT_GPU_TILE=2048` | Force GPU canvas tiling (tests tile seams) |
| `PHOTOCRAFT_TEXEL_GUARD=1` (or `=0`) | Force on (off) uploading egui's fully transparent texels as alpha 1/255. On by default only for Intel Iris Xe on DX12, whose driver shows stale memory in all-zero texture blocks: red squares in brush previews and tool icons (`ui-egui/src/texel_guard.rs`; check a GPU with `cargo run --release -p photocraft-gpu --example zero_block_probe -- dx12 400`) |
| `PHOTOCRAFT_FX_NOCACHE=1` | Bypass the CPU layer-effect map cache (`compose::effect_maps`) |
| `PHOTOCRAFT_CPU_COMPOSE=1` | Keep the wgpu canvas but composite on the CPU (compare GPU vs CPU renders, e.g. with the snapshot example) |
| `PHOTOCRAFT_LOCALE` | Override Auto's native UI language for this launch; unsupported tags use English. See [system language detection](localization.md#first-launch-and-system-language). |
| `PHOTOCRAFT_FX_TRACE=1` | Print the CPU time spent on GPU effect shapes and distance fields per rebuild |
| `PHOTOCRAFT_STROKE_TRACE=1` (or `=<file.csv>`; also `--stroke-trace <stderr|file.csv>`, or `ui.set {"strokeTrace": true|false}` at runtime, without a file) | Time every frame of each brush stroke; print a summary per stroke, and with a path also append each frame to that CSV (see [Stroke latency trace](#stroke-latency-trace)) |
| `PHOTOCRAFT_PRESENT_MODE=novsync` (or `--present-mode`) | Present mode for this launch: `fifo`, `autovsync`, or `novsync` (also `immediate`, `mailbox`: no vsync, the first of Immediate, Mailbox, Fifo the driver offers). Default: vsync, or no vsync when Preferences › Performance › Low-Latency Drawing is on (it ships off). For latency comparisons; shown in the stroke trace. A bad `--present-mode` is a usage error; a bad variable is logged and ignored |
| `PHOTOCRAFT_FRAME_LATENCY=1` (or `--frame-latency`) | Frames the swap chain may queue, 1 to 3 (wgpu's GL backend ignores it). For latency comparisons; shown in the stroke trace. A bad `--frame-latency` is a usage error; a bad variable is logged and ignored |
| `PHOTOCRAFT_PRINT_PORTAL=1` | Linux: File › Print always opens the system print dialog (the XDG print portal) instead of talking to CUPS; `0` never does. See [printing](printing.md). |
| `PHOTOCRAFT_THEME_FILE=tokens.json` | **Debug builds only:** live design-token overrides, re-read on change |

### Live design tokens

```json
{ "card": "#323232", "tab_strip": "#262626", "accent": "#378ef0", "radius": 4 }
```

Keys are the field names of `theme::Tokens` (`crates/ui-egui/src/theme.rs`). Edit and save the file while the app runs to see changes immediately, with no recompile. This is compiled out of release builds.

### Stroke latency trace

To find where a stroke's input-to-pixel time goes on a given machine (#1343), launch with `PHOTOCRAFT_STROKE_TRACE=1` (a summary per stroke on standard error) or `PHOTOCRAFT_STROKE_TRACE=strokes.csv` (also every frame, appended to that file). Paint a few strokes with the mouse or pen. Each summary gives p50/p95 in ms:

```text
stroke trace: 62 frames on vulkan NVIDIA GeForce RTX 5090 (p50/p95 ms): interval 8.33/8.53 moves/frame 1.00/2.00 stroke 0.80/1.53 canvas 0.40/0.75 ui 0.91/1.41 cpu 2.20/2.84 wait 6.04/6.64
```

| Column | What it is |
|---|---|
| `interval` | Time between frame starts while drawing (the display's refresh period when the app keeps up) |
| `moves/frame` | Pointer moves the OS delivered per frame (control-channel `ui.pointer` input bypasses raw input and counts 0) |
| `stroke` | Rendering the stroke's new points (the live stroke; on the last frame, the commit) |
| `canvas` | Canvas refresh: composite and upload |
| `ui` | Building the UI, the two above included |
| `cpu` | eframe's CPU time per frame: UI, tessellation and GPU submission, without the vsync wait |
| `wait` | `interval − cpu`: waiting on vsync or the swap chain, or idle |

What the app can't time is the rest of input-to-photon: the OS input queue before a frame starts (up to one `interval`), frames queued for the display (the surface keeps up to two; the GL backend ignores that setting), and the compositor. So the first line names the backend and how frames are presented. To compare presentation settings without rebuilding, launch with `PHOTOCRAFT_PRESENT_MODE` and `PHOTOCRAFT_FRAME_LATENCY` (see [Environment variables](#environment-variables)): with `novsync` the app no longer waits on vsync (`wait` near 0): each refresh shows the newest frame, and where the driver only offers Immediate, the screen may tear. The last summary is also in the control channel's `perf.strokeTrace` (`ui.inspect`). The code is `crates/ui-egui/src/stroke_trace.rs`.

The trace has no clock of its own: it reads the per-frame stage record the app gathers every frame (`crates/ui-egui/src/frame_stages.rs`). The same record feeds the slow-frame ring: any frame over 50 ms is kept (the last 64, in `perf.slowFrames`) and logged at `info`, at most one line a second with a count of the slow frames in between, naming its input, command, damage, composite, upload, GPU and present times and the canvas redraw's kind and pixels.

## Driving the app programmatically

Start the app with a private token file. It then accepts authenticated JSON lines on `127.0.0.1:7878`:

```sh
TOKEN=$(tr -d '\r\n' < .private/control.token)
printf '%s\n' "{\"id\":\"auth\",\"method\":\"auth\",\"params\":{\"token\":\"$TOKEN\"}}" \
              '{"id":1,"method":"engine.execute","params":{"command":"layer.newAdjustmentLayer.hueSaturation","params":{"hue":30}}}' \
              '{"id":2,"method":"ui.screenshot","params":{"path":"evidence/shot.png"}}' | nc 127.0.0.1 7878
```

See `docs/control-protocol.md` for every method. Tips:

- **macOS does not render occluded windows.** `ui.screenshot` raises the window first (`focus: true` by default). Use `ui.focus` before other visual checks.
- **Capture only our own window.** For native captures (to see the real title bar and traffic lights), capture by window id (`screencapture -l <CGWindowID>`), never a screen region, which can grab other apps.
- **Pointer gestures:** `ui.pointer` takes events in *document* coordinates and runs them through the same tool state machine as the mouse.
- **Seeing tile storage:** `ui.set {"tileGrid": true}` overlays the active layer's stored tiles, which shows how sparse a layer is and which tiles share pixels (`ui-egui/src/canvas/tile_overlay.rs`).

## Headless CLI

`apps/photocraft-cli` builds the binary `photocraft-cli`:

```sh
cargo run -p photocraft-cli -- convert in.psd out.pcraft               # any supported format -> any
cargo run -p photocraft-cli -- info out.pcraft                          # JSON: size, mode, depth, layer tree
cargo run -p photocraft-cli -- info out.psd --detail                    # also text runs, anti-aliasing, full layer-effect settings
cargo run -p photocraft-cli -- run in.png --cmd layer.new.layer --params '{"name":"Ink"}' \
                                          --cmd filter.blur.gaussianBlur --params '{"radius":3}' --out out.psd
cargo run -p photocraft-cli -- run --new '{"width":800,"height":600}' --cmd document.inspect
cargo run -p photocraft-cli -- batch --actions actions.json --in photos/ --out done/ --format jpg
cargo run -p photocraft-cli -- commands --filter blur                    # the command registry
cargo run -p photocraft-cli -- commands file.automate.photomerge           # parameters for one command ID
cargo run -p photocraft-cli --example man-and-completions -- out/       # man pages + bash/zsh/fish/elvish/PowerShell completions
```

`commands <ID> --json` returns one registry entry as an object. `commands --json` returns an array, with an optional `--filter` for discovery.

The Linux AppImage includes the same CLI. Select it with a leading `--cli`:

```sh
./photocraft-<version>-linux-x86_64.AppImage --cli --help
./photocraft-<version>-linux-x86_64.AppImage --cli mcp
ln -s photocraft-<version>-linux-x86_64.AppImage photocraft-cli
./photocraft-cli commands --filter blur
```

The `--cli` selector is removed; all remaining arguments, stdin, stdout, stderr and the exit status are passed through. CLI launches skip desktop integration. The symlink form uses the AppImage runtime's `ARGV0`; the normal AppImage name launches the GUI.

### GPU rendering

PhotoCraft CLI supports optional native GPU acceleration for flat exports and composition in `convert`, `run`, `batch`, `serve`, and headless `mcp`:

- `--gpu`: Opt into GPU acceleration. Prefers a hardware adapter, performs bounded multi-band readback, and automatically falls back to CPU if an unsupported document feature (such as unsupported blend modes or layered saves) is encountered or if the GPU device becomes unavailable.
- `--no-gpu`: Explicitly disable GPU rendering and use CPU composition (the default).
- `PHOTOCRAFT_GPU`: Environment variable equivalent when neither flag is supplied (`1` enables GPU, `0` disables it). An empty or whitespace-only value is treated as unset (defaulting to CPU). Any other value is rejected with a usage error naming the variable. Explicit `--gpu` or `--no-gpu` flags always override the environment variable.
- **Backend scope and limitations**: GPU acceleration applies to flat exports (e.g. PNG, JPEG, WebP, flat TIFF). Layered/native saves (`.pcraft`, PSD, TIFF with layers) and embedded thumbnail generation remain CPU operations.
- **Diagnostics and protocol safety**: GPU initialization status, adapter information, and deduplicated fallback warnings are written to standard error. Standard output (JSON lines in `run`, MCP protocol frames, etc.) is never polluted with diagnostics.
- **Bridge MCP**: When `photocraft-cli mcp` is bridged to a running desktop app (`--bridge`), explicit `--gpu` / `--no-gpu` flags are rejected because the desktop process controls rendering. `PHOTOCRAFT_GPU` is ignored in bridge mode to prevent ambient environment variables from disrupting live bridges.

`actions.json` holds the steps of a recorded action: `[["<id>", {…}], …]`, `[{"command": "<id>", "params": {…}}, …]` or bare ids, as a list or wrapped in `{"actions": …}` or `{"steps": …}`; a droplet file works too. It can also be an Actions set (the Actions panel's `actions.json`, `{"actions": [{"name": …, "steps": […]}, …]}`): `--action <name>` picks the action to play (optional when the set holds one), and the whole set is loaded for each file, so a step that plays another action of the set works. `batch` refuses an `--out` folder that is the `--in` folder, since the results would replace the originals, unless `--in-place` is given. `run` prints one JSON line per command result.

## Native format (.pcraft)

`crates/format` defines the lossless native bundle. It is either a ZIP of STORE entries or a directory with the same layout:

- `manifest.json`: the versioned document tree, with migrations in `format/src/migrate.rs`.
- `tiles/<blake3>.zst` and `blobs/<blake3>.zst`: zstd-compressed objects, content-addressed by the BLAKE3 hash of their uncompressed bytes.
- `thumb.png` and `composite/preview.png`: previews.
- `composite/full.png`: the flattened document at the canvas size, for other apps that read `.pcraft` files. Saves write it only when asked (`ExportOptions::pcraft_full_composite`, off by default), and may leave it out in the cases listed in [the format guide](../book/src/formats/pcraft.md). Check the manifest's `full_composite` member to confirm it was written.
- `save.lock` (directory bundles only): an empty file a save holds an OS file lock on, so two writers or processes saving one bundle take turns (#4957).

Keep one `PcraftWriter` per open document: re-saving then only compresses and writes tiles that changed. Directory bundles verify objects on first encounter in a folder; later saves reuse them while their file size and modification time are unchanged, and re-verify changed objects, repair missing or damaged objects, and garbage-collect unreferenced ones. `format::Autosaver` writes snapshots into a recovery directory on a background thread. `list_recovery` / `recover` / `discard_recovery` implement crash recovery, and `format::RecoveryStore` is the lifecycle the desktop app uses: new documents autosave under per-launch keys (document ids restart every launch, so they never overwrite an older entry), and a recovered document adopts the entry it came from. That entry is replaced in place by the next autosave and removed only when the document is saved or closed, never just because it was recovered, so a second crash loses nothing. The web build has no crash recovery (no autosave services).

At startup the desktop lists recovery metadata, then decodes one document at a time through the existing background-job system. The window stays usable, with recovery progress and Cancel in the status bar. Cancel skips the rest of that launch's recovery queue and prevents the current result from opening; the decoder may finish in the background. Failed or cancelled loads leave their recovery files intact for a later launch. Turning off Preferences › File Handling › Recover on launch skips discovery altogether.

`photocraft-io` routes `.pcraft` through this crate in `import`/`export`, detecting it by magic or by extension.

## MCP (agents)

`photocraft-cli mcp` serves MCP on stdio using `crates/automation`, which is built on `rmcp`:

- **Headless:** `photocraft-cli mcp --headless --automation-read-root <project> --automation-read-root <library> --automation-write-root <project>`. This is the setup for agents (client configuration: [MCP conventions](mcp.md#set-up)); use `--headless` in scripts, tests and agent sessions so the session never reaches a window. It drives an in-process engine session with ordered read directories and one write directory.
- **Live app:** start `photocraft --control 7878 --control-token-file <private-path> --automation-read-root <project> --automation-read-root <library> --automation-write-root <project>`, then run `photocraft-cli mcp --bridge 127.0.0.1:7878 --control-token-file <private-path>`. The desktop process owns the roots; root flags on the bridging CLI are a usage error. See `docs/control-protocol.md#mcp-bridge`.

For headless MCP clients, pass absolute paths to deliberately chosen trusted workspace directories in the launch arguments. Desktop `PHOTOCRAFT_AUTOMATION_READ_ROOT` and `PHOTOCRAFT_AUTOMATION_WRITE_ROOT` environment variables do **not** grant headless CLI access. Omitting a root flag deliberately denies that direction of access.

Read flags accumulate in order, including mixed `--automation-read-root <dir>` and
`--automation-read-root=<dir>` syntax; duplicate read roots are allowed. A headless relative read
uses the first existing regular file. Only a missing file falls through to the next root;
directory, permission, path-escape and decoding errors stop the request. Desktop `app.open`
(and bridged `doc_open`) also accepts native directory `.pcraft` through the selected read
capability. An earlier root's ZIP file wins over a later root's directory, and loading errors
in a selected directory are terminal. Directory opens never establish an implicit save target;
use explicit layered Save As beneath the write root, even when both capabilities match.
Every root must be an existing directory, and empty or missing values fail startup. There is still only one write root;
repeating its flag is a usage error even for identical values. Write authority does not imply
read authority. A read-only library document needs an explicit Save As into the write root before
it has an implicit save target; aliases and nested roots also require explicit Save As.
These roots do not enable additional ambient asset reads or headless directory-bundle access;
desktop directory `.pcraft` reads use only the granted read capabilities.

Tools:

- `agent_folders` (where the app opens and saves files for agents: `read_folder`, `write_folder`; a headless session with several read roots adds `read_folders`. With the preferences' folders empty this is the default agent folder, `Documents/ArtCraft/Agents/PhotoCraft`. In `--bridge` mode both are `null`, with a note: the app's own launch decides)
- `session_list`
- `doc_open`, `doc_new`, `doc_place`, `doc_replace_smart_object`, `doc_export_layers`, `doc_export_data_sets`, `doc_import_data_sets`, `doc_save`, `doc_export`, `doc_inspect`, `render_preview` (returns a PNG image), `doc_select`, `doc_close`
- `command_list`, `command_run`, `command_batch` (several commands per call)
- `jobs_list` (running background jobs with progress, then recently finished ones with their result or error), `jobs_cancel` (one job by id, or every running job)
- bridge only: `ui_inspect`, `ui_screenshot`, `ui_pointer`, `ui_menu_invoke`, `ui_set`, `control_call`

`doc_export_layers` in workspace headless mode returns `{files, count, skipped}`. `count` is
only the number of files written. Each skipped top-level layer is reported as
`{layer, name, reason}` (session id, original name, explanation); `skipped` is `[]` when every
layer exports. Hidden layers are reported when `visible_only` is true (the default; `visibleOnly` in the engine/serve params), and
standalone adjustments are reported because they have no pixels of their own. Groups still
export merged, so their children are not separate skips. Filename numbering is unchanged;
encoding or write failures remain errors. The engine command and trusted-local exports add
the same `skipped` array to their existing `{files}` response. See the
[`doc.exportLayers` protocol entry](control-protocol.md#headless-server) for details.

Claude Code (`.mcp.json` in the repo root, or `claude mcp add`):

```json
{
  "mcpServers": {
    "photocraft": {
      "command": "/path/to/photocraft/target/release/photocraft-cli",
      "args": ["mcp", "--headless", "--automation-read-root", "/absolute/path/to/trusted/workspace", "--automation-read-root", "/absolute/path/to/reference/library", "--automation-write-root", "/absolute/path/to/trusted/workspace"]
    },
    "photocraft-live": {
      "command": "/path/to/photocraft/target/release/photocraft-cli",
      "args": ["mcp", "--bridge", "127.0.0.1:7878", "--control-token-file", "/private/path/photocraft-control.token"]
    }
  }
}
```

```sh
cargo build --release -p photocraft-cli
mkdir -p "$PWD/photocraft-work"
claude mcp add photocraft -- "$PWD/target/release/photocraft-cli" mcp --headless \
  --automation-read-root "$PWD/photocraft-work" \
  --automation-write-root "$PWD/photocraft-work"
```

`doc_inspect` (and the engine command `document.inspect`) reports the layer tree with kinds,
bounds, masks, selection, effects (`effects.items[].kind`), smart filters (`smartFilters[]`), smart
object sources (`smartSource`: `embedded` with its file name, or `linked` with a file path or, for a
PSD placed layer, the `Idnt` uuid its duplicates share), shared contents (`smartContents`: an `id`
every copy of the same contents has, and the number of `instances`; Replace Contents changes them
all and lists them in its result), type
text, adjustment settings, channels and history, so agents can verify what they did without a
screenshot. `crates/automation/tests/it/agent_tasks.rs` is the reference: ten realistic edit tasks
(title card, colour grade, undo/redo, editable smart blur, masks, saved selections, align,
capability-scoped export, resize/crop, CMYK + native save) driven purely over MCP.

Without MCP, `photocraft-cli serve [--port N]` keeps a headless session open and answers JSON lines
(see `docs/control-protocol.md#headless-server`).

A typical agent loop (place inputs under a configured read root and outputs under the write root):

1. `doc_open {path}`
2. `command_list {filter:"blur"}`
3. `command_run {id:"filter.blur.gaussianBlur", params:{radius:4}}`
4. `render_preview` to check the result
5. `doc_save {path:"out.pcraft"}`

## Colour management

`craft-cms` ([storytold/craft-libs](https://github.com/storytold/craft-libs/tree/main/crates/cms)) is our own pure-Rust ICC engine (v2/v4 parsing, matrix/TRC and LUT profiles, all four
intents, black point compensation). It ships CC0 built-in profiles, including a synthetic
"PhotoCraft Coated CMYK", because Adobe's CMYK profiles are proprietary (see its README).

- Documents carry an optional embedded ICC profile (`Document::icc_profile`); `edit.assignProfile`
  and `edit.convertToProfile` change it. Mode changes (`image.mode.*`) convert through cms.
- **Proof Colors** (⌘Y), **Proof Setup** and **Gamut Warning** (⇧⌘Y) bake a 3D LUT
  (`cms::Lut3d`) that the canvas shader applies; the document pixels never change.
- Convert colours with `craft_cms::transform::cached(src, dst, opts)`: transforms are cached
  process-wide and integer buffers use precomputed tables or a device link.

## Menu parity

`cargo xtask parity` compares Photoshop's menu tree (`crates/ui-egui/src/menu_catalog.rs`) with
the live command registry (`menus::is_live`) and rewrites [`docs/parity-checklist.md`](parity-checklist.md). The test
`parity::tests::parity_does_not_regress` fails if the live count drops below `parity::FLOOR`.

`cargo xtask i18n-report` prints the UI translation coverage for each language in the
`crates/ui-egui/src/i18n.rs` registry, in stable language-code order, from the craft-i18n checkout
`CRAFT_I18N_DIR` names (the one the build embeds; without it the report says it was skipped). Its
English-key set is derived from UI `tl!` literals and `trn` forms, the menu catalog and UI command
table, and menu command labels in the engine source; each key is looked up as the app does (the
`craft-i18n` crate: PhotoCraft's rows over the shared ones). After the counts and the rows kept in
English (a translation that is the English itself) it lists, per language, the source keys it lacks
(one line for a language with none), then any catalog rows the crate skips. A missing translation
shows in English and fails nothing: `cargo xtask ci` runs the report as its last step so the list
appears in the log, and only prints a warning if the report itself can't run.

## Panel command routing

Every panel button must dispatch an engine command by id (AGENTS.md rule 1), so the UI, CLI,
control channel and MCP stay equivalent. `cargo xtask panel-commands` (also a step of
`cargo xtask ci` and of CI) scans `crates/ui-egui/src` outside test code for click handlers: the
block of an `if` whose condition calls `.clicked()`, `.changed()`, `.dragged()` and friends, or a
widget function that takes a `Ui` and returns `bool`. Inside one it fails, with file:line, on a
direct document or session change: `active_mut()`, `Arc::make_mut` on a doc,
`session.undo/redo/select_layer/add_document/close(…)` or an assignment to a session field
(`app.session.tools.foreground = …`). Dispatch the command instead (`app.run`, `menus::invoke`).
A passing scan is not complete coverage. The scanner is lexical: it does not follow calls into
helpers, and it only recognises an `if` block (a `match` arm guard with a block counts) or a
`let` local holding a response, so a `match` on a response without such a guard, a response kept
in a struct field and tested later, or a closure callback is not checked. Preferences
(`edit_prefs`), shell view state (`app.ui`, the `UI_COMMANDS`) and switching the active document
are out of scope. Existing violations are listed in
`ALLOWLIST` in `xtask/src/panel_commands.rs` by file and function, each with its reason; an entry
that matches nothing any more is an error, so the list only shrinks.

## Testing strategy

- **Unit and property tests** in every crate. proptest is used for tile COW, regions and codecs.
- **Format crates:**
  - synthetic generators (`psd::testgen`)
  - byte-exact round trips
  - malformed-input sweeps (truncate at every offset)
  - fuzz targets (`crates/*/fuzz`)
- **Real-file corpora** in `corpus/` (gitignored, fetched at pinned commits, sha256-verified): opt-in locally through the `corpus` cargo feature, always run in CI. See [Test corpora](#test-corpora).
- **Composite oracle:** a PSD's embedded merged image is compared with our compositor's output. The pass rate is tracked in the roadmap.
- **UI:** unit tests for widgets and state, plus screenshot checks through the control channel.

## Performance notes

- The CPU canvas records whether an uploaded image is entirely opaque, so software window
  adapters do not rasterize a transparency checker that the image completely hides. An edit
  that introduces transparency restores the checker; partial uploads conservatively retain it
  until a full upload proves the image opaque again. Pan/zoom frames reuse this metadata.
  Pattern Preview retains every legacy checker pass: opaque texels alone do not establish
  identical coverage between repeated copies on every adapter.
  Compare the old checker pass with the optimized path on a synthetic 24 MP document using
  `cargo test --release -p photocraft-ui-egui --lib cpu_canvas_background_benchmark -- --ignored --nocapture`.
  The benchmark alternates both paths on the same cached image and reports the adapter and
  per-frame p50/p95, including offscreen rasterization and synchronous readback. It checks
  identical rendered pixels for opaque and transparent images. This measures warm canvas
  presentation, not input-to-photon latency or document recompositing. Set the test-only
  `PHOTOCRAFT_CPU_BENCH_OUTPUT` to a directory to save its JSON and before/after PNGs.
  For the small pixel-identity regression, set `PHOTOCRAFT_CPU_PIXEL_OUTPUT` and run
  `cargo test -p photocraft-ui-egui --lib omitting_an_occluded_checker_preserves_cpu_canvas_pixels -- --nocapture`.
  This reports the adapter and saves per-view reference/optimized PNGs and exact difference
  counts/bounds without relaxing the pixel comparison.

- The canvas is presented by a custom WGSL shader (`ui-egui/src/gpu_canvas.rs`): mip-mapped/nearest sampling, procedural checkerboard, pixel grid, tiling. Brush strokes upload only their damage rect.
- **The canvas composites on the GPU** (`photocraft-gpu`, driven from `gpu_canvas.rs`), layer effects included. What the planner can't express returns `Unsupported` and the canvas falls back to the CPU compositor (`photocraft-compose`, also the reference for export and tests): Multichannel documents, and documents or effect regions over the texture limit. Pieces the GPU can't derive itself are rasterised once on the CPU and cached (`compose::masks` for vector masks, `compose::shape_split` for stroked shapes with clipped layers, effect distance fields). Timings of the interactive paths: `cargo run --release -p photocraft-ui-egui --example interactive_bench`; effects: `--example fx_bench` (`--compare files…` for GPU vs CPU); the cost of changing a chisel bevel's size (a dragged slider, GPU and CPU, ellipse and text): `--example bevel_bench`; large documents (open, refresh, thumbnails, a filter, a stroke, saves; one operation per run so `/usr/bin/time -l` gives its peak memory): `--example large_image_bench -- --size 14000x14000 --op psd`. The app requests the adapter's own texture limit (egui's default is 8192 px; see `gpu_canvas::use_adapter_limits`); beyond it the CPU fallback composites and uploads in bands (`compose::render_bands`), and exports, thumbnails and flattening stream bands too, so no full-size float composite is ever held. Rendering fidelity: `cargo run --release -p photocraft-io --example oracle_diff -- corpus/psd` (the whole PSD oracle table in seconds). `ui.inspect` → `perf.renderPath` names the reason, typed, with the last 32 changes, and `perf.timings.gpuFallback` as text (`null` on the GPU path); the log has one `render path:` line per change, and the status bar says CPU Rendering (or GPU Memory Full) with the reason in its tooltip.
- **Layer effects on the GPU** (`gpu/src/fx.rs`, kernels in `gpu/src/compose.wgsl`). Every enabled effect becomes a *map program* over the layer's effect region (shift, dilate, Gaussian blur, glow ramp, bevel height and shading, contour, stroke band), mirroring `compose::effects` step by step; the chunked composite then paints through the maps, clipped to that region, and copies the result back into the backdrop in place, so a small text layer costs only its own pixels. The layer's shape (`compose::layer_shape`) and its distance fields (`compose::effects::distance_field`: a transform whose tie-breaking a parallel GPU pass can't reproduce bit for bit) come from compose on the CPU: bands computed in parallel, except the Euclidean fields of precise glows and chiselled bevels (a halo as tall as the bevel size would make most of a band's work redundant), which are one window whose passes run on all threads, the CPU compositor's own way. Everything is cached per layer state: an unrelated edit, or an effect's colour or opacity, rebuilds nothing; a brush dab recomputes the touched 256² tiles grown by the effect reach; changing one effect's geometry rebuilds that effect only. Cache budget `gpu::FX_BUDGET` (1.5 GB, least recently drawn layers evicted first). `PHOTOCRAFT_FX_TRACE=1` prints the CPU time of each rebuild.
- The canvas grows a stroke's damage rect by the effect reach of the layers around it (`canvas::effect_reach`), so effects beyond the dab refresh too (on both paths).
- **Numbers** (7360 × 4912, 8 text layers + one painted layer with drop shadow + stroke + bevel, Hue/Saturation on top; M4 Pro; `cargo run --release -p photocraft-ui-egui --example fx_bench`), CPU fallback → GPU: full refresh with warm effect maps 5.7 s → 47 ms; Hue/Saturation tweak above the effects 4.7 s → 31 ms; brush dab on a plain layer 32 → 1.7 ms; brush dab on the effect layer (its maps rebuilt around the dab) 659 → 3.7 ms; first refresh (all maps built) 6.4 s → 0.39 s. With the CPU ~14× oversubscribed by parallel builds (min of 7 runs): 8.1 s → 0.33 s, 9.9 s → 0.28 s, 28 → 2.2 ms, 1.7 s → 89 ms; moving a text layer 7 px 336 → 13 ms. `fx_bench --compare corpus/psd/…/*.psd` reports the GPU vs CPU difference on real files (30 of the 31 corpus files with effects render on the GPU, worst 0.12/255).
- On the CPU path `compose::effect_maps` caches shadow, glow, bevel and satin maps per layer state (LRU, 768 MB budget).
- Live adjustment previews on large documents use a downsampled proxy (`ui-egui/src/proxy.rs`).
- **Opening JPEG and PNG files** (#10259). `cargo run --release -p photocraft-ui-egui --example flat_open_bench` generates 24 and 36 MP JPEG, PNG RGB 8-bit, RGB 16-bit and RGBA 8-bit inputs (and a JPEG with EXIF orientation 6) from seeded gradients and noise, caches them in the target directory's `fixtures/` (`--cache`), and times the real open (`import`), session `admission`, the codec `decode`, `orient`, `tiles` (`image_to_document`), the `first composite` and the whole `editable` chain. Each case runs in its own process (`--case <key>` runs one by hand). Its peak resident memory (`VmHWM`, Linux only, else `n/a`) is a process-lifetime high-water mark: `peak_process_after_import_bytes` is read after real import and admission, while `peak_process_after_all_passes_bytes` also includes the standalone decode/orient/tiles pass, GPU setup and warm-up, and editable-open passes. The latter is not an isolated composite or editable-open peak. Each timing row identifies which reading it carries in `peak_rss_provenance`. `--quick` uses 1200x800 images, `--only <substring>` filters cases, `--cpu` skips the GPU, `--json <file>` writes the report `cargo xtask perf` reads (scenarios P83 to P86).
- **Content-Aware tools** (`algo::inpaint`, `algo::content_aware`: Fill, Spot Healing, Patch, Content-Aware Move). `cargo run --release -p photocraft-engine --example content_aware_bench -- bench caf|heal|cancel` times the P21, P22 and P49 rows without the UI, one sample per line, so two builds can be run in turn and pooled. `-- hash` prints a hash of every tool's output at 8, 16 and 32 bits and in Gray, CMYK and Lab: the fill is fitted to Photoshop, so a speed-up must leave both builds' lists equal. The solver works only over the hole's bounds grown by a patch radius (nothing else changes or is matched). PatchMatch sweeps its bands in wavefronts when there are fewer bands than threads; each cell sees the same neighbours and random numbers as in raster order, so the result does not depend on the thread count. Cancellation is checked per row: a 24 MP fill stops within tens of milliseconds, most of it spent freeing its buffers.
- `ui.inspect` returns `perf` timings (UI ms per frame, composite ms, upload ms).
- Never scan full surfaces per frame. Cache per document revision (`PhotocraftApp::cached_bounds`). An uncached `content_bounds()` on a 36 MP layer once cost 77 ms per frame.

### Headless GPU rendering and flat export (issue #8062)

PhotoCraft foundation PR 1 adds an optional, additive headless GPU rendering backend for flat export and headless automation sessions:

- **Layering & Contracts:**
  - `photocraft-gpu` (L3) provides windowless native context creation ([`NativeContext`]), checked bounded band readback ([`readback::render_bands`]), and device health monitoring ([`DeviceHealth`]). It does not depend on IO or UI crates.
  - `photocraft-io` (L4) defines the renderer contract ([`BandRenderer`], [`CpuRenderer`], [`RenderBand`], [`RenderError`]) and additive export entrypoints ([`export_with_renderer`], [`export_flat_with_renderer`], [`document_to_image_with_renderer`]). Wgpu types are excluded from the public IO contract.
  - `photocraft-automation` (L6) provides the [`GpuRenderer`] adapter behind the `gpu` cargo feature, with lazy adapter initialization, compositor caching across edits, capability-scoped writes, and preview sizing.

- **Supported Matrix:**
  - Color modes: RGB and Grayscale (including ICC profile conversions and working spaces).
  - Depth: 8-bit unsigned integer. 16-bit unsigned integer and 32-bit floating point documents use the CPU compositor: layer content is uploaded as half-precision textures, which cannot preserve their samples.
  - Features: Straight-alpha transparency, Photoshop blend modes, opacity × fill opacity, layer masks, vector masks, clipping groups, isolated/pass-through groups, adjustments, solid/gradient fills, and GPU-supported layer effects.
  - Targets: Flat raster exports (PNG, JPEG, TIFF, WebP, etc.) and automation `render_png` previews.

- **Conservative CPU Fallback:**
  - Documents requiring ink-value mixing ([`cmyk::renders_inks`]), Multichannel documents, and unproven features fall back to the CPU reference compositor.
  - Any compositor rejection ([`Compositor::supports`]), device loss, shader compiler error, staging allocation limit, or buffer mapping failure triggers a 100% whole-export restart on the CPU compositor, discarding partial GPU attempts. No CPU and GPU bands are ever mixed.
  - Atomic destination writes guarantee that failed exports never corrupt or replace existing files on disk.

## Scorecard and performance budgets

[`docs/scorecard.md`](scorecard.md) says, with numbers, where PhotoCraft stands per area. It is
generated; never edit it by hand.

```sh
cargo xtask scorecard            # regenerate docs/scorecard.md
cargo xtask scorecard --check    # what CI runs: fails if the committed file is stale
cargo xtask perf                 # full benchmark run (tens of minutes, release build)
cargo xtask perf --quick         # small synthetic documents (about a minute once built)
cargo xtask perf --update-baseline   # also write perf/baseline.json from this run (refused when contended)
cargo xtask perf --update-baseline --from a/results.json --from b/results.json ...   # baseline from saved runs
```

**Sources.** The scorecard reads only committed files, so it is deterministic:
- `scorecard/*.toml`: one checklist per area (tools, file compatibility, UI, type, automation,
  reliability, distribution, open bugs). Each item has an `id`, a short `target`, a `status`
  (`done`, `partial` or `missing`), the `issue` and a `note` with the evidence (file:line).
  Statuses must be true on `main`: verify against the code, and say `partial` with a note when
  unsure. Flip a row in the PR that changes it.
- `perf/budgets.toml`: the benches `xtask perf` runs and the scenarios P1…Pn, each mapped to one
  bench row, with a budget (targets from #209, #210, #211). `enforce = false` marks a target the
  code doesn't meet yet (reported as over budget; only regressions fail); flip it to `true` in the
  PR that meets it. Scenarios the code can't support yet carry `not_measurable` and a reason, never
  a number.
- `perf/baseline.json`: the numbers the scorecard shows, written only by
  `cargo xtask perf --update-baseline`, with the machine (CPU, RAM, GPU adapter, OS), its machine
  class, commit, date, load average, core count and how many runs it was built from. A baseline
  recorded with `--allow-contended` carries `"contended": true`, and the scorecard labels any
  contended baseline (one whose 1-minute load at the start was above `max_load_per_core` per core).
- `crates/io/tests/it/corpus.rs`: the corpus floors (every `Source { .. }` constant).
- `xtask/*-corpus.sha256`: file counts for pinned corpora, so stale counts in doc comments cannot
  change the reported denominators. No downloaded corpus is needed to generate the scorecard.
- The prefs audit: `Preferences` fields that no code reads (target 0, #204), plus counts taken
  from the tree (never-crash attribute coverage, `docs/parity-checklist.md`).

**Perf runs.** `xtask perf` builds the benches in release (`perf_scenarios`, `interactive_bench`,
`fx_bench`, `bevel_bench`, `type_bench`, `large_image_bench`, and `layout_bench` once it exists), runs each with
`--json`, and merges the reports into `target/perf/results.json` keyed by scenario id, with p50,
p95 and max (nearest rank over the samples), peak RSS measured in-process (`photocraft-testkit`'s
`perf::RssSampler`), GPU bytes held by the canvas, and the load average before and after each
bench. `target/perf/summary.md` is the Markdown table. It exits non-zero when an enforced budget
breaks, when a scenario's p50 regresses more than 15 % (`--threshold`, or `regression_pct`)
against a baseline from the same machine class and mode, or when a bench fails. Runs from
different machine classes are never compared, and `--quick` numbers are only compared with a
quick baseline. Machines that run other work give noisy numbers: check the load average in the
summary before trusting a regression, and record it next to any number you quote. A run whose
1-minute load at the start (sampled before the release build, so the harness's own compile doesn't
count) is above `settings.max_load_per_core` per core is marked **contended**
in the summary, and `--update-baseline` refuses to record it unless `--allow-contended` is given.

**Recording a baseline.** One run is noisy, especially on the shared nightly runner, so build the
baseline from several: download the last five or more nightly `perf-results` artifacts
(`gh run download <run id> -n perf-results -D runs/<run id>`), then run
`cargo xtask perf --update-baseline --from runs/<id1>/results.json --from runs/<id2>/results.json ...`
(add `--allow-contended` for the GitHub runner, which is never idle). It needs at least
`settings.baseline_min_runs` runs of one machine class and mode, all from a clean tree. Each
scenario gets the median p50 and the highest p50 of the runs; a regression is judged against that
highest p50 (the runs' own noise), so only changes bigger than the runner's spread flag. It also
prints which budgets could be enforced (within `settings.enforce_margin` of the budget in every
run) and which enforced budgets went over in some run. Commit `perf/baseline.json` and the
regenerated `docs/scorecard.md` in a PR.

**Measuring one scenario.** A full run is tens of minutes; one row is seconds once its bench is
built. `xtask perf`'s own flags are `--quick`, `--update-baseline` (with `--from` and
`--allow-contended`), `--threshold`, `--bench` (repeatable, one bench per name), `--skip-build`
and `--reuse`; it has no way to pick a single
*row*. The bench binary takes those filters itself — `--only <substring>` (row names are matched
with `contains`), `--group <name>` and `--reps N` — so to time one row run the bench directly:

```sh
cargo run --release -p photocraft-ui-egui --example perf_scenarios -- \
  --only "Select > Modify > Smooth" --json target/perf/p26.json
```

That writes the row's own report and stops there: it does **not** evaluate the budget, so read
`p50_ms`/`p95_ms`/`max_ms` out of the JSON yourself. Use `cargo xtask perf --bench <name>` when you
want the verdict, the merged `results.json`/`summary.md` and the regression check.
Every `--bench` name must match a `[[bench]]` name in `perf/budgets.toml`; an unknown name
is rejected before any benchmark runs or any report or baseline is written.

`perf_scenarios` rows that time a command and then the canvas refresh after it also split each
sample: `cmd_samples_ms` and `refresh_samples_ms` (`samples_ms`, what budgets judge, is their sum),
`refresh_kinds` (how many refreshes were `gpu-rect`, `gpu-full`, `rect`/`full` on the CPU
compositor, also without an adapter, `none` when nothing needed drawing, …) and `fallbacks` (why
the wgpu compositor didn't draw, `CpuReason::kind`). The console line ends with the medians, e.g.
`cmd 0.06 + refresh 1.71 ms {"gpu-rect": 7}`, so a slow row says whether the engine or the canvas
is the cost before you profile it. The bench refreshes like the app's `damage_since`: the last
edit's rect only when the canvas showed the revision before it, else everything; a row whose timed
refresh also had to draw untimed setup edits is reported on stderr.

Read the sample count before quoting a percentile. `--reps` defaults to 7 in `--quick` and 15
otherwise, it is per bench, and some rows cap it themselves (the `#211` algorithm rows use
`b.reps.min(5)`); percentiles are nearest-rank, so **at n ≤ 5 the "p95" is simply the maximum**. A
budgeted scenario the baseline has no row for fails the run (`missing` is in `Status::fails()`),
so add the `[[scenario]]` and its baseline row together.

**A red `cargo xtask perf` is not always your budget.** The committed baseline carries
`failed.P12` (a wgpu panic writing `pc_compose_uniforms`), so the command exits non-zero before
any of this is about your change: read the row, not the exit code. And do not read the committed
verdicts as a clean-machine measurement: `perf/baseline.json` was written on 2026-10-05 at a load
average near 225 on a 14-core Apple M4 Pro, which is why P26 and P27 are over budget there while
`perf/budgets.toml` records 20–45 ms p95 for P26 on a clean 16-core machine (`enforce = false`
until CI cores are measured). Quote a number with the load average and the machine class beside it.

**Flipping `enforce`.** `enforce = true` makes the nightly fail whenever that budget breaks, and a
baseline file belongs to exactly one machine class. Flip the row and refresh the baseline on the
nightly's own class in the same change, or `docs/scorecard.md` turns "BUDGET BROKEN" from numbers
nobody measured on that machine.

**Adding a scenario.** Add a row to a bench (keep its name stable: it is the key), give the
bench `--json` support through `photocraft_testkit::perf::{row, report, write_report}`, then add a
`[[scenario]]` to `perf/budgets.toml` and run `cargo xtask scorecard`.

**CI.** `ci.yml` runs `cargo xtask scorecard --check`. `perf-nightly.yml` runs `cargo xtask perf`
on a fixed macOS runner every night (and on demand), posts the table as the job summary, uploads
`results.json`, and fails on a broken budget or regression. It never runs on pull requests: the
release build of the benches alone takes longer than PR CI should. To give the nightly runner
its own baseline, run the workflow by hand with `update_baseline` and commit the `perf-baseline`
artifact as `perf/baseline.json`.

## Web build

`apps/photocraft-web` runs the same `PhotocraftApp` in the browser through eframe's web runner. The renderer is wgpu: WebGPU where the browser has it, WebGL2 otherwise. It is Rust only. The only JavaScript is the glue that wasm-bindgen generates.

```sh
brew install trunk                 # or: cargo install trunk --locked
cd apps/photocraft-web
trunk build --release              # writes ../../dist/web (index.html, .js glue, .wasm)
trunk serve --release              # dev server on http://127.0.0.1:8765
```

Any static file server works for `dist/web`, for example `python3 -m http.server 8765` run inside that directory. Trunk downloads the matching `wasm-bindgen` and `wasm-opt` itself. `trunk build --release` uses the `wasm-release` Cargo profile (`data-cargo-profile` in `index.html`: fat LTO, opt-level "z" for the UI, engine, I/O and web shells and for large crates off the hot paths (document model, file parsers, JSON, SVG parsing, shader translation), "s" for other crates except pixel processing, which keeps level 3). The UI override reduces browser code size while retaining the speed-oriented settings for filters and compositing. Serve the `.wasm` with compression; its raw size varies with the source and compiler. Some static hosts refuse a file that large (Cloudflare's per-file cap is 25 MiB), so the release site doesn't hold it as one file: `packaging/web/package.sh` gzips it, cuts it into parts of at most 20 MiB under `app/`, and ships the page of `apps/photocraft-web-boot`, a small module that fetches the parts, has the browser inflate them (or inflates them itself where the browser can't) and passes the stream to the app's own loader (issue #5302). The script fails if any file in the site is over 24 MiB; the wasm's own size is no longer limited, but it is still what every visitor downloads, so watch it. Pull-request CI also builds the actual browser app with the same pinned Trunk version as the release job and runs `packaging/web/package.sh`, including the relative-URL and file-size checks. The `web build and wasm size gate` check runs on main and on PRs that change something the web build compiles or packages (`apps/photocraft-web`, `apps/photocraft-web-boot`, `packaging/web`, crate sources and manifests, `Cargo.toml`/`Cargo.lock`, the CI workflow), and reports the wasm's size and the site's largest file in the Actions job summary. The web build never embeds craft-fonts (see Fonts above). To see where the bytes go, run `twiggy top -n 40` on `target/wasm32-unknown-unknown/wasm-release/photocraft-web.wasm` (before wasm-opt strips the names).

URL flags: `?webgl` forces the WebGL2 backend, and `?cpu` forces the CPU canvas path. `?free-mb=N` is a diagnostic: the memory gates and the low-memory warning behave as if only N MiB could be allocated, so they can be checked in a browser without gigabytes of images (for example `?free-mb=300`, then Place a large image, or `?free-mb=400` for the warning).

Running out of memory in the browser: a failed allocation aborts the WebAssembly module, and stable Rust can't turn that into an error, so the page froze on its last frame. Three layers now cover it (#10024). **Gate:** Place, Image Size, a smart-object re-render and every save or export (Save, Save a Copy, Export As, layer and batch exports) ask `photocraft_raster::headroom::ensure` first (a trial `try_reserve_exact` of the operation's estimated need plus 128 MiB, freed at once; always passes off the web), and refuse with an error naming the operation and the need when it won't fit (`photocraft_engine::memory_gate`, estimates per operation; `photocraft_io::estimate_export_bytes` for saves). **Warn:** `memory_warning` posts a sticky notice when linear memory is within 512 MiB of the 4 GiB wasm32 ceiling (`headroom::below` reads the memory size and allocates nothing, since a periodic trial reservation would grow memory that never shrinks), and re-arms at or above 768 MiB in simulations. Real wasm linear memory normally does not shrink, so the warning cannot normally re-arm. A PSD/PSB source's estimate adds a canvas-sized surface per layer (the layer count is read from its layer info, without decoding); one that isn't 8-bit RGB or grayscale, or whose sections can't be read, has no safe bound and is refused before Place or smart-object rendering on the web. **Backstop:** if the module still traps, `index.html` holds a hidden `#photocraft_stopped` message that `web.rs` reveals (the `error` and `unhandledrejection` events), saying whether it ran out of memory or hit an internal error (a panic's message is kept by a chained panic hook), with a Reload link; the "Leave site?" prompt is skipped then.

To build and serve the web app entirely in Docker, run from the repository root:

```sh
docker build --load -t photocraft-web:local .
docker run --rm -p 8080:8080 photocraft-web:local
```

Open http://localhost:8080/. See [Docker hosting](../packaging/web/README.md#docker) for
HTTPS/reverse-proxy deployment and browser limitations.

How the web shell (`apps/photocraft-web/src/web.rs`) differs from desktop:

- **File dialogs** use `rfd::AsyncFileDialog`. Chosen file contents arrive asynchronously through `Services::file_dialog`; this includes File › Open and single-file commands such as Place Embedded.
- **Save / Save As / Export** trigger a browser download of the encoded bytes. The shell does this with a Blob, an object URL and a temporary `<a download>`, all created from Rust. There is no save dialog, so the suggested name becomes the download name.
- **Drag-and-drop:** `WebShell` takes the frame's `dropped_files` before the app sees them. It reads each file with `DroppedFile::bytes_async` and pushes the bytes into `Services::inbox`.
- **Startup failures:** `index.html` shows "Loading PhotoCraft…" until the app removes it, or replaces it with the error when the web runner fails to start. If the `.wasm` never downloads or doesn't match the page's `.js` (a stale cached `index.html` after a deploy), no Rust runs at all, so the page itself (CSS only, no script) adds a hint with a Reload link after 20 seconds.
- **No control server:** browsers can't listen on TCP. To automate the web build, drive headless Chrome with `--remote-debugging-port`. `Page.setInterceptFileChooserDialog` plus `DOM.setFileInputFiles` covers Open, `Input.dispatchDragEvent` with `files` covers drops, and `Browser.setDownloadBehavior` captures downloads.
- Headless Chrome on macOS (`--headless=new --enable-unsafe-webgpu`) gets a real WebGPU adapter.

### Jobs without threads (Place, #10031)

wasm32-unknown-unknown has no threads, so on the web `Session::start` runs every command inline
except Place, which is a job that `poll_jobs` steps on the UI thread (a *cooperative* job):

- `jobs::StepWork` is work that runs a slice at a time; `jobs::run_stepped` / `Session::start_job_stepped`
  register it. With `Session::cooperative_jobs()` (always on for wasm, `set_cooperative_jobs(true)`
  runs the same path on a desktop, for tests) each `poll_jobs` gives one such job about 8 ms
  (`set_job_step_budget`; zero means one unit of work per poll, which tests use to count polls
  without depending on the machine). Elsewhere the same work runs to the end on a worker thread,
  or inline under `execute`, and gives the same result.
- `file_cmds::PlaceSteps` cuts a place into units: a plain PNG decodes a row at a time
  (`photocraft_codecs::PngDecodeRows`, through `photocraft_io::PngImport`) and, when its rows come
  in final order, each group of 256 rows becomes tiles at once and is dropped, as the one-shot import
  does, so the decoded image never exists beside the layer (a 100 MP RGBA8 file would cost about 400 MB
  more, too much for a browser tab). An interlaced, animated or oriented PNG is decoded whole, turned
  upright in bands of 64 rows (`photocraft_codecs::OrientSteps`) and copied into tiles in bands; any
  other format decodes in one unit. The flatten runs in bands of four tiles (`composite_to_surface`,
  the tiles moved into the result), the resize in bands of 64 output rows
  (`photocraft_algo::resample::ResizeSteps`, the code `resize_surface` runs), and moving the pixels to
  where they land a tile at a time (`photocraft_raster::TranslateSteps`, the code
  `Surface::translated` runs). Without a cooperative session each stage is one unit and a desktop
  keeps its parallel flatten, resize and translate.
- The UI places through a job when `background_jobs || session.cooperative_jobs()`
  (`jobs_ui::place_in_background`); `background_jobs` stays off on the web, since save, print and
  the other commands gated on it need threads. The status bar shows the progress and Esc cancels.
- Measure it with `RAYON_NUM_THREADS=1 cargo test --release -p photocraft-engine --test
  place_steps_measure -- --ignored --nocapture` (a synthetic 4096×4096 RGBA PNG into a
  3600×4200 document). 2026-10-29, one core: 4096 row units of 0.1 ms, flatten bands 5.3 ms,
  resize bands 5.8 ms; the units that cannot be cut up are opening the PNG (6 ms), image to document
  (10 ms) and translate, layer and apply (13 ms, once 23 ms); 95 polls, 950 ms in all, as long as the
  inline place (1000 ms). Wasm is slower than a desktop core, so check a release web build too.


## Indexed Color timings

The stock Indexed Color dialog exposes Matte: None, Foreground Color, Background Color,
White, Black, 50% Gray, Netscape Gray and Other… (the shared Color Picker). Choosing Other…
opens the picker without replacing the current matte; Cancel leaves that choice unchanged, and
OK commits the picked `#rrggbb` in document RGB coordinates. Automation accepts `matte` as
`none`, `foreground`, `background`, `white`, `black`, `gray` (50% Gray, encoded
`#808080`), `netscapeGray` (Netscape Gray, encoded `#c0c0c0`) or `#rrggbb`. Foreground/background
tool colours are converted from the working RGB profile into the document profile and clipped
to its encodable RGB range before blending. A selected matte blends all
partially transparent edges; with Transparency on, fully clear pixels stay transparent.
With Transparency off, the selected matte also fills clear pixels. None retains the existing
hard-edged transparency/default flattening behavior. Indexed conversion retains the document's
ICC profile and encoded RGB sample representation; matte colours are interpreted in the document
RGB coordinate space. Default Indexed → RGB expands the stored RGB samples without converting
them to the working profile; an explicitly supplied destination profile still requests a CMS
conversion. Inline and worker dialog previews inherit the current foreground/background tool
colors, and changing those colors invalidates both cached frames and pending worker results,
including when the preview proxy factor changes. A same-color frame at the old factor can
remain visible during a drag until the new result arrives. This follows Adobe's documented
[Indexed Color conversion options](https://helpx.adobe.com/photoshop/desktop/adjust-color/color-modes/conversion-options-for-indexed-color-images.html).
`cargo run --release -p photocraft-engine --example indexed_color_perf -- image.png` measures
palette construction, Floyd–Steinberg diffusion, and the complete full-resolution CPU preview
path (proxy copy, engine command, result composition; excludes GPU upload/presentation).
It prints JSON lines for 8, 16, 32, 64, 128 and 256 colours, with one warmup and three measured
runs per count, plus palette and pixel hashes for exact before/after comparisons. Input files
stay local; do not publish personal images, palettes, or metadata with benchmark reports.

The synthetic 24 MP lookup comparison is reproducible with
`cargo test --release -p photocraft-algo indexed_diffusion_24mp_release_comparison -- --ignored --nocapture`.
It alternates linear/accelerated lookup order and checks identical indices and pixels.
For the 2026-10-09 local timings both binaries used `CARGO_PROFILE_RELEASE_LTO=false` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`; compare binaries built with the same settings.

On native desktop sessions, Indexed Color live previews calculate and flatten on one worker.
The last preview remains visible while dragging; intermediate settings are coalesced, and only
a result matching the current document revision, active layer, dialog and parameters is uploaded.
GPU upload/display conversion still run on the UI thread. Web and `PHOTOCRAFT_INLINE_JOBS=1`
sessions retain synchronous previews (the web has no threads; only Place is stepped there, see
Jobs without threads). Closing the dialog invalidates its result; an already
running calculation finishes without editing the session.

## Offscreen UI snapshots (no window)

Render the full UI headlessly with the real wgpu canvas, e.g. for design reviews or when the app
window would be occluded (macOS doesn't render occluded windows, so live `ui.screenshot` must raise
the window and steal focus):

```sh
cargo run --release -p photocraft-ui-egui --example snapshot -- \
    --out ui.png --size 1440x900 --scale 2 --open photo.jpg \
    --script '[["ui.set", {"tool": "type"}], ["ui.menu.invoke", {"id": "image.canvasSize"}]]'
```

`--script` is a list of control-protocol calls (`[method, params]`), applied in order.
Input calls (`ui.key`, `ui.type`, `ui.click`) now reply only after the app has processed the events,
so a following `ui.inspect` observes their effect.


## Photoshop Actions (.atn)

`craft-psd` reads Photoshop Actions files (`atn`, versions 12 and 16) and writes version 16
(Photoshop 6 and later); `photocraft-engine`'s `atn_cmds` maps their events onto commands (`actions.load`,
`actions.save`; the Actions panel menu's Load/Save Actions…; `photocraft-cli batch --actions
set.atn`). To see what a set holds (event ids, panel names, the parameter keys Photoshop
recorded) when adding an event to the table:

```sh
cargo run -p craft-psd --example atn_dump -- "Default Actions.atn"
cargo run -p craft-psd --example atn_roundtrip -- "Default Actions.atn"   # parse, write, diff
```

The Classic Actions panel asks before clearing, resetting, or replacing the library. Reset
offers OK, Cancel, and Append for PhotoCraft Basics. Replace validates the entire ATN archive
before it removes existing sets. The latest library change can be undone through Edit › Undo
without changing document History. Command callers use `confirm: true` with `actions.clearAll`,
`actions.reset` (mode `append` or `replace`), or `actions.replace`, then `actions.undoLibrary`
to undo. Use `actions.load` for a same-set import.

The real-file oracles are `corpus/atn/` (16 sets from seven public repositories, see *Test
corpora*): `craft-psd`'s corpus test parses every file and rewrites it byte for byte;
`photocraft-engine`'s loads, saves and reloads every set and caps the steps that still have no
PhotoCraft equivalent.

Events outside the table load as `actions.photoshopStep` steps that keep the descriptor
verbatim (so Save Actions writes them back) and fail at playback with the step's Photoshop name.

Recorded direct Gradient Map (`GrMp`) and Replace Color (`RplC`) forms are described in
[the ATN reference](atn.md#supported-direct-adjustment-settings), based on davidmann4's
measurements in #10603. Gradient Map keeps its event, fractional RGB stops and recorded name;
unsupported interpolation, midpoint and transparency settings remain preserved steps.
Replace Color accepts `labMinimum` / `labMaximum` (three D50 Lab numbers each), mutually
exclusive with RGB samples and localized settings. The new option matches native surface samples through
the document profile, retains alpha and untouched native pixels, and uses one undoable edit.
A zero tone shift validates its inputs without changing pixels. The existing RGB option keeps
its previous behavior. Explicit Lab bounds require a composite pixel-layer target.

Artboard from Group action settings follow [the measured guide/background behavior](atn.md#newer-events-string-id-only):
guide IDs are ignored session metadata, 1 or absent `changeBackground` applies the
background, and other integer flags give white. The group's bounds are retained.
Background-only `editArtboardEvent` uses the existing Artboard edit command; its
recorded rectangle/preset are retained for saving, without resizing the target.

`crates/psd/tests/it/atn_contract.rs` checks the parser's public API against small, independently
encoded version-16 fixtures (the version-12 ones are read by `atn_v12::`) in `crates/psd/tests/fixtures/atn/` (provenance and checksums in
its README): `cargo test -p craft-psd --test it atn_contract::`.
Recorded layer indexes and ordinals resolve against the full stack, including collapsed children
and hidden group-end positions. Indexed moves use the stack before the move. Recorded document
indexes are one-based opening order; a native numeric `document` parameter remains a zero-based
tab index. Layer comp references retain their name, index, ID or ordinal form when saved, including
the measured comp ordinals that reapply the current or first comp. Invalid comp indexes do nothing,
even with an empty comp list. Recording-document layer IDs and layer/comp offsets stay kept steps.
These rules follow [davidmann4's measured reference](https://github.com/storytold/photocraft/pull/10603)
(#10701).

## Remove Tool quality

`cargo run --release -p photocraft-engine --example remove_quality -- <dir> [out dir]` fills
holes (discs and thin lines over background) in five photos with `photocraft_algo::remove` and
prints, per hole, the PSNR against the original, `texture` (the fill's mean gradient over the
original's: below 1 it is smoother than what it replaces) and `seam` (the same on the band along the
hole's edge: above 1 the edge shows). With an out dir it writes original | hole | fill crops. The
photos are public domain, not committed; download them at 1920 px wide into `<dir>` as:

| File | Photo |
|---|---|
| `01.jpg` | [The Tetons and the Snake River](https://commons.wikimedia.org/wiki/File:Adams_The_Tetons_and_the_Snake_River.jpg), Ansel Adams, 1942 (U.S. National Archives) |
| `02.jpg` | [Ansel Adams, National Archives 79-AAB-01](https://commons.wikimedia.org/wiki/File:Ansel_Adams_-_National_Archives_79-AAB-01.jpg) (U.S. National Archives) |
| `03.jpg` | [Hiking at Crane Meadows National Wildlife Refuge](https://commons.wikimedia.org/wiki/File:Hiking_at_Crane_Meadows_National_Wildlife_Refuge_(49018614166).jpg) (USFWS) |
| `04.jpg` | [Meadow Anemone, Lake Andes National Wildlife Refuge](https://commons.wikimedia.org/wiki/File:Meadow_Anemone_Lake_Andes_National_Wildlife_Refuge_South_Dakota_(53923253226).jpg) (USFWS) |
| `06.jpg` | [Line5070, NOAA Photo Library](https://commons.wikimedia.org/wiki/File:Line5070_-_Flickr_-_NOAA_Photo_Library.jpg) (NOAA) |

`https://commons.wikimedia.org/wiki/Special:FilePath/<file name>?width=1600` serves each at the
size the cases were placed for (Commons rounds it to 1920). Timing on a 24 MP document through the
command: `cargo run --release -p photocraft-engine --example remove_bench`.

## PSD import pixel memory limits

PSD/PSB imports preflight layer, user-mask, merged-image, extra-channel and pattern pixel storage
before merged-image validation or decoding. The conservative estimate sums retained tile
storage (including padding and negative offsets) and the largest decode/conversion workspace.
It does not credit uniform-tile sharing or pruning, so some files that could fit after decoding
are refused. Valid off-canvas pixels are preserved; oversized layers are rejected rather than
clipped.

Native desktop platforms use an adaptive memory policy evaluated against currently available
physical RAM (excluding swap) and, where measurable, system commit headroom:
- **Hard budget (H)** for known memory, with A the available RAM and C the commit headroom:
  where C is known (Windows), $\min(C - r(C), \text{aggregate address-space cap})$, where the
  commit reserve $r(C) = \min(\max(C/4, 256 \text{ MiB}), 512 \text{ MiB})$; otherwise
  $\min(\lfloor 3A/4 \rfloor, A - 256 \text{ MiB}, \text{aggregate address-space cap})$. C counts the page
  file, which backs what free RAM cannot hold, and Windows refuses an allocation only past it, so
  there little free RAM asks for approval instead of refusing. An approved import therefore
  always leaves at least `LOW_MEMORY_RESERVE` (256 MiB) of the measurement that set H.
- **Soft budget (S)**: $\min(A/2, 8 \text{ GiB}, \max(A - 1 \text{ GiB}, A/4), \max(C - 512 \text{ MiB}, C/4), H)$
  (the commit term only where C is known).
- The low-memory band: with more than 4/3 GiB free, automatic opening is unchanged (it leaves
  1 GiB free). Below that, up to a quarter of the free RAM opens automatically and the rest goes
  to approval, up to $\min(3A/4, A - 256 \text{ MiB})$ (or the commit room where C is known). The commit reserve shrinks from a flat
  512 MiB to a quarter of the headroom with a 256 MiB floor. At or below 256 MiB of either
  measurement there is no room and every file is refused. For example 1 GiB free gives S = 256 MiB
  and H = 768 MiB; 512 MiB free gives S = 128 MiB and H = 256 MiB.
- Scratch-disk credit (see `docs/scratch-disks.md`) is added on top of these limits before a
  caller's limit applies; non-spillable memory stays against RAM alone.
- Files requiring $\le S$ are admitted automatically.
- Files requiring $S < E \le H$ prompt for explicit one-shot user confirmation ("Open anyway") in the UI. Headless callers default to no interactive dialog and require explicit per-invocation opt-in:
  - Engine commands: `file.openAs` and `file.placeEmbedded` take `approveHighMemory: bool` (default `false`); `file.approveMemory` takes `{"id": u64, "approve": bool = true}`.
  - Headless RPC / control protocol: `doc.open` and `doc.place` take `approveHighMemory: bool`.
  - MCP: `doc_open` and `doc_place` take `approve_high_memory: bool` (default `false`; a wrong type is refused, not coerced).
  - CLI: `convert`, `info`, `run`, and `batch` take `--approve-high-memory`.
  - Explicit approval authorizes imports within $(S, H]$ but never bypasses the hard memory budget $H$.
- Files requiring $> H$ are refused and cannot be overridden.
- When available RAM is unknown (an unsupported platform or a failed provider), native
  automatic admission is 2 GiB, not 8 GiB:
  $S = \min(2 \text{ GiB}, \max(C - 512 \text{ MiB}, C/4), H)$, where $H$ is the aggregate
  address-space cap (`native_platform_cap`), reduced by known commit headroom as above. Estimates above $S$ need the same
  explicit, per-invocation approval as known-memory estimates above $S$, and approval is possible
  up to $H$. Estimates above 8 GiB remain approvable; `MemoryBudget::warning_threshold` and
  `MemoryBudget::requires_uncertainty_warning` let callers show the uncertain-capacity warning.
  8 GiB is a warning threshold, not a hard ceiling, because the process may still run out of
  memory.
- These budgets apply to an import's **aggregate peak estimate**, not to one allocation: a peak
  may sum many layer, mask, merged and workspace buffers. Each individual buffer must still fit
  the target's layout limit (`isize::MAX`) and the decoder's own per-buffer allowance
  (`craft-psd`'s `MAX_DECODED_BYTES`, `photocraft-codecs`' `Limits::max_alloc`), which is
  enforced by fallible allocation or an explicit cap where that buffer is created. A 64-bit
  native process has no measurable aggregate address-space cap, so admission relies on explicit
  approval plus those per-buffer checks; 32-bit native uses a 2 GiB project cap
  (`NATIVE_32BIT_PEAK_CAP`), a product choice below its 4 GiB address space.
- WebAssembly (wasm32): automatic admission is 1 GiB; estimates above it use the same explicit
  approval. The architectural linear-memory limit is 4 GiB (65,536 × 64 KiB pages), shared with
  the runtime, stack, allocator, resident document and history, and one Rust allocation cannot
  exceed `isize::MAX` (2 GiB − 1). Admission uses a **project cap of 2 GiB**
  (`WASM_MAX_PEAK_BUDGET`) for the aggregate peak, chosen below the address space to leave room
  for the rest; it is not an architectural maximum, browsers often allow less, and allocation can
  still fail.
- macOS reads a conservative reclaimable-memory measurement through `sysinfo`'s safe API:
  $\min(\text{total} - \text{used}, \text{available})$, never below `free`. `total` is
  `HW_MEMSIZE`; `used` is `internal_page_count - purgeable_count + wire_count +
  compressor_page_count`; `available` is sysinfo's `available_memory` (`active + inactive +
  free_count`, where XNU counts speculative pages inside `free_count`); `free` is its
  `free_memory` (`free_count - speculative`). XNU documents *available memory* (active +
  inactive + free + speculative) as everything not wired, compressed or stolen, which counts
  anonymous working sets, while $\text{total} - \text{used}$ is the pool that can be handed out
  without evicting one: free + file-backed + purgeable pages, close to the fully-reclaimable
  pool jetsam monitors. Taking the smaller of the two keeps a counter disagreement
  conservative, and `free` is a measured floor because those pages are allocatable by
  definition. Swap is excluded. A genuine zero reading stays zero; unknown memory is reported
  only when the provider query demonstrably failed (zero installed size or zero used memory,
  which a live host cannot report). Linux reads `MemAvailable` from `/proc/meminfo` and
  constrains it by the memory cgroup: v2 from the unified hierarchy's
  `memory.max`/`memory.current`/`memory.swap.max`, using `cgroup.controllers` and
  `cgroup.subtree_control` to distinguish a genuinely disabled controller (and the interface-file
  exemption of the hierarchy root) from a view that is missing files it should expose; v1 from the
  `memory` controller mount found in `/proc/self/mountinfo` (including dedicated mounts, bind
  mounts and non-root process paths), applying every visible ancestor limit. When several mounts
  match, the widest view (the shortest cgroup mount root) is used so a deep bind mount cannot hide
  a constrained ancestor. Inactive page cache counts as reclaimable (`inactive_file` on v2,
  `total_inactive_file` on v1). A v1 `memsw` limit also caps RAM; per ancestor its swap allowance
  is `memsw limit - memory limit - swap already used`, and those allowances are combined
  separately from RAM headroom. A memory cgroup whose mount, path, membership, limit or usage
  cannot be read, or whose membership file is malformed or empty, leaves the host's
  `MemAvailable` and `SwapFree` (flagged `constraint_unreadable`): an upper bound, as on the
  platforms that have no cgroup figure at all. Reading it as zero refused every file, even a
  small JPEG, on machines with plenty of free RAM. PSD/PSB and layered-TIFF admission then treats
  available RAM as unknown, with the host's free RAM as the headroom: up to 2 GiB opens without
  asking, more needs approval (with the uncertain-capacity warning above 8 GiB), and nothing past
  the host's free RAM less its reserve is admitted. Flat imports (`check_fits`) are bounded by the
  host's free RAM and swap.
- Applications can lower the admission threshold with `ImportOptions::psd_max_pixel_bytes`; explicit caller limits may lower admission, never bypass the hard boundary.
- Concurrent PSD decodes are serialized using a process-wide, cancellation-aware admission gate, with nested decodes sharing the enclosing allowance.
- A pending high-memory approval is bound to one source and one estimate. The engine keeps at
  most 32 pending preflights and, separately, at most 1 GiB of source bytes
  (`Session::MAX_PENDING_PREFLIGHT_BYTES`): only an in-memory source holds data (a path streams
  from its file once opened), and an `Arc` shared by several preflights is counted once. The
  retention cap is not a pixel budget or an admission limit; it keeps an unanswered prompt from
  pinning unbounded memory, and is deliberately below the 2 GiB web hard cap. The charge is
  computed from the queue, so answering, cancelling, refusing or clearing releases it.
- The approval verifies the file it decodes, not the path it was told about: the importer opens
  the path once, reads `photocraft_io::FileIdentity` from that handle (Unix: device, inode,
  length, mtime and ctime with nanoseconds), refuses with `SourceChanged` when it is not the
  approved file, and re-reads the identity from the same handle when the memory preflight pauses
  for approval. Windows has no stable file-index API in `std`, so its identity is the length and
  modification time (a different file with both preserved is not distinguished there). The
  `file.approveMemory` permission is one-shot and is not journaled or recorded in an action. A
  refusal above the hard ceiling is the typed `PsdHardBudget` error (name, required, limit,
  `free_memory`), not a string, and it releases the queued source. Its message says where the
  limit comes from: the computer's memory on 64-bit desktop; the web build names its fixed cap;
  on 32-bit desktop the limit may be either, so the message mentions the 2 GiB cap and that the
  64-bit build may open the file. Those two also link the releases page. Sizes appear in GiB
  or MiB next to the exact bytes. When measured memory set the limit, the message also gives
  the free-memory reading and advises closing other apps.
- A layered TIFF (Photoshop layer data in tags 37724/34377) is admitted by the same policy
  before its composite is decoded. The page's tags are read into the PSD model first, without
  pixels; then that model's layer/workspace estimate, the decoded composite and its
  extra-sample planes, the planar big-endian merged copy, a 16-bit-float conversion's extra
  copies, the decoder's scratch buffers (one strip or tile per worker, see
  `codecs::TiffBands::decode_scratch_bytes`) and the decoder's copy of the tags are charged
  together, with the caller limit and approval flags from `ImportOptions`. A zero caller limit
  means the adaptive budget, as for a PSD. A TIFF whose layer tag cannot be read still opens
  flattened with the same warning as before, and that whole-image decode and conversion are
  bounded the same way. A layered TIFF opened inside another import spends the enclosing
  attempt's remaining allowance instead of resolving a fresh budget, and its admission guard is
  held across the composite decode and the PSD conversion, so a top-level import is charged
  once and a same-file continuation is never charged again.
- Before waiting for the decode gate, an import checks admission; it checks again with a fresh
  measurement once admitted, and only then decodes. This holds for the ordinary PSD and layered
  TIFF paths and for the standalone legacy `psd_to_document` conversion, so an ineligible file
  never waits behind an active decode. A nested import checks cancellation before consuming its
  parent's remaining allowance and takes the reentrant admission guard first, so a cancelled or
  refused nested import never spends the parent's budget. Hiding a large estimate behind a
  destroyed composite or a malformed layer tag does not bypass the obvious bound: the
  codecs' per-buffer limit (`Limits::max_alloc`) and the flat band check still apply to a page
  opened without Photoshop layers.

Headless RPC and MCP report approval-required memory errors with byte counts (`required`,
`softLimit`, `hardLimit`, and `availableRam` when known); here `availableRam` means available
physical RAM. A hard-budget refusal reports
`required` and `hardLimit`, plus `available` and `availableRam` when measured free memory set the
limit (the typed `free_memory` field). Both fields then contain the commit headroom where it is
known, else the available RAM, so `availableRam` can represent commit
headroom rather than physical RAM. There is never a soft limit, because no approval can raise
that ceiling. A limit set by the caller, the platform cap, or an unknown capacity carries no
free-memory figure. This holds for `doc.open` and `doc.place` and for the MCP `doc_open` and
`doc_place` tools, including a refusal from `file.openAs`/`file.placeEmbedded` reached through a
command. GUI automation imports currently cross a service boundary that returns string errors.

When measured free memory set the limit, the refusal message gives the free amount and ends with
"Close other apps and try again"; a reading of zero says PhotoCraft measured no free memory. The approval prompt warns that PhotoCraft may run out of
memory when opening the file would leave less than 1 GiB of the measured free RAM
(`LOW_MEMORY_WARNING_MARGIN`).

An import exceeding the hard budget returns `IoError::PsdImportBudget` with the estimated
and allowed byte counts (and `free_memory` when measured memory set the limit); imports requiring
confirmation return `IoError::PsdApprovalRequired` when unapproved. Damaged-file recovery never bypasses these memory guards. The legacy
`psd_to_document` conversion APIs cannot return an error, so they return an empty document and
an explicit warning on preflight refusal. Layer and mask pixel allocation failures also fail
ordinary imports instead of opening partial content.

User and real masks decode into tiles one tile row at a time, converting sample byte order
in place. Raw and RLE source-backed masks read only the current band (plus the RLE row index);
ZIP still inflates one whole plane before handing out bands. No full-mask interleave copy is
needed. A damaged later band discards all previously written bands of that mask.

Pattern block headers are inspected without decoding pixels. The same allowance includes
all decoded pattern planes, padded tiles, bitmap/indexed expansion and conversion copies,
including earlier records in a block that later proves malformed. Pattern conversion reserves
pixel buffers fallibly. Multichannel conversion uses one tile-row buffer and applies alpha/ink
polarity before writing tiles, without a full-plane float buffer or alpha readback.

The #8593 allowance covers these pixel paths, not total process
RSS: encoded input, parser metadata, smart-filter caches, embedded smart-object
contents, generated vector caches, and text preparation are outside it and retain their
existing limits. Joining these paths to a shared budget and streaming ZIP inflation are follow-up work. An accepted
estimate does not guarantee allocation success on a memory-constrained host.

The legacy `memory::available()` helper used by flat TIFF conversion keeps its established
meaning: on Linux it reports `MemAvailable + SwapFree`, now bounded by cgroup v2 swap limits or
v1 `memsw`, and it is `None` on Windows and macOS. The adaptive budget is the only consumer of
the macOS physical-memory provider. Banded flat TIFF pages keep that helper; a layered TIFF's
whole-image work is admitted by the adaptive policy above.

## Test corpora

Real files are our best oracles, but they are large binaries, so they never go into this
repository. They live in `corpus/` (gitignored) and are fetched at **pinned commits** and checked
against committed **sha256 manifests**. All pins are in one place:
[`xtask/src/corpus_pins.rs`](../xtask/src/corpus_pins.rs).

| Directory | What | Source | Manifest |
|---|---|---|---|
| `corpus/photoshop/` | 258 PSDs we authored with Photoshop: smart filters, layer-style effect shapes, the text engine, adjustments in every mode and depth | https://github.com/storytold/photocraft-corpus (ours, MIT OR Apache-2.0) | `xtask/photoshop-corpus.sha256` |
| `corpus/gimp/` | 14 XCF files written by GIMP 3.2.6 with GIMP's merged rendering of each as a PNG (28 files), the oracles of the XCF reader | https://github.com/storytold/photocraft-corpus (ours, MIT OR Apache-2.0; its own pin) | `xtask/gimp-corpus.sha256` |
| `corpus/psd/` | 170 small psd-tools and ag-psd files, the mix most PSD tests use | psd-tools and ag-psd upstreams (MIT) | `xtask/psd-corpus.sha256` |
| `corpus/psd-tools/` | the complete psd-tools test set (309 files) | psd-tools upstream (MIT) | `xtask/psd-tools-corpus.sha256` |
| `corpus/heif/` | 9 small HEIC/HEIF files (checkerboards, RGB strips, a grid-tiled photo with EXIF/XMP, each with Apple's decode as `.ref.png`; a 10-bit RGBA file with its source PNG), for the `heif` feature | heic-rs (MIT OR Apache-2.0) and pillow-heif (BSD-3-Clause) upstreams | `xtask/heif-corpus.sha256` |
| `corpus/exr/` | the 5 deep OpenEXR test images (scanline deep data with half colour and u32 ID channels; 2.3 MB), checked against the ID manifests of their upstream sidecars | OpenEXR upstream at v3.5.2 (BSD-3-Clause) | `xtask/exr-corpus.sha256` |
| `corpus/affinity/` | 21 public Affinity documents and the 18 Affinity 3 samples for #1606, with exported PNG references | vector-art and affinity-samples (CC0), AFDesignLoad, Jac21/Branding and AssetStoreTemplate (MIT) upstreams | `xtask/affinity-corpus.sha256` |
| `corpus/atn/` | 16 Photoshop Actions sets from seven public repositories (frequency separation, adjustments, Save for Web, generative workflows…), the real-file oracles of the `.atn` parser and import | sbaril, bjango, BKWLD, atntools, trimmer, alpha-utility, gif-creator upstreams (MIT, BSD, Unlicense) | `xtask/atn-corpus.sha256` |
| `corpus/pngsuite/` | PngSuite | schaik.com release archive (public domain) | (fixed archive) |

```sh
cargo xtask corpus                 # where each corpus lives, its pin, present or missing
cargo xtask corpus --all           # fetch everything missing or stale (cold: about 15 s; verified copies are left alone)
cargo xtask test-corpus            # fetch, then cargo test --release --features corpus (+ heif on codecs, io) on psd, codecs, io, engine
cargo xtask test-corpus -p io      # narrow to one crate (repeat -p for more)
cargo xtask test-corpus --changed  # only if psd, io, codecs, compose, gpu, text, format or affinity changed vs origin/main
cargo xtask test-corpus -- --nocapture   # pass arguments to the test binaries (per-file tables)
scripts/fetch-corpus.sh            # the same as cargo xtask corpus --all
```

**Opt-in locally, strict when opted in, always in CI.**

- The corpus tests sit behind the `corpus` cargo feature of `craft-psd`, `photocraft-codecs`,
  `photocraft-io` and `photocraft-engine`, so plain `cargo test` neither compiles nor needs them.
  The HEIF ones also need the `heif` feature of `photocraft-codecs`/`photocraft-io` (test-corpus
  turns it on).
- With the feature on, a missing corpus is a failure ("run `cargo xtask corpus --all`"), never a
  silent skip, and every floor is enforced.
- The tests that walk `corpus/psd`, `corpus/psd-tools` and `corpus/photoshop` take each
  directory's fixed sample (`photocraft-testkit`'s `corpus` module: every colour mode and depth,
  PSD and PSB, every tagged block key outside the large files, each oracle kind, at small canvas
  sizes), so each test stays near a second. `PHOTOCRAFT_FULL_SWEEP=1` takes every file, as it
  takes every case of the testkit sweeps; the Affinity test's sampled rows are marked in its table.
  A sample file a pin removes fails the test: pick its replacement for the sample.
- If you touch psd, io, codecs, compose, gpu, text or format, run `cargo xtask test-corpus` before
  you finish, and `PHOTOCRAFT_FULL_SWEEP=1 cargo xtask test-corpus` when the change could reach
  files outside the samples.
- CI: the Linux gate builds the corpus tests in (`PHOTOCRAFT_CORPUS_TESTS=1`) and each test shard
  runs `cargo xtask corpus --all` first (pinned, sha256-verified, about 20 MB). Pull requests and
  main run the samples; the nightly run sets `PHOTOCRAFT_FULL_SWEEP=1` and runs every file.

**Our own corpus: [photocraft-corpus](https://github.com/storytold/photocraft-corpus).**

- **Authoring clone:** a normal git clone, `git clone git@github.com:storytold/photocraft-corpus.git`,
  placed next to this checkout (`../photocraft-corpus`). Its generators write there, and you commit
  and push there.
- **Consuming copy:** `corpus/photoshop/` here. It is a plain directory: the pinned snapshot
  (downloaded as the codeload tarball of the pinned commit, then verified).
- **Local mode:** `cargo xtask corpus --photoshop --local` copies `photoshop/` (and `--gimp --local` `gimp/`) from
  `../photocraft-corpus` (or `PHOTOCRAFT_CORPUS_REPO=<path>`) instead of downloading. It warns when
  the clone's HEAD isn't the pin or its files differ from the manifest. Use it to test regenerated
  files before pushing: `cargo xtask test-corpus --local` copies them and runs every corpus test.
- **Bumping the pin:** commit and push in photocraft-corpus, then in a PR here set
  `PHOTOCRAFT_CORPUS_COMMIT` in `corpus_pins.rs` (`PHOTOCRAFT_CORPUS_GIMP_COMMIT` for `gimp/`), run
  `cargo xtask corpus --photoshop --update-manifest` (or `--gimp --update-manifest`), commit the manifest diff, run
  `cargo xtask test-corpus`, and raise floors that improved.
- **Not a submodule or a subtree:** a subtree would put the binaries back into this repository's
  history, and submodules cause init and detached-HEAD friction for every contributor. A pin plus a
  manifest gives the same reproducibility.
- The third-party sets (psd-tools, ag-psd, PngSuite) are fetched from their upstreams the same way,
  and are never copied into photocraft-corpus.

## PSD write recipes

The PSD write oracle exercises actual edits before export. The recipe runner opens each
base with `photocraft-cli`, applies its commands to a uniquely selected layer, exports
and reopens the PSD, and checks the specified properties (it reads layers with
`photocraft-cli info --detail`). It records the generated
files and results for a later independent Photoshop verification (#6130).

```sh
cargo xtask corpus --photoshop
cargo build -p photocraft-cli --release
cargo xtask psd-write-oracle xtask/psd-write-oracle/starter.json corpus/photoshop target/release/photocraft-cli target/psd-write-oracle
```

The output directory must not exist. It contains `report.json`, `manifest.json`, a
candidate PSD per successful export, a `base.psd` copy of the hashed base bytes, and
CLI stdout/stderr for diagnosis. The CLI runs on that copy, so it never opens the corpus.
A failed case does not prevent the other cases from running, but the command exits nonzero.
Once an export succeeded, a failing case keeps its candidate in the manifest, with an
`exported file: ...` error if reopening or checking it failed.
The manifest records the checkout revision, whether tracked files were modified, the
CLI binary hash, recipe hash, corpus revision and candidate hashes (revision and
dirty state are `unknown` outside a git checkout). The checkout
revision does not establish where a supplied binary was built; use a binary built from
that revision and preserve the CI run's provenance. Missing fonts and other warnings
are recorded. The runner never overwrites or opens its input PSDs beyond hashing them.

Recipes are versioned JSON (`version` must be `1`; any other value is rejected). Unknown keys anywhere in a recipe are an error, so a typo never passes as "nothing to check". A case has an `id` that is unique ignoring letter case (it names the case's output directory), a relative `base` PSD path,
its `base_sha256`, a `target` with layer `kind` and optional `name`, and `checks`.
An optional list of `commands` contains a `command` id and `params`; the runner
supplies the resolved `layer` id. Targets that match zero or multiple layers fail.
Only `type.*` and `layer.layerStyle.*` commands are accepted, except `layer.layerStyle.contours.*`,
which edit the contour library rather than the document and can read or write any file. Checks use JSON pointers
relative to the inspected layer: `unchanged` requires a present, equal value before
and after; `equals` checks the exported value; `changed_to` requires the exported
value to match and differ from the base. Numbers compare by exact value, so `17` equals `17.0`. Every edited case needs a `changed_to` check.
Every check is run and reported (not only the first failure), each result naming the layer and the property path. See the starter recipes for examples. Regenerate hashes when deliberately changing
the corpus pin, and review them against `xtask/photoshop-corpus.sha256`.

These checks use PhotoCraft's own importer and inspector; they do **not** prove that
Photoshop can open the output or interprets it correctly. The report marks those
stages `not_run`. The ordinary CI gate does not yet run this recipe command or
upload its artifacts; that integration and the Photoshop judge are separate work.

## Rendering fidelity (PSD oracle)

`cargo xtask test-corpus -p io -- --nocapture` compares our composite of every corpus PSD with
Photoshop's own merged image (PASS ≤ 2/255) and checks that export → re-import renders the same,
per source with its own floors: `corpus/psd`, the psd-tools set (also a truncation/corruption sweep
over every file that must never panic) and our Photoshop set `corpus/photoshop` (per-feature-group
totals: `smart-filters`, `effects`, `text`, `adjustments/<mode><bits>`). Smart objects and type
layers composite Photoshop's cached pixels there; `cargo xtask test-corpus -p engine -- --nocapture`
(`crates/engine/tests/it/photoshop_oracles.rs`) re-renders them with our smart-filter stack and text
engine and is the failure map for both. A panic is reported as `CRASH` and fails the run. Files without a real merged image (Maximize Compatibility off)
are judged against their embedded thumbnail instead (`PASS (thumbnail)`, a strict low-resolution
check); a file only SKIPs when it has no oracle at all. Raise the floors in `crates/io/tests/it/corpus.rs` when they
improve; never lower them. Synthetic reproductions of corpus findings live in
`crates/io/tests/it/corpus_regressions.rs` (corpus files are never committed). To dig into one file:

```sh
cargo run --release -p photocraft-io --example oracle_diff -- corpus/psd/<file>.psd 0 png /tmp/diff.png
```

writes ours | Photoshop | a diff heatmap side by side; `col`, `row`, `worst [n]`, `grid x0 y0 x1 y1 [ch]`,
`layerpx x y` and `DUMP_FX=1` print samples, the worst pixels, value grids, per-layer pixels and raw
effect descriptors. Findings so far: fill-layer gradients are framed by the layer's mask bounds;
Photoshop's gradient Smoothness is a Catmull-Rom blend and "Perceptual" interpolation is Oklab
(baked into dense stops on import, `crates/io/src/gradient_bake.rs`); a shape layer's vector
stroke is drawn above its clipped layers; linked effect patterns tile from the layer's `fxrp`
reference point; stroke distances follow a 5 × 5 chamfer metric (1, √2, √5) seeded at sub-pixel
edge offsets; interior effects keep the layer's alpha; outside strokes blend onto the backdrop with
their own modes, an upper stroke covering lower ones.

## System printing

`file.print` and `file.printOneCopy` keep PDF layout, scaling, marks and ICC conversion in
PhotoCraft and submit the rendered bytes through `craft-print` at the Git revision pinned in
`Cargo.toml`. CUPS streams the PDF on macOS/Linux; Windows uses the shared Windows PDF backend.
The driver receives exact physical sheet size so it does not scale PhotoCraft's layout twice.
Windows raster printing does not establish physical-printer colour fidelity; test critical
photo output with the actual printer and its profile.

Desktop commands run composition and submission on a background worker. The UI reports success
only when the spooler accepts the job; remove submitted jobs in the system print queue. Headless
`Session::execute` stays synchronous. The returned `pdf` is `null` for a spool-only job, and
`command` is a diagnostic preview, not an executable command with a PDF path. Supplying `output`
keeps a PDF at that path and defaults `send` to false. `dryRun` renders the PDF and reports the
backend command without submitting; it writes a PDF only when `output` is explicit. `send: false`
without an output requires `dryRun: true`. Remembered print settings omit `output`, `dryRun` and
`send`, so Print One Copy derives submission from its own output choice. Shared spooler transport
files are automatically removed on Windows; CUPS needs none.
