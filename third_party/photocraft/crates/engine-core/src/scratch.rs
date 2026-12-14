//! Native tile storage configuration, kept out of the preference data model.

use std::sync::{Mutex, PoisonError};

use crate::prefs::Preferences;

/// A web session has no filesystem or memory-supervision thread.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
pub(crate) struct Runtime;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::Runtime;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    // Weak ownership: the process-wide cache cannot keep a session's worker alive.
    pub(crate) struct Runtime {
        _worker: Arc<Worker>,
    }

    impl Default for Runtime {
        fn default() -> Self {
            static SHARED: OnceLock<Mutex<Weak<Worker>>> = OnceLock::new();
            let mut shared = SHARED.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
            let worker = shared.upgrade().unwrap_or_else(|| {
                let worker = Arc::new(Worker::start());
                *shared = Arc::downgrade(&worker);
                worker
            });
            Self { _worker: worker }
        }
    }

    struct Worker {
        stop: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    impl Worker {
        fn start() -> Self {
            let stop = Arc::new((Mutex::new(false), Condvar::new()));
            let flag = stop.clone();
            let thread = std::thread::Builder::new()
                .name("pc-memory-residency".into())
                .spawn(move || {
                    let _maintenance = photocraft_raster::spill::background_maintenance();
                    let mut measured = Instant::now();
                    loop {
                        let (lock, wake) = &*flag;
                        let stopped = lock.lock().unwrap_or_else(PoisonError::into_inner);
                        let (stopped, _) = wake.wait_timeout_while(stopped, Duration::from_millis(100), |stop| !*stop).unwrap_or_else(PoisonError::into_inner);
                        if *stopped {
                            break;
                        }
                        drop(stopped);
                        if measured.elapsed() >= Duration::from_secs(2) {
                            photocraft_raster::memory::refresh();
                            measured = Instant::now();
                        }
                        photocraft_raster::spill::maintain_budget();
                    }
                })
                .ok();
            // If spawning fails, raster's synchronous fallback still enforces the budget.
            Self { stop, thread }
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            let (lock, wake) = &*self.stop;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            wake.notify_all();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn workers_stop_join_and_can_restart() {
            for _ in 0..3 {
                let worker = Worker::start();
                assert!(worker.thread.is_some());
                let stop = worker.stop.clone();
                let began = Instant::now();
                drop(worker);
                assert!(*stop.0.lock().unwrap());
                assert!(began.elapsed() < Duration::from_secs(2));
            }
        }

        #[test]
        fn sessions_share_supervision_without_static_ownership() {
            let a = Runtime::default();
            let b = Runtime::default();
            assert!(Arc::ptr_eq(&a._worker, &b._worker));
            let weak = Arc::downgrade(&a._worker);
            drop((a, b));
            // Other engine tests can hold the shared runtime concurrently; a private worker
            // proves the same ownership contract without depending on their timing.
            let worker = Arc::new(Worker::start());
            let private = Arc::downgrade(&worker);
            drop(worker);
            assert!(private.upgrade().is_none());
            drop(weak);
        }

        #[test]
        fn preferences_use_fixed_scratch_capacity_in_an_isolated_process() {
            const CHILD: &str = "PHOTOCRAFT_SCRATCH_CAPACITY_TEST_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "scratch::native::tests::preferences_use_fixed_scratch_capacity_in_an_isolated_process"])
                    .env(CHILD, "1")
                    .status()
                    .unwrap();
                assert!(status.success(), "isolated scratch test failed: {status}");
                return;
            }

            // If configure uses this query even once, it pauses for lack of room. This catches an
            // override that is missing or is installed after configuring the scratch directory.
            photocraft_raster::spill::set_volume_space_for_tests(|_| Some((0, 64 << 30)));
            super::super::configure(&super::super::Settings::of(&crate::prefs::Preferences::default()));
            assert!(!photocraft_raster::spill::paused());
            let room = (32_u64 << 30) - (64_u64 << 30) / 20;
            assert_eq!(photocraft_raster::spill::scratch_capacity(), Some(room - room / 64));
        }

        /// A preference edit that changes neither Memory Usage nor the scratch disks configures
        /// neither again: a dragged dialog remembers its place through a preference edit every
        /// frame, and configuring took milliseconds each time.
        #[test]
        fn unrelated_preference_edits_leave_the_scratch_disk_alone() {
            const CHILD: &str = "PHOTOCRAFT_SCRATCH_UNRELATED_EDIT_TEST_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "scratch::native::tests::unrelated_preference_edits_leave_the_scratch_disk_alone"])
                    .env(CHILD, "1")
                    .status()
                    .unwrap();
                assert!(status.success(), "isolated scratch test failed: {status}");
                return;
            }

            let mut session = crate::Session::new();
            // As at startup (`prefs_ui::startup`).
            session.apply_prefs();
            let configured = photocraft_raster::memory::configuration_generation;
            let before = configured();
            session.edit_prefs(|p| {
                p.sections.insert("photocraft.test.window".into(), serde_json::json!({"x": 1}));
            });
            assert_eq!(configured(), before, "a section edit configured the scratch disk again");
            session.edit_prefs(|p| p.performance.memory_usage_percent = Some(p.performance.memory_usage_percent.unwrap_or(70) - 10));
            assert!(configured() > before, "a Memory Usage edit must reach the memory budgets");
        }

        #[test]
        fn preferences_restore_shared_scratch_after_another_session_reconfigures_it() {
            const CHILD: &str = "PHOTOCRAFT_SCRATCH_SESSION_HANDOFF_TEST_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "scratch::native::tests::preferences_restore_shared_scratch_after_another_session_reconfigures_it"])
                    .env(CHILD, "1")
                    .status()
                    .unwrap();
                assert!(status.success(), "isolated scratch test failed: {status}");
                return;
            }

            let primary_dir = tempfile::tempdir().unwrap();
            let temporary_dir = tempfile::tempdir().unwrap();
            let set = |session: &mut crate::Session, mb, dir: &std::path::Path| {
                session.edit_prefs(|p| {
                    p.performance.memory_usage_mb = mb;
                    p.performance.memory_usage_percent = None;
                    p.scratch_disks.disks = vec![crate::prefs::ScratchDisk { path: dir.to_string_lossy().into_owned(), enabled: true }];
                });
            };
            let actual = || (photocraft_raster::memory::stats().1.process_ceiling_bytes >> 20, photocraft_raster::spill::stats().dir);
            let configured = photocraft_raster::memory::configuration_generation;
            let mut primary = crate::Session::new();
            let mut temporary = crate::Session::new();
            let primary_settings = (2048, Some(primary_dir.path().to_path_buf()));
            let temporary_settings = (1024, Some(temporary_dir.path().to_path_buf()));

            set(&mut primary, 2048, primary_dir.path());
            assert_eq!(actual(), primary_settings);
            let first = configured();
            set(&mut temporary, 2048, primary_dir.path());
            assert_eq!(configured(), first, "a different session with the same settings does not configure again");

            set(&mut temporary, 1024, temporary_dir.path());
            assert_eq!(actual(), temporary_settings);
            let replaced = configured();
            primary.edit_prefs(|p| {
                p.sections.insert("photocraft.test.window".into(), serde_json::json!({"x": 1}));
            });
            assert_eq!(actual(), primary_settings, "the next main-session edit reapplies both process-wide settings");
            assert_eq!(configured(), replaced + 1);
            primary.apply_prefs();
            assert_eq!(configured(), replaced + 1, "steady-state preference applications stay cheap");
            primary.edit_prefs(|p| p.scratch_disks.disks.clear());
        }
    }
}

/// What [`configure`] reads from the preferences. An edit that leaves it the same leaves the
/// scratch disk and the memory budgets as they are ([`crate::Session::apply_prefs`]): configuring
/// them again re-measures memory, probes the scratch folder and restarts a paused disk's backoff,
/// which takes milliseconds, and preference edits come once per frame while a remembered window
/// is dragged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    percent: Option<u8>,
    absolute_mb: u32,
    /// The first enabled scratch disk.
    #[cfg(not(target_arch = "wasm32"))]
    dir: Option<std::path::PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    size_limit_mb: u32,
    /// The tile budget's override (`PHOTOCRAFT_TILE_BUDGET_MB`), when set.
    #[cfg(not(target_arch = "wasm32"))]
    tile_override: Option<usize>,
}

impl Settings {
    pub(crate) fn of(prefs: &Preferences) -> Self {
        Settings {
            percent: prefs.performance.memory_usage_percent,
            // The web build's cap applies here too (effective_memory_usage_mb).
            absolute_mb: prefs.performance.effective_memory_usage_mb(),
            #[cfg(not(target_arch = "wasm32"))]
            dir: prefs
                .scratch_disks
                .disks
                .iter()
                .find(|d| d.enabled && !d.path.trim().is_empty())
                .map(|d| if d.path.trim() == "(system temp)" { system_temp_dir() } else { std::path::PathBuf::from(d.path.trim()) }),
            #[cfg(not(target_arch = "wasm32"))]
            size_limit_mb: prefs.scratch_disks.size_limit_mb,
            #[cfg(not(target_arch = "wasm32"))]
            tile_override: std::env::var_os("PHOTOCRAFT_TILE_BUDGET_MB").is_some().then(|| prefs.performance.tile_budget_bytes()),
        }
    }
}

/// Changes the process-wide memory and scratch configuration only when the last request differs.
pub(crate) fn configure(settings: &Settings) {
    // Any session can set these globals. Hold the lock through both writes so requests cannot
    // interleave and leave the memory policy and spill folder from different sessions.
    static CONFIGURED: Mutex<Option<Settings>> = Mutex::new(None);
    let mut configured = CONFIGURED.lock().unwrap_or_else(PoisonError::into_inner);
    if configured.as_ref() == Some(settings) {
        return;
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    photocraft_raster::spill::use_test_volume_space();
    let budget = photocraft_raster::memory::configure(photocraft_raster::memory::Policy {
        percent: settings.percent,
        absolute_bytes: u64::from(settings.absolute_mb).saturating_mul(1 << 20),
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        // An unusable or full directory pauses eviction without dropping resident pixels and
        // is retried with backoff; History's byte limit applies meanwhile (sync_scratch_state).
        // The reason is exposed in ui.inspect and the application's status bar.
        let tiles = settings.tile_override.unwrap_or_else(|| usize::try_from(budget.tile_bytes).unwrap_or(usize::MAX));
        let limit = settings.size_limit_mb;
        photocraft_raster::spill::set_size_cap((limit > 0).then(|| u64::from(limit).saturating_mul(1 << 20)));
        let _ = photocraft_raster::spill::configure(settings.dir.as_deref(), tiles);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = budget;
    // A paused scratch disk keeps its requested folder and retries on its own. Keep the same
    // request cached so an unrelated preference edit does not restart its backoff.
    *configured = Some(settings.clone());
}

/// The folder the `(system temp)` scratch disk names: the system's temporary folder, except on
/// Linux when that is kept in memory (a `tmpfs` /tmp), where spilling would free nothing. Then it
/// is `/var/tmp` when that is writable and on disk, else `$XDG_CACHE_HOME/photocraft/scratch`
/// when that is on disk; with neither, the system's temporary folder stays.
/// Worked out once per process; the Linux lookups that take longer than [`linux::LOOKUP_WAIT`]
/// (a stuck mount) leave the system's temporary folder as it is.
#[cfg(not(target_arch = "wasm32"))]
pub fn system_temp_dir() -> std::path::PathBuf {
    static DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let temp = std::env::temp_dir();
        #[cfg(target_os = "linux")]
        {
            let (send, answer) = std::sync::mpsc::channel();
            let probe = temp.clone();
            let spawned = std::thread::Builder::new().name("scratch-temp-lookup".into()).spawn(move || {
                let _ = send.send(linux::disk_backed_system_temp(&probe));
            });
            if spawned.is_ok()
                && let Ok(Some(dir)) = answer.recv_timeout(linux::LOOKUP_WAIT)
            {
                return dir;
            }
        }
        temp
    })
    .clone()
}

#[cfg(target_os = "linux")]
mod linux {
    use photocraft_raster::memory::system::memory_backed_in;
    use std::path::{Component, Path, PathBuf};
    use std::time::Duration;

    /// How long the folder lookups may take: the wait the scratch disk gives a slow folder.
    pub(super) const LOOKUP_WAIT: Duration = Duration::from_secs(2);

    /// [`disk_backed_temp`] on this system's mount table and folders. Without a working
    /// directory to place a relative `temp` in, the system's temporary folder stays.
    pub(super) fn disk_backed_system_temp(temp: &Path) -> Option<PathBuf> {
        let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
        let cwd = std::env::current_dir().ok()?;
        let writable = |dir: &Path| tempfile::Builder::new().prefix(".photocraft-").tempfile_in(dir).is_ok();
        let cache_scratch = || cache_home().map(|cache| real(&cwd, &cache.join("photocraft").join("scratch")));
        disk_backed_temp(&real(&cwd, temp), || real(&cwd, Path::new("/var/tmp")), &mountinfo, writable, cache_scratch)
    }

    /// `path` resolved one component at a time the way creating it will resolve it: a relative
    /// one (a relative `TMPDIR`) from the working directory `cwd`, each existing folder made
    /// canonical, through any symlink, and each `..` stepping out of the folder resolved so far,
    /// which is a real folder once created. So a folder not created yet is placed on the mount
    /// that will hold it, even with a `..` after a folder that is missing.
    fn real(cwd: &Path, path: &Path) -> PathBuf {
        let mut resolved = PathBuf::new();
        for component in cwd.join(path).components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    resolved.pop();
                }
                _ => {
                    resolved.push(component);
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                    }
                }
            }
        }
        resolved
    }

    /// The disk-backed folder to spill to instead of the memory-backed `temp`, or `None` when
    /// `temp` is on disk (or nothing better is known). `var_tmp` gives the canonical `/var/tmp`,
    /// since one symlinked into a `tmpfs` /tmp is memory-backed too, and `cache_scratch` the
    /// canonical scratch folder in the user's cache, which is skipped when memory-backed as well;
    /// they and `writable` are only asked once `temp` proves memory-backed.
    pub(super) fn disk_backed_temp(
        temp: &Path,
        var_tmp: impl FnOnce() -> PathBuf,
        mountinfo: &str,
        writable: impl FnOnce(&Path) -> bool,
        cache_scratch: impl FnOnce() -> Option<PathBuf>,
    ) -> Option<PathBuf> {
        if !memory_backed_in(mountinfo, temp) {
            return None;
        }
        let var_tmp = var_tmp();
        if !memory_backed_in(mountinfo, &var_tmp) && writable(&var_tmp) {
            return Some(var_tmp);
        }
        cache_scratch().filter(|scratch| !memory_backed_in(mountinfo, scratch))
    }

    /// `$XDG_CACHE_HOME`, else `~/.cache`; the XDG spec ignores a relative value.
    pub(super) fn cache_home() -> Option<PathBuf> {
        let absolute = |key: &str| std::env::var_os(key).map(PathBuf::from).filter(|path| path.is_absolute());
        absolute("XDG_CACHE_HOME").or_else(|| absolute("HOME").map(|home| home.join(".cache")))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A mount table with `/` on ext4, plus each `(mount point, filesystem)` in order, the
        /// mount points escaped as the kernel writes them.
        fn table(mounts: &[(&str, &str)]) -> String {
            let mut text = String::from("22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n");
            for (i, (point, fstype)) in mounts.iter().enumerate() {
                let point = point.replace('\\', "\\134").replace(' ', "\\040").replace('\t', "\\011").replace('\n', "\\012");
                text.push_str(&format!("{} 22 0:{} / {point} rw,nosuid,nodev shared:{} - {fstype} {fstype} rw\n", 30 + i, 40 + i, 10 + i));
            }
            text
        }

        fn resolve(mountinfo: &str, writable: bool) -> Option<PathBuf> {
            disk_backed_temp(
                Path::new("/tmp"),
                || PathBuf::from("/var/tmp"),
                mountinfo,
                |_| writable,
                || Some(PathBuf::from("/home/u/.cache/photocraft/scratch")),
            )
        }

        /// A disk-backed /tmp is kept without looking `/var/tmp` up, which could hang on a stuck mount.
        fn kept(mountinfo: &str) -> bool {
            fn looked_up<T>(what: &str) -> T {
                panic!("{what} looked up for a disk-backed /tmp")
            }
            disk_backed_temp(Path::new("/tmp"), || looked_up("/var/tmp"), mountinfo, |_| looked_up("writability"), || looked_up("the cache folder")).is_none()
        }

        #[test]
        fn a_tmpfs_tmp_moves_to_a_disk_backed_folder() {
            let cache = PathBuf::from("/home/u/.cache/photocraft/scratch");
            assert_eq!(resolve(&table(&[("/tmp", "tmpfs")]), true), Some(PathBuf::from("/var/tmp")), "tmpfs /tmp, disk-backed /var/tmp");
            assert_eq!(resolve(&table(&[("/tmp", "ramfs")]), true), Some(PathBuf::from("/var/tmp")), "ramfs counts as memory too");
            assert_eq!(resolve(&table(&[("/tmp", "tmpfs")]), false), Some(cache.clone()), "a /var/tmp that can't be written is skipped");
            assert_eq!(resolve(&table(&[("/tmp", "tmpfs"), ("/var/tmp", "tmpfs")]), true), Some(cache.clone()), "memory-backed /var/tmp");
            assert_eq!(
                disk_backed_temp(Path::new("/tmp"), || PathBuf::from("/tmp"), &table(&[("/tmp", "tmpfs")]), |_| true, || None),
                None,
                "a /var/tmp linked into /tmp and no cache folder: nothing better than /tmp"
            );
        }

        #[test]
        fn a_memory_backed_cache_is_not_a_fallback() {
            let all_in_memory = [("/tmp", "tmpfs"), ("/var/tmp", "tmpfs")];
            assert_eq!(resolve(&table(&[&all_in_memory[..], &[("/home", "tmpfs")]].concat()), true), None, "home kept in memory");
            assert_eq!(resolve(&table(&[&all_in_memory[..], &[("/home/u/.cache", "tmpfs")]].concat()), true), None, "cache kept in memory");
        }

        /// A scratch folder not created yet lands where its nearest existing folder really is.
        #[test]
        fn a_folder_not_created_yet_resolves_through_its_parent() {
            let root = tempfile::tempdir().unwrap();
            let real_root = std::fs::canonicalize(root.path()).unwrap();
            std::fs::create_dir(real_root.join("target")).unwrap();
            std::os::unix::fs::symlink(real_root.join("target"), real_root.join("link")).unwrap();
            assert_eq!(real(Path::new("/"), &real_root.join("link/photocraft/scratch")), real_root.join("target/photocraft/scratch"));
            assert_eq!(real(Path::new("/"), &real_root.join("link")), real_root.join("target"), "an existing folder");
        }

        /// A `..` after a folder not created yet steps back to where creating the path will go, so
        /// the mount check sees the folder that receives the scratch files, not the spelling.
        #[test]
        fn a_dot_dot_after_a_missing_folder_resolves_where_spilling_goes() {
            let root = tempfile::tempdir().unwrap();
            let real_root = std::fs::canonicalize(root.path()).unwrap();
            std::fs::create_dir_all(real_root.join("deep/target")).unwrap();
            std::os::unix::fs::symlink(real_root.join("deep/target"), real_root.join("link")).unwrap();
            assert_eq!(
                real(Path::new("/"), &real_root.join("missing/./../link/scratch")),
                real_root.join("deep/target/scratch"),
                "through the symlink after `..`"
            );
            assert_eq!(
                real(Path::new("/"), &real_root.join("link/../missing/scratch")),
                real_root.join("deep/missing/scratch"),
                "`..` leaves a symlink's target, not the link's folder"
            );
            assert_eq!(
                real(Path::new("/"), &real_root.join("missing/../target-scratch")),
                real_root.join("target-scratch"),
                "nothing left over of the missing folder"
            );

            // Stand-ins for the memory-backed temporary folders, so the mount holding `root` (often
            // `/tmp`) stays on disk and only the cache mount can make the cache memory-backed.
            let cache = real_root.join("deep/target");
            let mountinfo = table(&[("/memory/tmp", "tmpfs"), ("/memory/var-tmp", "tmpfs"), (cache.to_str().unwrap(), "tmpfs")]);
            let cache_scratch = || Some(real(Path::new("/"), &real_root.join("missing/../link/photocraft/scratch")));
            assert_eq!(
                disk_backed_temp(Path::new("/memory/tmp"), || PathBuf::from("/memory/var-tmp"), &mountinfo, |_| true, cache_scratch),
                None,
                "a cache spelt through a missing folder is still seen in memory"
            );
        }

        /// A relative `TMPDIR` names a folder from the working directory, so a leading `..` leaves
        /// it: the mount check sees the sibling folder that spilling uses, not one under `cwd`.
        #[test]
        fn a_relative_temp_resolves_from_the_working_directory() {
            let root = tempfile::tempdir().unwrap();
            let real_root = std::fs::canonicalize(root.path()).unwrap();
            let (work, scratch) = (real_root.join("work"), real_root.join("scratch"));
            std::fs::create_dir(&work).unwrap();
            std::fs::create_dir(&scratch).unwrap();
            assert_eq!(real(&work, Path::new("../scratch")), scratch, "the sibling of the working directory");
            assert_eq!(real(&work, Path::new("../missing/./scratch")), real_root.join("missing/scratch"), "a sibling not created yet");
            assert_eq!(real(&work, Path::new("/var/tmp")), real(Path::new("/"), Path::new("/var/tmp")), "an absolute path ignores it");

            let temp = real(&work, Path::new("../scratch"));
            let var_tmp = || PathBuf::from("/var/tmp");
            let sibling_in_memory = table(&[(scratch.to_str().unwrap(), "tmpfs")]);
            assert_eq!(disk_backed_temp(&temp, var_tmp, &sibling_in_memory, |_| true, || None), Some(var_tmp()), "the sibling's own mount counts");
            let work_in_memory = table(&[(work.to_str().unwrap(), "tmpfs")]);
            assert_eq!(disk_backed_temp(&temp, var_tmp, &work_in_memory, |_| true, || None), None, "the working directory's mount doesn't");
        }

        #[test]
        fn a_disk_backed_tmp_is_kept() {
            assert!(kept(&table(&[])), "/tmp on the root disk");
            assert!(kept(&table(&[("/tmp", "ext4")])), "/tmp on its own disk");
            assert!(kept(&table(&[("/tmp", "tmpfs"), ("/tmp", "xfs")])), "a later mount over a tmpfs /tmp covers it");
            assert!(kept(&table(&[("/tmpfs", "tmpfs"), ("/run", "tmpfs")])), "only the mount holding /tmp counts");
        }
    }
}
