//! Nightly-v1 bootstrap backed by `craft-nightly`. Selected before logging, updates, fonts or
//! saved state. Stable launches retain their original arguments and directory policy.

use std::ffi::OsString;
use std::path::PathBuf;

pub use craft_nightly::Profile;

const APP_ID: &str = "photocraft";
const STABLE_DIR_NAMES: &[&str] = &["photocraft", "Photocraft", "PhotoCraft"];
const FORBIDDEN_ENV_VARS: &[&str] = &["PHOTOCRAFT_CONFIG_DIR"];
pub(crate) const FOLDER_ONLY_ENTRIES: &[&str] = &["Recovery", "AgentFiles", "Presets", "logs"];
const LEADING_FLAGS: &[&str] = &["--safe-gpu"];

pub fn current() -> &'static Profile {
    craft_nightly::current().unwrap_or(&Profile::Stable)
}

pub fn startup_options() -> craft_nightly::StartupOptions {
    craft_nightly::StartupOptions::with_leading_flags(LEADING_FLAGS)
}

pub fn profile_spec() -> craft_nightly::AppProfileSpec {
    let mut roots = extra_install_roots(|key| std::env::var_os(key));
    roots.extend(craft::control::agents::default_folder(crate::AGENT_APP_NAME));
    profile_spec_with_extra(roots)
}

/// App-specific stable installation and platform state paths that were fenced by the prior
/// PhotoCraft validator, in addition to the shared config/data/cache directory names.
fn extra_install_roots(env: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let absolute = |key: &str| env(key).map(PathBuf::from).filter(|path| path.is_absolute());
    let mut roots = Vec::new();
    #[cfg(windows)]
    {
        if let Some(local) = absolute("LOCALAPPDATA") {
            roots.push(local.join("Programs/ArtCraft/PhotoCraft"));
        }
        for key in ["ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"] {
            if let Some(base) = absolute(key) {
                roots.push(base.join("ArtCraft/PhotoCraft"));
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        roots.extend(["/usr/bin/photocraft", "/usr/local/bin/photocraft", "/opt/photocraft"].map(PathBuf::from));
        if let Some(home) = absolute("HOME") {
            roots.push(home.join(".var/app/ai.storyteller.photocraft"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        roots.push(PathBuf::from("/Applications/PhotoCraft.app"));
        if let Some(home) = absolute("HOME") {
            roots.push(home.join("Applications/PhotoCraft.app"));
            roots.push(home.join("Library/Preferences/ai.storyteller.photocraft.plist"));
            roots.push(home.join("Library/Saved Application State/ai.storyteller.photocraft.savedState"));
        }
    }
    roots
}

pub fn profile_spec_with_extra(extra_forbidden_roots: Vec<PathBuf>) -> craft_nightly::AppProfileSpec {
    craft_nightly::AppProfileSpec {
        app_id: APP_ID,
        display_name: "PhotoCraft",
        stable_dir_names: STABLE_DIR_NAMES,
        stable_package_id: "ai.storyteller.photocraft",
        nightly_package_id: "ai.storyteller.photocraft.nightly",
        profile_root_env: None,
        forbidden_env_vars: FORBIDDEN_ENV_VARS,
        portable_markers: &photocraft_automation::app_dirs::PORTABLE_MARKERS,
        folder_only_entries: FOLDER_ONLY_ENTRIES,
        extra_forbidden_roots,
    }
}

pub fn app_args(launch: craft_nightly::Launch) -> Vec<OsString> {
    let mut args = launch.leading_flags;
    args.extend(launch.passthrough_args);
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_nightly::{BuildFlavor, NIGHTLY_V1_CONTRACT};
    use std::path::Path;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    fn absolute() -> &'static str {
        if cfg!(windows) { r"C:\NightlyData\profiles\photocraft" } else { "/nightly-data/profiles/photocraft" }
    }

    fn nightly() -> Vec<OsString> {
        args(&["--launch-profile", NIGHTLY_V1_CONTRACT, "--profile-root", absolute(), "--"])
    }

    #[test]
    fn photo_install_roots_retain_platform_specific_locations() {
        let base = PathBuf::from(absolute());
        let roots = extra_install_roots(|_| Some(base.clone().into_os_string()));
        #[cfg(windows)]
        {
            assert!(roots.contains(&base.join("Programs/ArtCraft/PhotoCraft")));
            assert!(roots.contains(&base.join("ArtCraft/PhotoCraft")));
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            assert!(roots.contains(&PathBuf::from("/opt/photocraft")));
            assert!(roots.contains(&base.join(".var/app/ai.storyteller.photocraft")));
        }
        #[cfg(target_os = "macos")]
        {
            assert!(roots.contains(&PathBuf::from("/Applications/PhotoCraft.app")));
            assert!(roots.contains(&base.join("Library/Preferences/ai.storyteller.photocraft.plist")));
            assert!(roots.contains(&base.join("Library/Saved Application State/ai.storyteller.photocraft.savedState")));
        }
    }

    #[test]
    fn internal_cpu_retry_preserves_the_nightly_root_and_literal_files() {
        let spec = profile_spec_with_extra(Vec::new());
        let mut argv = args(&["--safe-gpu"]);
        argv.extend(nightly());
        argv.extend(args(&["document with spaces.psd", "--safe-gpu", "--profile-root"]));
        let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, argv.clone(), &startup_options()).unwrap();
        assert_eq!(launch.profile, Profile::NightlyV1(PathBuf::from(absolute())));
        assert_eq!(launch.leading_flags, args(&["--safe-gpu"]));
        assert_eq!(launch.passthrough_args, args(&["document with spaces.psd", "--safe-gpu", "--profile-root"]));
        assert_eq!(app_args(launch), args(&["--safe-gpu", "document with spaces.psd", "--safe-gpu", "--profile-root"]));
        assert!(
            craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, argv, &craft_nightly::StartupOptions::default()).is_err(),
            "without leading flags configured, --safe-gpu before --launch-profile is rejected"
        );
    }

    #[test]
    fn direct_nightly_launch_resolves_canonical_root_and_preserves_user_arguments() {
        let spec = profile_spec_with_extra(Vec::new());
        let expected = craft_nightly::canonical_profile_root(APP_ID).expect("canonical nightly root");
        let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, args(&["--safe-gpu", "document.psd"]), &startup_options()).unwrap();
        assert_eq!(launch.profile, Profile::NightlyV1(expected));
        assert_eq!(app_args(launch), args(&["--safe-gpu", "document.psd"]));
    }

    #[test]
    fn stable_arguments_and_directory_policy_are_unchanged() {
        let spec = profile_spec_with_extra(Vec::new());
        for argv in [
            args(&[]),
            args(&["--new-instance", "a.psd"]),
            args(&["--safe-gpu", "--new-instance", "stable.psd"]),
            args(&["--", "--launch-profile", "file.psd"]),
        ] {
            let launch = craft_nightly::parse_startup(BuildFlavor::Stable, &spec, argv.clone(), &startup_options()).unwrap();
            assert_eq!(launch.profile, Profile::Stable);
            assert_eq!(app_args(launch), argv);
        }
    }

    #[test]
    fn exact_version_and_root_are_parsed_without_reinterpreting_file_names() {
        let spec = profile_spec_with_extra(Vec::new());
        let mut argv = nightly();
        argv.extend(args(&["--profile-root", "image with spaces.psd"]));
        let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, argv, &startup_options()).unwrap();
        assert_eq!(launch.profile, Profile::NightlyV1(PathBuf::from(absolute())));
        assert_eq!(launch.passthrough_args, args(&["--profile-root", "image with spaces.psd"]));
    }

    #[test]
    fn missing_duplicate_and_unknown_profile_arguments_are_refused() {
        let spec = profile_spec_with_extra(Vec::new());
        for argv in [
            args(&["--launch-profile", NIGHTLY_V1_CONTRACT]),
            args(&["--profile-root", absolute()]),
            args(&["--launch-profile", "future-v2", "--profile-root", absolute(), "--"]),
            args(&["--launch-profile", NIGHTLY_V1_CONTRACT, "--launch-profile", NIGHTLY_V1_CONTRACT, "--profile-root", absolute(), "--"]),
            args(&["--launch-profile", NIGHTLY_V1_CONTRACT, "--profile-root", absolute(), "--profile-root", absolute(), "--"]),
            args(&["--launch-profile", NIGHTLY_V1_CONTRACT, "--profile-root", "", "--"]),
        ] {
            assert!(craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, argv, &startup_options()).is_err());
        }
    }

    #[test]
    fn the_launcher_version_check_is_recognized_as_a_version_query() {
        let spec = profile_spec_with_extra(Vec::new());
        let pair = &["--launch-profile", NIGHTLY_V1_CONTRACT, "--profile-root", absolute()];
        let reversed = &["--profile-root", absolute(), "--launch-profile", NIGHTLY_V1_CONTRACT];
        for flag in ["--version", "-V"] {
            for form in [pair, reversed] {
                let mut argv = args(form);
                argv.push(flag.into());
                let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, argv.clone(), &startup_options()).unwrap();
                assert!(launch.is_version_query(), "{argv:?}");
            }
            let via_helper = craft_nightly::launch_arguments(Path::new(absolute()), &[OsString::from(flag)]);
            let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, via_helper, &startup_options()).unwrap();
            assert!(launch.is_version_query());
        }
        let non_version = craft_nightly::launch_arguments(Path::new(absolute()), &[OsString::from("--help")]);
        let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, non_version, &startup_options()).unwrap();
        assert!(!launch.is_version_query());
    }

    #[test]
    fn photocraft_spec_preserves_required_fencing_configuration() {
        let agent = PathBuf::from(absolute()).join("stable-agent");
        let spec = profile_spec_with_extra(vec![agent.clone()]);
        assert_eq!(spec.app_id, "photocraft");
        assert_eq!(spec.stable_dir_names, &["photocraft", "Photocraft", "PhotoCraft"]);
        assert_eq!(spec.forbidden_env_vars, &["PHOTOCRAFT_CONFIG_DIR"]);
        assert_eq!(spec.portable_markers, &photocraft_automation::app_dirs::PORTABLE_MARKERS);
        assert_eq!(spec.folder_only_entries, &["Recovery", "AgentFiles", "Presets", "logs"]);
        assert_eq!(spec.extra_forbidden_roots, vec![agent]);
    }
}
