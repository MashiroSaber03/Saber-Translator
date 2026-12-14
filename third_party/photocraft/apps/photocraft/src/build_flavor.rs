//! Build-time channel is distinct from a launch selector. A runtime environment cannot promote a stable build.

pub use craft_nightly::BuildFlavor;

pub const COMPILED: BuildFlavor = if cfg!(photocraft_nightly_v1) { BuildFlavor::NightlyV1 } else { BuildFlavor::Stable };

/// The packaging/version probe must work even when no profile location can be resolved.
pub fn version_query(args: &[std::ffi::OsString]) -> bool {
    matches!(args, [arg] if arg == "--version" || arg == "-V")
}

pub fn needs_native_error(flavor: BuildFlavor, desktop_session: bool) -> bool {
    desktop_session && flavor == BuildFlavor::NightlyV1
}

pub fn version(flavor: BuildFlavor, stable: &str) -> String {
    match flavor {
        BuildFlavor::Stable => stable.to_owned(),
        BuildFlavor::NightlyV1 => format!("{stable} (nightly-v1)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch_profile;
    use craft_nightly::{Profile, ProfileError};
    use std::ffi::OsString;
    use std::path::PathBuf;

    fn absolute_root() -> PathBuf {
        if cfg!(windows) { PathBuf::from(r"C:\NightlyData\profiles\photocraft") } else { PathBuf::from("/nightly-data/profiles/photocraft") }
    }

    #[test]
    fn plain_version_queries_are_unambiguous() {
        assert!(super::version_query(&["--version".into()]));
        assert!(super::version_query(&["-V".into()]));
        assert!(!super::version_query(&["--".into(), "--version".into()]));
        assert!(!super::version_query(&["--version".into(), "example".into()]));
    }

    #[test]
    fn only_a_nightly_desktop_refusal_requests_a_native_dialog() {
        assert!(needs_native_error(BuildFlavor::NightlyV1, true));
        assert!(!needs_native_error(BuildFlavor::NightlyV1, false));
        assert!(!needs_native_error(BuildFlavor::Stable, true));
        assert!(!needs_native_error(BuildFlavor::Stable, false));
    }

    #[test]
    fn nightly_build_direct_launch_resolves_canonical_isolated_profile_root() {
        let spec = launch_profile::profile_spec_with_extra(Vec::new());
        let expected = craft_nightly::canonical_profile_root(spec.app_id).expect("canonical nightly profile root");
        let launch = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, [OsString::from("photo.pcraft")], &launch_profile::startup_options())
            .expect("direct nightly launch should succeed");
        assert_eq!(launch.profile, Profile::NightlyV1(expected));
        assert!(launch.profile.is_nightly());
        assert_eq!(launch.passthrough_args, vec![OsString::from("photo.pcraft")]);
    }

    #[test]
    fn stable_and_nightly_flavors_accept_only_their_own_profile() {
        let spec = launch_profile::profile_spec_with_extra(Vec::new());
        let options = launch_profile::startup_options();
        let root = absolute_root();
        let nightly_args = craft_nightly::launch_arguments(&root, &[]);

        let stable = craft_nightly::parse_startup(BuildFlavor::Stable, &spec, Vec::new(), &options).expect("stable launch");
        assert_eq!(stable.profile, Profile::Stable);

        let stable_with_nightly = craft_nightly::parse_startup(BuildFlavor::Stable, &spec, nightly_args.clone(), &options);
        assert!(matches!(stable_with_nightly, Err(ProfileError::NightlyFlagsInStableBuild)));

        let nightly = craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, nightly_args, &options).expect("nightly launch");
        assert_eq!(nightly.profile, Profile::NightlyV1(root));
    }

    #[test]
    fn nightly_version_query_is_unambiguous_and_never_reinterprets_file_arguments() {
        let spec = launch_profile::profile_spec_with_extra(Vec::new());
        let options = launch_profile::startup_options();
        assert_eq!(version(BuildFlavor::Stable, "0.23.1"), "0.23.1");
        assert_eq!(version(BuildFlavor::NightlyV1, "0.23.1"), "0.23.1 (nightly-v1)");
        assert!(craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, [OsString::from("--version")], &options).unwrap().is_version_query());
        assert!(craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, [OsString::from("-V")], &options).unwrap().is_version_query());
        assert!(
            !craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, [OsString::from("--"), OsString::from("--version")], &options)
                .unwrap()
                .is_version_query()
        );
        assert!(!craft_nightly::parse_startup(BuildFlavor::NightlyV1, &spec, Vec::new(), &options).unwrap().is_version_query());
    }
}
