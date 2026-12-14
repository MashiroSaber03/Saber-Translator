//! App-specific nightly profile helpers. The core nightly profile fence lives in `craft-nightly`.

use std::path::{Component, Path, PathBuf};

fn absolute(path: PathBuf, label: &str) -> Result<PathBuf, String> {
    if !path.is_absolute() || path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!("{label} must be absolute and contain no parent traversal"));
    }
    Ok(path)
}

/// Resolve existing ancestors before creating anything. A dangling link or inaccessible ancestor
/// is not a missing directory that may be replaced or followed later.
fn canonical_future(path: &Path) -> Result<PathBuf, String> {
    let mut parent = path;
    let mut missing = Vec::new();
    loop {
        match std::fs::symlink_metadata(parent) {
            Ok(_) => break,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                missing.push(parent.file_name().ok_or("the profile root has no existing ancestor")?.to_os_string());
                parent = parent.parent().ok_or("the profile root has no existing ancestor")?;
            }
            Err(error) => return Err(format!("cannot inspect the profile boundary: {error}")),
        }
    }
    let mut resolved = std::fs::canonicalize(parent).map_err(|e| format!("cannot resolve the profile boundary: {e}"))?;
    for part in missing.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

fn private_subdirectory(root: &Path, name: impl AsRef<Path>, label: &str) -> Result<PathBuf, String> {
    let chosen = canonical_future(&absolute(root.to_path_buf(), "the nightly profile root")?)?;
    let child = canonical_future(&chosen.join(name))?;
    if child == chosen || !child.starts_with(&chosen) {
        return Err(format!("the nightly {label} must stay inside its selected profile"));
    }
    match std::fs::symlink_metadata(&child) {
        Ok(metadata) if !metadata.is_dir() => return Err(format!("the nightly {label} must be a directory")),
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("cannot inspect the nightly {label}: {error}")),
    }
    Ok(child)
}

/// The nightly fallback for files made by agents. Resolving it never creates a directory and
/// never falls back to the stable Documents folder. The SDK creates it lazily if a default is
/// actually needed; explicit user-chosen document roots keep their existing semantics.
pub fn agent_directory(root: &Path) -> Result<PathBuf, String> {
    private_subdirectory(root, "AgentFiles", "default agent folder")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch_profile;
    use craft_nightly::ProfileError;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Fixture {
        root: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let root = loop {
                let candidate = std::env::temp_dir().join(format!("photocraft-profile-policy-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
                match std::fs::create_dir(&candidate) {
                    Ok(()) => break std::fs::canonicalize(candidate).unwrap(),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create owned fixture: {error}"),
                }
            };
            Self { root }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.root).unwrap();
        }
    }

    #[test]
    fn agent_default_is_private_lazy_and_preserves_stable_documents() {
        let fixture = Fixture::new();
        let stable = fixture.root.join("Documents/ArtCraft/Agents/PhotoCraft");
        std::fs::create_dir_all(&stable).unwrap();
        std::fs::write(stable.join("existing-document"), b"stable document bytes").unwrap();
        let spec = launch_profile::profile_spec_with_extra(vec![stable.clone()]);
        let private = craft_nightly::validate_and_prepare_root(&fixture.root.join("nightly-profile"), &spec).unwrap();
        let agent = agent_directory(&private).unwrap();
        assert!(agent.starts_with(&private) && agent != private);
        assert!(!agent.exists(), "resolving the fallback must not create it before use");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::write(agent.join("new-document"), b"nightly document bytes").unwrap();
        assert_eq!(std::fs::read(stable.join("existing-document")).unwrap(), b"stable document bytes");
        assert_eq!(std::fs::read_dir(&stable).unwrap().count(), 1);
        assert_eq!(std::fs::read(agent.join("new-document")).unwrap(), b"nightly document bytes");
    }

    #[test]
    fn stable_agent_known_folder_and_overlaps_refuse() {
        let fixture = Fixture::new();
        let stable = fixture.root.join("redirected documents/ArtCraft/Agents/PhotoCraft");
        std::fs::create_dir_all(&stable).unwrap();
        std::fs::write(stable.join("existing-document"), b"stable document bytes").unwrap();
        let spec = launch_profile::profile_spec_with_extra(vec![stable.clone()]);
        for root in [stable.clone(), stable.join("nightly"), stable.parent().unwrap().to_path_buf()] {
            let result = craft_nightly::validate_and_prepare_root(&root, &spec);
            assert!(matches!(result, Err(ProfileError::ForbiddenRootOverlap { .. })), "{root:?}: {result:?}");
        }
        assert_eq!(std::fs::read(stable.join("existing-document")).unwrap(), b"stable document bytes");
        assert_eq!(std::fs::read_dir(&stable).unwrap().count(), 1);
    }

    #[test]
    #[cfg(unix)]
    fn agent_default_rejects_existing_and_dangling_escape_aliases_before_writes() {
        let fixture = Fixture::new();
        let private = fixture.root.join("nightly-profile");
        let outside = fixture.root.join("stable-agent-files");
        std::fs::create_dir_all(&private).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("existing-document"), b"stable document bytes").unwrap();
        let spec = launch_profile::profile_spec_with_extra(vec![outside.clone()]);
        for target in [&outside, &outside.join("missing")] {
            let alias = private.join("AgentFiles");
            std::os::unix::fs::symlink(target, &alias).unwrap();
            assert!(agent_directory(&private).is_err());
            assert!(craft_nightly::validate_and_prepare_root(&private, &spec).is_err());
            assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 1);
            std::fs::remove_file(alias).unwrap();
        }
        assert_eq!(std::fs::read(outside.join("existing-document")).unwrap(), b"stable document bytes");
    }

    #[test]
    fn failed_profile_preparation_does_not_start_with_stable() {
        let fixture = Fixture::new();
        let root = fixture.root.join("not-a-directory");
        std::fs::write(&root, b"an ordinary file").unwrap();
        let argv = craft_nightly::launch_arguments(&root, &[]);
        let spec = launch_profile::profile_spec_with_extra(Vec::new());
        let result = craft_nightly::prepare_launch(craft_nightly::BuildFlavor::NightlyV1, &spec, argv, &launch_profile::startup_options());
        assert!(matches!(result, Err(ProfileError::NotADirectory(_))));
        assert_eq!(std::fs::read(&root).unwrap(), b"an ordinary file");
    }

    #[test]
    fn nightly_profile_reopens_after_saving_settings_and_session_state() {
        let fixture = Fixture::new();
        let spec = launch_profile::profile_spec_with_extra(Vec::new());
        let private = fixture.root.join("nightly-reopen");
        assert_eq!(craft_nightly::validate_and_prepare_root(&private, &spec).unwrap(), private);
        for name in ["ui.ron", "settings.json", "nightly-session.lock", "nightly-session.json"] {
            std::fs::write(private.join(name), b"saved profile data").unwrap();
        }
        for name in launch_profile::FOLDER_ONLY_ENTRIES {
            std::fs::create_dir(private.join(name)).unwrap();
        }
        assert_eq!(craft_nightly::validate_and_prepare_root(&private, &spec).unwrap(), private);
        assert_eq!(std::fs::read(private.join("ui.ron")).unwrap(), b"saved profile data");
        for name in launch_profile::FOLDER_ONLY_ENTRIES {
            let path = private.join(name);
            std::fs::remove_dir(&path).unwrap();
            std::fs::write(&path, b"not a directory").unwrap();
            assert!(
                matches!(craft_nightly::validate_and_prepare_root(&private, &spec), Err(ProfileError::ExpectedDirectoryEntry(_))),
                "{name} must stay a directory"
            );
            std::fs::remove_file(&path).unwrap();
            std::fs::create_dir(&path).unwrap();
        }
    }
}
