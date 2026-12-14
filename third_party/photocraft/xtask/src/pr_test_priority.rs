//! Schedule simple changed Rust regressions earlier in their existing Linux CI shards.

use std::collections::BTreeSet;
use std::ops::RangeInclusive;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::changed_test_candidates::changed_test_names;
use crate::shards::{Binary, PriorityTest, Shard};

const MAX_FILES: usize = 32;
const MAX_TESTS: usize = 24;
const UPSTREAM: &str = "https://github.com/storytold/photocraft.git";

fn git(root: &Path, args: &[&str]) -> Result<String, &'static str> {
    let out = Command::new("git").current_dir(root).args(args).stderr(Stdio::null()).output().map_err(|_| "could not run Git")?;
    if !out.status.success() {
        return Err("tested Git source unavailable");
    }
    String::from_utf8(out.stdout).map_err(|_| "Git output is not UTF-8")
}

fn commit(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn ensure_parent(root: &Path, base: &str) -> Result<(), &'static str> {
    let object = format!("{base}^{{commit}}");
    if git(root, &["cat-file", "-t", &object]).is_err() {
        // Gate's build checkout is shallow. Request only this public, verified parent.
        // A missing or slow parent leaves scheduling unchanged.
        let fetched = Command::new("timeout")
            .current_dir(root)
            .args(["12s", "git", "fetch", "--no-tags", "--depth=1", "--no-write-fetch-head", "--no-recurse-submodules", UPSTREAM, base])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !fetched {
            return Err("tested merge parent unavailable");
        }
        git(root, &["cat-file", "-t", &object])?;
    }
    Ok(())
}

fn rust_id(value: &str) -> bool {
    let mut chars = value.bytes();
    chars.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') && chars.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn package_id(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn module_path(path: &str) -> Option<Vec<&str>> {
    let mut pieces: Vec<_> = path.strip_suffix(".rs")?.split('/').collect();
    if matches!(pieces.last(), Some(&"mod" | &"lib" | &"main")) {
        pieces.pop();
    }
    pieces.iter().all(|part| rust_id(part)).then_some(pieces)
}

/// Resolve the usual sibling #[path] test modules as well as conventional Rust file modules.
fn test_module(root: &Path, head: &str, package: &str, relative: &str) -> Option<String> {
    let src = format!("{package}/src/");
    let filename = relative.rsplit('/').next()?;
    let attribute = format!("#[path = \"{filename}\"]");
    let scope = relative.rsplit_once('/').map_or_else(|| src.clone(), |(parent, _)| format!("{src}{parent}"));
    let candidates = git(root, &["grep", "-l", "-z", "-F", "-e", &attribute, head, "--", &scope]).unwrap_or_default();
    let mut aliases = BTreeSet::new();
    for entry in candidates.split('\0').filter(|entry| !entry.is_empty()) {
        let declaring = entry.strip_prefix(head)?.strip_prefix(':')?;
        let modules = module_path(declaring.strip_prefix(&src)?)?;
        let content = git(root, &["show", entry]).ok()?;
        for (line, next) in content.lines().zip(content.lines().skip(1)) {
            if line.trim() == attribute {
                let alias = next.trim().strip_prefix("mod ")?.strip_suffix(';')?;
                if !rust_id(alias) {
                    return None;
                }
                let mut path = modules.clone();
                path.push(alias);
                aliases.insert(path.join("::"));
            }
        }
    }
    match aliases.len() {
        0 => {
            let module = module_path(relative)?;
            (!module.is_empty()).then(|| module.join("::"))
        }
        1 => aliases.pop_first(),
        _ => None,
    }
}

fn new_lines(diff: &str) -> Option<Vec<RangeInclusive<usize>>> {
    let mut ranges = Vec::new();
    for line in diff.lines().filter(|line| line.starts_with("@@ ")) {
        let field = line.split_whitespace().nth(2)?.strip_prefix('+')?;
        let (start, count) = field.split_once(',').unwrap_or((field, "1"));
        let start = start.parse::<usize>().ok()?;
        let count = count.parse::<usize>().ok()?;
        if count > 0 {
            if start == 0 {
                return None;
            }
            ranges.push(start..=start.checked_add(count - 1)?);
        }
    }
    Some(ranges)
}

pub fn select(root: &Path, binaries: &[Binary], listing: &serde_json::Value) -> Result<BTreeSet<PriorityTest>, &'static str> {
    let mut selected = BTreeSet::new();
    if std::env::var("GITHUB_EVENT_NAME").as_deref() != Ok("pull_request") {
        return Ok(selected);
    }
    let event_path = std::env::var_os("GITHUB_EVENT_PATH").ok_or("missing pull request event")?;
    let event: serde_json::Value =
        serde_json::from_slice(&std::fs::read(event_path).map_err(|_| "missing pull request event")?).map_err(|_| "unreadable pull request event")?;
    let id = |path| event.pointer(path).and_then(serde_json::Value::as_str).filter(|id| commit(id)).ok_or("missing pull request commit");
    let base = id("/pull_request/base/sha")?;
    let tip = id("/pull_request/head/sha")?;
    let merge = git(root, &["rev-parse", "--verify", "HEAD"])?;
    let merge = merge.trim();
    if !commit(merge) || std::env::var("GITHUB_SHA").as_deref() != Ok(merge) {
        return Err("checkout differs from the test event");
    }
    let object = git(root, &["cat-file", "-p", merge])?;
    if !object.lines().take_while(|line| !line.is_empty()).filter_map(|line| line.strip_prefix("parent ")).eq([base, tip]) {
        return Err("checkout is not the event's tested merge");
    }
    ensure_parent(root, base)?;
    let paths = git(root, &["diff", "--name-only", "-z", "--diff-filter=AM", "--no-renames", base, merge, "--", "*.rs"])?;
    let paths: Vec<_> = paths.split('\0').filter(|path| !path.is_empty()).collect();
    if paths.len() > MAX_FILES {
        return Err("too many changed Rust paths");
    }
    for path in paths {
        let mut components = path.splitn(4, '/');
        let (Some("crates" | "apps"), Some(folder), Some("src"), Some(relative)) = (components.next(), components.next(), components.next(), components.next())
        else {
            continue;
        };
        if !package_id(folder) || module_path(relative).is_none() {
            continue;
        }
        let Some((package, _)) = path.split_once("/src/") else { continue };
        let manifest = git(root, &["show", &format!("{merge}:{package}/Cargo.toml")])?;
        let manifest: toml::Value = toml::from_str(&manifest).map_err(|_| "cannot resolve package scope")?;
        let Some(name) = manifest.get("package").and_then(|table| table.get("name")).and_then(toml::Value::as_str).filter(|id| package_id(id)) else {
            continue;
        };
        let Some(binary) = binaries.iter().find(|binary| binary.id == name) else { continue };
        let Some(inventory) = &binary.tests else { continue };
        let source = git(root, &["show", &format!("{merge}:{path}")])?;
        let diff = git(root, &["diff", "--unified=0", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", base, merge, "--", path])?;
        let Some(ranges) = new_lines(&diff) else { continue };
        let names = changed_test_names(&source, &ranges);
        if names.is_empty() {
            continue;
        }
        let Some(module) = test_module(root, merge, package, relative) else { continue };
        let prefix = format!("{module}::");
        for name in names {
            let mut matches = inventory
                .iter()
                .filter(|test| test.name.starts_with(&prefix) && test.name.rsplit("::").next() == Some(name) && test.name.split("::").all(rust_id));
            if let Some(test) = matches.next()
                && !test.gpu
                && matches.next().is_none()
                && listing["rust-suites"][&binary.id]["testcases"][&test.name]["ignored"].as_bool() == Some(false)
            {
                selected.insert(PriorityTest { binary: binary.id.clone(), name: test.name.clone() });
            }
        }
        if selected.len() > MAX_TESTS {
            return Err("too many exact candidates");
        }
    }
    Ok(selected)
}

fn priority_config(shard: &Shard) -> Option<String> {
    if shard.prioritized.is_empty() || shard.prioritized.len() > MAX_TESTS {
        return None;
    }
    let mut terms = BTreeSet::new();
    for test in &shard.prioritized {
        if !package_id(&test.binary) || !test.name.split("::").all(rust_id) || !shard.contains_test(test) {
            return None;
        }
        terms.insert(format!("(binary_id(={}) & test(={}))", test.binary, test.name));
    }
    let filter = terms.into_iter().collect::<Vec<_>>().join(" | ");
    Some(format!("[[profile.ci.overrides]]\nfilter = '{filter}'\npriority = 25\n"))
}

pub fn write_config(from: &Path, shard: &Shard) -> Option<String> {
    let text = priority_config(shard)?;
    let path = from.join("target").join("pr-test-priority.toml");
    let path = std::path::absolute(path).ok()?;
    if std::fs::write(&path, text).is_err() {
        eprintln!("note: PR test priority config unavailable; using ordinary order");
        return None;
    }
    eprintln!("PR test priority: {} exact test(s) eligible for priority 25", shard.prioritized.len());
    Some(format!("photocraft-pr-tests:{}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_new_side_of_diff_hunks_counts() {
        let diff = "@@ -0,0 +1,3 @@\n+one\n@@ -7,2 +8,0 @@\n-old\n@@ -20 +24 @@\n+new\n";
        assert_eq!(new_lines(diff), Some(vec![1..=3, 24..=24]));
        assert_eq!(new_lines("@@ -1 +bad @@"), None);
    }

    #[test]
    fn ordering_config_keeps_the_shard_filters_and_rejects_an_unknown_case() {
        let mut shard = Shard { binaries: BTreeSet::from(["engine".into()]), ..Shard::default() };
        let filter = shard.filter();
        let archive_filter = shard.archive_filter();
        assert_eq!(priority_config(&shard), None);
        shard.prioritized.push(PriorityTest { binary: "engine".into(), name: "cmd::tests::t".into() });
        let config = priority_config(&shard).unwrap();
        let parsed: toml::Value = toml::from_str(&config).unwrap();
        assert_eq!(parsed["profile"]["ci"]["overrides"][0]["priority"].as_integer(), Some(25));
        assert!(config.contains("(binary_id(=engine) & test(=cmd::tests::t))"));
        assert_eq!(shard.filter(), filter);
        assert_eq!(shard.archive_filter(), archive_filter);
        shard.prioritized[0].binary = "other".into();
        assert_eq!(priority_config(&shard), None);
    }
}
