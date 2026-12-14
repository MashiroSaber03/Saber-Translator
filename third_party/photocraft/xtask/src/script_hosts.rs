//! `cargo xtask script-hosts`: the apps don't start a script host to reach the OS.
//!
//! Starting PowerShell (or `pwsh`, `cscript`, `wscript`, `mshta`, `osascript`) from the app to call
//! a system API is slow, blocked where scripts are locked down (Constrained Language Mode under
//! AppLocker or App Control), looks like malware to endpoint protection, and on Windows opens a
//! console window from the GUI app (#20944). Embedding C# for `Add-Type`/`DllImport` adds a compiler
//! run on the user's machine. OS calls that need `unsafe` go through the craft-libs platform crates
//! (craft-win32, craft-appkit, craft-wayland) behind a safe API instead.
//!
//! The check reads every `.rs` file under `apps/` and `crates/` except tests, examples and benches
//! (`tests/`, `examples/`, `benches/`, `tests.rs`, `*_tests.rs` and inline `#[cfg(test)] mod … { }`
//! blocks) and refuses, outside comments, the name of a script host as a word and the markers of
//! code compiled at run time. A use that must stay for now is listed in [`ALLOWLIST`] with the
//! reason.

use std::path::Path;

/// Script hosts, matched as a word (case-insensitive) with or without `.exe`.
const HOSTS: [&str; 6] = ["powershell", "pwsh", "cscript", "wscript", "mshta", "osascript"];

/// Markers of code that a script host compiles or decodes at run time (case-insensitive).
const MARKERS: [&str; 3] = ["add-type", "dllimport", "-encodedcommand"];

/// A use that stays for now, with the reason.
#[derive(Debug, Clone, Copy)]
pub struct Allowed {
    /// Path relative to the workspace root, with `/` separators.
    pub file: &'static str,
    /// The host or marker allowed in that file, as in [`HOSTS`] and [`MARKERS`].
    pub what: &'static str,
    pub reason: &'static str,
}

pub const ALLOWLIST: &[Allowed] = &[Allowed {
    file: "apps/photocraft/src/monitor_profile.rs",
    what: "osascript",
    reason: "macOS display profiles through AppKit by AppleScriptObjC, until craft-appkit offers the call; endpoint protection flags it (#12980)",
}];

/// Whether `c` continues an identifier, so a host name next to it is part of a longer word.
fn word(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric() || c == '_')
}

/// What `line` names: the hosts and markers it contains.
fn found_in(line: &str) -> Vec<&'static str> {
    let lower = line.to_ascii_lowercase();
    let mut found = Vec::new();
    for host in HOSTS {
        let hit = lower.match_indices(host).any(|(at, _)| {
            let before = lower[..at].chars().next_back();
            let rest = &lower[at + host.len()..];
            let rest = rest.strip_prefix(".exe").unwrap_or(rest);
            !word(before) && !word(rest.chars().next())
        });
        if hit {
            found.push(host);
        }
    }
    found.extend(MARKERS.into_iter().filter(|m| lower.contains(m)));
    found
}

/// The `(line number, host or marker)` pairs of `source` outside comments and inline test modules.
fn scan(source: &str) -> Vec<(usize, &'static str)> {
    let (mut code, structure) = mask(source);
    let mut i = 0;
    while i < structure.len() {
        if let Some(end) = starts(&structure, i, "#[cfg(test)]").then(|| test_module_end(&structure, i)).flatten() {
            blank(&mut code, i, end);
            i = end;
        } else {
            i += 1;
        }
    }
    let code: String = code.into_iter().collect();
    code.lines().enumerate().flat_map(|(i, line)| found_in(line).into_iter().map(move |what| (i + 1, what))).collect()
}

/// Blanks `v[from..to]`, keeping line breaks so line numbers stay.
fn blank(v: &mut [char], from: usize, to: usize) {
    let len = v.len();
    for c in &mut v[from.min(len)..to.min(len)] {
        if *c != '\n' {
            *c = ' ';
        }
    }
}

/// Whether `text` reads `word` at `at`.
fn starts(text: &[char], at: usize, word: &str) -> bool {
    (at..).zip(word.chars()).all(|(k, w)| text.get(k) == Some(&w))
}

/// `source` twice, char for char with its line breaks: `code` with comments blanked, and
/// `structure` with the contents of string and char literals blanked as well, so the braces left
/// in it are the source's own.
fn mask(source: &str) -> (Vec<char>, Vec<char>) {
    let chars: Vec<char> = source.chars().collect();
    let mut code = chars.clone();
    let mut structure = chars.clone();
    let at = |i: usize| chars.get(i).copied();
    let mut i = 0;
    while i < chars.len() {
        if starts(&chars, i, "//") {
            let end = chars[i..].iter().position(|&c| c == '\n').map_or(chars.len(), |k| i + k);
            blank(&mut code, i, end);
            blank(&mut structure, i, end);
            i = end;
        } else if starts(&chars, i, "/*") {
            let (mut depth, mut k) = (1, i + 2);
            while k < chars.len() && depth > 0 {
                if starts(&chars, k, "/*") {
                    depth += 1;
                    k += 2;
                } else if starts(&chars, k, "*/") {
                    depth -= 1;
                    k += 2;
                } else {
                    k += 1;
                }
            }
            blank(&mut code, i, k);
            blank(&mut structure, i, k);
            i = k;
        } else if chars[i] == 'r' && raw_start(&chars, i) {
            let hashes = chars[i + 1..].iter().take_while(|&&c| c == '#').count();
            let open = i + 1 + hashes;
            let close: String = std::iter::once('"').chain(std::iter::repeat_n('#', hashes)).collect();
            let end = (open + 1..chars.len()).find(|&k| starts(&chars, k, &close)).unwrap_or(chars.len());
            blank(&mut structure, open + 1, end);
            i = end + close.len();
        } else if chars[i] == '"' {
            let mut k = i + 1;
            while k < chars.len() && chars[k] != '"' {
                k += if chars[k] == '\\' { 2 } else { 1 };
            }
            blank(&mut structure, i + 1, k);
            i = k + 1;
        } else if chars[i] == '\'' {
            // A char literal ('x' or an escape); otherwise a lifetime or label.
            let end = if at(i + 1) == Some('\\') {
                chars.get(i + 3..).and_then(|rest| rest.iter().position(|&c| c == '\'')).map(|k| i + 3 + k)
            } else {
                (at(i + 2) == Some('\'')).then_some(i + 2)
            };
            match end {
                Some(end) => {
                    blank(&mut structure, i + 1, end);
                    i = end + 1;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    (code, structure)
}

/// Whether the `r` at `i` opens a raw string (`r"`, `r#"`, `br"`, `cr"`) rather than ending a name.
fn raw_start(chars: &[char], i: usize) -> bool {
    let before = |k: usize| k.checked_sub(1).and_then(|k| chars.get(k).copied());
    let token_start = match before(i) {
        Some('b' | 'c') => !word(before(i - 1)),
        prev => !word(prev),
    };
    let hashes = chars[i + 1..].iter().take_while(|&&c| c == '#').count();
    token_start && chars.get(i + 1 + hashes) == Some(&'"')
}

/// The end (exclusive) of the inline test module whose `#[cfg(test)]` is at `at` in `structure`,
/// or `None` when no `mod name { … }` follows it; more attributes may come between.
fn test_module_end(structure: &[char], at: usize) -> Option<usize> {
    let skip_space = |mut k: usize| {
        while structure.get(k).is_some_and(|c| c.is_whitespace()) {
            k += 1;
        }
        k
    };
    let keyword = |k: usize, kw: &str| starts(structure, k, kw) && !word(structure.get(k + kw.len()).copied());
    let mut k = skip_space(at + "#[cfg(test)]".len());
    while starts(structure, k, "#[") {
        k += 1;
        let mut depth = 0;
        while k < structure.len() {
            depth += match structure[k] {
                '[' => 1,
                ']' => -1,
                _ => 0,
            };
            k += 1;
            if depth == 0 {
                break;
            }
        }
        k = skip_space(k);
    }
    if keyword(k, "pub") {
        k = skip_space(k + 3);
        if structure.get(k) == Some(&'(') {
            k = skip_space(k + structure[k..].iter().position(|&c| c == ')')? + 1);
        }
    }
    if !keyword(k, "mod") {
        return None;
    }
    k = skip_space(k + 3);
    // A raw identifier, such as `mod r#tests`.
    if starts(structure, k, "r#") {
        k += 2;
    }
    while word(structure.get(k).copied()) {
        k += 1;
    }
    k = skip_space(k);
    if structure.get(k) != Some(&'{') {
        return None;
    }
    let mut depth = 0i64;
    for (j, &c) in structure.iter().enumerate().skip(k) {
        depth += match c {
            '{' => 1,
            '}' => -1,
            _ => 0,
        };
        if depth == 0 {
            return Some(j + 1);
        }
    }
    Some(structure.len())
}

fn skipped(path: &Path) -> bool {
    let test_dir = path.components().any(|c| matches!(c.as_os_str().to_str(), Some("tests" | "examples" | "benches" | "target")));
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    test_dir || stem == "tests" || stem.ends_with("_tests")
}

/// Every `.rs` file under `dir`; a directory or entry that cannot be read is an error, so a partial
/// scan never reads as clean.
fn collect(dir: &Path, files: &mut Vec<std::path::PathBuf>) -> Result<(), String> {
    let cannot = |e: std::io::Error| format!("script-hosts: cannot read {}: {e}", dir.display());
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(cannot)? {
        entries.push(entry.map_err(cannot)?.path());
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect(&path, files)?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
    Ok(())
}

/// Every use under `root` that is not allow-listed, plus allow-list entries that no longer match.
fn violations(root: &Path, allowlist: &[Allowed]) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    for top in ["apps", "crates"] {
        collect(&root.join(top), &mut files)?;
    }
    let mut out = Vec::new();
    let mut seen = vec![false; allowlist.len()];
    for file in files {
        let rel = file.strip_prefix(root).unwrap_or(&file).to_string_lossy().replace('\\', "/");
        if skipped(Path::new(&rel)) {
            continue;
        }
        let source = std::fs::read_to_string(&file).map_err(|e| format!("script-hosts: cannot read {rel}: {e}"))?;
        for (line, what) in scan(&source) {
            if let Some(entry) = allowlist.iter().position(|a| a.file == rel && a.what == what) {
                seen[entry] = true;
                continue;
            }
            out.push(if HOSTS.contains(&what) {
                format!("{rel}:{line}: starts the script host `{what}`")
            } else {
                format!("{rel}:{line}: `{what}`: code compiled or decoded by a script host at run time")
            });
        }
    }
    for (a, seen) in allowlist.iter().zip(seen) {
        if !seen {
            out.push(format!("{}: allow-list entry for `{}` matches nothing; delete it from xtask/src/script_hosts.rs", a.file, a.what));
        }
    }
    Ok(out)
}

pub fn run(root: &Path) -> Result<(), String> {
    let found = violations(root, ALLOWLIST)?;
    if found.is_empty() {
        println!("script-hosts: ok");
        for a in ALLOWLIST {
            println!("  still allowed: {} in {} ({})", a.what, a.file, a.reason);
        }
        return Ok(());
    }
    Err(format!(
        "script-hosts: call the OS API through a craft-libs platform crate (craft-win32, craft-appkit, craft-wayland) instead of a script host:\n  {}",
        found.join("\n  ")
    ))
}

#[cfg(test)]
mod tests {
    use super::{Allowed, scan, skipped, violations};
    use std::path::Path;

    #[test]
    fn refuses_script_hosts_and_run_time_code_in_app_code() {
        let source = r#"
fn windows_reply() {
    let mut cmd = std::process::Command::new(powershell());
}
fn powershell() -> PathBuf {
    root.join(r"System32\WindowsPowerShell\v1.0\powershell.exe")
}
const SCRIPT: &str = r"Add-Type -TypeDefinition @'
  [DllImport(""mscms.dll"")]
'@";
fn mac() { Command::new("/usr/bin/osascript"); }
fn other() { Command::new("PWSH.EXE"); Command::new("cscript"); }
"#;
        let found = scan(source);
        let lines = |what: &str| found.iter().filter(|(_, w)| *w == what).map(|(l, _)| *l).collect::<Vec<_>>();
        assert_eq!(lines("powershell"), [3, 5, 6], "the helper and the program path, not the WindowsPowerShell folder");
        assert!(!lines("add-type").is_empty() && !lines("dllimport").is_empty());
        assert!(!lines("osascript").is_empty() && !lines("pwsh").is_empty() && !lines("cscript").is_empty());
    }

    #[test]
    fn comments_tests_and_longer_words_pass() {
        let source = r#"
//! Reads the profile without PowerShell.
/// Unlike osascript, this calls AppKit.
fn read_powershell_free() {} // a longer word is not the host
#[cfg(test)]
mod tests {
    fn helper() { Command::new("powershell"); }
}
fn after() {}
"#;
        assert!(scan(source).is_empty(), "{:?}", scan(source));
        assert!(skipped(Path::new("crates/a/tests/it/x.rs")) && skipped(Path::new("crates/a/src/print_cmds_tests.rs")));
        assert!(skipped(Path::new("crates/engine/examples/abr_memory.rs")));
        assert!(!skipped(Path::new("apps/photocraft/src/monitor_profile.rs")));
    }

    #[test]
    fn trailing_and_block_comments_unicode_names_and_attributed_test_modules_pass() {
        let source = r#"
fn f() {} // powershell
/* osascript
   /* nested */ pwsh */
fn powershellλ() {}
#[cfg(test)]
#[allow(dead_code)]
// helpers
mod tests {
    fn helper() { Command::new("powershell"); }
}
"#;
        assert!(scan(source).is_empty(), "{:?}", scan(source));
        // Comment markers inside a string are not comments.
        assert_eq!(scan(r#"fn f() { run("// x", "powershell"); }"#), [(1, "powershell")]);
    }

    #[test]
    fn a_test_module_with_a_raw_identifier_name_passes() {
        let source = "#[cfg(test)]\nmod r#tests {\n    fn helper() { Command::new(\"powershell\"); }\n}\nfn later() { Command::new(\"pwsh\"); }\n";
        assert_eq!(scan(source), [(5, "pwsh")]);
    }

    #[test]
    fn a_test_module_does_not_hide_the_code_after_it() {
        let source = "#[cfg(test)]\nmod tests {\n}\nfn later() { Command::new(\"powershell\"); }\n";
        assert_eq!(scan(source), [(4, "powershell")]);
        let source = "#[cfg(test)]\nmod tests {\n    fn brace() { assert_eq!(\"{\".len(), '{'.len_utf8()); let _ = r#\"{\"#; }\n} fn production() { Command::new(\"powershell\"); }\n";
        assert_eq!(scan(source), [(4, "powershell")]);
    }

    #[test]
    fn a_live_exception_does_not_hide_a_stale_exception_for_the_same_file() {
        let root = tempfile::tempdir().unwrap();
        let file = "apps/synthetic.rs";
        std::fs::create_dir(root.path().join("apps")).unwrap();
        std::fs::create_dir(root.path().join("crates")).unwrap();
        let allowlist = [Allowed { file, what: "osascript", reason: "synthetic fixture" }, Allowed { file, what: "powershell", reason: "synthetic fixture" }];

        std::fs::write(root.path().join(file), r#"const HOST: &str = "osascript";"#).unwrap();
        let findings = violations(root.path(), &allowlist).unwrap();
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert!(findings[0].contains("entry for `powershell` matches nothing"), "{findings:?}");

        std::fs::write(root.path().join(file), r#"const HOSTS: [&str; 2] = ["osascript", "powershell"];"#).unwrap();
        assert!(violations(root.path(), &allowlist).unwrap().is_empty());
    }

    #[test]
    fn an_unreadable_tree_is_an_error_not_a_clean_scan() {
        assert!(violations(Path::new("no/such/workspace"), &[]).is_err());
    }
}
