use std::collections::BTreeSet;
use std::ops::RangeInclusive;

/// Find ordinary, named Rust tests intersecting added or changed lines in the tested source.
/// Line numbers are 1-based and inclusive. The caller scopes each name to its package and an
/// unambiguous, exact test in the archive. Unrecognized Rust syntax keeps its usual ordering.
pub fn changed_test_names<'a>(source: &'a str, changed_lines: &[RangeInclusive<usize>]) -> BTreeSet<&'a str> {
    let mut names = BTreeSet::new();
    let mut depth = 0;
    let mut module_depths = Vec::new();
    let mut test_attribute = None;
    let mut test = None;
    let mut block_comment_depth = 0;

    for (index, line) in source.lines().enumerate() {
        let number = index + 1;
        let Some(code) = structural_line(line, &mut block_comment_depth) else {
            return BTreeSet::new();
        };
        let code = code.trim();
        let old_depth = depth;
        for byte in code.bytes() {
            match byte {
                b'{' => depth += 1,
                b'}' if depth == 0 => return BTreeSet::new(),
                b'}' => depth -= 1,
                _ => {}
            }
        }
        if let Some((name, start, scope)) = test {
            if depth == scope {
                if changed_lines.iter().any(|range| *range.start() <= number && start <= *range.end()) {
                    names.insert(name);
                }
                test = None;
            } else if depth < scope {
                return BTreeSet::new();
            }
            continue;
        }

        if old_depth == module_depths.len() {
            if let Some(start) = test_attribute.take()
                && depth == old_depth + 1
                && let Some(name) = test_name(line.trim())
            {
                test = Some((name, start, old_depth));
            }
            if code == "#[test]" && line.trim() == code {
                test_attribute = Some(number);
            } else if depth == old_depth + 1 && is_module(code) {
                module_depths.push(depth);
            }
        }
        module_depths.retain(|scope| *scope <= depth);
    }

    if depth != 0 || block_comment_depth != 0 {
        return BTreeSet::new();
    }
    names
}

fn is_module(line: &str) -> bool {
    let line = line.strip_prefix("pub ").unwrap_or(line);
    line.strip_prefix("mod ").and_then(|line| line.strip_suffix('{')).is_some_and(|name| identifier(name.trim()))
}

fn test_name(line: &str) -> Option<&str> {
    let (name, tail) = line.strip_prefix("fn ")?.split_once('(')?;
    let name = name.trim();
    (identifier(name) && tail.strip_prefix(')')?.trim() == "{").then_some(name)
}

fn identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    matches!(bytes.next(), Some(b'a'..=b'z' | b'A'..=b'Z' | b'_')) && name != "_" && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// Keep braces outside ordinary strings, character literals and comments. A raw or continued
/// string is outside this pilot's grammar, so a file containing one falls back entirely.
fn structural_line(line: &str, block_depth: &mut usize) -> Option<String> {
    let bytes = line.as_bytes();
    let mut result = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let tail = &bytes[i..];
        if tail.starts_with(b"/*") {
            *block_depth += 1;
            i += 2;
        } else if *block_depth > 0 {
            if tail.starts_with(b"*/") {
                *block_depth -= 1;
                i += 2;
                result.push(' ');
            } else {
                i += 1;
            }
        } else if tail.starts_with(b"//") {
            break;
        } else if tail[0] == b'r' && raw_string_start(&tail[1..]) {
            return None;
        } else if tail[0] == b'"' {
            i += 1;
            loop {
                match *bytes.get(i)? {
                    b'\\' => i += 2,
                    b'"' => {
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            result.push(' ');
        } else if let Some(length) = character_literal_len(tail) {
            i += length;
            result.push(' ');
        } else {
            result.push(char::from(tail[0]));
            i += 1;
        }
    }
    Some(result)
}

fn raw_string_start(tail: &[u8]) -> bool {
    matches!(tail.iter().find(|&&byte| byte != b'#'), Some(b'"'))
}

fn character_literal_len(tail: &[u8]) -> Option<usize> {
    match tail {
        [b'\'', b'\\', _, b'\'', ..] => Some(4),
        [b'\'', byte, b'\'', ..] if *byte != b'\'' && *byte != b'\\' => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_new_or_body_changed_tests_without_helper_changes() {
        let source = "use vendor::fixture;\nfn make_fixture() {}\n\n#[test]\nfn added_case() {\n    check(1);\n}\n\nmod tests {\n    #[test]\n    fn body_changed() {\n        check(2);\n    }\n}\n";
        assert_eq!(changed_test_names(source, &[2..=2, 4..=7, 12..=12]), BTreeSet::from(["added_case", "body_changed"]));
        assert!(changed_test_names(source, std::slice::from_ref(&(2..=2))).is_empty());
    }

    #[test]
    fn comments_strings_and_nested_non_modules_do_not_create_tests() {
        let source = "/*\n#[test]\nfn fake() {\n}\n*/\nmacro_rules! m {\n    () => {\n        #[test]\n        fn in_macro() {\n        }\n    }\n}\n#[test]\nfn actual() {\n    check(\"} /* not comment\", '}'); // {\n}\n";
        assert_eq!(changed_test_names(source, std::slice::from_ref(&(1..=16))), BTreeSet::from(["actual"]));
    }

    #[test]
    fn ambiguous_syntax_keeps_ordinary_order() {
        let source = "#[test]\nfn raw() {\n    check(r#\"}\"#);\n}\n";
        assert!(changed_test_names(source, std::slice::from_ref(&(1..=4))).is_empty());
        let invalid_header = "#[test]\nfn complex() -> Result<(), Error> {\n    Ok(())\n}\n";
        assert!(changed_test_names(invalid_header, std::slice::from_ref(&(1..=4))).is_empty());
    }
}
