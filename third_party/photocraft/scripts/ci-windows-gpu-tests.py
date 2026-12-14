"""What a pull request's Windows legs skip (.github/workflows/ci.yml): photocraft-gpu's tests, and the
tests of packages with no platform-specific code.

The Windows runners have no GPU: wgpu renders on WARP, the Direct3D 12 software rasterizer, where
photocraft-gpu's parity tests take about half of the integration leg's test time (#15247). The Linux
gate runs them on every pull request, and main runs them on Windows too, so a pull request's Windows
legs skip them unless the pull request changes something they are built from:

- photocraft-gpu or a workspace package it depends on (any dependency kind, from `cargo metadata`,
  so a new dependency is covered without editing this file);
- any package's `Cargo.toml`: `cargo test --workspace` unifies features across the members, so a
  feature turned on in another member's manifest can change how photocraft-gpu's dependencies are
  built, and `Cargo.lock` does not record features;
- any file outside the workspace packages, except the documentation-only paths below. That covers
  the shared build inputs (workspace manifest, lockfile, Cargo and nextest config, this workflow,
  this script) and any input added later.

The same rule picks the platform-neutral packages (NEUTRAL) to skip: one is skipped when neither it nor
any workspace package it depends on has a changed file, and nothing shared changed (any manifest, or
a file outside the packages that is not documentation). They have no `cfg(windows)`, `cfg(unix)` or
`cfg(target_os ...)` in their sources, so Windows adds no coverage over the Linux gate for them.

The Linux gate skips by the same rule for every package except photocraft-gpu, whose tests the Linux
gate runs on every pull request (`--skip-linux`).

A package also counts as changed when a changed file is one its build or tests read from outside its
own directory (`member_reads`): the paths it declares in its Cargo.toml under
`[package.metadata.craft] reads`, as the suite's other apps do, and the literal paths its Rust sources
name that climb out of their directory (`include_str!("../..")`, or `"../x"` joined onto
`CARGO_MANIFEST_DIR`) and name a tracked file or directory. Documentation a package reads counts too.
A package whose read holds whole package directories (the repository root or `crates/`, as a source
audit that walks the tree does) runs its own tests when a file under that read changes, but its
dependents are not selected for that read alone.

Usage:
  ci-windows-gpu-tests.py BASE               prints `true` (run photocraft-gpu's tests) or `false`.
  ci-windows-gpu-tests.py --skip-neutral BASE  prints the neutral packages to skip, space-separated
                                               (nothing when none).
  ci-windows-gpu-tests.py --skip-linux BASE    prints the packages the Linux gate skips, space-separated
                                               (nothing when none).
"""

import json
import os
import posixpath
import re
import subprocess
import sys

GPU = 'photocraft-gpu'

# Outside every workspace package and never read by a build or a test. Anything else outside the
# packages counts as related, so an unknown new input runs the tests rather than skipping them.
UNRELATED_PREFIXES = ('docs/', 'log/', 'contributors/', 'scorecard/')
UNRELATED_SUFFIXES = ('.md',)

# Workspace packages whose sources and tests have no platform-specific code (checked with
# `grep -rE 'cfg\(.*(windows|unix|target_os|target_family)'` over each package; the only `cfg` in their
# manifests is `not(target_arch = "wasm32")`). Add a package only after the same check.
NEUTRAL = (
    'photocraft-algo',
    'photocraft-color',
    'photocraft-compose',
    'photocraft-doc',
    'photocraft-geom',
    'photocraft-ops',
    'photocraft-paint',
    'photocraft-raw',
    'photocraft-vector',
)


# A string literal that climbs out of its directory: `"../x"`, `"/../x"` (as concat!'ed onto
# CARGO_MANIFEST_DIR) or `"../.."`.
CLIMB = re.compile(r'"(/?\.\.(?:/[^"\\\n]*)?)"')
# The literal path of an include_str!, include_bytes! or include! call, relative to the file.
# The path of an include_str!, include_bytes! or include! call, as an ordinary or raw string
# (r"..", r#".."#), relative to the source file.
INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?!\s*[(\[{]\s*(?:r(#*)"(.*?)"\1|"([^"\\\n]+)")')
# A path segment other than `.` or `..`.
NAMED = re.compile(r'(?:\A|/)(?!\.\.?(?:/|\Z))[^/]')
# The repository root as a read: every file.
ROOT_READ = ''


def _norm(path):
    path = posixpath.normpath(path)
    return ROOT_READ if path == '.' else path


def _covers(read, path):
    return read == ROOT_READ or path == read or path.startswith(read + '/')


def member_reads(packages, root, files):
    """{package: the repository paths it reads outside its own directory}: its declared
    `[package.metadata.craft] reads` (from `cargo metadata`), and the literal paths its tracked Rust
    sources name that climb out of their directory and name a tracked file or directory (`files`,
    paths relative to the workspace root). include_str!, include_bytes! and include! paths are relative
    to the source; other literals are tried relative to the package's directory (std::fs reads of
    `CARGO_MANIFEST_DIR` joined with them, and the directory tests run in) and to the source. `''` is
    the repository root."""
    dirs = package_dirs(packages, root)
    by_depth = sorted(((d, n) for n, d in dirs.items() if d), key=lambda x: -len(x[0]))
    tracked = set(files)
    tracked_dirs = {posixpath.dirname(f) for f in files}
    tracked_dirs |= {d for t in list(tracked_dirs) for d in _parents(t)}
    out = {p['name']: set() for p in packages}
    for p in packages:
        craft = (p.get('metadata') or {}).get('craft') or {}
        out[p['name']].update(_norm(r.strip('/')) for r in craft.get('reads', []) if isinstance(r, str))
        if craft.get('reads-every-member') is True:
            out[p['name']].add(ROOT_READ)
    for f in files:
        if not f.endswith('.rs'):
            continue
        owner = next((n for d, n in by_depth if f.startswith(d + '/')), None)
        if owner is None:
            continue
        own = dirs[owner]
        try:
            with open(posixpath.join(root, f), encoding='utf-8', errors='replace') as handle:
                text = handle.read()
        except OSError:
            continue
        here = posixpath.dirname(f)
        candidates = [_norm(posixpath.join(here, a or b)) for _, a, b in INCLUDE.findall(text)]
        # A method chain may put `.join("../..")` on the line after `env!("CARGO_MANIFEST_DIR")`.
        for line in re.sub(r'\n[ \t]*\.', '.', text).splitlines():
            for lit in CLIMB.findall(line):
                lit = lit.lstrip('/')
                # `..` steps alone name a directory only when joined onto the package's directory;
                # elsewhere they are data, such as hostile paths fed to a sanitizer.
                if not NAMED.search(lit):
                    if 'CARGO_MANIFEST_DIR' in line:
                        candidates.append(_norm(posixpath.join(own, lit)))
                    continue
                candidates += [_norm(posixpath.join(own, lit)), _norm(posixpath.join(here, lit))]
        for read in candidates:
            if read.startswith('..') or _covers(own, read) and read != ROOT_READ:
                continue
            if read == ROOT_READ or read in tracked or read in tracked_dirs:
                out[owner].add(read)
    return out


def _parents(path):
    while '/' in path:
        path = path.rsplit('/', 1)[0]
        yield path


def _broad(read, dirs):
    """Whether `read` holds a whole package directory (the root, `crates`): a tree walk."""
    return any(_covers(read, d) for d in dirs if d)


def readers_of(changed, reads, dirs=()):
    """The packages that read a changed file (`reads` from `member_reads`) through a read that holds no
    whole package directory; those count as owners of the file, so their dependents run too."""
    return {n for n, rs in (reads or {}).items() for r in rs if not _broad(r, dirs) for c in changed if _covers(r, c)}


def tree_readers(changed, reads, dirs):
    """The packages that read a changed file through a read that holds a whole package directory (the
    repository root, `crates`): their own tests run, not their dependents', as a tree walk audits
    sources rather than linking them. Documentation counts only for a package that names it."""
    code = [c for c in changed if not (c.startswith(UNRELATED_PREFIXES) or c.endswith(UNRELATED_SUFFIXES))]
    return {n for n, rs in (reads or {}).items() for r in rs if _broad(r, dirs) for c in code if _covers(r, c)}


def workspace_deps(packages):
    """Each workspace package's workspace dependencies (every kind, from `cargo metadata`)."""
    names = {p['name'] for p in packages}
    return {p['name']: {d['name'] for d in p['dependencies'] if d['name'] in names} for p in packages}


def inputs_of(name, deps):
    """`name` and every workspace package it depends on, directly or not."""
    seen, todo = {name}, [name]
    while todo:
        for d in deps[todo.pop()]:
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return seen


def gpu_inputs(packages):
    """The workspace packages photocraft-gpu is built from (itself included).

    `packages` is `cargo metadata`'s `packages` list. Raises ValueError when photocraft-gpu is not in
    the workspace, so a rename cannot silently turn the selection off.
    """
    if GPU not in {p['name'] for p in packages}:
        raise ValueError(f'{GPU} is not a workspace package')
    return inputs_of(GPU, workspace_deps(packages))


def package_dirs(packages, root):
    """Each package's directory relative to the workspace root, with `/` separators."""
    root = root.replace('\\', '/').rstrip('/') + '/'
    out = {}
    for p in packages:
        manifest = p['manifest_path'].replace('\\', '/')
        if manifest.startswith(root):
            rel = manifest[len(root):]
            out[p['name']] = rel.rsplit('/', 1)[0] if '/' in rel else ''
    return out


def changed_packages(changed, packages, root, reads=None):
    """The workspace packages that own a changed file (paths relative to the workspace root) or read
    one (`reads`, from `member_reads`), or None when a change can affect every package: any package
    manifest, or a file outside the packages that is not documentation (module docstring)."""
    # Longest directory first, so a nested package wins over the one around it.
    dirs = sorted(((d, n) for n, d in package_dirs(packages, root).items() if d), key=lambda x: -len(x[0]))
    owners = readers_of(changed, reads, package_dirs(packages, root).values())
    for path in changed:
        # Feature unification: any member manifest can change the build of every other package.
        if path == 'Cargo.toml' or path.endswith('/Cargo.toml'):
            return None
        owner = next((n for d, n in dirs if path.startswith(d + '/')), None)
        if owner is not None:
            owners.add(owner)
            continue
        if path.startswith(UNRELATED_PREFIXES) or path.endswith(UNRELATED_SUFFIXES):
            continue
        return None
    return owners


def needs_gpu_tests(changed, packages, root, reads=None):
    """Whether the changed files (paths relative to the workspace root) can affect the GPU tests."""
    inputs = gpu_inputs(packages)
    owners = changed_packages(changed, packages, root, reads)
    return owners is None or bool(owners & inputs) or GPU in tree_readers(changed, reads, package_dirs(packages, root).values())


def neutral_to_skip(changed, packages, root, reads=None):
    """The NEUTRAL packages whose tests the Windows legs skip for these changed files, sorted."""
    owners = changed_packages(changed, packages, root, reads)
    if owners is None:
        return []
    deps = workspace_deps(packages)
    keep = tree_readers(changed, reads, package_dirs(packages, root).values())
    return sorted(n for n in NEUTRAL if n in deps and n not in keep and not (inputs_of(n, deps) & owners))


def linux_to_skip(changed, packages, root, reads=None):
    """Every workspace package but photocraft-gpu whose tests the Linux gate skips for these changed
    files, sorted: nothing it depends on (itself included) has a changed file, and nothing shared
    changed."""
    owners = changed_packages(changed, packages, root, reads)
    if owners is None:
        return []
    deps = workspace_deps(packages)
    keep = tree_readers(changed, reads, package_dirs(packages, root).values())
    return sorted(n for n in deps if n != GPU and n not in keep and not (inputs_of(n, deps) & owners))


def changed_files(base, cwd=None):
    """The files changed between `base` and HEAD. `--no-renames` lists both sides of a move: by
    default git names only the destination, so moving a file out of photocraft-gpu would look like a
    change in the package it moved to."""
    if not base or any(c in base for c in '\r\n\0'):
        raise ValueError('expected one Git revision as the base')
    # The revision goes to Git on standard input, never into the argument list, so Git cannot read it
    # as an option; `git cat-file --batch-check` prints the commit ID, or `<revision> missing`.
    resolved = subprocess.run(
        ['git', 'cat-file', '--batch-check=%(objectname)'],
        input=os.fsencode(f'{base}^{{commit}}\n'), check=True, capture_output=True, cwd=cwd,
    ).stdout.strip()
    if not re.fullmatch(rb'(?:[0-9a-f]{40}|[0-9a-f]{64})', resolved):
        raise ValueError('Git did not resolve the base to a commit ID')
    out = subprocess.run(
        ['git', 'diff', '--name-only', '--no-renames', resolved.decode('ascii'), 'HEAD', '--'],
        check=True, capture_output=True, text=True, cwd=cwd,
    )
    return out.stdout.split()


def main(argv):
    args = argv[1:]
    skip_neutral = args[:1] == ['--skip-neutral']
    skip_linux = args[:1] == ['--skip-linux']
    if skip_neutral or skip_linux:
        args = args[1:]
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    changed = changed_files(args[0])
    meta = json.loads(subprocess.run(['cargo', 'metadata', '--no-deps', '--format-version', '1'], check=True, capture_output=True, text=True).stdout)
    packages, root = meta['packages'], meta['workspace_root']
    files = subprocess.run(['git', 'ls-files', '-z'], check=True, capture_output=True, text=True, cwd=root).stdout.split('\0')
    # A read of a file the pull request deletes or moves still counts: the reader's test fails
    # without it, so the changed paths join the tracked ones.
    reads = member_reads(packages, root, sorted({f for f in files if f} | set(changed)))
    if skip_linux:
        print(' '.join(linux_to_skip(changed, packages, root, reads)))
    elif skip_neutral:
        print(' '.join(neutral_to_skip(changed, packages, root, reads)))
    else:
        print('true' if needs_gpu_tests(changed, packages, root, reads) else 'false')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
