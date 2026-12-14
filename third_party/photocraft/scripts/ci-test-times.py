#!/usr/bin/env python3
"""Refresh .config/ci-test-times.tsv from the gate's test shards of one CI run.

    python3 scripts/ci-test-times.py <run-id> [--repo storytold/photocraft] [--force]

The gate's build job balances its per-shard archives by these times (xtask/src/shards.rs). Take a
completed main run, which runs every test; refresh after large test changes. The script refuses other
runs (pull requests can omit packages from the desktop tests) and incomplete runs unless given --force.
A forced refresh warns when it accepts a run the script would otherwise reject.
Main's Linux gate runs on the cluster's self-hosted runners (`linux-cluster` rows), pull requests on
GitHub's hosted ones (`linux` rows), so the hosted rows can only come from a pull request: take one
whose `platforms` job skipped no package, with --force.
Each platform present must have all its timing shards succeed and report complete timings. Individual
shards can be empty. A run refreshes the rows of the runner kinds it has shards on and keeps the
others. Needs a GitHub token: GH_TOKEN or GITHUB_TOKEN, else the one `gh auth token` prints.

Rows, tab-separated:
    bin   <os> <binary-id> <test count> <total seconds>
    test  <os> <binary-id> <seconds> <test name>     (tests of TEST_ROW_SECONDS or more)
Linux rows include shard 1, which runs nextest's `gpu` group, then a share of the other tests
(`--gpu-shard` in ci.yml): the build job makes that share smaller by the group's times.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TIMES = Path(__file__).resolve().parent.parent / '.config' / 'ci-test-times.tsv'
TEST_ROW_SECONDS = 1.0
API = 'https://api.github.com'
TIMEOUT = 60
JOBS_PER_PAGE = 100
# The gate's shard jobs of each set of rows.
JOBS = {
    'linux': re.compile(r'^gate / test (\d+)/(\d+) \(ubuntu-[^)]+\)$'),
    'linux-cluster': re.compile(r'^gate / test (\d+)/(\d+) \(artcraft-k8s-main\)$'),
    'windows': re.compile(r'^windows / test (\d+)/(\d+) \(windows'),
}
# Colour codes; the API's logs carry the escape character, which `gh run view --log` prints as the two characters `^[`.
ANSI = re.compile(r'(?:\x1b|\^\[)\[[0-9;]*m')
# nextest's final status line of a test: `PASS [   1.673s] (   1/4515) <binary-id> <test name>`.
RESULT = re.compile(r'\b(?:PASS|FAIL|FLAKY|LEAK|LEAK-FAIL|TIMEOUT|SIGSEGV|SIGABRT|SIGBUS|SIGILL|ABORT) \[\s*([\d.]+)s\] (?:\(\s*\d+/\d+\) )?(\S+) (.*\S|.)\s*$')
BOUNDARY = re.compile(
    r'\b(?:Nextest run ID [a-f0-9-]{36} with nextest profile: (?P<profile>\S+)[ \t]*$'
    r'|Summary\s+\[\s*[\d.]+s\]\s+(?P<total>\d+) tests? run: (?P<passed>\d+) passed\b)', re.MULTILINE
)
HEADER = """\
# Test times of the CI gate's shards, which the build job balances its per-shard archives by
# (xtask/src/shards.rs). Written by scripts/ci-test-times.py; refresh it after large test changes.
# A missing or stale row only costs balance: the build's own test listing decides which tests run.
# `linux` rows are from GitHub's hosted runners (pull requests), `linux-cluster` rows from main's
# self-hosted cluster runners.
# bin  <os> <binary-id> <test count> <total seconds>
# test <os> <binary-id> <seconds> <test name>
"""
# One header line per set of rows: the run they come from.
SOURCE = re.compile(r'^# (\S+) rows: run (\d+)$')
# The single source line of a file written before the rows were kept per runner kind.
OLD_SOURCE = re.compile(r'^# .*from run (\d+)')
# xtask's line before the GPU shard's gpu round (`ci tests --shard 1 --gpu`), which a second round
# for the shard's share of the other tests follows.
GPU_ROUND = re.compile(r'\bshard \d+: the gpu group of \d+ test binaries')


def parse_log(text):
    """{(binary, test): seconds} from one shard job's log."""
    times = {}
    for line in text.splitlines():
        m = RESULT.search(ANSI.sub('', line))
        if m:
            times[(m.group(2), m.group(3))] = float(m.group(1))
    return times


def complete_timings(text):
    """A successful job can still have a missing or truncated Nextest log."""
    clean = ANSI.sub('', text)
    start = None
    profiles = []
    times = {}
    for boundary in BOUNDARY.finditer(clean):
        if boundary['profile']:
            if start is not None:
                raise ValueError('a Nextest invocation has no summary')
            profiles.append(boundary['profile'])
            start = boundary.end()
            continue
        if start is None:
            raise ValueError('a Nextest summary has no run header')
        found = parse_log(clean[start:boundary.start()])
        total, passed = int(boundary['total']), int(boundary['passed'])
        if len(found) != total or passed != total:
            raise ValueError(f'Nextest reported {total} tests, {passed} passed, with {len(found)} timed results')
        if times.keys() & found.keys():
            raise ValueError('multiple Nextest invocations reported the same timed test')
        times.update(found)
        start = None
    if start is not None:
        raise ValueError('a Nextest invocation has no summary')
    if not profiles:
        raise ValueError('no timed test results')
    # ci-test-shard.sh extracts the archive, then xtask runs test and panic_hunt: once, or on the
    # Linux GPU shard twice (the gpu group, then the shard's share of the other tests). A GPU shard
    # from before the second round names no gpu round and ran once.
    rounds = 2 if GPU_ROUND.search(clean) else 1
    if profiles != ['default'] + ['ci', 'ci'] * rounds:
        raise ValueError('missing or unexpected Nextest invocation sequence for the archive shard')
    return times


def rows(os_name, times):
    """The file's rows of one OS from {(binary, test): seconds}."""
    bins = {}
    for (binary, _), seconds in times.items():
        count, total = bins.get(binary, (0, 0.0))
        bins[binary] = (count + 1, total + seconds)
    out = [f'bin\t{os_name}\t{b}\t{c}\t{t:.2f}' for b, (c, t) in sorted(bins.items())]
    out += [f'test\t{os_name}\t{b}\t{s:.2f}\t{t}' for (b, t), s in sorted(times.items()) if s >= TEST_ROW_SECONDS]
    return out


def merge(old_text, fresh, run):
    """The new file: fresh rows for the OSes in `fresh` ({os: rows}), the old rows of the others."""
    kept = [line for line in old_text.splitlines()
            if line and not line.startswith('#') and line.split('\t')[1] not in fresh]
    body = kept + [row for os_name in sorted(fresh) for row in fresh[os_name]]
    body.sort(key=lambda r: (r.split('\t')[1], r.split('\t')[0] != 'bin', r.split('\t')[2]))
    sources = {}
    old_run = 'unknown'
    for line in old_text.splitlines():
        if match := SOURCE.match(line):
            sources[match[1]] = match[2]
        elif match := OLD_SOURCE.match(line):
            old_run = match[1]
    sources = {os_name: sources.get(os_name, old_run) for os_name in {row.split('\t')[1] for row in kept}}
    sources.update({os_name: str(run) for os_name in fresh})
    return HEADER + ''.join(f'# {os_name} rows: run {source}\n' for os_name, source in sorted(sources.items())) + '\n'.join(body) + '\n'


def refusal(run, default_branch='main'):
    """Why a run cannot refresh the times, or None: only main's pushes and nightly runs test every
    package. Require a completed run before trusting its matrix of observed jobs."""
    if run['event'] not in ('push', 'schedule') or run['headBranch'] != default_branch:
        return (f"run {run.get('databaseId', '')} is a {run['event']} run on {run['headBranch']}: only main's push and "
                'nightly runs test every package (pull requests can omit packages on Linux and Windows)')
    if run['status'] != 'completed':
        return f"run {run.get('databaseId', '')} is {run['status']}, not completed"
    return None


def vanished(old_text, fresh):
    """Binaries the old file has for an OS in `fresh` ({os: rows}) that the fresh rows lack."""
    def binaries(lines):
        out = {}
        for line in lines:
            cols = line.split('\t')
            if len(cols) == 5 and cols[0] == 'bin':
                out.setdefault(cols[1], set()).add(cols[2])
        return out
    old = binaries(line for line in old_text.splitlines() if not line.startswith("#"))
    new = binaries(row for rows in fresh.values() for row in rows)
    return {os_name: sorted(old.get(os_name, set()) - new.get(os_name, set())) for os_name in fresh
            if old.get(os_name, set()) - new.get(os_name, set())}


def repository(value):
    match = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_.-]+)', value)
    if match is None or match[2] in ('.', '..'):
        raise argparse.ArgumentTypeError('expected a GitHub owner/repository')
    return match[1], match[2]


def run_id(value):
    if re.fullmatch(r'[1-9][0-9]*', value) is None:
        raise argparse.ArgumentTypeError('expected a positive numeric GitHub Actions ID')
    return int(value)


def github_token():
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'):
        token = os.environ.get(name, '').strip()
        if token:
            return token
    try:
        token = subprocess.run(['gh', 'auth', 'token'], check=True, capture_output=True, text=True, timeout=TIMEOUT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        token = ''
    if not token:
        sys.exit('no GitHub token: set GH_TOKEN or GITHUB_TOKEN, or log in with `gh auth login`')
    return token


def api_get(token, path):
    """The body of one GET of `path` under the API, as text."""
    request = urllib.request.Request(API + path, headers={
        'Accept': 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
        'User-Agent': 'photocraft-ci-test-times',
    })
    # Not an ordinary header: urllib would send that one on to a redirect's host. The job log answers
    # 302 with a plain-text URL on another host, which takes no GitHub token.
    request.add_unredirected_header('Authorization', f'Bearer {token}')
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.read().decode('utf-8', 'replace').replace('\r\n', '\n')
    except urllib.error.HTTPError as error:
        sys.exit(f'GitHub API {path}: HTTP {error.code} {error.reason}')
    except (urllib.error.URLError, OSError) as error:
        sys.exit(f'GitHub API {path}: {getattr(error, "reason", error)}')


def repo_path(repo):
    owner, name = repo
    return f'/repos/{urllib.parse.quote(owner, safe="")}/{urllib.parse.quote(name, safe="")}'


def fetch_run(token, repo, run):
    """The run and its jobs, with the names `gh run view --json databaseId,event,headBranch,status,jobs` used."""
    base = f'{repo_path(repo)}/actions/runs/{urllib.parse.quote(str(int(run)), safe="")}'
    info = json.loads(api_get(token, base))
    jobs = []
    page = 1
    while True:
        data = json.loads(api_get(token, f'{base}/jobs?per_page={JOBS_PER_PAGE}&page={page}'))
        jobs += data['jobs']
        if not data['jobs'] or len(jobs) >= data['total_count']:
            break
        page += 1
    return {
        'databaseId': info['id'], 'event': info['event'], 'headBranch': info['head_branch'], 'status': info['status'],
        'jobs': [{'databaseId': job['id'], 'name': job['name'], 'status': job['status'], 'conclusion': job['conclusion'] or ''}
                 for job in jobs],
    }


def fetch_log(token, repo, job_id):
    return api_get(token, f'{repo_path(repo)}/actions/jobs/{urllib.parse.quote(str(int(job_id)), safe="")}/logs')


def timing_jobs(os_name, jobs):
    """Return the complete, successful set of timing shards, or reject the refresh."""
    pattern = JOBS[os_name]
    by_shard = {}
    total = None
    for job in jobs:
        match = pattern.match(job['name'])
        if not match:
            continue
        shard, count = map(int, match.groups())
        if not 1 <= shard <= count or (total is not None and count != total) or shard in by_shard:
            raise ValueError(f"inconsistent {os_name} matrix at {job['name']}")
        total = count
        by_shard[shard] = job
    if total is None:
        return []
    expected = set(range(1, total + 1))
    missing = sorted(expected - by_shard.keys())
    if missing:
        raise ValueError(f"{os_name} is missing timing shards {', '.join(map(str, missing))} of {total}")
    selected = [by_shard[shard] for shard in sorted(expected)]
    for job in selected:
        if job['conclusion'] != 'success':
            raise ValueError(f"{job['name']} ended {job['conclusion'] or 'without a conclusion'}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run', type=run_id)
    parser.add_argument('--repo', type=repository, default='storytold/photocraft')
    parser.add_argument('--force', action='store_true', help='allow an incomplete run or one other than a main push or nightly run')
    args = parser.parse_args()
    token = github_token()
    run = fetch_run(token, args.repo, args.run)
    reason = refusal(run)
    if reason:
        if not args.force:
            sys.exit(f'{reason}; --force takes it anyway')
        print(f'warning: {reason}. Proceeding with --force.', file=sys.stderr)
    try:
        selected = {os_name: timing_jobs(os_name, run['jobs']) for os_name in JOBS}
    except ValueError as error:
        sys.exit(f"cannot refresh timings: {error}")
    fresh = {}
    for os_name, jobs in selected.items():
        times = {}
        for job in jobs:
            job_id = job['databaseId']
            if type(job_id) is not int or job_id <= 0:
                sys.exit('cannot refresh timings: invalid job ID')
            log = fetch_log(token, args.repo, job_id)
            try:
                found = complete_timings(log)
            except ValueError as error:
                sys.exit(f"cannot refresh timings: {job['name']}: {error}")
            overlap = times.keys() & found.keys()
            if overlap:
                binary, test = min(overlap)
                sys.exit(f"cannot refresh timings: {job['name']}: {binary} {test} already reported by another {os_name} shard")
            print(f"{job['name']}: {len(found)} tests", file=sys.stderr)
            times.update(found)
        if jobs and not times:
            sys.exit(f'cannot refresh timings: no timed test results across {os_name} shards')
        if times:
            fresh[os_name] = rows(os_name, times)
    if not fresh:
        sys.exit(f'run {args.run} has no gate test shards')
    old = TIMES.read_text() if TIMES.exists() else ''
    for os_name, binaries in vanished(old, fresh).items():
        print(f"warning: {os_name}: the run has no tests of {', '.join(binaries)}; their rows go", file=sys.stderr)
    TIMES.write_text(merge(old, fresh, args.run))
    print(f'wrote {TIMES}', file=sys.stderr)


if __name__ == '__main__':
    main()
