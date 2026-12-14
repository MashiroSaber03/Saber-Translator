import importlib.util
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('test_times', Path(__file__).with_name('ci-test-times.py'))
times = importlib.util.module_from_spec(spec)
spec.loader.exec_module(times)

# As `gh run view --log` printed them: job, step, timestamp, and the escape character as `^[`. The
# API's own logs have no job and step columns and carry the escape character itself.
LOG = '\n'.join([
    'gate / test 4/4 (ubuntu-24.04)\tUNKNOWN STEP\t2026-11-19T16:21:04.4143043Z ^[[32;1m        PASS^[[0m [   1.673s] (   1/4515) '
    '^[[35;1mphotocraft-engine^[[0m ^[[36mcmd::retouch::tests^[[0m^[[36m::^[[0m^[[34;1mslow_one^[[0m',
    'gate / test 4/4 (ubuntu-24.04)\tUNKNOWN STEP\t2026-11-19T16:21:05.0Z \x1b[32;1m        PASS\x1b[0m [   0.272s] (   2/4515) '
    '\x1b[35;1mphotocraft::it\x1b[0m \x1b[36mcontrol\x1b[0m\x1b[36m::\x1b[0m\x1b[34;1mquick\x1b[0m',
    'x\tUNKNOWN STEP\t2026-11-19T16:21:06.0Z         SLOW [> 60.000s] photocraft-engine cmd::still_running',
    'x\tUNKNOWN STEP\t2026-11-19T16:21:07.0Z         FAIL [   2.500s] (   3/4515) photocraft-engine cmd::fails',
    # nextest repeats each failure at the end of the run.
    'x\tUNKNOWN STEP\t2026-11-19T16:21:09.0Z         FAIL [   2.500s] (   3/4515) photocraft-engine cmd::fails',
    'x\tUNKNOWN STEP\t2026-11-19T16:21:08.0Z      Summary [ 527.727s] 4515 tests run: 4515 passed',
])
COMPLETE_LOG = '\n'.join([
    '2026-12-02T07:36:09.9007419Z  Nextest run ID 12be9922-b6cd-4fc4-a1eb-bc276f07e822 with nextest profile: default',
    '2026-12-02T07:36:09.9011769Z      Summary [   0.000s] 0 tests run: 0 passed, 0 skipped',
    'job\tGate\t2026-12-02T07:36:13.6949367Z  Nextest run ID fe9f8acd-81e0-4590-8c31-16f067e81151 with nextest profile: ci',
    'job\tGate\t2026-12-02T07:36:13.6950100Z \x1b[32;1mPASS\x1b[0m [   1.673s] (   1/1) photocraft-engine cmd::slow_one',
    'job\tGate\t2026-12-02T07:36:15.6949367Z      Summary [   1.700s] 1 test run: 1 passed, 0 skipped',
    '2026-12-02T07:46:03.8338226Z  Nextest run ID d5af8021-c9a0-429e-8414-9866d7d2d42d with nextest profile: ci',
    '2026-12-02T07:46:03.8342560Z      Summary [   0.000s] 0 tests run: 0 passed, 0 skipped',
])
EMPTY_LOG = '\n'.join(
    line.replace('1 test run: 1 passed', '0 tests run: 0 passed')
    for line in COMPLETE_LOG.splitlines() if 'PASS' not in line
)


class Body:
    def __init__(self, data):
        self.data = data if isinstance(data, bytes) else data.encode()

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class StubApi:
    """`urlopen` as the REST API answers it: the run, its jobs by page, and one log per request."""

    def __init__(self, run, jobs, logs):
        self.run, self.logs, self.requests = run, logs, []
        self.jobs = [
            {'id': job['databaseId'], 'name': job['name'], 'status': 'completed', 'conclusion': job['conclusion'],
             'started_at': '2026-12-02T07:00:00Z', 'completed_at': '2026-12-02T07:50:00Z', 'steps': []}
            for job in jobs
        ]

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        assert timeout, 'every request needs a timeout'
        url = urllib.parse.urlsplit(request.full_url)
        assert url.scheme == 'https' and url.netloc == 'api.github.com', request.full_url
        parts = url.path.split('/')
        if url.path == '/repos/storytold/photocraft/actions/runs/123':
            return Body(json.dumps({'id': 123, **self.run, 'conclusion': 'success'}))
        if url.path == '/repos/storytold/photocraft/actions/runs/123/jobs':
            query = urllib.parse.parse_qs(url.query)
            size, page = int(query['per_page'][0]), int(query['page'][0])
            return Body(json.dumps({'total_count': len(self.jobs), 'jobs': self.jobs[(page - 1) * size:page * size]}))
        if parts[:6] == ['', 'repos', 'storytold', 'photocraft', 'actions', 'jobs'] and parts[7] == 'logs':
            assert parts[6] in {str(job['id']) for job in self.jobs}, request.full_url
            return Body(next(self.logs))
        raise AssertionError(f'unexpected request {request.full_url}')


class TestTimes(unittest.TestCase):
    def test_reads_each_finished_test_once(self):
        self.assertEqual(times.parse_log(LOG), {
            ('photocraft-engine', 'cmd::retouch::tests::slow_one'): 1.673,
            ('photocraft::it', 'control::quick'): 0.272,
            ('photocraft-engine', 'cmd::fails'): 2.5,
        })

    def test_rows_total_each_binary_and_list_the_slow_tests(self):
        self.assertEqual(times.rows('linux', times.parse_log(LOG)), [
            'bin\tlinux\tphotocraft-engine\t2\t4.17',
            'bin\tlinux\tphotocraft::it\t1\t0.27',
            'test\tlinux\tphotocraft-engine\t2.50\tcmd::fails',
            'test\tlinux\tphotocraft-engine\t1.67\tcmd::retouch::tests::slow_one',
        ])

    def test_a_refresh_keeps_the_rows_of_the_os_it_did_not_read(self):
        old = '# old header\nbin\twindows\tw\t1\t9.00\nbin\tlinux\tstale\t1\t1.00\n'
        new = times.merge(old, {'linux': ['bin\tlinux\tfresh\t1\t2.00']}, 123)
        body = [line for line in new.splitlines() if not line.startswith('#')]
        self.assertEqual(body, ['bin\tlinux\tfresh\t1\t2.00', 'bin\twindows\tw\t1\t9.00'])
        self.assertIn('run 123', new)

    def test_only_runs_that_test_every_package_refresh_the_times(self):
        self.assertIsNone(times.refusal({'event': 'push', 'headBranch': 'main', 'status': 'completed'}))
        self.assertIsNone(times.refusal({'event': 'schedule', 'headBranch': 'main', 'status': 'completed'}))
        self.assertIn('pull_request', times.refusal({'event': 'pull_request', 'headBranch': 'ci-x'}))
        self.assertIsNotNone(times.refusal({'event': 'push', 'headBranch': 'ci-x'}))

    def test_names_the_binaries_a_refresh_drops(self):
        old = 'bin\twindows\tgpu::it\t1\t9.00\nbin\twindows\tui\t1\t9.00\nbin\tlinux\tgpu::it\t1\t1.00\n'
        self.assertEqual(times.vanished(old, {'windows': ['bin\twindows\tui\t1\t2.00']}), {'windows': ['gpu::it']})
        self.assertEqual(times.vanished(old, {'linux': ['bin\tlinux\tgpu::it\t1\t2.00']}), {})


    def test_non_numeric_run_is_rejected_before_fetching(self):
        with patch.object(times.sys, 'argv', ['ci-test-times.py', 'not-a-run']):
            with patch.object(times.urllib.request, 'urlopen') as gh:
                with self.assertRaises(SystemExit) as failure:
                    times.main()
                self.assertEqual(failure.exception.code, 2)
                gh.assert_not_called()

    def test_incomplete_repository_name_is_rejected_before_fetching(self):
        with patch.object(times.sys, 'argv', ['ci-test-times.py', '123', '--repo', 'owner']):
            with patch.object(times.urllib.request, 'urlopen') as gh:
                with self.assertRaises(SystemExit) as failure:
                    times.main()
                self.assertEqual(failure.exception.code, 2)
                gh.assert_not_called()

    def refresh(self, jobs, table, *, error=None, log=LOG, force=False, status='completed', requests=None):
        job_logs = iter([log] * len(jobs) if isinstance(log, str) else log)
        args = ['ci-test-times.py', '123'] + (['--force'] if force else [])
        api = StubApi({'event': 'push', 'head_branch': 'main', 'status': status}, jobs, job_logs)
        with TemporaryDirectory() as folder:
            path = Path(folder, 'ci-test-times.tsv')
            path.write_text(table)
            before = path.read_bytes()
            with patch.object(times, 'TIMES', path), patch.object(times.sys, 'argv', args):
                with patch.dict(os.environ, {'GH_TOKEN': 'test-token'}), patch.object(times.urllib.request, 'urlopen', api):
                    if error:
                        with self.assertRaisesRegex(SystemExit, error):
                            times.main()
                        self.assertEqual(path.read_bytes(), before)
                    else:
                        times.main()
                    if requests is not None:
                        requests.extend(api.requests)
                    return path.read_text(), len(api.requests)

    def test_each_linux_runner_kind_refreshes_its_own_rows_and_shard_1_counts(self):
        saved = '# linux-cluster rows: run 7\nbin\tlinux-cluster\told\t1\t3.00\nbin\twindows\told\t1\t9.00\n'
        gpu_log = COMPLETE_LOG.replace('cmd::slow_one', 'gpu_tests::slow_one')
        for runner, rows in (('ubuntu-24.04', 'linux'), ('artcraft-k8s-main', 'linux-cluster')):
            with self.subTest(runner=runner):
                jobs = [
                    {'name': f'gate / test 1/2 ({runner})', 'conclusion': 'success', 'databaseId': 8},
                    {'name': f'gate / test 2/2 ({runner})', 'conclusion': 'success', 'databaseId': 9},
                ]
                result, calls = self.refresh(jobs, saved, log=[gpu_log, COMPLETE_LOG])
                self.assertEqual(calls, 4)
                self.assertIn(f'bin\t{rows}\tphotocraft-engine\t2\t3.35\n', result)
                self.assertIn(f'# {rows} rows: run 123\n', result)
                self.assertIn('bin\twindows\told\t1\t9.00\n', result)
                self.assertIn('# windows rows: run unknown\n', result)
                cluster_kept = rows == 'linux'
                self.assertEqual('bin\tlinux-cluster\told\t1\t3.00\n' in result, cluster_kept)
                self.assertEqual('# linux-cluster rows: run 7\n' in result, cluster_kept)
                # A skipped shard 1 would leave its tests out of the rows.
                self.refresh([dict(jobs[0], conclusion='skipped'), jobs[1]], saved, error='ended skipped', log=COMPLETE_LOG)

    def test_the_gpu_shard_runs_test_and_panic_hunt_twice(self):
        lines = COMPLETE_LOG.splitlines()
        gpu_round = lines[:2] + ['2026-12-02T07:36:13.0Z shard 1: the gpu group of 6 test binaries'] + lines[2:]
        second_round = [line.replace('slow_one', 'other_one') for line in lines[2:]]
        self.assertEqual(len(times.complete_timings('\n'.join(gpu_round + second_round))), 2)
        # A log cut off after the gpu round would drop the shard's other tests from the rows.
        with self.assertRaisesRegex(ValueError, 'unexpected Nextest invocation sequence'):
            times.complete_timings('\n'.join(gpu_round))
        with self.assertRaisesRegex(ValueError, 'unexpected Nextest invocation sequence'):
            times.complete_timings('\n'.join(gpu_round + second_round + lines[5:]))
        # A GPU shard from before the second round ran the group once.
        self.assertEqual(len(times.complete_timings(COMPLETE_LOG)), 1)

    def test_matrix_failure_or_missing_shard_keeps_the_entire_table_even_with_force(self):
        saved = 'bin\tlinux\told\t1\t1.50\nbin\twindows\told\t1\t9.00\n'
        linux = {'name': 'gate / test 1/1 (ubuntu-24.04)', 'conclusion': 'success', 'databaseId': 9}
        first = {'name': 'windows / test 1/2 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}
        last = {'name': 'windows / test 2/2 (windows-latest)', 'conclusion': 'cancelled', 'databaseId': 11}
        scenarios = [
            ([first], 'windows is missing timing shards 2 of 2'),
            ([first, last], 'ended cancelled'),
            ([first, first, last], 'inconsistent windows matrix'),
            ([first, dict(last, name='windows / test 2/3 (windows-latest)')], 'inconsistent windows matrix'),
        ]
        for windows, error in scenarios:
            with self.subTest(error=error):
                _, calls = self.refresh([linux, *windows], saved, error=error, force=True)
                self.assertEqual(calls, 2)

    def test_accepted_shard_without_timed_results_keeps_the_table(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}]
        self.refresh(jobs, 'bin\twindows\told\t1\t9.00\n', error='no timed test results', log='no test results')

    def test_complete_empty_shard_allows_other_shards_to_refresh(self):
        jobs = [
            {'name': f'windows / test {number}/2 (windows-latest)', 'conclusion': 'success', 'databaseId': number}
            for number in (1, 2)
        ]
        saved = 'bin\twindows\told\t1\t9.00\n'
        result, calls = self.refresh(jobs, saved, log=[EMPTY_LOG, COMPLETE_LOG])
        self.assertEqual(calls, 4)
        self.assertIn('bin\twindows\tphotocraft-engine\t1\t1.67\n', result)
        self.assertNotIn(saved, result)

    def test_every_shard_empty_on_one_platform_keeps_the_entire_table(self):
        jobs = [
            {'name': 'gate / test 1/1 (artcraft-k8s-main)', 'conclusion': 'success', 'databaseId': 9},
            {'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10},
        ]
        saved = 'bin\tlinux\tstale\t1\t4.00\nbin\twindows\told\t1\t9.00\n'
        _, calls = self.refresh(
            jobs, saved, error='no timed test results across windows shards', log=[COMPLETE_LOG, EMPTY_LOG],
        )
        self.assertEqual(calls, 4)

    def test_incomplete_run_needs_force_even_when_all_shards_have_passed(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}]
        saved = 'bin\twindows\told\t1\t9.00\n'
        _, calls = self.refresh(
            jobs, saved, error='is in_progress, not completed', log=COMPLETE_LOG, status='in_progress',
        )
        self.assertEqual(calls, 2)
        with patch.object(times.sys, 'stderr', io.StringIO()) as stderr:
            result, calls = self.refresh(jobs, saved, log=COMPLETE_LOG, force=True, status='in_progress')
            self.assertIn('run 123 is in_progress, not completed. Proceeding with --force.', stderr.getvalue())
        self.assertEqual(calls, 3)
        self.assertIn('bin\twindows\tphotocraft-engine\t1\t1.67\n', result)
        _, calls = self.refresh(
            jobs, saved, error='invocation has no summary', log=COMPLETE_LOG.rsplit('\n', 1)[0],
            force=True, status='in_progress',
        )
        self.assertEqual(calls, 3)

    def test_partially_retrieved_successful_shard_keeps_the_table(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}]
        saved = 'bin\twindows\told\t1\t9.00\n'
        cases = (
            (COMPLETE_LOG.replace('1 test run: 1 passed', '2 tests run: 2 passed'), 'with 1 timed results'),
            (COMPLETE_LOG.rsplit('\n', 1)[0], 'invocation has no summary'),
            (COMPLETE_LOG.split('\n', 1)[1], 'summary has no run header'),
        )
        for log, error in cases:
            with self.subTest(error=error):
                self.refresh(jobs, saved, error=error, log=log)

    def test_missing_whole_ordinary_invocation_keeps_the_table(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}]
        saved = 'bin\twindows\told\t1\t9.00\n'
        extract_start, extract_end, _, panic_result, panic_summary, panic_start, _ = COMPLETE_LOG.splitlines()
        panic_result = panic_result.replace('photocraft-engine cmd::slow_one', 'photocraft-engine::panic_hunt smoke')
        log = '\n'.join((extract_start, extract_end, panic_start, panic_result, panic_summary))
        self.refresh(jobs, saved, error='missing or unexpected Nextest invocation sequence', log=log, force=True)

    def test_duplicate_timing_identity_in_the_same_platform_keeps_the_table(self):
        jobs = [
            {'name': f'windows / test {number}/2 (windows-latest)', 'conclusion': 'success', 'databaseId': number}
            for number in (1, 2)
        ]
        saved = 'bin\twindows\told\t1\t9.00\n'
        _, calls = self.refresh(
            jobs, saved, error='photocraft-engine cmd::slow_one already reported by another windows shard',
            log=COMPLETE_LOG, force=True,
        )
        self.assertEqual(calls, 4)

    def test_the_same_timing_identity_on_different_platforms_is_valid(self):
        jobs = [
            {'name': 'gate / test 1/1 (artcraft-k8s-main)', 'conclusion': 'success', 'databaseId': 9},
            {'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10},
        ]
        result, calls = self.refresh(jobs, '', log=COMPLETE_LOG)
        self.assertEqual(calls, 4)
        self.assertIn('bin\tlinux-cluster\tphotocraft-engine\t1\t1.67\n', result)
        self.assertIn('bin\twindows\tphotocraft-engine\t1\t1.67\n', result)

    def test_requests_name_only_validated_pieces_and_keep_the_token_off_redirects(self):
        jobs = [{'name': 'gate / test 1/1 (ubuntu-24.04)', 'conclusion': 'success', 'databaseId': 9}]
        requests = []
        self.refresh(jobs, '', log=COMPLETE_LOG, requests=requests)
        self.assertEqual([request.full_url for request in requests], [
            'https://api.github.com/repos/storytold/photocraft/actions/runs/123',
            'https://api.github.com/repos/storytold/photocraft/actions/runs/123/jobs?per_page=100&page=1',
            'https://api.github.com/repos/storytold/photocraft/actions/jobs/9/logs',
        ])
        for request in requests:
            # An ordinary header would follow the log's redirect to another host.
            self.assertNotIn('Authorization', request.headers)
            self.assertEqual(request.unredirected_hdrs['Authorization'], 'Bearer test-token')

    def test_every_page_of_jobs_is_read(self):
        filler = [{'name': f'other job {n}', 'conclusion': 'success', 'databaseId': 1000 + n} for n in range(205)]
        shard = {'name': 'gate / test 1/1 (ubuntu-24.04)', 'conclusion': 'success', 'databaseId': 9}
        requests = []
        result, _ = self.refresh([*filler, shard], '', log=COMPLETE_LOG, requests=requests)
        self.assertIn('bin\tlinux\tphotocraft-engine\t1\t1.67\n', result)
        self.assertEqual([request.full_url.rsplit('page=', 1)[1] for request in requests[1:-1]], ['1', '2', '3'])

    def test_a_job_without_a_conclusion_is_named(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': None, 'databaseId': 10}]
        _, calls = self.refresh(jobs, 'bin\twindows\told\t1\t9.00\n', error='ended without a conclusion', force=True)
        self.assertEqual(calls, 2)

    def test_crlf_logs_read_as_lf_logs_do(self):
        jobs = [{'name': 'windows / test 1/1 (windows-latest)', 'conclusion': 'success', 'databaseId': 10}]
        crlf, _ = self.refresh(jobs, '', log=COMPLETE_LOG.replace('\n', '\r\n'))
        lf, _ = self.refresh(jobs, '', log=COMPLETE_LOG)
        self.assertEqual(crlf, lf)

    def test_an_api_error_stops_the_refresh_with_its_status(self):
        error = urllib.error.HTTPError('https://api.github.com/x', 404, 'Not Found', {}, io.BytesIO())
        with patch.object(times.sys, 'argv', ['ci-test-times.py', '123']), patch.dict(os.environ, {'GH_TOKEN': 'test-token'}):
            with patch.object(times.urllib.request, 'urlopen', side_effect=error):
                with self.assertRaisesRegex(SystemExit, r'/actions/runs/123: HTTP 404 Not Found'):
                    times.main()

    def test_token_comes_from_the_environment_before_gh(self):
        with patch.dict(os.environ, {'GH_TOKEN': '', 'GITHUB_TOKEN': ' from-env '}):
            with patch.object(times.subprocess, 'run') as gh:
                self.assertEqual(times.github_token(), 'from-env')
                gh.assert_not_called()

    def test_token_falls_back_to_a_fixed_gh_call_or_fails_clearly(self):
        with patch.dict(os.environ, {'GH_TOKEN': '', 'GITHUB_TOKEN': ''}):
            done = times.subprocess.CompletedProcess([], 0, stdout='from-gh\n')
            with patch.object(times.subprocess, 'run', return_value=done) as gh:
                self.assertEqual(times.github_token(), 'from-gh')
                self.assertEqual(gh.call_args.args, (['gh', 'auth', 'token'],))
            with patch.object(times.subprocess, 'run', side_effect=FileNotFoundError):
                with self.assertRaisesRegex(SystemExit, 'no GitHub token'):
                    times.github_token()


if __name__ == '__main__':
    unittest.main()
