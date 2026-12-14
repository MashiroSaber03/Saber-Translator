import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch
from io import StringIO

import engine_cut, move_tests, rust_source

class Boundaries(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()/'repo'
        self.root.mkdir()
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)
        root = patch.object(rust_source, 'REPO_ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)

    def git(self, *args):
        return subprocess.check_output(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.com', *args], text=True).strip()

    def test_reads_checkout_module_and_can_move_file(self):
        self.git('init', '-q')
        Path('lib.rs').write_text('mod child;\n', encoding='utf-8')
        Path('child.rs').write_text('#[test]\nfn normal() {}\n', encoding='utf-8')
        self.git('add','lib.rs','child.rs')
        self.git('commit','-qm','Initial fixture')
        self.assertIn('child.rs', rust_source.test_regions('lib.rs'))
        engine_cut.move_unit('child.rs','sub/child.rs')
        self.assertTrue(Path('sub/child.rs').is_file())
        self.assertFalse(Path('child.rs').exists())

    def test_reads_from_git_revision_and_reports_absent_file(self):
        self.git('init','-q')
        Path('sample.rs').write_text('pub fn one() {}\n', encoding='utf-8')
        self.git('add','sample.rs')
        self.git('commit','-qm','Baseline')
        Path('sample.rs').write_text('pub fn one() { let x = 1; }\n', encoding='utf-8')
        self.git('commit','-qam','Revise')
        self.assertEqual('pub fn one() {}\n', rust_source.git_show('HEAD~1','sample.rs'))
        self.assertIsNone(rust_source.git_show('HEAD','absent.rs'))
        self.assertEqual([('sample.rs','fn one')],rust_source.edited_definitions('HEAD~1','HEAD',[('sample.rs','fn one')],[]))

    def test_list_reads_checkout_file_or_explicit_stdin(self):
        Path('list.tsv').write_text('example\tentry\n', encoding='utf-8')
        self.assertEqual('example\tentry\n', move_tests.read_list('list.tsv'))
        with patch.object(sys,'stdin',StringIO('second\n')):
            self.assertEqual('second\n',move_tests.read_list('-'))

    def test_rejects_an_unrelated_workspace_file(self):
        other = self.root.parent/'unrelated.tsv'
        other.write_text('fixture only\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'inside the PhotoCraft checkout'):
            move_tests.read_list(other)

if __name__ == '__main__':
    unittest.main()
