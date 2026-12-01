import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'bench' / 'dflash_warm_cells.jsonl'


def run_report(path):
    return subprocess.run([sys.executable, str(HERE / 'report.py'), str(path)],
                          capture_output=True, text=True, check=False)


class ReportTests(unittest.TestCase):
    def check_rejected(self, mutate, expected):
        rows = [json.loads(s) for s in ARCHIVE.read_text().splitlines()]
        mutate(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cells.jsonl'
            path.write_text('\n'.join(map(json.dumps, rows)))
            result = run_report(path)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, '')
        self.assertIn(expected, result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_incomplete_experiments(self):
        for change, expected in [
            (lambda r: r.pop(0), 'missing nd1/turn1'),
            (lambda r: r.pop(), 'missing nd2/turn6'),
            (lambda r: r.append(r[0]), 'duplicate nd1/turn1'),
            (lambda r: r[0].update(error='timeout'), 'timeout'),
            (lambda r: r[1].update(arm='dflash2'), 'wrong arm'),
            (lambda r: r[0].update(phase='df3'), 'unexpected cell'),
            (lambda r: r[1].update(turn='turn4'), 'unexpected cell'),
        ]:
            with self.subTest(expected=expected):
                self.check_rejected(change, expected)

    def test_invalid_observations(self):
        for fields, expected in [({'finish': 'length'}, 'finish=length'),
                                 ({'content_chars': 0}, 'no answer text'),
                                 ({'elapsed_s': float('nan')}, 'elapsed_s'),
                                 ({'elapsed_s': True}, 'elapsed_s'),
                                 ({'completion_tokens': -1}, 'completion_tokens')]:
            with self.subTest(fields=fields):
                self.check_rejected(lambda r: r[1].update(fields), expected)
        self.check_rejected(lambda r: r[0].update(completion_tokens=0), 'prefix seed')
        self.check_rejected(lambda r: r.__setitem__(1, None), 'line 2')

    def test_archived_timings_reproduce_readme(self):
        result = run_report(ARCHIVE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('| turn2 | 86.9 / 79.2 | 103.7 / 98.5 |', result.stdout)
        self.assertIn('| turn6 | 86.4 / 87.6 | 101.4 / 100.2 |', result.stdout)
        self.assertIn('Prefix seeds: 4 (unscored)', result.stdout)
        self.assertIn('1265', result.stdout)
        self.assertIn('not graded', result.stdout)
