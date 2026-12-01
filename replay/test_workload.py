import unittest
from pathlib import Path

from workload import load_workload


class WorkloadTests(unittest.TestCase):
    def test_smoke_has_objective_answer_from_its_source(self):
        seed, scored = load_workload('smoke')
        self.assertTrue(seed['seed'])
        self.assertEqual(seed['max_tokens'], 1)
        self.assertIn('config["' + scored['expected'] + '"]', seed['text'])
        self.assertFalse(scored['seed'])
        self.assertNotIn(scored['expected'], scored['text'])

    def test_deep_reuses_frozen_inputs_and_has_no_invented_grades(self):
        rows = load_workload('deep')
        bench = Path(__file__).resolve().parents[1] / 'bench'
        self.assertEqual([r['turn'] for r in rows], ['turn1', 'turn2', 'turn6'])
        self.assertIn((bench / 'replay_base_ctx.txt').read_text(encoding='utf-8'), rows[0]['text'])
        for r in rows[1:]:
            self.assertEqual(r['text'], (bench / f"replay_{r['turn'].replace('turn','turn_')}.txt").read_text(encoding='utf-8'))
            self.assertIsNone(r['expected'])
        with self.assertRaises(ValueError):
            load_workload('unknown')
