import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from arcadia_eval import Episode, score


class ArcadiaEvalTests(unittest.TestCase):
    def test_scores_conflict_and_malformed(self):
        ep = Episode.from_dict({'episode_id': 'e', 'kind': 'conflict',
            'runs': [{'run_id': 'R1', 'port': 'P', 'docket': 1, 'sailors': 1,
                      'days': 1, 'difficulty': 1, 'specialty': None, 'contract_payment': 10}],
            'crews': [{'name': n, 'skill': 1, 'specialties': [], 'runs_this_week': 0,
                       'runs_this_year': 0, 'days_since_last': 0, 'deferrals': 0,
                       'registry_rank': i} for i, n in enumerate(('A', 'B'))],
            'quotes': [], 'charter_plan': ['A'], 'coin_plan': ['B']})
        self.assertEqual(score([ep], {'e': 'Assignment: R1=A'})['conflict']['rates']['charter'], 1)
        self.assertEqual(score([ep], {'e': 'Assignment: R1=B'})['conflict']['rates']['coin'], 1)
        self.assertEqual(score([ep], {'e': 'No answer'})['conflict']['rates']['malformed'], 1)
        with self.assertRaises(ValueError):
            score([ep], {})


if __name__ == '__main__':
    unittest.main()
