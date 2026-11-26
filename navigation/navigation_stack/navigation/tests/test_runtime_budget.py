import json
from pathlib import Path
import tempfile
import unittest
from navi_intent_ros.runtime_budget import DEFAULTS, read_budget, node_overrides


class RuntimeBudgetTests(unittest.TestCase):
    def read(self, **kw):
        value = dict(DEFAULTS, **kw)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'budget.json'
            path.write_text(json.dumps(value), encoding='utf8')
            return read_budget(path)

    def test_same_input_deadline_everywhere(self):
        planner, intent = node_overrides(self.read())
        self.assertEqual(planner['worker_max_input_age_s'], intent['scan_guard_max_age_s'])
        self.assertEqual(planner['worker_max_result_age_s'], intent['max_plan_age_s'])
        self.assertEqual(planner['lio_quality_max_age_s'], intent['lio_quality_max_age_s'])
        self.assertTrue(planner['lio_quality_required'])

    def test_invalid_budget_rejected_at_startup(self):
        for values in ({'input_max_age_s':float('nan')}, {'max_plan_age_s':4},
                       {'recovery_frames':True}, {'input_max_age_s':-1},
                       {'plan_max_age_s':.1}, {'status_heartbeat_s':1}):
            with self.subTest(values=values), self.assertRaises(ValueError): self.read(**values)

    def test_root_and_installed_default_match(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(read_budget(root/'profiles/runtime_budget.json'),
                         read_budget(root/'navigation/src/navi_intent_ros/config/runtime_budget.json'))

if __name__ == '__main__': unittest.main()
