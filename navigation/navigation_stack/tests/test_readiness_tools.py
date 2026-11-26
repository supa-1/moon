import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'navigation/tools'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

Readiness = load('wait_localization').Readiness
Observation = load('health_watch').Observation
navigation_args = load('stack_runner').navigation_args

def frame(n, **kw):
    value = dict(schema='fastlio-quality-v1', localization_session_id='epoch-a', session_started_s=90.,
        stamp_s=100.+n*.1, source_stamp_s=100.+n*.1-.03, sequence=n,
        valid=True, corrected=True, global_frame='camera_init', body_frame='body')
    value.update(kw)
    return value

class ReadinessTests(unittest.TestCase):
    def test_three_distinct_corrected_frames_required(self):
        gate = Readiness()
        for n, expected in enumerate((False, False, True)):
            self.assertEqual(gate.ingest(frame(n), 100.+n*.1, n*.1), expected)

    def test_restart_needs_three_new_frames(self):
        gate = Readiness()
        for n in range(3): gate.ingest(frame(n), 100.+n*.1, n*.1)
        self.assertFalse(gate.ingest(frame(3, localization_session_id='epoch-b'), 100.3, .3))
        self.assertEqual(gate.count, 1)

    def test_bad_reports_do_not_warm_up(self):
        for kw in ({'valid':False}, {'corrected':False}, {'restart_required':True},
                   {'localization_session_id':None}, {'source_stamp_s':98.}, {'stamp_s':101.},
                   {'session_started_s':100.1}, {'global_frame':'other'}):
            gate = Readiness()
            self.assertFalse(gate.ingest(frame(0, **kw), 100., 1.))
            self.assertEqual(gate.count, 0)

    def test_duplicates_and_silence_reset_streak(self):
        gate = Readiness()
        gate.ingest(frame(0), 100., 1.)
        self.assertFalse(gate.ingest(frame(0), 100., 1.01))
        self.assertEqual(gate.count, 0)
        gate.ingest(frame(1), 100.1, 2.)
        self.assertEqual(gate.count, 1)

    def test_multiple_publishers_rejected(self):
        gate = Readiness()
        self.assertFalse(gate.ingest(frame(0), 100., 1., 2))
        self.assertEqual(gate.reason, 'need_exactly_one_localization_publisher')

    def test_session_start_cannot_change_without_new_id(self):
        gate = Readiness()
        gate.ingest(frame(0), 100., 1.)
        self.assertFalse(gate.ingest(frame(1, session_started_s=91.), 100.1, 1.1))
        self.assertEqual(gate.reason, 'localization_session_metadata_changed')
        self.assertEqual(gate.count, 0)

    def test_source_and_reception_have_independent_budgets(self):
        gate = Readiness(max_age=2., reception_timeout=.2)
        gate.ingest(frame(0), 100., 1.)
        gate.ingest(frame(1), 100.1, 1.3)
        self.assertEqual(gate.count, 1)
        gate = Readiness(max_age=.2, reception_timeout=2.)
        gate.ingest(frame(0), 100., 1.)
        gate.ingest(frame(1), 100.1, 1.3)
        self.assertEqual(gate.count, 2)

    def test_launcher_locks_precede_environment_and_process_start(self):
        for relative, marker in (('start_stack.sh', 'NAVI_STACK_ROOT='),
                                 ('navigation/start_lidar.sh', 'NAVI_LIDAR_ROOT='),
                                 ('navigation/start_fastlio.sh', 'NAVI_FASTLIO_ROOT=')):
            text = (ROOT/relative).read_text(encoding='utf8')
            self.assertLess(text.index('flock -n 9'), text.index(marker))
            self.assertIn('exec 9>', text)

    def test_report_keeps_blockers_and_percentiles(self):
        obs = Observation()
        for i in range(10):
            obs.add('intent', dict(reason='plan_data_stale', plan_age_s=i*.1), i*.1)
        obs.add('health', dict(reason='localization_restart', blocking_reasons=['epoch_mismatch']), 1.)
        report = obs.report(2.)
        self.assertEqual(report['streams']['intent']['reasons']['plan_data_stale'], 10)
        self.assertAlmostEqual(report['streams']['intent']['metrics']['plan_age_s']['max'], .9)
        self.assertEqual(report['streams']['health']['last']['blocking_reasons'], ['epoch_mismatch'])
        self.assertIn('/fast_lio/localization_status', report['missing_topics'])

    def test_stack_only_accepts_ros_arguments_and_known_modes(self):
        self.assertEqual(navigation_args(['mode:=course', 'debug:=false']), ['mode:=course', 'debug:=false'])
        for args in (['mode:=other'], ['--execute'], ['mode:=explore\nother']):
            with self.assertRaises(ValueError): navigation_args(args)

if __name__ == '__main__': unittest.main()
