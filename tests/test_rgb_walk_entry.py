import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from mission.config import master
import run_dog_detect as entry


class RgbWalkEntryTests(unittest.TestCase):
    def test_mono_or_disabled_approach_cannot_silently_start_rgb_test(self):
        for change in ({'camera_source':'oak_mono_left'},{'enabled':False}):
            settings=master();settings.DOG_APPROACH.update(change)
            with patch.object(entry,'master',return_value=settings),patch.object(entry,'integrated_main') as run:
                with self.assertRaisesRegex(RuntimeError,'RGB'):entry.main(['run','--execute'])
                run.assert_not_called()

    def test_rgb_run_uses_dog_profile_and_prints_the_agreed_flow(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),patch.object(entry,'integrated_main',return_value=0) as run:
            self.assertEqual(entry.main(['run','--execute']),0)
        args=run.call_args[0][0]
        self.assertEqual(args[0],'run');self.assertIn('--execute',args)
        self.assertEqual(Path(args[args.index('--config')+1]).name,'robot_config_dog.py')
        for value in ('science_targets_rgb.pt','10.0','25','0.3','1920/1920','1080p'):
            self.assertIn(value,output.getvalue())

    def test_parameter_profile_has_no_id_or_eighteen_sample_gate(self):
        settings=master();approach,model=entry.check_profile(settings)
        self.assertTrue(model.endswith('science_targets_rgb.pt'))
        self.assertEqual(approach['search_timeout_s'],10.)
        self.assertEqual(approach['target_class_ids'],[0,1,2])
        self.assertEqual(approach['depth_batch_size'],25)
        self.assertEqual(approach['depth_batch_min_valid'],1)
        self.assertEqual(approach['stop_distance_m'],.3)


if __name__=='__main__':unittest.main()
