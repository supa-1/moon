import contextlib
import io
import unittest
from mission.messages import Progress


class ProgressTests(unittest.TestCase):
    def test_wait_is_rate_limited_and_explains_both_dependencies(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            progress=Progress(2.)
            for now in (0.,.02,.2,1.,2.):
                progress.update('WAIT_READY','loading',now,{'fresh':False},False)
        self.assertEqual(output.getvalue().count('[等待]'),2)
        self.assertIn('相机/模型就绪=False',output.getvalue())
        self.assertIn('状态反馈新鲜=False',output.getvalue())

    def test_failed_stage_is_not_reported_as_passed(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            progress=Progress()
            progress.update('STAND','request',0.)
            progress.update('FAULT','timeout',3.)
        self.assertIn('[失败]',output.getvalue())
        self.assertNotIn('[通过]',output.getvalue())
