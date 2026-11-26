import copy
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'arm/jetson'))
from bpx_bridge.client import RobotClient,RobotError
from bpx_bridge.simulator import SimulatedSerial
from read_arm_pose import DEFAULTS,capture,read_once,settings,IdleStateError,failure_hint


class PoseReadoutTests(unittest.TestCase):
    def test_fault_hint_does_not_report_feedback_timeout_that_did_not_happen(self):
        from bpx_bridge.client import Status
        hint=failure_hint(IdleStateError(Status('FAULT',0,'CAN_ERROR',True,0),True))
        self.assertIn('尚未发送编码器查询',hint)
        self.assertNotIn('FEEDBACK_TIMEOUT',hint)

    def test_after_query_failure_does_not_claim_no_query_sent(self):
        from bpx_bridge.client import Status
        hint=failure_hint(IdleStateError(Status('STANDBY',0,'FEEDBACK_TIMEOUT',True,0),False))
        self.assertIn('查询后',hint)
        self.assertNotIn('尚未发送',hint)
    def test_capture_never_arms_moves_stops_or_disarms(self):
        serial=SimulatedSerial()
        options,_,firmware=settings()
        with RobotClient('fake',serial_factory=lambda *a,**k:serial) as client:
            record=capture(client,options,firmware,sleep=lambda t:None)
        self.assertEqual(len(record['samples']),3)
        self.assertFalse(record['ready_for_initialization'])
        self.assertTrue(all(a['encoder_angle_deg'] is None for a in record['samples'][0]['axes']))
        self.assertTrue({f.kind for f in serial.writes}<={'HELLO','STATUS','READ_ENCODERS'})

    def test_fault_rejected_without_encoder_query(self):
        serial=SimulatedSerial();serial.state='FAULT';serial.fault='CAN_ERROR'
        options,_,firmware=settings()
        with RobotClient('fake',serial_factory=lambda *a,**k:serial) as client:
            with self.assertRaisesRegex(RobotError,'CAN_ERROR'):read_once(client,options,firmware)
        self.assertNotIn('READ_ENCODERS',[f.kind for f in serial.writes])

    def test_verified_scale_only_and_negative_signed_value(self):
        from bpx_bridge.client import Status
        options,_,firmware=settings()
        options=copy.deepcopy(options)
        options['feedback_counts_per_motor_degree']=[100.]*4
        options['feedback_scale_verified']=[True,False,False,False]
        records=[]
        for i in range(4):
            records.append(dict(axis=i,bus=firmware['can_buses'][i],can_id=firmware['can_ids'][i],
                                raw_hex=(b'\x92'+(-1234).to_bytes(7,'little',signed=True)).hex(),
                                position_counts=-1234,format='SIGNED56'))
        class Client:
            def status(self):return Status('STANDBY',0,'NONE',True,0)
            def read_encoders(self):return records
        sample=read_once(Client(),options,firmware)
        self.assertAlmostEqual(sample['axes'][0]['encoder_angle_deg'],-12.34)
        self.assertIsNone(sample['axes'][1]['encoder_angle_deg'])


if __name__=='__main__':unittest.main()
