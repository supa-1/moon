#!/usr/bin/env python3
"""No ROS or sensors required: demonstrate the body-relative output contract."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentEngine, Pose

engine = IntentEngine()
for title, goal, yaw in [('front', [1., 0.], 0.), ('left curve', [1., 1.], 0.),
                         ('right curve', [1., -1.], 0.), ('after left turn', [0., 1.], math.pi/2)]:
    engine.ingest(dict(state='track', reason='offline_demo', should_stop=False,
                       global_frame='odom', base_frame='base_link',
                       scan_stamp_s=100., waypoint_xy=goal), 10.)
    output = engine.sample(100.05, 10.05, Pose(0., 0., yaw, 100.))
    print(title)
    print(json.dumps(output, indent=2, allow_nan=False))
