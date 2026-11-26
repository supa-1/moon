#!/usr/bin/env python3
"""Before FAST-LIO starts, wait for fresh LiDAR/IMU with compatible stamps.

Does not change timestamps, relax localization quality, or connect the robot.
"""
import argparse
import json
import math
from pathlib import Path
import time


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


class SensorPair:
    def __init__(self,config):
        self.config=config
        for key in ('timeout_s','max_age_s','future_tolerance_s','max_sensor_skew_s','reception_timeout_s'):
            if not finite(config.get(key)) or config[key]<=0:raise ValueError('Invalid sensor startup setting: '+key)
        if type(config.get('required_lidar_frames')) is not int or config['required_lidar_frames']<1:
            raise ValueError('required_lidar_frames must be positive')
        self.count=0;self.reason='waiting_for_sensor_pair'
        self.lidar_stamp=self.imu_stamp=None
        self.lidar_received=self.imu_received=None
        self.previous_accepted_lidar=None
        self.lidar_age=self.imu_age=self.skew=None

    def imu(self,stamp,received):
        if self.imu_stamp is not None and finite(stamp) and stamp<self.imu_stamp:
            self.count=0
        self.imu_stamp,self.imu_received=stamp,received

    def fresh(self,stamp,received,wall,mono):
        return (finite(stamp) and stamp>0 and finite(received) and
                -self.config['future_tolerance_s']<=wall-stamp<=self.config['max_age_s'] and
                0<=mono-received<=self.config['reception_timeout_s'])

    def lidar(self,stamp,wall,mono):
        self.lidar_stamp,self.lidar_received=stamp,mono
        self.lidar_age=wall-stamp if finite(stamp) else None
        self.imu_age=wall-self.imu_stamp if finite(self.imu_stamp) else None
        self.skew=abs(stamp-self.imu_stamp) if finite(stamp) and finite(self.imu_stamp) else None
        reason=None
        if not self.fresh(stamp,mono,wall,mono):reason='lidar_stale_or_future'
        elif not self.fresh(self.imu_stamp,self.imu_received,wall,mono):reason='imu_missing_stale_or_future'
        elif self.skew>self.config['max_sensor_skew_s']:reason='lidar_imu_stamp_skew'
        elif self.previous_accepted_lidar is not None and stamp<=self.previous_accepted_lidar:reason='lidar_stamp_not_advancing'
        if reason:
            self.count=0;self.reason=reason;self.previous_accepted_lidar=None
            return False
        self.previous_accepted_lidar=stamp
        self.count+=1
        self.reason='ready' if self.count>=self.config['required_lidar_frames'] else 'confirming_fresh_sensor_pair'
        return self.ready(wall,mono)

    def ready(self,wall,mono):
        return (self.count>=self.config['required_lidar_frames'] and
                self.fresh(self.lidar_stamp,self.lidar_received,wall,mono) and
                self.fresh(self.imu_stamp,self.imu_received,wall,mono))

    def diagnostics(self):
        return dict(reason=self.reason,frames=self.count,required_frames=self.config['required_lidar_frames'],
                    lidar_age_s=self.lidar_age,imu_age_s=self.imu_age,sensor_skew_s=self.skew)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    args=parser.parse_args(argv)
    config=json.loads(args.config.read_text(encoding='utf-8'))
    pair=SensorPair(config)
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from livox_ros_driver2.msg import CustomMsg
    from sensor_msgs.msg import Imu
    rclpy.init(args=[])
    node=rclpy.create_node('bpx_wait_fresh_sensor_pair')
    def wall():return node.get_clock().now().nanoseconds*1e-9
    def stamp(msg):return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
    def lidar(msg):pair.lidar(stamp(msg),wall(),time.monotonic())
    def imu(msg):pair.imu(stamp(msg),time.monotonic())
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT,durability=DurabilityPolicy.VOLATILE)
    subscriptions=[node.create_subscription(CustomMsg,config['lidar_topic'],lidar,qos),
                   node.create_subscription(Imu,config['imu_topic'],imu,qos)]
    deadline=time.monotonic()+config['timeout_s'];last_print=0.
    print('Waiting for fresh LiDAR/IMU before starting FAST-LIO.',flush=True)
    try:
        while rclpy.ok() and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.05)
            now=time.monotonic()
            if pair.ready(wall(),now):
                print('Sensor startup ready: '+json.dumps(pair.diagnostics()),flush=True)
                return 0
            if now-last_print>=1.:
                print('Sensor startup: '+json.dumps(pair.diagnostics()),flush=True);last_print=now
        print('Sensor startup timeout: '+json.dumps(pair.diagnostics()),flush=True)
        return 2
    except KeyboardInterrupt:return 130
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':raise SystemExit(main())
