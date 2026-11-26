"""Camera and target approach, borrowed by the navigation SDK owner.

No SDK connection, arm access or navigation velocity sender is created here.
"""
import time
import json
from .config import load,master
from .runtime import Worker
from .approach_flow import ApproachMachine
from .debug_runtime import Telemetry
from .approach_config import validate


class CubeNavigation:
    def __init__(self,path,controller,stopping,worker_factory=Worker):
        self.config=load(path)
        c=self.config
        if c['dog_approach']['search_timeout_s'] is not None:
            raise ValueError('Navigation scan must not have a timed forward search')
        validate(c['dog_approach'],c['motion_overrides'],c['debug'],for_motion=True)
        self.controller,self.stopping=controller,stopping
        self.config_path=path;self.worker_factory=worker_factory
        self.pickup_wait_s=master(path).SIMULATED_PICKUP['lying_wait_s']
        self.machine=ApproachMachine(c,time.monotonic())
        self.monitor=Telemetry(controller.robot,c)
        self.ready=False;self.last_vision=time.monotonic()
        self.measurement=None;self.frozen=False;self.scanning=False
        self.worker=worker_factory(c,path,'preview',False)

    def events(self):
        candidate=None
        while self.worker.events:
            event,received=self.worker.events.popleft()
            kind=event.get('event')
            if kind in ('ready','target','no_target','measurement','held'):
                self.last_vision=received
            if kind=='ready':self.ready=True
            if kind=='error':raise RuntimeError('OAK/YOLO: '+str(event.get('error')))
            if kind=='target':
                proposed=event.get('observation')
                if self.machine.valid_candidate(proposed,time.monotonic()):candidate=proposed
            if kind=='measurement':self.measurement=event.get('observation')
            if kind=='held' and event.get('observation',{}).get('frozen') is True:
                if self.machine.phase=='FREEZE_VISION' and received>=self.machine.since:self.frozen=True
        if self.worker.process.poll() is not None:raise RuntimeError('视觉进程已退出')
        return candidate

    def health(self):
        if self.stopping():raise InterruptedError('用户停止')
        now=time.monotonic()
        if self.ready and now-self.last_vision>self.config['vision_stall_timeout_s']:
            raise RuntimeError('视觉心跳超时，停止导航')

    def heartbeat(self):
        m=self.machine
        self.worker.heartbeat(True,phase=m.phase,reference=m.reference,
                              motion_progress=m.progress(time.monotonic(),{}))

    def warmup(self,maintenance=lambda:None):
        deadline=time.monotonic()+self.config['startup_timeout_s']
        while not self.ready:
            maintenance()
            self.health();self.events();self.heartbeat()
            if time.monotonic()>=deadline:raise RuntimeError('相机出图预热超时，不起立')
            time.sleep(self.config['tick_s'])

    def scan(self,active):
        self.health()
        if active and not self.scanning:
            self.scanning=True
            self.machine.change('WALK',time.monotonic(),'navigation scanning; no search time limit')
        candidate=self.events()
        if candidate is not None:
            # Before SDK getters, logging or another navigation command.
            if self.controller.robot.setVelocity(0.,0.,0.) is False:
                raise RuntimeError('SDK拒绝识别停车')
            self.machine.latch_candidate(candidate,time.monotonic(),{})
            return True
        self.monitor.poll(time.monotonic())  # Establish SDK timestamp progress before handoff.
        self.heartbeat()
        return False

    def approach(self,maintenance=lambda:None):
        """Return resume_navigation for unconfirmed candidates; confirmed tasks end."""
        robot=self.controller.robot;m=self.machine;c=self.config
        while m.phase not in ('DONE','FAULT'):
            maintenance()  # Publish navigation hold status while vision owns motion.
            self.health();self.events()
            now=time.monotonic()
            if m.phase=='APPROACH' and not m.forward_allowed(now):
                if robot.setVelocity(0.,0.,0.) is False:raise RuntimeError('SDK拒绝靠近停车')
            telemetry=self.monitor.poll(now)
            now=time.monotonic()
            actions=m.tick(now,telemetry,preview_ready=True,vision_alive=True,
                           candidate=None,measurement=self.measurement,vision_frozen=self.frozen)
            if m.phase=='FINAL_STOP' and m.final_cause=='confirmation_failed':
                if robot.setVelocity(0.,0.,0.) is False:
                    raise RuntimeError('SDK拒绝确认失败停车')
                from .depth_diagnostics import save_report
                try:save_report(c,m,telemetry,now)
                except OSError as exc:print('测距诊断保存失败: '+str(exc),flush=True)
                # PRECISION has not closed the camera or released walk control.
                self.machine=ApproachMachine(c,now)
                self.machine.change('WALK',now,'candidate confirmation failed; resume navigation and RGB scanning')
                self.measurement=None;self.frozen=False;self.last_phase='WALK'
                self.heartbeat()
                print('候选魔方未确认/测距失败：取消本次靠近，不趴下，恢复导航并继续识别。',flush=True)
                return 'resume_navigation'
            for action in actions:
                if self.stopping():raise InterruptedError('用户停止')
                if action=='zero':result=robot.setVelocity(0.,0.,0.)
                elif action=='approach_forward':
                    result=robot.setVelocity(c['dog_approach']['advance_speed_mps'],0.,0.) if m.forward_allowed(time.monotonic()) else robot.setVelocity(0.,0.,0.)
                elif action=='release':
                    result=robot.setVelocityControlFlag(False);self.controller.velocity_enabled=False
                elif action=='sit':result=robot.setSitDown()
                elif action=='cancel_worker':self.worker.stop();result=True
                elif action=='close_preview':result=True  # Final heartbeat first; close in owner cleanup.
                else:raise RuntimeError('导航接管禁止动作: '+action)
                if result is False:raise RuntimeError('SDK拒绝动作: '+action)
            self.worker.heartbeat(True,phase=m.phase,reference=m.reference,
                                  motion_progress=m.progress(now,telemetry))
            if getattr(self,'last_phase',None)!=m.phase:
                print(json.dumps(dict(phase=m.phase,reason=m.reason),ensure_ascii=False),flush=True)
                self.last_phase=m.phase
            time.sleep(c['tick_s'])
        from .depth_diagnostics import save_report
        try:save_report(c,m,telemetry,time.monotonic())
        except OSError as exc:print('测距诊断保存失败: '+str(exc),flush=True)
        if m.phase=='FAULT':raise RuntimeError(m.reason)
        if m.outcome in ('odometry_distance_reached','target_already_close'):
            print('已确认趴下；模拟夹取等待%s秒，然后重新起立并继续导航。'%self.pickup_wait_s,flush=True)
            return 'resume_after_pickup'
        print('魔方任务结束；已确认趴下；原因='+str(m.outcome),flush=True)
        return 0

    def prepare_resume_after_pickup(self,maintenance=lambda:None):
        """Keep lying for the configured dwell; reopen vision without restarting navigation."""
        deadline=time.monotonic()+self.pickup_wait_s
        self.worker.close()
        self.ready=False;self.last_vision=time.monotonic()
        self.measurement=None;self.frozen=False;self.scanning=False;self.last_phase=None
        self.machine=ApproachMachine(self.config,time.monotonic())
        self.worker=self.worker_factory(self.config,self.config_path,'preview',False)
        def lying_progress():
            maintenance()
            self.health()
            telemetry=self.monitor.poll(time.monotonic())
            if telemetry.get('fresh') is not True or telemetry.get('state')!=0:
                raise RuntimeError('模拟夹取等待时未保持新鲜趴下反馈')
        # Camera/model recovery overlaps the five-second dwell. Never stand before either completes.
        self.warmup(lying_progress)
        while time.monotonic()<deadline:
            lying_progress();self.events();self.heartbeat()
            time.sleep(self.config['tick_s'])
        self.health()

    def close(self):
        self.worker.close()
