"""Console progress only; no control decisions or hardware calls."""
from datetime import datetime

STEPS = {
 'WAIT_READY':'启动准备：等待相机、模型和机械狗反馈',
 'STAND':'请求机械狗起身', 'WALK_READY':'零速等待新鲜里程计',
 'WALK':'低速直行并识别目标物（尚未锁定距离）', 'STOP':'停车并确认机身停稳',
 'RELEASE':'释放速度控制', 'SIT':'请求机械狗坐下',
 'SETTLE':'确认坐姿和机身稳定', 'PREPARE':'关闭 RGB 预览，准备交接相机',
 'GRASP':'进入 RGB-D 测距与机械臂抓取',
 'DONE':'本次流程结束，机械狗保持坐姿', 'FAULT':'任务中止'}
STEPS.update(SEARCH_STOP='候选出现，停车并验证停稳',PRECISION='静止精识和一次深度锁定',FREEZE_VISION='关闭相机识别并等待确认',
             APPROACH='仅按里程计靠近，已停止相机识别',APPROACH_BRAKE='靠近短步暂停和里程计核对',
             FINAL_STOP='确认最终停稳')


def say(step, result, detail=''):
    print('[%s][%s][%s] %s' % (datetime.now().strftime('%H:%M:%S'),result,step,detail),flush=True)


class Progress:
    def __init__(self, interval=2.):
        self.previous=None
        self.last_wait=float('-inf')
        self.interval=interval

    def update(self,phase,reason,now,telemetry=None,preview_ready=False):
        if phase != self.previous:
            if self.previous and phase != 'FAULT':
                say(STEPS.get(self.previous,self.previous),'通过','已满足进入下一阶段的条件')
            say(STEPS.get(phase,phase),'失败' if phase=='FAULT' else '通过' if phase=='DONE' else '开始',reason)
            self.previous=phase
            self.last_wait=float('-inf')
        if phase not in ('DONE','FAULT') and now-self.last_wait>=self.interval:
            t=telemetry or {}
            say(STEPS.get(phase,phase),'等待',
                '相机/模型就绪=%s；状态反馈新鲜=%s；里程计新鲜=%s；运动状态=%s；本轮尚未检测到终止错误' %
                (preview_ready,t.get('fresh'),t.get('pose_fresh'),t.get('state'))+
                '；control_mode=%s；硬急停=%s；里程计时间戳=%s；里程计年龄=%s' %
                (t.get('control_mode'),t.get('hard_estop'),t.get('pose_stamp_ms'),t.get('odometry_age_s')))
            self.last_wait=now
