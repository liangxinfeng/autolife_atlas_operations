"""手动示教沿用300的单次保持会话：原厂负责使能，页面内复用，不重复切模式。"""
from .runtime_identity import identity
import json,time,math
from std_msgs.msg import String
from std_srvs.srv import SetBool
from control_center_joint_control.joint_definitions import BODY_JOINTS
from .sync_session import PositionSyncSession


class ManualHoldSession(PositionSyncSession):
    def __init__(self,node,**kwargs):
        super().__init__(node,**kwargs)
        self.vendor_state=None;self.vendor_stamp=0.;self.verified=False
        self.subscription=node.create_subscription(String,f'/robot_state_topic_{identity().topic_suffix}',self.on_state,10)

    def on_state(self,msg):
        try:
            value=json.loads(msg.data)['state']
            if type(value) is not int:raise ValueError('state')
            self.vendor_state=value;self.vendor_stamp=time.monotonic()
        except (ValueError,TypeError,KeyError):self.vendor_state=None

    def begin(self,refreshed=None):
        n=self.node;self.started=time.monotonic();self.future=None;self.accepted_at=None
        if not n._is_feedback_fresh():raise ValueError('等待本机关节反馈')
        from .pose_feedback_read import PoseFeedbackRead
        self.reader=None;self.anchor=None
        if refreshed is None:self.reader=PoseFeedbackRead(n)
        else:
            # 执行器刚完成主动硬件读取，不能再重复创建6组读取服务。
            from control_center_joint_control.joint_definitions import ALL_JOINTS
            if set(refreshed)!=set(ALL_JOINTS):raise ValueError('复用读取缺少完整关节')
            if not all(math.isfinite(float(v)) for v in refreshed.values()) or not all(math.isfinite(float(n._current.get(k,float('nan')))) for k in refreshed):
                raise ValueError('主动读取或当前关节反馈无效')
            self.anchor=dict(n._current)
        # 仅软件标记准备中，不调用旧的逐组电机模式/使能流程，不下发运动。
        n.last_lock_reason=''
        n._hardware_enabled=True;n._hardware_ready=False;n._hardware_prepare=None
        n._hardware_unlock_mode='without_reset';n._leg_waist_enabled=False
        n._last_operator_activity=self.started;n._preview=dict(n._current)

    def enter_prepared(self,spin,refreshed):
        """原厂保持入口自身完成使能；不先调用第二套逐组使能。"""
        if self.requires_grasp_finish:
            deadline=time.monotonic()+2.
            while not self.finish_client.service_is_ready():
                spin()
                if time.monotonic()>deadline:raise ValueError('抓取保持交接服务未就绪')
        self.begin(refreshed=refreshed)
        while not self.poll():spin()

    def poll(self):
        n=self.node;now=time.monotonic()
        if not n._hardware_enabled:raise ValueError('手动保持准备期间控制权失效')
        if not n._is_feedback_fresh():
            # 原厂使能服务尚未返回时正在切模式，没有开始播放轨迹。
            # 在原12秒服务期限内继续接收回包，不把切换缺帧当成运动故障。
            if self.future is not None and not self.future.done() and not self.active:
                if now-self.started>12.:raise ValueError('原厂保持使能超时，已停止此次调节')
                return False
            raise ValueError('手动保持准备期间反馈失效')
        n._last_operator_activity=now
        if self.future is None:
            if not self.client.service_is_ready() or self.vendor_state is None or now-self.vendor_stamp>1.:
                if now-self.started>2.:
                    if not self.client.service_is_ready():
                        raise ValueError('原厂保持服务不可用：'+self.client.srv_name)
                    raise ValueError('未收到新鲜的原厂控制状态：'+self.subscription.topic_name)
                return False
            if self.vendor_state!=0:raise ValueError('原厂关节已有控制会话，请先停止其他遥操或复位')
            if self.anchor is None:
                self.anchor=self.reader.poll()
                if self.anchor is None:return False
                self.reader.close();self.reader=None
                self.started=now
            self.requested_at=now;self.requested=True;self.future=self.client.call_async(SetBool.Request(data=True));return False
        if not self.future.done():
            if now-self.started>12.:raise ValueError('原厂保持使能超时，已停止此次调节')
            self.send_heartbeat(now)
            return False
        if self.accepted_at is None:
            result=self.future.result()
            if not result.success:
                self.requested=False
                raise ValueError('原厂保持使能拒绝：'+result.message)
            # 原厂已确认保持式 ASYNC→HOME→SYNC；此时才认定硬件就绪。
            from .transfer_stream import accept_ticket
            accept_ticket(n,result)
            self.accepted_at=now;self.active=True;n._hardware_ready=True
        super().tick()
        from .pose_start_ready import feedback_issue
        issue=feedback_issue(n,BODY_JOINTS,now,self.requested_at)
        if self.vendor_state!=2 or not self.requested_at<=self.vendor_stamp<=now or now-self.vendor_stamp>1.:
            issue='原厂SYNC模式尚未确认'
        if issue:
            if now-self.accepted_at>=4.:raise ValueError('保持使能：'+issue)
            return False
        self.verified=True
        return True

    def tick(self):
        super().tick()
        if self.active and self.verified:
            if self.vendor_state!=2 or time.monotonic()-self.vendor_stamp>1.:
                raise ValueError('原厂保持会话已退出或状态反馈中断，已停止调节')

    def close(self,preserve_grippers=False):
        try:return super().close(preserve_grippers=preserve_grippers)
        finally:
            self.verified=False
            if getattr(self,'reader',None):self.reader.close();self.reader=None
            if self.subscription is not None:self.node.destroy_subscription(self.subscription);self.subscription=None


def keep_idle(engine):
    """无动作时只维护已有保持会话；不发送新的姿态、不开新会话。"""
    if not getattr(engine,'manual_session',False):return
    try:
        engine.sync_session.tick()
        if engine.bridge._communication_lost_joints(BODY_JOINTS):raise ValueError('保持期间关节通信中断')
        engine.bridge._last_operator_activity=time.monotonic()
    except Exception as exc:
        engine.stop()
        try:engine.release()
        except Exception:pass
        engine.completed.emit('manual-pose-idle',False,str(exc))
