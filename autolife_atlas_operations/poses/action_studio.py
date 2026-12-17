"""Embedded full-body teaching adapter; reuse the verified joint controller.

The bridge exists only while teaching or executing a named action. Releasing
it clears software goals, not motor holding power. Grasp keeps its own lease.
"""
from autolife_atlas_operations.bundle_layout import location
import json
import os
import time
from pathlib import Path
from PyQt5 import QtCore as C, QtWidgets as Q
from .task_flow import full_record
from copy import deepcopy


def selected_frame_action(record,row):
    record=full_record(record)
    if not 0<=row<len(record['keyframes']):raise ValueError('请先选中一个关键帧')
    result=deepcopy(record);result['keyframes']=[deepcopy(record['keyframes'][row])]
    result.pop('trajectory',None)
    if 'keep_grippers_at' in result:
        if row in result['keep_grippers_at']:result['keep_grippers_at']=[0]
        else:result.pop('keep_grippers_at')
    if record.get('visual_bindings'):
        bound=record['visual_bindings'].get(str(row));result['visual_bindings']={'0':deepcopy(bound)} if bound else {}
    result['loop_count']=1;result['keyframes'][0]['hold_sec']=0.
    return result


def measured_frame_values(status):
    from control_center_joint_control.joint_definitions import ALL_JOINTS
    from .teaching_motion import measured_position
    import math
    age=float(status.get('feedback_age_sec',float('inf')))
    if not status.get('connected') or not math.isfinite(age) or not 0<=age<=.6:
        raise ValueError('等待新鲜关节反馈')
    if status.get('action_running') or status.get('active_goal_groups') or status.get('hardware_prepare_stage'):
        raise ValueError('请等待关节到位停稳后再记录')
    values={}
    for n in ALL_JOINTS:
        d=status.get('joints',{}).get(n,{})
        if d.get('communication_lost',True) or d.get('current_deg') is None:raise ValueError('关节反馈不完整：'+n)
        speed=float(d.get('speed_deg_s',float('inf')))
        if not math.isfinite(speed) or abs(speed)>2.:raise ValueError('关节仍在运动或速度反馈无效，请停稳后再记录')
        values[n]=measured_position(n,d['current_deg'])
    return values


def entry_gripper_hold(record,current):
    """Runtime-only handoff: do not squeeze carried objects to a taught width."""
    from control_center_joint_control.joint_definitions import GRIPPER_JOINTS,JOINT_LIMITS
    import math
    result=deepcopy(record)
    for n in GRIPPER_JOINTS:
        value=float(current[n]);lo,hi=JOINT_LIMITS[n]
        if not math.isfinite(value) or not lo-2.<=value<=hi+2.:
            raise ValueError('持物动作夹爪反馈无效：'+n)
        # This robot uses 10deg open / 330deg closed. A deliberate first-frame
        # opening must remain intact; only suppress additional closing.
        if result['keyframes'][0]['joints_deg'][n]>=value:
            if 'trajectory' in result:
                result['trajectory'].setdefault('entry_gripper_hold',{})[n]=min(hi,max(lo,value))
            else:result['keyframes'][0]['joints_deg'][n]=min(hi,max(lo,value))
    return full_record(result)


def make_panel(node):
    from control_center_joint_control.control_panel import ControlPanel
    from control_center_joint_control.action_editor import ActionLibraryPage
    from control_center_joint_control.joint_definitions import ALL_JOINTS, GROUP_ORDER

    class AllJointPage(ActionLibraryPage):
        def __init__(self):
            super().__init__()
            self.record_measured=Q.QPushButton('记录实测全身姿态')
            self.goto_button=Q.QPushButton('到达选中帧（真机）')
            self.replace_measured=Q.QPushButton('实测替换选中帧')
            line=Q.QHBoxLayout();line.addWidget(self.record_measured);line.addWidget(self.goto_button);line.addWidget(self.replace_measured)
            self.layout().insertLayout(1,line)
            self.replace_button.setText('替换为编辑目标')
            self.goto_button.setToolTip('确认后仅执行选中帧，包含腰腿和夹爪；到位后可继续微调，不会执行后续帧。')
            self._update_controls()

        def selected_groups(self):
            return list(GROUP_ORDER)

        def suggest_groups(self, groups):
            pass

        def _update_controls(self):
            for check in self.group_checks.values():
                check.blockSignals(True); check.setChecked(True); check.blockSignals(False)
            super()._update_controls()
            self.group_summary.setText('始终记录全身23个关节；到达时间越短，要求速度越快（受驱动限制）')
            if hasattr(self,'goto_button'):
                enabled=0<=self.frame_list.currentRow()<len(self._frames) and not getattr(self,'_robot_running',False)
                self.goto_button.setEnabled(enabled);self.replace_measured.setEnabled(enabled)

        def set_progress(self,running,*args,**kwargs):
            super().set_progress(running,*args,**kwargs)
            self._robot_running=bool(running);self._update_controls()

        def build_record(self):
            return full_record(super().build_record())

    class FullPanel(ControlPanel):
        def go_to_selected_frame(self):
            try:
                if self._status.get('action_running') or self._status.get('active_goal_groups'):
                    raise ValueError('当前关节正在运动，请先停止并停稳')
                measured_frame_values(self._status)
                row=self.action_page.frame_list.currentRow()
                record=selected_frame_action(self.action_page.build_record(),row)
            except (ValueError,KeyError,TypeError) as exc:
                Q.QMessageBox.warning(self,'不能到达关键帧',str(exc));return
            # Selecting/previewing a frame must never queue live motor goals.
            self._pending_live_groups.clear();self._pending_live_joint_names.clear()
            self._set_checked_silently(self.live_toggle,False)
            self.execute_joint_action(f'到达第{row+1}帧（含腰腿与夹爪）',record)

        def capture_measured_frame(self,replace=False):
            try:
                if replace and self.action_page.frame_list.currentRow()<0:raise ValueError('请先选中要替换的关键帧')
                self.action_page.add_captured_frame(measured_frame_values(self._status),replace)
                self.event_label.setText('已替换选中帧；点击“保存动作”写入动作库' if replace else '已记录实测全身姿态')
            except (ValueError,KeyError,TypeError) as exc:Q.QMessageBox.warning(self,'不能记录',str(exc))

        def capture_action_frame(self, replace):
            try:
                self.action_page.add_captured_frame(self._action_target_values(ALL_JOINTS), replace)
            except ValueError as exc:
                Q.QMessageBox.warning(self, '不能记录', str(exc))

        def save_joint_action(self, name, record):
            try: record = full_record(record)
            except ValueError as exc:
                Q.QMessageBox.warning(self, '不能保存', str(exc)); return
            super().save_joint_action(name, record)

    panel = FullPanel(node)
    old = panel.action_page
    index = panel.tabs.indexOf(old)
    panel.tabs.removeTab(index); old.deleteLater()
    page = AllJointPage(); panel.action_page = page
    page.findChild(Q.QFrame, 'actionGroupSelector').hide()
    page.capture_requested.connect(panel.capture_action_frame)
    page.frame_selected.connect(panel.preview_action_frame)
    page.save_requested.connect(panel.save_joint_action)
    page.delete_requested.connect(panel.delete_joint_action)
    page.preview_requested.connect(panel.preview_joint_action)
    page.stop_preview_requested.connect(panel.stop_action_preview)
    page.execute_requested.connect(panel.execute_joint_action)
    page.cancel_requested.connect(panel.cancel_joint_action)
    page.goto_button.clicked.connect(panel.go_to_selected_frame)
    page.replace_measured.clicked.connect(lambda:panel.capture_measured_frame(True))
    page.record_measured.clicked.connect(lambda:panel.capture_measured_frame(False))
    page.set_actions(panel._actions, panel._action_file)
    panel.tabs.insertTab(index, page, '全身动作库')
    panel.tabs.setCurrentWidget(page)
    return panel


class ActionExecutor(Q.QWidget):
    """Lazy ROS/UI lifetime, exclusive vendor bridge, exact completion receipt."""
    completed = C.pyqtSignal(str, bool, str)

    def __init__(self, owner):
        super().__init__(); self.owner = owner; self.bridge = None; self.panel = None
        self.node = None; self.job = None; self._ros = False; self.sync_session = None; self.sync_exit_ok = True
        # A transfer can be the first action. Only explicit, current-session goals override feedback.
        self.gripper_targets = {}
        self.library = location(owner.root, 'data/fixed_actions')
        self.layout_ = Q.QVBoxLayout(self)
        self.note = Q.QLabel('模型编辑与模拟不驱动真机。固定轨迹只适用于已示教的相对位置；不能感知门阻力或环境变化。')
        self.note.setWordWrap(True); self.layout_.addWidget(self.note)
        self.timer = C.QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(10)

    def ensure(self):
        import rclpy
        from control_center_joint_control.control_panel import JointControlRosNode
        from control_center_joint_control.joint_bridge import JointBridge
        if not self._ros:
            if not rclpy.ok():
                names = ['preview_command', 'apply_command', 'action_command', 'status',
                         'set_hardware_enabled', 'set_hardware_enabled_without_reset', 'set_leg_waist_enabled']
                args = ['--ros-args']
                for n in names: args += ['-r', f'/control_center_joint_control/{n}:=/shelf_grasp_joint_control/{n}']
                rclpy.init(args=args)
            self._ros = True
        if self.panel is None:
            self.library.mkdir(parents=True, exist_ok=True)
            # Do not import unrelated partial-body actions from the control center.
            for filename, key in [('saved_joint_actions.yaml', 'actions'), ('saved_joint_poses.yaml', 'poses')]:
                path = self.library / filename
                if not path.exists(): path.write_text('version: 1\n' + key + ': {}\n', encoding='utf-8')
            key = 'CONTROL_CENTER_JOINT_CONTROL_LIBRARY_DIR'; previous = os.environ.get(key)
            os.environ[key] = str(self.library)
            try:
                self.node = JointControlRosNode(); self.panel = make_panel(self.node)
            finally:
                if previous is None: os.environ.pop(key, None)
                else: os.environ[key] = previous
            self.panel.setWindowFlags(C.Qt.Widget); self.layout_.addWidget(self.panel)
        if self.bridge is None:
            from .pose_execution_bridge import make_bridge
            ReceiptBridge=make_bridge(JointBridge,self)
            self.bridge = ReceiptBridge()
            from .task_pause import BridgePause
            self.bridge.task_pause=BridgePause(self.bridge,self.owner.run)
        return self.bridge

    def records(self):
        from control_center_joint_control.action_library import load_action_library
        path = self.library / 'saved_joint_actions.yaml'
        return load_action_library(path) if path.exists() else {}

    def moving(self):
        b = self.bridge
        return bool(b and (b._action_state or b._active_goals or b._hardware_prepare)) or self.job is not None

    def release(self):
        if self.moving(): raise ValueError('仍有动作或使能请求在执行，请先结束当前操作')
        self._close_visual_base();self.manual_session=False
        self._close_sync()
        if self.panel:
            self.panel.stop_action_preview(quiet=True); self.panel.preview_timer.stop()
            self.panel._pending_live_groups.clear(); self.panel._pending_live_joint_names.clear()
            self.panel._pending_preview_groups.clear()
            self.panel._set_checked_silently(self.panel.live_toggle, False)
        if self.bridge:
            self.bridge._lock('切换模块，关节下发已锁定，保持力不变')
            handle = self.bridge._instance_lock_handle
            self.bridge.destroy_node()
            if handle: handle.close()
            self.bridge = None
        self.gripper_targets = {}

    def execute(self, token, record, *, preserve_grippers_at_entry=False,visual_source=None,visual_base_anchor=None,keep_session=False,disposal_targets=None,pickup_hold=None,passive_arm=None,retract_to=None,observe_return=None):
        # 已有保持会话直接复用，禁止先退出再重复逐轴使能。
        record = full_record(record); b = self.ensure()
        if self.moving(): raise ValueError('关节编辑动作未结束')
        if visual_source is not None:
            if visual_base_anchor is None:raise ValueError('纠偏动作缺少底盘参考')
            from .demo_protocol import StationaryBaseGuard
            self.visual_base_guard=StationaryBaseGuard(b)
            self.visual_base_guard.reference_pose=visual_base_anchor
        if pickup_hold is not None:
            # 抓取执行器刚交回夹爪控制权，先前示教缓存已过期。另一只手取实时反馈。
            from .disposal import normalize_hold
            self.gripper_targets=normalize_hold(pickup_hold)
        if passive_arm:record['disposal_passive']=passive_arm
        if retract_to:record['disposal_retract']=retract_to
        self.panel.setEnabled(False)
        self.job = dict(token=token, record=record, phase='feedback', started=time.monotonic(),
                        preserve_grippers_at_entry=preserve_grippers_at_entry,visual_source=visual_source,keep_session=keep_session,disposal_targets=disposal_targets)
        if observe_return:self.job['observe_return']=observe_return
        b.outcome = None

    def adjust_posture(self,token,setting,*,keep_session=False):
        from .step_posture import targets
        desired=targets(setting)
        if not desired:raise ValueError('没有设置调姿目标')
        b=self.ensure()
        if self.moving():raise ValueError('关节编辑动作未结束')
        self.panel.setEnabled(False);b.outcome=None
        ready=b._hardware_enabled and b._hardware_ready and b._is_feedback_fresh()
        self.job=dict(token=token,posture=desired,keep_session=keep_session,phase='sync' if ready and self.sync_session else 'feedback',started=time.monotonic())

    def prepare_posture(self,token,refreshed=None):
        """Hold-only enable before navigation; keep this controller for the leg."""
        b=self.ensure()
        if self.moving():raise ValueError('关节编辑动作未结束')
        self.panel.setEnabled(False);b.outcome=None
        self.job=dict(token=token,prepare_only=True,phase='feedback',started=time.monotonic(),refreshed=refreshed)

    def _close_visual_base(self):
        guard=getattr(self,'visual_base_guard',None)
        if guard:
            self.visual_base_guard=None;guard.close()

    def _close_sync(self):
        if self.bridge:self.bridge.teaching_sync_verified=False
        session=self.sync_session
        if session is None:return
        self.sync_session=None
        try:
            ok=session.close(preserve_grippers=True) if self.gripper_targets else session.close()
        except Exception as exc:
            ok=False
            if self.bridge:self.bridge._event('轨迹SYNC退出异常：'+str(exc),'error')
        self.sync_exit_ok=bool(ok)
        if not ok:
            self.note.setText('SYNC退出未确认，已停止动作并停止会话心跳；请保持停用并检查原厂服务。')
            from .core import atomic_json
            atomic_json(self.owner.run/'sync_exit_error.json',dict(time=time.time(),reason='SYNC退出未确认，执行器已停止'))

    def stop(self):
        self._close_visual_base();self.manual_session=False
        self.job = None
        if self.bridge:
            if getattr(self.bridge,'task_pause',None):self.bridge.task_pause.cancel()
            if self.bridge._action_state: self.bridge._cancel_action('操作员停止')
            # Hold the measured pose for unfinished manual goals, too.
            if self.bridge._active_goals and self.bridge._is_feedback_fresh():
                from control_center_joint_control.joint_definitions import GROUPS, group_joint_names
                from .teaching_motion import measured_position
                self.bridge._publish_vendor(self.bridge._whole_body_pub, {
                    GROUPS[g]['command_key']: [measured_position(n,self.bridge._current[n]) for n in group_joint_names(g)]
                    for g in ('neck','left_arm','right_arm','leg_waist')})
                try:
                    jaws = {side+'_gripper_target_joints_position': [measured_position(
                        'Joint_'+side.title()+'_Gripper', self.bridge._current['Joint_'+side.title()+'_Gripper'])]
                            for side in ('left','right')}
                except (ValueError, KeyError, TypeError) as exc:
                    self.bridge._event('夹爪保持读数无效：'+str(exc),'error')
                else:
                    self.bridge._publish_vendor(self.bridge._gripper_pub, jaws)
            self.bridge._lock('动作停止，禁止继续下发')
        self._close_sync()
        if self.panel: self.panel.setEnabled(True)

    def tick(self):
        if self.bridge is None: return
        import rclpy
        # Feedback, command timers and service replies exceed 100 callbacks/s.
        # Drain a bounded batch without blocking Qt or sharing mutable bridge
        # state across threads; one callback per 10ms accumulates old feedback.
        deadline=time.monotonic()+.003
        for _ in range(16):
            rclpy.spin_once(self.bridge, timeout_sec=0.)
            if time.monotonic()>=deadline:break
        if not self.job:
            if getattr(self,'pending_open',None):
                from .dual_cleanup import observe_release
                observe_release(self)
            from .pose_manual_session import keep_idle
            keep_idle(self)
            return
        self.pending_open=None
        j = self.job; b = self.bridge
        # 保留准备阶段证据，而不只记录到点/报错；便于区分反馈跳变和真实运动。
        now_trace=time.monotonic()
        if now_trace-j.get('trace_time',-float('inf'))>=.1 or j.get('trace_phase')!=j['phase']:
            j['trace_time']=now_trace;j['trace_phase']=j['phase']
            try:
                with (self.owner.run/'pose_session_events.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(time=time.time(),token=j['token'],phase=j['phase'],
                        measured=dict(b._current),ready=b._hardware_ready,
                        command=dict((b._action_state or {}).get('commanded_values',{}))),ensure_ascii=False)+'\n')
            except (OSError,AttributeError,KeyError,TypeError):pass
        try:
            if self.sync_session is not None:self.sync_session.tick()
        except Exception as exc:
            token=j['token'];self.stop()
            try:self.release()
            except Exception as cleanup: self.note.setText('动作已停止；释放提示：'+str(cleanup))
            self.completed.emit(token,False,str(exc));return
        now=time.monotonic();last=j.get('pause_tick',now);j['pause_tick']=now
        if (self.owner.run/'task_pause').exists():
            failed=b.outcome and b.outcome[0]==j['token'] and not b.outcome[1]
            lost=(b.task_pause.started is not None and not b._hardware_ready) or (j['phase']!='feedback' and not b._hardware_enabled)
            if failed or lost or (b._hardware_enabled and not b._is_feedback_fresh()):
                reason=b.outcome[2] if failed else '暂停期间反馈或控制权失效'
                token=j['token'];self.stop();self.completed.emit(token,False,reason);return
            j['started']+=now-last
            if j.get('stable') is not None:j['stable']+=now-last
            return
        if j.get('manual'):
            from .pose_workspace_motion import advance
            advance(self)
            return
        try:
            if time.monotonic()-j['started'] > (300 if j['phase']=='posture' else 60 if j['phase'] != 'running' else 3600):
                raise ValueError('动作准备/执行超时')
            guard=getattr(self,'visual_base_guard',None)
            if guard:
                if guard.last is None and j['phase']=='feedback' and time.monotonic()-j['started']<3:return
                try:guard.check()
                except ValueError as exc:raise ValueError('物体纠偏动作：'+str(exc).replace('放置','执行')) from exc
            from std_srvs.srv import SetBool
            from std_msgs.msg import String
            if j['phase'] == 'feedback':
                if not b._is_feedback_fresh(): return
                if j.get('record',{}).get('retarget_arm'):
                    if 'retarget_future' not in j:
                        from concurrent.futures import ThreadPoolExecutor
                        from .action_retarget import prepare
                        if not hasattr(self,'retarget_pool'):self.retarget_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='action-mirror')
                        j['retarget_source']=dict(b._current)
                        j['retarget_future']=self.retarget_pool.submit(prepare,deepcopy(j['record']),j['retarget_source'],
                            dict(self.owner.studio.cfg),location(self.owner.root, 'data/fixed_actions'))
                        return
                    if not j['retarget_future'].done():return
                    if any(abs(b._current[n]-v)>(2. if 'Gripper' in n else .5) for n,v in j['retarget_source'].items()):
                        raise ValueError('镜像规划期间姿态改变，请保持停止后重试')
                    j['record']=j['retarget_future'].result()
                # 读取真实起点后，一边等待原厂保持使能，一边计算动作轨迹。
                # 只有两者都完成才进入 sync 执行分支，不重复创建控制会话。
                from .pose_manual_session import ManualHoldSession
                if not j.get('session_started'):
                    if not (getattr(self,'manual_session',False) and self.sync_session and self.sync_session.active):
                        self.sync_exit_ok=True
                        self.sync_session=ManualHoldSession(b,preserve_gripper_targets=True)
                        self.sync_session.begin(refreshed=j.get('refreshed'))
                    j['session_started']=True
                if not getattr(self.sync_session,'verified',False):self.sync_session.poll()
                if not getattr(self.sync_session,'verified',False) and self.sync_session.anchor is None:return
                if 'trajectory' in j.get('record',{}) or j.get('record',{}).get('transfer_arm'):
                    if 'plan_future' not in j:
                        from concurrent.futures import ThreadPoolExecutor
                        from .teaching_trajectory import plan
                        if not hasattr(self,'plan_pool'):self.plan_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='teaching-plan')
                        entry=dict(b._current);record=deepcopy(j['record'])
                        if record.get('disposal_passive') or record.get('transfer_arm'):entry.update(self.gripper_targets)
                        if j.get('preserve_grippers_at_entry'):record=entry_gripper_hold(record,entry)
                        j['plan_entry']=entry
                        j['plan_future']=self.plan_pool.submit(plan,record,entry,location(self.owner.root, 'data/fixed_actions'))
                        return
                    if not j['plan_future'].done():return
                    j['prepared']=j['plan_future'].result()
                j['phase']='sync'
            elif j['phase'] in ('enable','sync'):
                if not b._hardware_enabled: raise ValueError(b._last_event)
                if j['phase']=='sync':
                    if not getattr(self.sync_session,'verified',False) and not self.sync_session.poll():return
                    if not b._hardware_ready:return
                    self.manual_session=True;b.teaching_sync_verified=True
                    b._event('单次保持会话已就绪，从新鲜实测位置开始动作')
                elif not b._hardware_ready:return
                if j.get('prepare_only'):
                    if not b._is_feedback_fresh():return
                    self.job=None
                    self.completed.emit(j['token'],True,'保持式准备完成，等待导航接受后调姿')
                    return
                if 'posture' not in j or 'Joint_Ankle' in j['posture']:
                    response = b._set_leg_waist_enabled(SetBool.Request(data=True), SetBool.Response())
                    if not response.success: raise ValueError(response.message)
                    if j['phase']=='sync':
                        # 原厂保持入口不含踝膝；先锁存完整当前值，再仅补充尚未使能的两轴。
                        enabled=getattr(self.sync_session,'lower_enabled',set())
                        lower={n:True for n in ('Joint_Ankle','Joint_Knee') if n not in enabled}
                        if lower:
                            from .teaching_motion import measured_joints
                            b._publish_hardware_hold_pose({'hold_targets':measured_joints(b._current)})
                            b._publish_vendor(b._joint_enable_pub,lower)
                            self.sync_session.lower_enabled=enabled|set(lower)
                            self.sync_session.lower_ready_gate=dict(started=time.monotonic(),names=tuple(lower))
                            b._event('已发送踝膝使能，等待本次反馈')
                        from .pose_start_ready import ready
                        if not ready(b,self.sync_session):return
                if 'posture' in j:
                    from control_center_joint_control.joint_definitions import group_joint_names
                    wanted=j['posture'];groups=[]
                    if 'Joint_Ankle' in wanted:
                        from .teaching_motion import measured_position
                        goals={n:measured_position(n,b._current[n]) for n in group_joint_names('leg_waist')}
                        goals.update({n:v for n,v in wanted.items() if n in goals})
                        b._on_apply(String(data=json.dumps(dict(group='leg_waist',targets_deg=goals,speed_scale=1.,motion_profile='body_height'))))
                        groups.append('leg_waist')
                    if 'Joint_Neck_Pitch' in wanted:
                        b._on_apply(String(data=json.dumps(dict(group='neck',single_joint='Joint_Neck_Pitch',
                            targets_deg={'Joint_Neck_Pitch':wanted['Joint_Neck_Pitch']},speed_scale=1.))))
                        groups.append('neck')
                    if not b._hardware_ready or any(g not in b._active_goals for g in groups):raise ValueError('调姿目标未被控制器接收：'+b._last_event)
                    j.update(phase='posture',started=time.monotonic(),stable=None)
                    return
                if j.get('visual_source'):
                    from control_center_joint_control.joint_definitions import BODY_JOINTS
                    if not b._is_feedback_fresh():raise ValueError('纠偏动作等待新鲜反馈')
                    if max(abs(b._current[n]-j['visual_source'][n]) for n in BODY_JOINTS)>.5:
                        raise ValueError('纠偏后使能期间姿态改变，请重新定位参照；没有播放旧轨迹')
                if j.get('preserve_grippers_at_entry') and not j.get('prepared'):
                    j['record']=entry_gripper_hold(j['record'],b._current)
                    b._event('抓取动作接续：首帧保持当前持物开度；后续帧按示教开合')
                if j.get('disposal_targets'):
                    from .teaching_motion import measured_joints
                    from .pose_execution_profile import pose_record,read_speed
                    source=measured_joints(b._current);source.update(self.gripper_targets)
                    target={**source,**j['disposal_targets']}
                    j['record']=pose_record(target,source,read_speed(self.owner.root),'丢垃圾收尾')
                if j.get('selected_targets'):
                    from .pose_workspace_motion import source_changed
                    if source_changed(b._current,j['selected_source']):raise ValueError('末端调节准备期间姿态改变，请重新取当前末端')
                    # 未选择的关节使用刚确认的实测保持值，夹爪保留当前执行意图。
                    from .teaching_motion import measured_joints
                    target=measured_joints(b._current);target.update(self.gripper_targets);target.update(j['selected_targets'])
                    j['record']['keyframes'][0]['joints_deg']=target
                if j.get('prepared') and any(abs(b._current[n]-v)>(2. if 'Gripper' in n else .5) for n,v in j['plan_entry'].items()):
                    # Regenerate entry from current feedback after enabling, using the same taught action.
                    j.pop('prepared')
                    if j.get('preserve_grippers_at_entry'):j['record']=entry_gripper_hold(j['record'],b._current)
                if j.get('prepared'):
                    j['record'],segments,self.teaching_phases=j.pop('prepared')
                else:
                    from .teaching_trajectory import plan
                    entry=dict(b._current);entry.update(self.gripper_targets)
                    j['record'],segments,self.teaching_phases=plan(
                        j['record'],entry,location(self.owner.root, 'data/fixed_actions'),
                        local_timing=bool(j['record'].get('transfer_budget')))
                if j.get('preserve_grippers_at_entry') and (self.owner.run/'held_object.json').is_file():
                    from .held_receipt import ActionPayload,current_payload
                    held=current_payload(self.owner.run)
                    if held.get('status')=='completed':
                        j['payload_watch']=ActionPayload(self.owner.run,held,b._current)
                b.teaching_segments=segments
                b._on_action_command(String(data=json.dumps(dict(command='start', name=j['token'], action=j['record']))))
                if not b._action_state: raise ValueError(b._last_event)
                j['phase'] = 'running'; j['started'] = time.monotonic()
            elif j['phase']=='posture':
                if not b._hardware_ready or not b._is_feedback_fresh():raise ValueError('身体/头部调姿反馈或控制权失效')
                if b._active_goals:return
                self.job=None;self.panel.setEnabled(True)
                if j.get('keep_session'):self.manual_session=True
                else:self.release()
                self.completed.emit(j['token'],True,'身体和头部调姿指令完成')
            elif j['phase'] == 'running':
                if 'observe_return' in j and b._action_state:
                    state=b._action_state
                    if state['frame_index']==len(state['record']['keyframes'])-1:
                        j.pop('observe_return')()
                if j.get('payload_watch'):j['payload_watch'].observe(b._current)
                if b.outcome and b.outcome[0] == j['token']:
                    _, ok, text = b.outcome
                    if not ok: raise ValueError(text)
                    j['phase']='settle'
                elif not b._hardware_ready or not b._is_feedback_fresh():raise ValueError('动作反馈或控制权失效')
            elif j['phase']=='settle':
                if not b._hardware_ready or not b._is_feedback_fresh():raise ValueError('动作结束反馈失效')
                watch=j.get('payload_watch')
                if watch:
                    watch.observe(b._current)
                    if watch.complete():
                        flow=self.owner.workflow
                        if flow.active and flow.cursor.token==j['token']:
                            flow.cursor.metadata['pick_empty']=True
                if (j['token'].startswith('pose-workspace-') and 'grippers' in j['record']['groups']
                        and len(j['record']['keyframes'])-1 not in j['record'].get('keep_grippers_at',())):
                    from .dual_cleanup import manual_release
                    manual_release(self,j['record']['keyframes'][-1]['joints_deg'])
                self.job = None; self.panel.setEnabled(True)
                if j.get('keep_session'):
                    self._close_visual_base();self.manual_session=True
                else:self.release()
                text='示教动作指令已完成' if self.sync_exit_ok else '动作指令完成，SYNC退出未确认'
                self.completed.emit(j['token'],self.sync_exit_ok,text)
        except Exception as exc:
            token = j['token']; self.stop()
            try:self.release()
            except Exception as cleanup:self.note.setText('动作已停止；释放提示：'+str(cleanup))
            self.completed.emit(token, False, str(exc))

    def shutdown(self):
        if hasattr(self,'plan_pool'):self.plan_pool.shutdown(wait=False,cancel_futures=True)
        self.stop(); self.release(); self.timer.stop()
        if self.panel: self.panel.spin_timer.stop()
        if self.node: self.node.destroy_node(); self.node = None


from .teaching_studio import TeachingStudio as ActionStudio
