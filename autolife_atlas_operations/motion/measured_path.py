"""Check native trajectory samples in the measured robot configuration."""
import json
import math
import numpy as np
from autolife_handeye_calibration_306.core import ARMS, BODY, NECK


class MeasuredPath:
    def __init__(self, plan, run):
        self.plan = plan
        self.run = run
        self.planner = None
        self.table_guard = None
        self.carrying = False
        self.resetting = False

    def load(self):
        from .vendor_grasp_planning import VendorGraspPlanner
        from .demo_planning import TableGuard
        p = VendorGraspPlanner(self.plan['config'])
        from .joint_limits import load_feedback_policy
        self.feedback_policy = (load_feedback_policy(p.cfg, p.arm_names)
                                if self.plan.get("joint_limit_policy") else None)
        p.configure_model(self.plan['source_q'])
        p.guard.begin_fixed_neck(self.plan['source_q'])
        active = self.plan.get('controlled_joints', ())
        p.guard.measured_fixed_neck = bool(active) and set(active).isdisjoint(NECK)
        if p.guard.measured_fixed_neck and p.guard.boot_head_notes:
            from .static_head_contact import StaticHeadContact
            p.guard.head_contact = StaticHeadContact.for_plan(p.guard,self.plan['source_q'])
            if p.guard.head_contact is not None:
                print('起始头壳与肩内壳已有模型重叠，固定颈部反馈抖动范围内仅作记录。',flush=True)


        if self.plan.get('table'):
            # Empty-arm checks do not use object orientation. For a loaded
            # transfer recover the same grasp frame used by the place planner.
            self.table_guard = TableGuard(p, self.plan['table'], self.plan['product'],
                                          self.plan['tcp'], np.eye(3))
            from scipy.spatial.transform import Rotation
            self.loaded_frame_ready = False
            landing=self.plan['segments'][1]['waypoints'][-1]
            self.release_start,self.release_rotation=p.pose(landing,self.table_guard.tcp)
            self.release_tool=self.release_rotation @ Rotation.from_quat(
                self.plan['config']['T_wrist_tool_quat_xyzw']).as_matrix()
            self.up=np.asarray(self.plan['up_torso'])

        self.planner = p

    def sweep(self, actual, target):
        if self.planner is None:
            self.load()
        p = self.planner
        if self.table_guard and self.carrying and not self.loaded_frame_ready:
            from .vendor_place_planning import VendorPlacePlanner
            from pathlib import Path
            parent = self.plan['parent_plan_id']
            if not parent or Path(parent).name != parent:
                raise ValueError('原抓取计划编号无效')
            grasp = json.loads((self.run / ('plan_' + parent + '.json')).read_text())
            if grasp.get('plan_id') != parent:
                raise ValueError('原抓取记录不匹配')
            self.table_guard.grasp_rotation = VendorPlacePlanner.placement_grasp_rotation(p, grasp)
            self.table_guard.checked_cache.clear()
            self.loaded_frame_ready = True
        names = tuple(target)
        delta = np.array([target[n] - actual[n] for n in names])
        if not np.isfinite(delta).all():
            raise ValueError('运动反馈或指令含无效数值')
        steps = max(1, math.ceil(np.max(np.abs(delta)) / .1))
        for i in range(steps + 1):
            q = dict(actual)
            q.update((n, actual[n] + d * (i / steps)) for n, d in zip(names, delta))
            if self.resetting:
                p.guard.check(q)
            else:
                p.check(q, np.asarray(self.plan['tcp']), self.carrying, self.plan['product'],
                        feedback_policy=self.feedback_policy)
            if self.table_guard:
                self.table_guard.check(q, self.carrying)
                if not self.resetting:
                    pos,rotation=p.pose(q,self.table_guard.tcp)
                    if self.carrying:
                        reference=self.table_guard.grasp_rotation
                        cosine=np.dot(rotation.T@self.up,reference.T@self.up)
                        if np.rad2deg(np.arccos(np.clip(cosine,-1.,1.)))>45:
                            raise ValueError('当前持物轨迹会使物品过度倾斜')
                    else:
                        from .demo_planning import check_release_departure
                        from .demo_config import carried_height
                        check_release_departure(pos-self.release_start,rotation,self.release_rotation,
                            self.release_tool,self.up,self.plan['demo_settings']['release_retreat_m'],
                            carried_height(self.plan['product']),self.plan['exit_lift_m'])
        # Path caches are intended for a finite plan; feedback is continuous.
        if len(p.guard.cache) > 4096:
            p.guard.cache.clear()
        if self.table_guard and len(self.table_guard.checked_cache) > 4096:
            self.table_guard.checked_cache.clear()

    def check_grasp_state(self, actual):
        self.planner.check(actual,np.asarray(self.plan['tcp']),self.carrying,self.plan['product'],
                        feedback_policy=self.feedback_policy)
        if len(self.planner.guard.cache)>4096:
            self.planner.guard.cache.clear()

    # Older resident adapters use this name only during a loaded return.
    check_carry_state = check_grasp_state

    def connect(self, adapter, trajectory, waypoints, options):
        """Rate-limited measured-to-planned join when a moving axis starts elsewhere."""
        if self.planner is None:
            self.load()
        actual = adapter.checked()
        names = BODY + ARMS['left'] + ARMS['right']
        active = adapter.plan['controlled_joints']
        goal = dict(zip(names, waypoints[0]))
        delta = max(abs(actual[n] - goal[n]) for n in active)
        carry_lead = getattr(adapter,'carry_lead',None)
        if carry_lead is not None and delta <= carry_lead:
            # This first setpoint is the one already being held during closure.
            # Verify an offset once, then keep the original timed carry block.
            if delta > .5:
                self.sweep(actual,{n:goal[n] for n in active})
            return
        if delta <= .5:
            return
        self.sweep(actual, {n: goal[n] for n in active})
        # Quintic blend with zero end velocity and acceleration. Bounds apply
        # even when the new entry is a long way from the stored first row.
        scale = max(.01,min(1.,float(self.plan['config'].get('grasp_speed_percent',100))/100.))
        duration = max(.15, 1.875 * delta / (12.*scale), math.sqrt(5.78 * delta / (40.*scale**2)))
        count = max(2, math.ceil(duration * 60.) + 1)
        rows = []
        for t in np.linspace(0., 1., count):
            blend = t*t*t*(10.+t*(-15.+6.*t))
            rows.append([actual[n]+(goal[n]-actual[n])*blend if n in active else goal[n] for n in names])
        if trajectory(adapter, rows, **{**options, 'duration':duration}) is False:
            raise ValueError('实测起点衔接轨迹执行中止')


class CheckedGraspBlock:
    """Track an already swept native path independently of the servo's progress."""
    def __init__(self, review, plan, rows, actual, rate_hz):
        from .motion import feedback_lead
        self.review = review
        self.active = tuple(plan['controlled_joints'])
        names = BODY + ARMS['left'] + ARMS['right']
        self.rows = np.asarray(rows)[:,[names.index(n) for n in self.active]]
        self.fixed = tuple(n for n in names+NECK if n not in self.active)
        self.reference = plan['source_q']
        self.issued = 0
        from collections import deque
        self.commands = deque([np.array([actual[n] for n in self.active])],
                              maxlen=max(2,math.ceil(rate_hz)))

        self.lead = feedback_lead(plan['config'],'carry' if review.carrying else 'grasp')
        self.rechecks = 0
        self.fixed_rechecks = 0

    def fixed_changed(self, actual):
        return any(abs(actual[n]-self.reference[n])>.5 for n in self.fixed)

    def validate_remaining(self, actual, checked):
        # This is only needed if the body/other arm changes the geometry.
        # Keep inactive axes measured throughout, and keep servicing cancel.
        state = dict(actual)
        import time
        poll_at = time.monotonic()
        for row in self.rows[self.issued:]:
            target = dict(zip(self.active,row))
            self.review.sweep(state,target)
            state.update(target)
            if time.monotonic() >= poll_at:
                checked()
                poll_at = time.monotonic()+.05
        self.reference = dict(actual)
        self.fixed_rechecks += 1
        self.rechecks += 1

    def before_write(self, actual, command, checked):
        # A vendor step can interpolate between rows. Advance the index only
        # after matching a row, never by guessing from elapsed time.
        target = np.array([command[n] for n in self.active])
        pos = np.array([actual[n] for n in self.active])
        while self.issued+1 < len(self.rows) and np.max(abs(self.rows[self.issued+1]-target))<=1.e-4:
            self.issued += 1
        while self.fixed_changed(actual):
            self.validate_remaining(actual,checked)
            actual = checked()
            pos = np.array([actual[n] for n in self.active])
        if np.max(abs(pos-target)) > self.lead:
            # A delayed arm on an already issued portion of the route is not
            # a new path. A genuinely off-route pose still needs a swept join.
            sent = np.asarray(self.commands)
            nearest = int(np.argmin(np.max(abs(sent-pos),axis=1)))
            gap = np.max(abs(sent[nearest]-pos))
            # Even when feedback is behind on the route, a sharp bend must
            # not turn the connection to the next target into a shortcut.
            segment = np.vstack((sent[nearest:],target)) - sent[nearest]
            line = segment[-1]
            u = np.clip((segment @ line)/max(float(line @ line),1.e-12),0.,1.)
            bend = np.max(abs(segment-u[:,None]*line))
            if gap > self.lead or bend > .5:
                while True:
                    self.review.sweep(actual,dict(zip(self.active,target)))
                    self.rechecks += 1
                    latest = checked()
                    fresh = np.array([latest[n] for n in self.active])
                    line = target-pos
                    u = np.clip(float((fresh-pos) @ line)/max(float(line @ line),1.e-12),0.,1.)
                    along_join = np.max(abs(fresh-(pos+u*line))) <= .5
                    if self.fixed_changed(latest):
                        self.validate_remaining(latest,checked)
                        latest = checked()
                        fresh = np.array([latest[n] for n in self.active])
                    elif along_join:
                        actual = latest
                        break
                    actual,pos = latest,fresh
        self.review.check_grasp_state(actual)
        self.commands.append(target)
        return actual
