"""Rank routes in a single observation. Only proven infeasibility removes an option."""
import time
from collections import Counter, namedtuple

from .inspection import active

Candidate = namedtuple("Candidate", "points local rot attitude turn pitch yaw")


class Search:
    def __init__(self, control):
        self.control = control
        self.failures = {}
        self.counts = Counter()
        self.next_report = 0.
        self.last_failure = None

    def record(self, arm, stage, reason):
        self.last_failure = stage
        self.counts[stage] += 1
        self.failures.setdefault((arm, stage), str(reason))

    def report(self, chosen=None):
        ctx = active.get()
        if ctx:
            ctx.event('handoff', title='轨迹试算', detail=dict(
                采用手臂=chosen, 统计=dict(self.counts),
                失败=[dict(手臂=a, 阶段=s, 原因=r) for (a,s),r in self.failures.items()]))

    def message(self):
        self.report()
        return '；'.join(f'{a} · {s}：{r}' for (a,s),r in self.failures.items())

    def ranked(self, routes, planner, tcp, container, tool, can_turn):
        """Evaluate the actual calibrated wrist, in torso coordinates. Defer uncertain
        poses within a bounded window so later contacts cannot starve earlier ones."""
        pending = []
        seen = set()
        reach = {}
        clear = {}
        probe = getattr(planner, 'wrist_reachable', None)
        from ..reach_envelope import WristEnvelope
        from scipy.spatial.transform import Rotation
        for route in routes:
            self.control.checkpoint()
            points, local, rot, attitude, turn, _, _ = route
            key = (local.tobytes(), rot.tobytes(), turn)
            if key in seen:
                continue
            seen.add(key)
            self.counts['候选'] += 1
            ctx = active.get()
            if ctx and time.monotonic() >= self.next_report:
                self.next_report = time.monotonic()+.5
                ctx.event('progress', arm=planner.cfg['arm'], attempts=self.counts['候选'],
                          previous_stage=self.last_failure, pitch=float(route.pitch))
            try:
                # Reuse the actual release orientation for both wall and reach checks.
                end = Rotation.from_euler('Z',turn).as_matrix() @ attitude if turn else attitude
                if container is not None:
                    blocked = False
                    for i in ((1,) if can_turn else (1,4)):
                        wrist = (attitude if i==1 else end) @ tool.T
                        pose = (points[i].tobytes(),wrist.tobytes())
                        if pose not in clear:
                            clear[pose] = not container.unavoidable(points[i],wrist)
                        if not clear[pose]:
                            self.record(planner.cfg['arm'], '接近' if i==1 else '放置',
                                        '夹爪在允许的求解偏差内仍会碰到来源容器')
                            blocked = True
                            break
                    if blocked:
                        continue
                # A turning transfer can have a different wrist at release.
                indices = (0,1) if can_turn else (0,1,2,4,3)
                likely = True
                if probe:
                    for i in indices:
                        wrist = rot
                        if turn and i >= 3:
                            # Rotate in world vertical, then transform to torso coordinates.
                            base_to_local = rot @ tool @ attitude.T
                            wrist = base_to_local @ end @ tool.T
                        pose = (local[i].tobytes(),wrist.tobytes())
                        if pose not in reach:
                            reach[pose] = probe(local[i],wrist,tcp)
                        if not reach[pose]:
                            likely = False
                            break
                # Only the vendor's geometric outer bound is a proof. A
                # heuristic from a different adapter can only reorder proposals.
                if not likely and isinstance(getattr(planner, '_wrist_envelope', None), WristEnvelope):
                    self.record(planner.cfg['arm'], ('预抓','接近','提起','转运','放置')[i],
                                '腕部超出当前腰臂的几何范围')
                    continue
            except ValueError:
                likely = False
            if likely:
                yield route
            else:
                self.counts['后排'] += 1
                pending.append(route)
                if len(pending)>=12:
                    yield pending.pop(0)
        yield from pending
