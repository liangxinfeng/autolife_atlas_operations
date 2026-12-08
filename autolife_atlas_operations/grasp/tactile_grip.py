"""Agile 双指法向接触反馈。物理单位及量程只接受匹配型号的厂家参数。"""
import json
import math
import time

METRIC='min_of_finger_peak_nf'
MODEL=254


class IncompleteFrame(ValueError):
    """A hand topic has not delivered both fingers in this frame."""


def sample(data, wall):
    if not isinstance(data, dict):
        raise ValueError('触觉帧格式无效，应为传感器记录表')
    fingers = {}
    required = ('sensor_id', 'board_id', 'model_id', 'status', 'point_count', 'timestamp', 'nf_value')
    for record in data.values():
        if not isinstance(record, dict):
            raise ValueError('触觉板记录格式无效')
        missing = [name for name in required if name not in record]
        if missing:
            raise ValueError('触觉板记录缺少字段 ' + ', '.join(missing))
        sensor = record['sensor_id']
        if type(sensor) is not int or sensor < 0 or sensor in fingers:
            raise ValueError(f'触觉传感器编号无效或重复，编号 {sensor!r}')
        if (record['board_id'] != 0 or record['model_id'] != MODEL or
                record['status'] != 0 or record['point_count'] != 4):
            raise ValueError(f'触觉板 {sensor} 状态、型号或测点数异常（状态 {record["status"]}）')
        try:
            stamp = float(record['timestamp'])
            values = record['nf_value']
            if not isinstance(values, (tuple, list)) or len(values) != 4:
                raise ValueError
            nf = [float(value) for value in values]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'触觉板 {sensor} 时间戳或法向测点格式无效') from exc
        if not 0 <= wall - stamp <= .25:
            raise IncompleteFrame(f'触觉板 {sensor} 数据已过期或时间戳异常')
        if not all(math.isfinite(value) and value >= 0 for value in nf):
            raise ValueError(f'触觉板 {sensor} 法向读数无效')
        fingers[sensor] = (max(nf), stamp)

    if len(fingers) < 2:
        raise IncompleteFrame(f'双指触觉帧仅收到 {len(fingers)}/2 块板，编号 {sorted(fingers)}')
    if len(fingers) > 2:
        raise ValueError(f'单手触觉帧含多余传感器，编号 {sorted(fingers)}')
    # Each hand has its own ROS topic. Vendor sensor IDs need not start at zero.
    first, second = (fingers[sensor] for sensor in sorted(fingers))
    if abs(first[1] - second[1]) > .1:
        raise IncompleteFrame('两指触觉时间不同步')
    return min(first[0], second[0]), (first[1], second[1])


def checked_settings(settings):
    if settings.get('model_id')!=MODEL or settings.get('metric')!=METRIC:
        raise ValueError('夹紧参考与触觉型号或测量方式不匹配')
    if settings.get('target') is None:raise ValueError('请先示教一个夹紧参考')
    value=float(settings['target'])
    if not math.isfinite(value) or value<=0:raise ValueError('夹紧参考必须大于零')
    limits=settings.get('rated_range')
    if limits is not None:
        lo,hi=map(float,limits)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0<=lo<hi and lo<=value<=hi):
            raise ValueError('夹紧参考超出传感器法向量程')
    return value


class TactileFeedback:
    def __init__(self,node,arm,suffix):
        from std_msgs.msg import String
        from rclpy.qos import qos_profile_sensor_data
        self.arm = arm
        self.packet = None
        self.error = None
        self.incomplete_since = None
        self.subscription=node.create_subscription(String,
            f'/topic_tactile_hand_{arm}_data_{suffix}',self.receive,qos_profile_sensor_data)

    def receive(self, msg):
        try:
            self.packet = sample(json.loads(msg.data), time.time())
            self.error = None
            self.incomplete_since = None
        except (ValueError, TypeError, OverflowError) as exc:
            self.packet = None
            self.error = ('左爪' if self.arm == 'left' else '右爪') + '：' + str(exc)
            if isinstance(exc, IncompleteFrame):
                if self.incomplete_since is None:
                    self.incomplete_since = time.monotonic()
            else:
                self.incomplete_since = None

    def fresh(self):
        if self.error:
            if self.incomplete_since is not None and time.monotonic() - self.incomplete_since <= .25:
                return None
            if self.incomplete_since is not None:raise IncompleteFrame(self.error)
            raise ValueError(self.error)
        if self.packet and max(self.packet[1])<=time.time()<=min(self.packet[1])+.25:return self.packet
        return None


def close_to_contact(node,cfg,arm,feedback,target,checked,clock,report,*,position_target):
    from .arm_selection import gripper_name
    from .grip_width import load_curve
    jaw=gripper_name(arm);field=arm+'_gripper_target_joints_position'
    _,positions,_=load_curve(dict(cfg,arm=arm))
    limit=min(float(cfg['gripper_closed_deg']),max(positions))
    lower=max(float(cfg.get('gripper_open_deg',10.)),min(positions))
    if not math.isfinite(lower) or not lower<limit:raise ValueError('夹爪开闭端点配置无效')
    rate=240.*float(cfg.get('gripper_speed_scale',.5))
    if not math.isfinite(rate) or not 24<=rate<=240:raise ValueError('夹爪速度无效')
    if not math.isfinite(position_target) or not lower<=position_target<=limit:
        raise ValueError('规划闭合位置超出夹爪标定范围')
    def send(v):
        node._publish_vendor(node._gripper_pub,{field:[v]})
        node._last_operator_activity=time.monotonic()
    q=checked();actual=float(q[jaw])
    if not math.isfinite(actual):raise ValueError('夹爪位置无效')
    start=clock();last=start;command=max(lower,min(limit,actual));stamps=None;first=None
    def finish_by_position(initial_position, contact_started, reason):
        # Start from measurement: a stalled drive may be well behind the last force-loop command.
        nonlocal command,actual
        position=max(lower,min(limit,initial_position))
        goal=position if contact_started else max(position,position_target)
        last_step=clock()
        print('触觉反馈暂缺，按本次计划开度完成闭合。',flush=True)
        while True:
            q=checked();now=clock();actual=float(q[jaw])
            if not math.isfinite(actual):raise ValueError('夹爪位置无效')
            try:frame=feedback.fresh()
            except IncompleteFrame:frame=None
            if frame and frame[0]>=target:
                # A fresh contact while closing by position also stops further tightening.
                goal=max(lower,min(position,actual))
                position=goal
            position=min(goal,position+rate*max(0.,min(.04,now-last_step)))
            last_step=now;command=position;send(position)
            if position>=goal:
                report(dict(phase='tactile_position_fallback',arm=arm,target=target,measured=None,
                            hold_position=position,measured_position=actual,planned_position=position_target,
                            reason=reason,physical_grip_verified=False))
                return 'position_command_unconfirmed'

    try:
        while True:
            q=checked();now=clock();actual=float(q[jaw])
            if not math.isfinite(actual):raise ValueError('夹爪位置无效')
            gap_reason=None
            try:frame=feedback.fresh()
            except IncompleteFrame as exc:
                frame=None;gap_reason=str(exc)
            valid=frame is not None and (stamps is None or all(b>a for a,b in zip(stamps,frame[1])))
            if not valid:
                if now-last <= (.25 if stamps is not None else .7):continue
                reason=gap_reason or getattr(feedback,'error',None) or '触觉帧缺失或未更新'
                return finish_by_position(actual,first is not None,reason)
            force,ids=frame
            dt=max(0.,min(.04,now-last));last=now;stamps=ids
            if force>=target:
                if first is None:
                    command=max(lower,min(command,actual));send(command);first=now
                elif now-first>=.04:
                    report(dict(phase='tactile_threshold',arm=arm,target=target,measured=force,hold_position=command))
                    return 'tactile_threshold_reached'
            else:
                first=None;command=min(limit,command+rate*dt);send(command)
                # Both command and feedback must have reached the closed endpoint.
                # The regular closing path uses two motor-position units of feedback tolerance.
                if command>=limit and abs(limit-actual)<=2.:
                    report(dict(phase='closed_endpoint_unconfirmed',arm=arm,target=target,measured=force,
                                hold_position=limit,measured_position=actual))
                    return 'closed_endpoint_unconfirmed'
            if now-start>2.+max(0.,limit-min(positions))/rate:
                hold=max(lower,min(limit,command,actual));send(hold)
                report(dict(phase='tactile_threshold_unconfirmed',arm=arm,target=target,measured=force,
                            hold_position=hold,measured_position=actual,physical_grip_verified=False))
                return 'position_command_unconfirmed'
    except ValueError:
        if math.isfinite(actual):send(max(lower,min(command,limit,actual)))
        raise


def teach_left():
    import rclpy
    from statistics import median
    from .runtime_identity import identity
    rclpy.init();node=rclpy.create_node('grasp_read_tactile_reference')
    try:
        reader=TactileFeedback(node,'left',identity().topic_suffix)
        end=time.monotonic()+3.;values=[];previous=None
        while time.monotonic()<end and len(values)<15:
            rclpy.spin_once(node,timeout_sec=.04)
            frame=reader.fresh()
            if frame and (previous is None or all(a>b for a,b in zip(frame[1],previous))):
                values.append(frame[0]);previous=frame[1]
        if len(values)<15 or median(values)<=0:raise ValueError('未采到稳定有效的左爪夹紧参考')
        print(json.dumps({'target':median(values)}),flush=True)
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':teach_left()
