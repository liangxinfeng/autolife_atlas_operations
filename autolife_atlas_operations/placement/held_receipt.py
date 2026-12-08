"""Session-local payload evidence. A confirmed release survives a later retreat fault."""
import json
from .core import atomic_json


def has_held(run):
    path=run/'held_object.json'
    if not path.is_file():return False
    # Older executors wrote an uncertain receipt AFTER reporting a completed
    # placement. Only that exact operation proves the old receipt obsolete.
    try:
        held=json.loads(path.read_text())
        if held.get('status')=='uncertain' and held.get('plan_id'):
            result=json.loads((run/'execution_result.json').read_text())
            if (result.get('status')=='placed' and result.get('plan_id')==held['plan_id']
                    and 'release_command_started' in result.get('effects',[])):
                return False
    except (OSError,ValueError,AttributeError):
        pass
    return True


def current_payload(run):
    try:return json.loads((run/'held_object.json').read_text())
    except (OSError,ValueError) as exc:raise ValueError('当前没有有效的抓取记录') from exc


def may_preopen(run, side):
    if not has_held(run):
        return True
    try:
        held_side = current_payload(run).get('arm', 'left')
    except (ValueError, AttributeError):
        return False
    return side in ('left', 'right') and held_side in ('left', 'right') and side != held_side


def begin_grasp_opening(run,arm):
    if not has_held(run):return
    held=current_payload(run)
    if held.get('arm','left')==arm:
        from .task_pause import archive_held
        archive_held(run)


def release_payload(run,plan,open_gripper):
    path=run/'held_object.json'
    parent=plan.get('parent_plan_id') or plan.get('grasp_plan_id')
    if parent and (not path.exists() or json.loads(path.read_text()).get('plan_id')!=parent):
        raise ValueError('放置引用的抓取已更新，请使用最近一次抓取重新规划放置')
    atomic_json(path,dict(status='uncertain',plan_id=plan['plan_id'],arm=plan.get('arm'),
                          grasp_plan_id=plan.get('grasp_plan_id'),reason='松爪结果尚未确认'))
    open_gripper()
    path.unlink()


def empty_pick(cursor):
    """Latest taking step owns the placement decision, even across passive steps."""
    if 'pick_empty' in cursor.metadata:return cursor.metadata['pick_empty'] is True
    last=cursor.metadata.get('cleanup_result',{})
    index=last.get('index')
    if not isinstance(index,int) or not 0<=index<cursor.index or last.get('picked') is not None:return False
    return not any(row['kind'] in ('grasp','cleanup') for row in cursor.record['steps'][index+1:cursor.index])


class ActionPayload:
    """Observe only outgoing commands for the hand carrying this item."""
    def __init__(self,run,receipt,current):
        from .arm_selection import gripper_name
        from control_center_joint_control.joint_definitions import JOINT_LIMITS
        self.path=run/'held_object.json'
        self.receipt=receipt
        side=receipt.get('arm','left')
        self.jaw=gripper_name(side)
        self.field=side+'_gripper_target_joints_position'
        self.start=float(current[self.jaw])
        self.open=float(JOINT_LIMITS[self.jaw][0])
        self.uncertain=False
        self.open_sent=False
        self.open_seen=False

    def before_output(self,packet):
        if not packet.get(self.field):return
        target=float(packet[self.field][0])
        if target>=self.start-1.:return
        if not self.uncertain:
            atomic_json(self.path,{**self.receipt,'status':'uncertain','reason':'示教动作已下发持物侧松爪指令'})
            self.uncertain=True
        if target<=self.open+1.:self.open_sent=True

    def observe(self,current):
        if self.open_sent and float(current.get(self.jaw,float('inf')))<=self.open+2.:
            self.open_seen=True

    def complete(self):
        if self.open_seen:
            saved=current_payload(self.path.parent)
            if saved.get('plan_id')==self.receipt['plan_id'] and saved.get('status')=='uncertain':
                self.path.unlink();return True
        return False
