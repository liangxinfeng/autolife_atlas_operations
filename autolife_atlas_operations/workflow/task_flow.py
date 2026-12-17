"""Small serial workflow protocol. A failed step never advances the cursor."""
from copy import deepcopy
import uuid
import math
from .task_runtime import TaskRuntime

KINDS = {'navigate': '导航', 'grasp': '抓取', 'cleanup': '自动清理桌面', 'place': '放置', 'interact':'物体交互', 'action': '示教动作', 'dispose':'自动丢垃圾', 'base':'底盘定量', 'tts':'语音播报'}


def full_record(record):
    from control_center_joint_control.action_library import normalize_action_record
    from control_center_joint_control.joint_definitions import ALL_JOINTS, GROUP_ORDER, JOINT_LIMITS
    if set(record.get('groups', [])) != set(GROUP_ORDER):
        raise ValueError('动作必须记录全部关节，请在示教动作页重新记录')
    for frame in record.get('keyframes', []):
        values = frame.get('joints_deg', {})
        if set(values) != set(ALL_JOINTS): raise ValueError('关键帧缺少全身关节，未自动补零')
        for name, value in values.items():
            lo, hi = JOINT_LIMITS[name]
            if not math.isfinite(float(value)) or not lo <= float(value) <= hi:
                raise ValueError('关键帧关节超限：' + name)
    result=normalize_action_record(record)
    if 'transfer_arm' in record:
        if record['transfer_arm'] not in ('left', 'right'):
            raise ValueError('入篮执行手臂无效')
        result['transfer_arm'] = record['transfer_arm']
        if 'transfer_budget' in record:
            from .grasp_speed import motion_budget
            if not isinstance(record['transfer_budget'],dict):
                raise ValueError('交互运动速度配置无效')
            result['transfer_budget']=motion_budget(record['transfer_budget'])
    if 'trajectory' in record:
        from .teaching_track import check_hash
        meta=record['trajectory'];indices=meta['indices'];speeds=meta['speeds']
        if len(indices)!=len(result['keyframes']) or len(speeds)!=len(indices) or len(indices)<2:
            raise ValueError('连续轨迹的编辑节点与录制引用不匹配')
        if indices!=sorted(set(indices)) or indices[0]!=0 or any(type(i) is not int or not 0<=i<=15000 for i in indices):
            raise ValueError('连续轨迹节点顺序不正确')
        if any(not math.isfinite(float(v)) or not 25<=float(v)<=150 for v in speeds):raise ValueError('连续轨迹速度无效')
        if result['loop_count']!=1:raise ValueError('连续轨迹需要在任务流程中重复调用，不能改为内部循环')
        minimums=meta.get('minimums',[.2]*len(indices))
        if len(minimums)!=len(indices) or any(not math.isfinite(float(v)) or not .2<=float(v)<=30 for v in minimums):raise ValueError('轨迹最短时间无效')
        result['trajectory']=dict(sha256=check_hash(meta['sha256']),indices=list(indices),speeds=list(map(float,speeds)),minimums=list(map(float,minimums)))
        if meta.get('disposal_hold'):
            from .disposal import normalize_hold
            result['trajectory']['disposal_hold']=normalize_hold(meta['disposal_hold'])
        if 'timing' in meta:
            if meta['timing'] not in ('recorded','interaction'):raise ValueError('连续轨迹时序模式无效')
            result['trajectory']['timing']=meta['timing']
        if 'entry_gripper_hold' in meta:
            from control_center_joint_control.joint_definitions import GRIPPER_JOINTS
            hold=meta['entry_gripper_hold']
            if any(n not in GRIPPER_JOINTS or not math.isfinite(float(v)) or not JOINT_LIMITS[n][0]<=float(v)<=JOINT_LIMITS[n][1] for n,v in hold.items()):raise ValueError('持物开度无效')
            result['trajectory']['entry_gripper_hold']=dict(hold)
    if record.get('keep_grippers_at'):
        keep=record['keep_grippers_at']
        if 'trajectory' in record or any(type(i)!=int or not 0<=i<len(result['keyframes']) for i in keep):
            raise ValueError('保持夹爪的姿态编号无效')
        result['keep_grippers_at']=sorted(set(keep))
    if record.get('bound_arm'):
        if record['bound_arm'] not in ('left','right','both'):raise ValueError('动作绑定手臂无效')
        result['bound_arm']=record['bound_arm']
    if record.get('visual_bindings'):
        from .visual_reference import record_bindings
        result['visual_bindings']=record_bindings(record)
    if record.get('retarget_arm'):
        if record['retarget_arm'] not in ('left','right'):raise ValueError('镜像手臂无效')
        result['retarget_arm']=record['retarget_arm']
    return result


def validate(record):
    rows = record.get('steps', [])
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError('流程需要1～100个步骤')
    result = []
    for row in rows:
        kind = row.get('kind'); target = str(row.get('target', '')).strip()
        if kind not in KINDS: raise ValueError('不支持的任务类型')
        if kind=='cleanup':target='当前桌面'
        if kind=='interact' and (not isinstance(row.get('target'),str) or not target):
            raise ValueError('请填写物体交互指令，例如把水瓶放进篮子')
        if kind=='dispose':target='自动丢垃圾'
        if kind not in ('place','base') and not target: raise ValueError('请填写航点、物品或动作名称')
        if len(target) > (500 if kind=='tts' else 160): raise ValueError('名称过长')
        from .step_posture import normalize
        item=dict(kind=kind,target=target);posture=normalize(row.get('posture'))
        if kind=='interact':
            posture=None
            if row.get('interaction_correction') is True:item['interaction_correction']=True
        if kind=='cleanup' and row.get('dual_arm') is True:
            item['dual_arm']=True
        if kind=='cleanup' and row.get('tables'):
            from .table_visits import locations
            item['tables']=locations(row)
        if kind=='dispose' and row.get('bin_waypoint'):
            name=row['bin_waypoint']
            if not isinstance(name,str) or not name.strip() or len(name)>160:raise ValueError('丢垃圾航点无效')
            item['bin_waypoint']=name
        if (item.get('tables') or item.get('bin_waypoint')) and row.get('navigation_map'):
            from .bundle_layout import navigation_map_path
            item['navigation_map']=navigation_map_path(row['navigation_map'])
        if kind=='dispose':
            from .disposal import options
            item.update(options(row));posture=None
        if kind=='grasp':
            policy=row.get('missing_target','required')
            if policy not in ('required','skip','wait'):raise ValueError('抓取缺失目标处理方式无效')
            if policy!='required':item['missing_target']=policy
        if kind=='tts':
            posture=None
            required=row.get('required', False)
            if type(required) is not bool:raise ValueError('播报必需标记无效')
            item['required']=required
        if kind=='action' and row.get('action_speed_percent') is not None:
            from .action_speed import percent
            item['action_speed_percent']=percent(row['action_speed_percent'])
        if kind=='action' and row.get('execution_arm','original')!='original':
            if row['execution_arm'] not in ('left','right'):raise ValueError('执行手臂无效')
            item['execution_arm']=row['execution_arm']
        if posture and posture['body_mode']=='recorded' and kind!='action':
            raise ValueError('沿用动作记录高度仅用于示教动作步骤')
        if kind=='base':
            from .base_sequence import normalize as base_normalize
            item['base']=base_normalize(row.get('base'));item['target']='底盘定量动作'
        if posture is not None:item['posture']=posture
        result.append(item)
    value=dict(version=1,steps=result)
    if record.get('auto_loop') is True:value['auto_loop']=True
    return value


class Cursor(TaskRuntime):
    def __init__(self, record, **kwargs):
        super().__init__(validate(record), **kwargs)

    def stop(self, reason):
        self.wait(reason)

    def retry(self, *, confirmed=True):
        # Explicit legacy caller retries remain confirmed; automatic callers
        # must opt in to the no-side-effect policy with confirmed=False.
        super().retry(confirmed=confirmed)


def select_instance(items, target, products):
    return select_candidates(items, target, products)[0]


class TargetNotVisible(ValueError):
    """A fresh task scan can recover without repeating any physical step."""


def select_candidates(items, target, products, semantic=False):
    from .auto_grasp import rank_candidates
    product_ids = {p['id'] for p in products if p['name'] == target}
    matches = items if semantic else [v for v in items if v.get('product_id') in product_ids or v.get('name') == target]
    if not matches: raise TargetNotVisible('未识别到任务目标：' + target)
    return rank_candidates(matches)


def validate_navigation_step(command, context):
    """Bind a base navigation request to the selected task step and map."""
    run_id = context.get('run_id', '')
    try:
        base_leg,separator,_=command['leg'].partition('@')
        prefix, index = base_leg.split(':'); index = int(index)
        rows = validate(context['record'])['steps']
        if not 0 <= index < len(rows): raise ValueError()
        row = rows[index]
        if (prefix != run_id or command.get('run_id') != run_id or
                command.get('map') != context.get('map')): raise ValueError()
        name=command.get('name');pose=command.get('return_pose')
        dock=command.get('return_dock')
        if dock is not None and (row['kind']!='cleanup' or pose is not None or
                dock!=(context.get('site_navigation') or {}).get('return_dock')):raise ValueError()
        if row['kind']=='navigate' and not separator and name==row['target'] and pose is None:return
        intent=context.get('site_navigation') or {}
        if (context.get('retry_index')!=index or intent.get('leg')!=command['leg']
                or intent.get('name')!=name or intent.get('return_pose')!=pose or intent.get('return_dock')!=dock):raise ValueError()
        from .table_visits import POSE_GOAL,valid_pose
        if row['kind']=='cleanup':
            if pose is None and name in row.get('tables',[]):return
            if not row.get('tables') and name==POSE_GOAL and valid_pose(pose):return
        if row['kind']=='dispose' and name==row.get('bin_waypoint') and name and pose is None:return
        raise ValueError()
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('导航请求与本轮任务快照不一致') from exc
