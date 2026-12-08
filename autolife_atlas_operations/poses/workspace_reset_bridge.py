"""全身复位专用入口：沿用正式姿态控制接口，不继承标定工具的禁用规则。

只由已检查的全身复位执行进程调用；ROS上的标定动作入口仍不开放。
"""
import json
from control_center_joint_control.joint_bridge import JointBridge
from control_center_joint_control.joint_definitions import GROUPS,group_joint_names
from std_srvs.srv import SetBool
from std_msgs.msg import String
from .pose_execution_bridge import make_bridge

def make_reset_bridge(base,context):
    class WorkspaceBridge(base):
        def _publish_vendor(self,publisher,payload):
            side=getattr(context,'recovery_arm',None)
            if side:
                if publisher is getattr(self,'_gripper_pub',None):return
                if publisher is getattr(self,'_whole_body_pub',None):
                    key=GROUPS[side+'_arm']['command_key']
                    if key not in payload:return
                    payload={key:payload[key]}
            return super()._publish_vendor(publisher,payload)

        def enable_workspace_body(self):
            return JointBridge._set_leg_waist_enabled(self,SetBool.Request(data=True),SetBool.Response())
        def start_workspace_reset(self,token,record):
            if not getattr(self,'teaching_sync_verified',False):
                raise ValueError('全身复位位置SYNC尚未就绪')
            if not str(token).startswith('workspace-reset-'):raise ValueError('全身复位调用来源无效')
            if getattr(context,'recovery_arm',None):
                group=context.recovery_arm+'_arm'
                names=group_joint_names(group)
                record=dict(record,groups=[group],keyframes=[
                    dict(f,joints_deg={n:f['joints_deg'][n] for n in names}) for f in record['keyframes']])
            JointBridge._on_action_command(self,String(data=json.dumps(dict(command='start',name=token,action=record))))
    return make_bridge(WorkspaceBridge,context)
