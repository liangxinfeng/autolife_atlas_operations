"""Read-only startup check with no hardware or task session."""
import json
import os
from pathlib import Path
from .bundle_layout import bundle_root, location
from .perception import model_paths
from .runtime_config import load_config

def main():
    root = bundle_root()
    cfg = load_config(root)
    paths = model_paths(cfg,root)
    for key in ('urdf_path','teaching_urdf_path','gripper_width_calibration','vendor_control_config'):
        if not Path(cfg[key]).is_file():
            raise FileNotFoundError(cfg[key])
    flows=json.loads(location(root,'data/task_flows.json').read_text())
    # Exercise the actual entry-point dependencies without connecting any driver.
    from .app import Window
    from control_center_module_lease import claim
    from control_center_joint_control.measured_feedback import measured_positions
    from control_center_navigation.srv import ListWaypoints, NavigateToPoseRefined
    from autolife_robot_sdk.utils.kdl_ik_solver import KdlSolver
    from transformers import AutoProcessor
    print(f'Atlas 作业中枢 · {root}')
    print(f"本机编号 {cfg['robot_id']}，通信域 {os.environ.get('ROS_DOMAIN_ID', '0')}，原厂配置 {os.environ.get('AUTOLIFE_CONFIG_DIR', '')}")
    print(f"SDK {os.environ.get('AUTOLIFE_SDK_ENVIRONMENT') or os.environ.get('AUTOLIFE_NATIVE_LIB_DIR', '')}")
    print(f"导航包 {os.environ.get('NAVIGATION_ROOT', '')}；窗口、关节反馈、视觉和 IK 接口可加载。")
    print(f'配置、机器人模型和 {len(paths)} 项视觉资源可读；任务 {len(flows)} 套。')

if __name__ == '__main__':
    main()
