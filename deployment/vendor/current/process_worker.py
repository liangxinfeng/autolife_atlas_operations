
def run_arm_joint_space_control(TOPIC_NODE_ID, config, shared_state_manager, arm_joint_init_complete, shutdown_event):
    from autolife_robot_arm.arm_vr_control_service import arm_joint_space_control
    arm_joint_space_control(TOPIC_NODE_ID, config, shared_state_manager, arm_joint_init_complete, shutdown_event)


def run_mod_motor_mp_control(TOPIC_NODE_ID, config, shared_state_manager, mod_names, publish_whole_body, shutdown_event):
    import sys
    sys.path.insert(0, '/home/ubuntu/ros2_ws/arm_extension')
    from autolife343_ext.feedback import install
    install(mod_names, TOPIC_NODE_ID)
    from autolife_robot_arm.arm_vr_control_service import mod_motor_mp_control
    mod_motor_mp_control(TOPIC_NODE_ID, config, shared_state_manager, mod_names, publish_whole_body, shutdown_event)


def run_stability_process(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event, stability_control_enabled=True):
    from autolife_robot_arm.arm_vr_control_service import stability_process
    stability_process(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event, stability_control_enabled)


def run_arm_action_control(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event):
    from autolife_robot_arm.arm_vr_control_service import arm_action_control
    arm_action_control(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event)


def run_gv_task_space_control(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event):
    from autolife_robot_arm.gv_vr_control_service import gv_task_space_control
    gv_task_space_control(TOPIC_NODE_ID, config, shared_state_manager, shutdown_event)
