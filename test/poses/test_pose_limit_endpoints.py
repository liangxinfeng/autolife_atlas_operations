import math
from types import SimpleNamespace

import numpy as np
import pytest

from autolife_atlas_operations.pose_gripper_intent import publish_pose
from autolife_atlas_operations.teaching_motion import curve
from autolife_atlas_operations.teaching_trajectory import build, evaluate
from control_center_joint_control.joint_definitions import GRIPPER_JOINTS, JOINT_LIMITS


@pytest.mark.parametrize("bound", [0, 1])
def test_limit_positions_pass_output_checks(bound):
    # Planned gripper positions at the preceding keyframe on robot 348.
    fraction = .15 if bound == 0 else .85
    start = {n: lo + (hi - lo) * fraction for n, (lo, hi) in JOINT_LIMITS.items()}
    start.update(Joint_Left_Gripper=144.92833251953124,
                 Joint_Right_Gripper=144.74474487304695)
    target = {n: limits[bound] for n, limits in JOINT_LIMITS.items()}
    record = {"keyframes": [{"joints_deg": target, "hold_sec": 0., "transition_sec": 20.}]}
    _, (segment,) = build(record, start)
    state = {"record": {"groups": ["grippers"]}, "commanded_values": {}}
    published = []
    node = SimpleNamespace(_gripper_pub=None, _publish_vendor=lambda pub, q: published.append(q))
    samples = [*np.linspace(0., 1., 101), .9999999, math.nextafter(1., 0.), 1.]
    for u in samples:
        for q in (evaluate(segment, u), curve(start, target, u)):
            assert all(min(start[n], target[n]) <= v <= max(start[n], target[n])
                       for n, v in q.items())
            publish_pose(node, lambda *args: None, state, q, {})
            if u == 1.:
                assert q == target
    assert len(published) == 2 * len(samples)
    assert state["commanded_values"] == {n: target[n] for n in GRIPPER_JOINTS}


@pytest.mark.parametrize("invalid", [9.999, 360.001, float("nan")])
def test_invalid_jaw_command_is_rejected_before_any_output(invalid):
    desired = {n: 10. for n in GRIPPER_JOINTS}
    desired["Joint_Left_Gripper"] = invalid
    with pytest.raises(ValueError, match="Joint_Left_Gripper"):
        publish_pose(None, lambda *args: pytest.fail("unexpected body output"),
                     {"record": {"groups": ["grippers"]}}, desired, {})
