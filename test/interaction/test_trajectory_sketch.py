import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autolife_atlas_operations.interaction import visual_sketch


def segment(motion, points):
    return dict(motion=motion, reference='把手转轴', goal='下压把手', points=points)


def test_points_remain_normalized_and_missing_geometry_stays_unknown():
    stages = [segment('rotate', [[500, 351], [503, 390], [509, 428]]), segment('rotate', [])]
    reply = dict(target='门把手', stages=stages, note='门铰链待测量')
    assert visual_sketch.parse_trajectory(json.dumps(reply)) == reply
    empty = dict(target='', stages=[], note='画面没有旋钮')
    assert visual_sketch.parse_trajectory(json.dumps(empty)) == empty


def test_degenerate_path_is_reported_without_inventing_geometry():
    straight = [[200, 200], [250, 250], [300, 300]]
    reply = dict(target='把手', stages=[segment('rotate', straight), segment('move', [[20, 30], [20, 30]])], note='')
    parsed = visual_sketch.parse_trajectory(json.dumps(reply))
    assert [s['points'] for s in parsed['stages']] == [[], []]
    assert '绕轴转动、移动' in parsed['note']


def test_expands_model_arc_in_image_aspect_ratio():
    arc = dict(pivot=[500, 500], start=[500, 300], direction='clockwise', sweep_deg=90)
    reply = dict(target='旋钮', stages=[dict(segment('rotate', []), arc=arc)], note='')
    stage = visual_sketch.parse_trajectory(json.dumps(reply), (800, 400))['stages'][0]
    assert stage['arc'] == arc
    assert stage['points'][0] == [500, 300]
    assert stage['points'][-1] == [600, 500]


@pytest.mark.parametrize('point', [[-1, 1000], [0, 1001], [True, 12], [4.1, 70], [12]])
def test_rejects_invalid_pixel_coordinates(point):
    reply = dict(target='旋钮', stages=[segment('rotate', [point])], note='')
    with pytest.raises(ValueError, match='坐标'):
        visual_sketch.parse_trajectory(json.dumps(reply))


def test_preview_uses_same_pixels_for_model_and_operator(monkeypatch):
    reply = dict(target='旋钮', stages=[segment('rotate', [[1, 2], [5, 2], [8, 1]])], note='')
    messages = []

    def ask(endpoint, prompt, content, max_tokens, schema, **kwargs):
        assert endpoint == 'local'
        assert '拧动旋钮' in prompt
        if content is None:
            return '{"path":"general"}', 'stop'
        assert schema is visual_sketch.TRAJECTORY_SCHEMA
        messages.append(content)
        return json.dumps(reply), 'stop'

    monkeypatch.setattr(visual_sketch, 'ask', ask)
    qwen = SimpleNamespace(start=lambda: None, endpoint='local', model_name='test')
    frame = dict(frame_id=41, image=np.zeros((720, 1280, 3), np.uint8))
    result = visual_sketch.trajectory_preview(qwen, frame, '拧动旋钮')
    assert result['frame_id'] == 41
    assert result['stages'] == reply['stages']
    image = base64.b64decode(result['image'])
    assert image == messages[0]
    assert cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR).shape == (540, 960, 3)


def test_truncated_model_reply_cannot_display_a_partial_path(monkeypatch):
    monkeypatch.setattr(visual_sketch, 'ask', lambda *args, **kwargs: ('{}', 'length'))
    qwen = SimpleNamespace(start=lambda: None, endpoint='local', model_name='test')
    frame = dict(frame_id=1, image=np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match='未完整返回'):
        visual_sketch.trajectory_preview(qwen, frame, '拧动旋钮')


def test_separates_lever_and_hinge_and_leaves_unseen_axis_unprojected():
    lever = dict(reference='把手轴', goal='按下把手', points=[],
                 arc=dict(pivot=[500, 500], start=[400, 500], direction='counterclockwise', sweep_deg=30))
    hinge = dict(reference='门铰链轴', goal='沿开门方向推动', points=[], arc=None)
    reply = dict(target='门把手', approach=[[300, 500], [400, 500]], contact=[400, 500],
                 first=lever, second=hinge, note='门铰链运动投影待确认')
    result = visual_sketch.trajectory_layout(json.dumps(reply), (800, 400))
    assert [stage['motion'] for stage in result['stages']] == ['approach', 'grasp', 'rotate', 'rotate']
    assert result['stages'][2]['points'][-1][1] > 500
    assert result['stages'][3]['points'] == []


def test_unresolved_dial_uses_model_confirmed_bounds_and_aligns_contact(monkeypatch):
    dial = dict(bounds=[300, 300, 700, 700], start_hour=12, direction='clockwise', sweep_deg=90)
    monkeypatch.setattr(visual_sketch, 'ask', lambda *args, **kwargs: (json.dumps(dial), 'stop'))
    sketch = dict(stages=[segment('grasp', [[500, 500]]), segment('rotate', []),
                          segment('release', [[500, 500]])], note='')
    visual_sketch.refine_dial(SimpleNamespace(endpoint='local'), b'image', '旋钮', sketch, (800, 400))
    grasp, turn, release = sketch['stages']
    assert turn['arc']['pivot'] == [500, 500]
    assert grasp['points'] == [turn['points'][0]]
    assert release['points'] == [turn['points'][-1]]
    assert turn['points'][0] != turn['points'][-1]
