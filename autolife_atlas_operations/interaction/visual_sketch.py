"""Image-space hints shared by contact and destination grounding. No robot I/O."""
import base64
import json
import math
import re
import cv2
import numpy as np

from requests import RequestException

from ..qwen_rules import TEXT, array, ask, either, obj


MOTION_LABELS = {
    'approach': '接近', 'grasp': '夹持', 'press': '按压', 'rotate': '绕轴转动',
    'move': '移动', 'release': '释放', 'retreat': '撤离',
}
_COORDINATE = dict(type='integer', minimum=0, maximum=1000)
_POINT = array(_COORDINATE, 2)
_PATH_MINIMUM = dict(approach=2, grasp=1, press=2, rotate=3, move=2, release=1, retreat=2)
_SEGMENTS = [
    obj(motion=either(*motions), reference=TEXT, goal=TEXT,
        points={'anyOf': [dict(array(_POINT), minItems=minimum, maxItems=maximum),
                          dict(array(_POINT), maxItems=0)]})
    for motions, minimum, maximum in (
        (('approach', 'press', 'move', 'retreat'), 2, 6), (('grasp', 'release'), 1, 1)
    )
]
_ARC = obj(pivot=_POINT, start=_POINT, direction=either('clockwise','counterclockwise'),
           sweep_deg=dict(type='integer', minimum=1, maximum=180))
_ROTATION = obj(reference=TEXT, goal=TEXT, arc={'anyOf': [_ARC, dict(type='null')]},
                points={'anyOf': [dict(array(_POINT), minItems=3, maxItems=6),
                                  dict(array(_POINT), maxItems=0)]})
_SEGMENTS.append(obj(motion=either('rotate'), **_ROTATION['properties']))
TRAJECTORY_SCHEMA = obj(target=TEXT, stages=dict(array({'anyOf': _SEGMENTS}), maxItems=10), note=TEXT)
_SELECT_SCHEMA = obj(path=either('two_axes', 'general'))
_DOOR_REFERENCE = re.compile(r'门|把手|手柄|拉手|闩|door|handle|lever|latch', re.IGNORECASE)
_NULLABLE_POINT = {'anyOf': [_POINT, dict(type='null')]}
_TWO_AXES_SCHEMA = obj(target=TEXT, approach=dict(array(_POINT), maxItems=6), contact=_NULLABLE_POINT,
                       first=_ROTATION, second=_ROTATION, note=TEXT)
_DIAL_SCHEMA = obj(
    bounds={'anyOf': [array(_COORDINATE, 4), dict(type='null')]},
    start_hour=dict(type='integer', minimum=1, maximum=12),
    direction=either('clockwise', 'counterclockwise'), sweep_deg=dict(type='integer', minimum=1, maximum=180),
)
_DIAL_PROMPT = """Inspect only the requested face-on rotary control in the image. Return bounds of
the whole circular knob [left,top,right,bottom] normalized over the whole image to 0–1000.
Read start_hour on that knob as a clock face. Choose the initial off-center contact near its
current pointer, and the approximate direction and angle to the requested target.
If there is no visible face-on rotary control for this stage, return bounds=null. Instruction: """
_SELECT_PROMPT = """这一条要求是否同时包含①压下杠杆门把手解除门闩，②推或拉铰链门。
如果同时要求两个动作，path填two_axes。旋钮、按钮和单独推门等填general。
例子：先把门把手按下去，再往前把门推开，填two_axes。原话："""
_TWO_AXES_PROMPT = """Draw two successive constrained rotations for this instruction on the given photo.
Use Simplified Chinese for all descriptions. All points are [x,y] normalized over the full image from 0 to 1000.
target is the actual object. contact is the first gripper contact point, at the free end of a door handle.
approach is a short projected path ending at contact. Use [] if it projects to a single point.
Return target empty, contact null and explain in note when the target is not visible.
first describes the initial rotating mechanism (e.g. a lever spindle). For a visible axis facing the
camera specify arc.pivot at the spindle, arc.start at the off-center contact point, direction as seen
by the viewer and an approximate sweep. A lever extending to the left sweeps downward counterclockwise,
and one extending to the right sweeps downward clockwise. Use points=[] when supplying arc.
second describes the subsequent mechanism (e.g. the door hinge), with its distinct axis named in reference.
For a hinge axis in the image plane set arc=null. Give three image path points only if the projected direction
can be inferred from the actual photo. If you cannot locate or project either axis, use points=[] and arc=null
for that stage and explain the uncertainty in note. Describe inferred motion as an image sketch.
Describe only planned actions. Do not claim they already happened.
Instruction: """
TRAJECTORY_PROMPT = """Draw the robot gripper's ordered motion sketch on this specific photo. Output JSON.
Use Simplified Chinese for target, reference, goal and note. Identify the actual target first.
If it is absent, output empty stages and explain in note. List just the necessary actions.
The motion type describes the physical mechanism. To open a hinged door with a lever, use
approach and grasp the lever's free end, rotate about the lever pivot, rotate the door about
its separate hinge axis while keeping contact, then release. These are two rotate stages.
Use press for a straight push button, rotate for a rotary selector, move for a free transfer.
For a free transfer, include the explicit ordered stages approach, grasp, move, release.
First grasp the item being moved, then move it to the destination, then release it.
Treat a basket receiving another object as a destination. Only grasp it when the user asks to move the basket itself.
For all coordinates, use the whole image normalized to 0–1000 with origin at its top left.
For a straight movement, supply at least two distinct points in motion order. For grasp or
release use one contact point. Consecutive phases should share their contact endpoint.
For an axis facing the camera, such as a visible lever pivot or knob, directly draw a preview
arc by giving arc.pivot at the actual center of rotation in the image, arc.start at the
gripper's actual off-center initial contact, direction as seen by the viewer, and an
approximate sweep_deg. The start point must be on the actual rim or lever end, distinct from its pivot.
For a rotary selector starting from the upper mark, start is on the upper rim, not its center.
Then leave points empty. For a door hinge in the image plane, set
arc null. Only give 3 distinct non-collinear points if you can estimate its projected path.
For unobservable geometry, leave points empty and arc null when applicable; explain what is
uncertain in note. This is an image-space sketch, so label inferred motion as approximate.
Describe only planned actions. Do not claim they already happened.
User instruction: """


def parse_trajectory(raw, image_size=(1000, 1000)):
    """Keep the model's geometry in image space and validate the preview contract."""
    try:
        reply = json.loads(raw)
        target, stages, note = (reply[key] for key in ('target', 'stages', 'note'))
        if not isinstance(stages, list) or len(stages) > 10:
            raise ValueError('阶段数量无效')
        if not all(isinstance(value, str) for value in (target, note)):
            raise ValueError('目标或备注格式无效')
        if stages and not target.strip():
            raise ValueError('缺少目标物品')
        if not stages and not note.strip():
            raise ValueError('缺少无法绘制的原因')
        validated = []
        unresolved = []
        for stage in stages:
            motion, reference, goal, points = (stage[key] for key in ('motion', 'reference', 'goal', 'points'))
            if (motion not in MOTION_LABELS or not isinstance(reference, str)
                    or not isinstance(goal, str) or not goal.strip()
                    or not isinstance(points, list) or len(points) > 6):
                raise ValueError('动作阶段格式无效')
            if not all(valid_point(point) for point in points):
                raise ValueError('草图坐标超出画面范围')
            arc = stage.get('arc')
            if arc is not None:
                if motion != 'rotate' or not isinstance(arc, dict):
                    raise ValueError('圆弧参数无效')
                points = projected_arc(arc, image_size)
                if not points:
                    unresolved.append(MOTION_LABELS[motion])
            if points and not path_matches_motion(motion, points):
                points = []
                unresolved.append(MOTION_LABELS[motion])
            clean = dict(motion=motion, reference=reference.strip(), goal=goal.strip(), points=points)
            if arc is not None and points:
                clean['arc'] = arc
            validated.append(clean)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Qwen 草图格式无效：'+str(exc)) from exc
    if unresolved:
        note = '；'.join(filter(None, (note.strip(), '图像投影待确认：' + '、'.join(dict.fromkeys(unresolved)))))
    return dict(target=target.strip(), stages=validated, note=note.strip())


def valid_point(point):
    return (isinstance(point, list) and len(point) == 2
            and all(type(coord) is int and 0 <= coord <= 1000 for coord in point))


def projected_arc(arc, image_size):
    pivot, start, direction, sweep = (arc[key] for key in ('pivot', 'start', 'direction', 'sweep_deg'))
    if (not valid_point(pivot) or not valid_point(start)
            or direction not in ('clockwise', 'counterclockwise')
            or type(sweep) is not int or not 1 <= sweep <= 180):
        raise ValueError('圆弧参数无效')
    width, height = image_size
    dx = (start[0] - pivot[0]) * width
    dy = (start[1] - pivot[1]) * height
    angle = math.radians(sweep) * (1 if direction == 'clockwise' else -1)
    points = []
    for step in np.linspace(0., angle, 6):
        cosine, sine = math.cos(step), math.sin(step)
        point = [round(pivot[0] + (cosine*dx - sine*dy)/width),
                 round(pivot[1] + (sine*dx + cosine*dy)/height)]
        if not valid_point(point):
            return []
        points.append(point)
    return points


def path_matches_motion(motion, points):
    if _PATH_MINIMUM[motion] == 1:
        return len(points) == 1
    distinct = list(dict.fromkeys(map(tuple, points)))
    if len(distinct) < _PATH_MINIMUM[motion]:
        return False
    if motion != 'rotate':
        return True
    (x0, y0), (x1, y1), *rest = distinct
    return any((x1-x0)*(y-y0) != (y1-y0)*(x-x0) for x, y in rest)


def trajectory_layout(raw, image_size):
    """Convert the model's ordered pair of rotation constraints into display stages."""
    try:
        result = json.loads(raw)
        target, note = result['target'], result['note']
        if not isinstance(target, str) or not isinstance(note, str):
            raise ValueError('目标或备注格式无效')
        if not target.strip():
            return parse_trajectory(json.dumps(dict(target='', stages=[], note=note)), image_size)
        first = dict(result['first'], motion='rotate')
        second = dict(result['second'], motion='rotate')
        arc = first.get('arc')
        contact = arc['start'] if arc else result['contact']
        if contact is not None and not valid_point(contact):
            raise ValueError('接触位置无效')
        stages = [
            dict(motion='approach', reference='首次接触点', goal='靠近操作部位', points=result['approach']),
            dict(motion='grasp', reference='首次接触点', goal='接触并保持', points=[contact] if contact else []),
            first,
            second,
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Qwen 双转轴草图格式无效：'+str(exc)) from exc
    return parse_trajectory(json.dumps(dict(target=target, stages=stages, note=note)), image_size)


def refine_dial(qwen, content, command, sketch, image_size):
    rotations = [stage for stage in sketch['stages'] if stage['motion'] == 'rotate']
    if len(rotations) != 1 or rotations[0]['points']:
        return
    stage = rotations[0]
    try:
        raw, finish = ask(qwen.endpoint, _DIAL_PROMPT + command + '\n' + stage['reference'],
                          content, 220, _DIAL_SCHEMA, timeout=(2, 12))
        if finish != 'stop':
            return
        dial = json.loads(raw)
        bounds = dial['bounds']
        if bounds is None:
            return
        left, top, right, bottom = bounds
        if not valid_point([left, top]) or not valid_point([right, bottom]):
            return
        width, height = image_size
        radius = min((right-left)*width, (bottom-top)*height) * .37
        hour = dial['start_hour']
        if radius <= 0 or type(hour) is not int or not 1 <= hour <= 12:
            return
        pivot = [round((left+right)/2), round((top+bottom)/2)]
        angle = math.tau * hour / 12
        start = [round(pivot[0] + radius*math.sin(angle)/width),
                 round(pivot[1] - radius*math.cos(angle)/height)]
        arc = dict(pivot=pivot, start=start, direction=dial['direction'], sweep_deg=dial['sweep_deg'])
        points = projected_arc(arc, image_size)
    except (RequestException, KeyError, TypeError, ValueError):
        return
    if not points or not path_matches_motion('rotate', points):
        return
    stage.update(arc=arc, points=points)
    i = sketch['stages'].index(stage)
    for neighbor, motion, point in ((i-1, 'grasp', start), (i+1, 'release', points[-1])):
        if 0 <= neighbor < len(sketch['stages']) and sketch['stages'][neighbor]['motion'] == motion:
            sketch['stages'][neighbor]['points'] = [point]
    sketch['note'] = '；'.join(filter(None, (
        sketch['note'].replace('、绕轴转动','').replace('图像投影待确认：绕轴转动','').strip('；'),
        '旋转弧由模型复核可见旋钮范围和起始方向后绘制',
    )))


def trajectory_preview(qwen, frame, instruction):
    """Use one frozen RGB view for trajectory grounding and for the operator."""
    instruction = instruction.strip()
    if not instruction:
        raise ValueError('请先输入物体交互指令')
    image = frame['image']
    height, width = image.shape[:2]
    if width > 960:
        image = cv2.resize(image, (960, round(height * 960 / width)), interpolation=cv2.INTER_AREA)
    success, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError('当前相机画面无法编码')
    content = jpeg.tobytes()
    qwen.start()
    command = json.dumps(instruction, ensure_ascii=False)
    two_axes = False
    if _DOOR_REFERENCE.search(instruction):
        selection, selected = ask(qwen.endpoint, _SELECT_PROMPT + instruction, None, 40, _SELECT_SCHEMA,
                                  timeout=(2, 16))
        try:
            two_axes = selected == 'stop' and json.loads(selection)['path'] == 'two_axes'
        except (ValueError, TypeError, KeyError):
            pass
    prompt, schema = (_TWO_AXES_PROMPT, _TWO_AXES_SCHEMA) if two_axes else (TRAJECTORY_PROMPT, TRAJECTORY_SCHEMA)
    raw, finish = ask(qwen.endpoint, prompt + command, content, 1200, schema, timeout=(2, 45))
    if finish != 'stop':
        raise ValueError('Qwen 未完整返回轨迹草图')
    parse = trajectory_layout if two_axes else parse_trajectory
    image_size = image.shape[1], image.shape[0]
    sketch = parse(raw, image_size)
    if not two_axes:
        refine_dial(qwen, content, command, sketch, image_size)
    return dict(**sketch, image=base64.b64encode(content).decode('ascii'),
                frame_id=int(frame['frame_id']), model=qwen.model_name)


def propose(qwen,image,box,instruction,sites=None):
    """Rank visible action sites on a crop and return original image coordinates."""
    h,w=image.shape[:2]
    x,y,r,b=np.clip(np.asarray(box,int),0,[w,h,w,h])
    if x>=r or y>=b:return []
    free_point = sites is None
    if free_point:
        sites=[np.array([[u-.015,v],[u+.015,v]])*[r-x,b-y]
               for v in (.25,.5,.75) for u in (.25,.5,.75)]
    if not len(sites):return []
    marked=cv2.resize(image[y:b,x:r],None,fx=2,fy=2)
    for i,site in enumerate(sites,1):
        a,end=np.rint(np.asarray(site)*2).astype(int)
        cv2.line(marked,a,end,(225,0,225),2)
        at=tuple(np.clip(a+[0,-4],[0,16],[marked.shape[1]-16,marked.shape[0]-1]))
        cv2.putText(marked,str(i),at,0,.65,(0,0,0),4)
        cv2.putText(marked,str(i),at,0,.65,(0,255,255),2)
    ok,jpeg=cv2.imencode('.jpg',marked)
    if not ok:return []
    prompt=(instruction+'。紫线是候选操作位置，数字是对应编号。观察紫线脚下的实际物体和周围空间，'
            '按最适合优先列出确实可用的编号。都不合适时返回空数组。')
    schema=obj(sites=array({'type':'integer','minimum':1,'maximum':len(sites)}))
    if free_point:
        coordinate={'type':'integer','minimum':0,'maximum':1000}
        schema=obj(point={'anyOf':[array(coordinate,2),{'type':'null'}]},**schema['properties'])
        prompt+=' 结合物体进入开口的方向，给出首选松爪点point，使用当前裁剪图[x,y]、0至1000；可位于编号之间。优先开口内部、可竖直进出的可见空位，看不清填null。'
    try:
        raw,finish=ask(qwen.endpoint,prompt,jpeg.tobytes(),100,
            schema,timeout=(2,12))
        if finish!='stop':return []
        reply=json.loads(raw)
        ranked=[(sites[i-1]+[x,y]).tolist() for i in dict.fromkeys(reply['sites'])
                if type(i) is int and 1<=i<=len(sites)]
        if free_point and reply.get('point') is not None:
            point=np.asarray(reply['point'],float)
            if point.shape==(2,) and np.all((point>=0)&(point<=1000)):
                pixel=(point/1000*[r-x,b-y]+[x,y]).tolist()
                ranked.insert(0,[pixel,pixel])
        return ranked
    except (RequestException,ValueError,KeyError,TypeError):return []


def release_point(lines,frame,camera,mouth,hull):
    """Intersect the proposed pixel ray with the measured mouth plane, inside the opening."""
    for line in lines:
        pixel=np.mean(line,axis=0).reshape(1,1,2)
        xy=cv2.undistortPoints(pixel,frame['K'],frame['D']).ravel()
        ray=camera[:3,:3]@np.r_[xy,1.]
        if abs(ray[2])<1e-8:continue
        t=(mouth[2]-camera[2,3])/ray[2]
        p=camera[:3,3]+t*ray
        if t>0 and cv2.pointPolygonTest(hull,tuple(p[:2]),True)>.015:return p
    return mouth
