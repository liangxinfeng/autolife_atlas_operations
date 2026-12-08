"""Turn a transfer request into ordered clauses and select one visible source at a time."""
import json
import re

import cv2
import numpy as np

from ..qwen_rules import BOX, TEXT, array, ask, either, obj


class ItemUnavailable(ValueError):
    """This particular pickup cannot be used before motion is dispatched."""


def clauses(instruction):
    # Keep the original text as context for omitted destinations in later clauses.
    if re.search(r'不要|不用|禁止|别把',instruction):
        raise ValueError('请将要执行的收纳指令单独填写，避免误解否定指令')
    separators = r"然后|接着|随后|最后|之后再|再(?=把|将|放|装|收|拿|夹|抓|处理)|[，,；;]\s*再"
    if instruction.lstrip().startswith('先'):
        separators += '|再'
    parts = [p.strip(" ，,；;。") for p in re.split(separators, instruction)]
    return [p for p in parts if p]


def plural(text):
    return bool(re.search(r"全部|所有|都|每[一件个只]|逐[一件个]|依次|分别|能.{0,8}(?:收纳|归纳|归位|归类|归放)|[和与及、]", text))


def needs_survey(text):
    return len(clauses(text)) > 1 or plural(text) or bool(re.search(r"收纳|归纳|归位|归类|收拾|整理", text))


def remember(box, frame, camera, cfg):
    """Anchor a source in the base frame; retain the image box for sparse depth."""
    h, w = frame['depth'].shape
    xy = np.asarray(box, float) * [w, h, w, h]
    center = (xy[:2] + xy[2:]) / 2
    size = xy[2:] - xy[:2]
    a = np.maximum(0, (center-size*.22).astype(int))
    b = np.minimum([w,h], np.ceil(center+size*.22).astype(int))
    z = frame['depth'][a[1]:b[1],a[0]:b[0]].astype(float)*cfg['depth_scale_m']
    lo, hi = cfg['depth_range_m']
    z = z[(z >= lo) & (z <= hi) & np.isfinite(z)]
    xyz = None
    if z.size:
        ray = cv2.undistortPoints(center.reshape(1,1,2), frame['K'], frame['D']).ravel()
        xyz = (camera[:3,:3] @ (np.r_[ray,1.]*np.median(z)) + camera[:3,3]).tolist()
    return dict(box=list(map(float,box)), xyz=xyz, camera=camera.tolist())


def visited(box, history, frame, camera):
    h,w = frame['depth'].shape
    box = np.asarray(box)
    for entry in history:
        old = np.asarray(entry['box'])
        center = (old[:2]+old[2:])/2
        if entry['xyz'] is not None:
            point = camera[:3,:3].T @ (np.asarray(entry['xyz'])-camera[:3,3])
            if point[2] <= 0: continue
            uv = cv2.projectPoints(point.reshape(1,3),np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0]
            center = uv.ravel()/[w,h]
        elif not np.allclose(camera,entry['camera'],atol=.01):
            continue
        # Two adjacent instances have distinct centers even if their boxes overlap.
        delta = np.abs(center-(box[:2]+box[2:])/2)
        if np.all(delta <= .45*np.minimum(old[2:]-old[:2],box[2:]-box[:2]) + .008):
            return True
    return False


def survey(perception, frame, camera, cfg, instruction, index, history):
    parts = clauses(instruction)
    active = parts[index]
    perception.qwen.start()
    ok,image = cv2.imencode('.jpg',frame['image'])
    if not ok: raise ValueError('无法编码收纳画面')
    schema = obj(items=array(obj(item_name=TEXT,item=BOX,container_name=TEXT,container=BOX)),
                 status=either('ok','uncertain','unsupported'), reason=TEXT)
    prompt = ('当前要做：'+active+'。原指令「'+instruction+'」只用于理解省略的目标容器。'
              '观察桌面，列出当前这一步指定的、仍在容器外的每件物品和对应敞口容器，别把后续步骤混进来。'
              '为每件给出中文名称和完整框，坐标为0至1000的[x1,y1,x2,y2]。同类多件分别列出。'
              '若要求自由整理，只列用途或归属明确的搭配；不动私人物品，不把收纳理解为扔垃圾。'
              '只支持抓一件放入敞口容器。没有剩余候选填空列表，视野不清或目标容器不明确标uncertain，其他动作标unsupported。')
    if history:
        prompt += '本阶段之前尝试过的物品有'+ '、'.join(entry['name'] for entry in history if 'name' in entry)+ '。同名但位于其他位置的独立物品仍须列出。'
    raw,finish=ask(perception.qwen.endpoint,prompt,image.tobytes(),1200,schema)
    if finish!='stop': raise ValueError('收纳识别结果未完整返回')
    result=json.loads(raw)
    if result['status']=='unsupported': raise ValueError('当前步骤仅支持将物品放入敞口容器：'+result['reason'])
    for row in result['items']:
        for role in ('item','container'):
            box=np.asarray(row[role],float)/1000.
            if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[:2]>=box[2:]) or np.any((box<0)|(box>1)):
                raise ValueError('收纳视觉框无效')
            row[role]=box
        if not row['item_name'].strip() or not row['container_name'].strip():raise ValueError('收纳目标描述为空')
        if not visited(row['item'],history,frame,camera):
            return row,remember(row['item'],frame,camera,cfg),None
    seen_again = bool(result['items']) and any(entry.get('placed') for entry in history)
    note = result['reason'] if result['status']=='uncertain' else ''
    if seen_again and not note:
        note='已操作位置仍被识别为候选，本轮未重复抓取'
    return None,None,note

