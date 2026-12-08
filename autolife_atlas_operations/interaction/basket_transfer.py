"""Ground a transfer instruction and plan its grasp and release in the base frame."""
import json
import math
import re

import cv2
import numpy as np

from .transfer_request import ItemUnavailable
from ..qwen_rules import ask, obj, either, BOX, TEXT
from ..visual_box_selection import segment_boxes


def transfer_objects(instruction, interpret=None):
    """Read the pickup and destination descriptions without an object vocabulary."""
    text = instruction.strip().strip('。！？!?.')
    if re.search(r'不要|不用|别把|禁止|然后|再把|再将', text):
        raise ValueError('每个物体交互步骤请填写一条要执行的入容器指令')
    text = re.sub(r'^(?:我想要?|我希望|请|帮我|麻烦|你|机器人|先|把|将|拿起|捡起|抓起|夹起|抓取|夹取|拿|拾起)+', '', text)
    match = re.fullmatch(r'(.+?)(?:放置到|放置于|放置在|放置进|放置入|放置|放进去|放进|放到|放入|放回|放在|装进|装入|投入|投进|丢进|丢到|扔进|扔到|送入|移入|移到|收入|归入|入)(.+)', text)
    if match is None:
        if interpret is not None:
            return interpret(text)
        raise ValueError('请写明要抓的物品和接收容器，例如“水瓶入篮”或“把纸团放进蓝色篮子”')
    item = match[1].strip(' ，,、')
    container = re.sub(r'(?:里面|之中|里边|内部|里|内|中)$','',match[2].strip()).strip()
    if not item or not container:
        raise ValueError('交互指令缺少物品或接收容器')
    return item, container if container!='篮' else '篮子'


def locate(perception, frame, instruction):
    qwen = perception.qwen
    qwen.start()
    ok, jpeg = cv2.imencode('.jpg', frame['image'])
    if not ok:
        raise ValueError('无法编码当前画面')
    def nullable(schema):
        return {'anyOf': [schema, {'type': 'null'}]}
    def interpret(text):
        # Unusual word order goes through the same local VLM. Never infer an unstated action from the image.
        prompt = ('Extract roles ONLY from this user request: '+json.dumps(text,ensure_ascii=False)
                  +'. For a request to put one item into a container, copy the pickup and receiving '
                  'descriptions from the request, preserving attributes. For other tasks return two nulls. '
                  'Do not add objects or actions from the photo.')
        raw, finish = ask(qwen.endpoint,prompt,jpeg.tobytes(),90,obj(pickup=nullable(TEXT),destination=nullable(TEXT)))
        roles = json.loads(raw) if finish=='stop' else {}
        if not all(isinstance(roles.get(k),str) and roles[k].strip() for k in ('pickup','destination')):
            raise ValueError('当前支持将一件物品放入敞口容器，请写明物品和接收容器')
        return roles['pickup'].strip(), roles['destination'].strip()
    item, container = transfer_objects(instruction,interpret)
    schema = obj(item_name=TEXT, item=nullable(BOX), container_name=TEXT,
                 container=nullable(BOX), grip=either('pinch','body'))
    prompt = (
        'Find the requested pickup object and the open receiving container in this photograph. '
        'Pickup description: '+json.dumps(item,ensure_ascii=False)+'. Receiving container: '
        +json.dumps(container,ensure_ascii=False)+'. Respect all color and position modifiers. '
        'Give each visible object a short name in Chinese and its tight whole-object bounding box '
        '[left,top,right,bottom] on 0..1000. Return null for any missing object. '
        'For waste, pick one visibly discarded scrap or wrapper; preserve intact belongings, towels '
        'and unopened supplies. A container cannot be its own pickup. Use pinch for soft cloth '
        'and thin scraps, body for gripping a rigid item such as a bottle around its middle.')
    raw, finish = ask(qwen.endpoint, prompt, jpeg.tobytes(), 200, schema)
    if finish != 'stop':
        raise ValueError('物体交互定位结果不完整')
    reply = json.loads(raw)
    coords = {}
    for name in ('item', 'container'):
        if reply.get(name) is None:
            raise ValueError(f'{instruction} · 画面未找到所指物品、容器或可见开口')
        xy = np.asarray(reply[name], dtype=float)
        if xy.shape != (4,) or not np.isfinite(xy).all() or np.any((xy < 0) | (xy > 1000)):
            raise ValueError(f'{instruction} · 视觉结果缺少有效坐标')
        if np.any(xy[2:] <= xy[:2]):
            raise ValueError(f'{instruction} · 物体框无效')
        coords[name] = xy / 1000
    coords.update(item_name=reply['item_name'], container_name=reply['container_name'], grip=reply['grip'])
    return verify_item(perception, frame, coords, item, instruction)


def verify_item(perception, frame, coords, item, instruction):
    qwen = perception.qwen
    # Check the selected item in isolation. The full image supplies position and container context.
    h,w = frame['image'].shape[:2]
    left,top,right,bottom = coords['item']*[w,h,w,h]
    margin = .15*max(right-left,bottom-top)
    crop = frame['image'][max(0,int(top-margin)):min(h,math.ceil(bottom+margin)),
                          max(0,int(left-margin)):min(w,math.ceil(right+margin))]
    detail = cv2.resize(crop,None,fx=320/max(crop.shape[:2]),fy=320/max(crop.shape[:2]))
    appearance = re.sub(r'^(?:在)?(?:桌面上|桌子上|桌上|画面[左右]侧|[左右][边侧]|靠窗|靠门)(?:的)?','',item) or item
    verify = ('Name the main object visible in this close-up in Chinese. Does it match the requested '
              'item '+json.dumps(appearance,ensure_ascii=False)+'? Judge physical identity here; position '
              'was specified in the original photograph. For a request for garbage, crumpled used tissue, '
              'paper scraps and torn wrappers qualify; intact belongings do not. Choose pinch for thin '
              'or soft material, body for rigid containers and bottles.')
    raw, finish = ask(qwen.endpoint,verify,cv2.imencode('.jpg',detail)[1].tobytes(),65,
                      obj(visible=TEXT,match=either('yes','no'),grip=either('pinch','body')))
    checked = json.loads(raw) if finish=='stop' else {}
    if finish!='stop': raise ValueError('局部识别结果未完整返回')
    if checked.get('match')!='yes' or not str(checked.get('visible','')).strip():
        raise ItemUnavailable(f'{instruction} · 所选区域未确认匹配所指物品')
    coords.update(item_name=checked['visible'],grip=checked['grip'])
    return coords


def surface(mask, frame, camera, cfg):
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.nonzero(mask)
    z = frame['depth'][y, x].astype(float) * cfg['depth_scale_m']
    low, high = cfg['depth_range_m']
    keep = np.isfinite(z) & (z >= low) & (z <= high)
    if not keep.any():
        raise ValueError('目标掩膜内无实测深度')
    uv = np.column_stack((x[keep], y[keep]))
    rays = cv2.undistortPoints(uv.astype(float)[:, None], frame['K'], frame['D']).reshape(-1, 2)
    xyz = np.column_stack((rays * z[keep, None], z[keep])) @ camera[:3, :3].T + camera[:3, 3]
    return uv, xyz


def destination(frame, camera, cfg, item, basket, grip='pinch'):
    """Measure the rim and item bottom; the grasp planner owns the contact point."""
    if item.shape != frame['depth'].shape or basket.shape != item.shape:
        raise ValueError('彩色分割与配对深度尺寸不同')
    if np.count_nonzero(item & basket) > .45 * min(item.sum(), basket.sum()):
        raise ItemUnavailable('物品与容器的分割明显重叠')
    try:
        _, cloud = surface(item, frame, camera, cfg)
    except ValueError as exc:
        raise ItemUnavailable(str(exc)) from exc
    _, container = surface(basket, frame, camera, cfg)
    rim = container[container[:,2] >= np.percentile(container[:,2],88), :2]
    hull = cv2.convexHull(rim.astype(np.float32))
    m = cv2.moments(hull)
    if m['m00'] <= 0:
        raise ValueError('实测篮沿无法确定篮口')
    xy = np.median(cloud[:,:2], axis=0)
    if cv2.pointPolygonTest(hull,tuple(map(float,xy)),False)>0:
        raise ItemUnavailable('所选物品已在容器开口投影内')
    # Width is measured across the bottle body, excluding the neck and edge returns.
    band = None
    if grip == 'body':
        ray=xy-camera[:2,3]
        along=cloud[:,:2]@(ray/max(np.linalg.norm(ray),1e-9))
        lo,hi=np.percentile(along,[25,75])
        margin=1.5*max(hi-lo,.004)
        cloud=cloud[(along>=lo-margin)&(along<=hi+margin)]
        z = cloud[:,2]; mid = np.median(z)
        core = cloud[np.abs(z-mid) <= max(.015,.15*np.ptp(z)), :2]
        if len(core) >= 2:
            band = core[::max(1,len(core)//256)]
    return dict(grip=grip,body_xy=band,hull=hull,mouth=np.array([m['m10']/m['m00'],m['m01']/m['m00'],np.percentile(container[:,2],96)]),
                bottom=float(np.percentile(cloud[:,2],5)))


def observe(perception, frame, camera, cfg, instruction, store, candidate=None):
    from ..core import crop_object, match
    from ..grounded_sam2 import normalize_prompt
    coords = (locate(perception, frame, instruction) if candidate is None else
              verify_item(perception, frame, candidate, candidate['item_name'], instruction))
    layers = segment_boxes(perception, frame, [coords['item'], coords['container']])
    if isinstance(layers[0], ValueError):
        raise ItemUnavailable(str(layers[0])) from layers[0]
    for layer, label in zip(layers, (coords['item_name'], coords['container_name'])):
        if isinstance(layer, ValueError):
            raise layer
        perception.counter += 1
        layer.update(name=label, id=perception.counter)
    item, basket = layers
    crop = crop_object(frame['image'], item['mask'])
    feature = perception.embed([crop])[0]
    found = match(feature, store.products, cfg['match_threshold'], cfg['match_margin'])
    product = next((p for p in store.products if p['id']==found['id']),None)
    try:
        label=normalize_prompt(coords['item_name'])
    except ValueError:
        label=coords['item_name']
    item.update(crop=crop, feature=feature, product=product, semantic_label=label)
    return layers, coords['grip']
