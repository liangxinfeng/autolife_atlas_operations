"""Ground a transfer instruction and plan its grasp and release in the base frame."""
import base64
import json
import math
import re

import cv2
import numpy as np

from .transfer_request import ItemUnavailable,box_coverage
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
    # A single-target scene query has already grounded identity and material together.
    if coords.get('scene_grip') in ('pinch','body') and coords.get('item_name'):
        return dict(coords,grip=coords['scene_grip'])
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
    if coords.get('exclude'):
        verify+=' Return match=no for any pickup matching this explicit exclusion: '+json.dumps(coords['exclude'],ensure_ascii=False)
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


def reference_photo(crop):
    scale=min(1.,160/max(crop.shape[:2]))
    photo=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),interpolation=cv2.INTER_AREA)
    ok,data=cv2.imencode('.jpg',photo)
    return base64.b64encode(data).decode('ascii') if ok else None


def assess_containment(goal,jpeg,details=None):
    details={} if details is None else details
    prompt=('图中'+json.dumps(goal['item'],ensure_ascii=False)+'与'+json.dumps(goal['container'],ensure_ascii=False)
            +'的空间关系是什么？沿同一件物品的整体轮廓判断：完全落入开口、部分跨在容器边缘，还是整件留在容器外。'
            '物品在容器旁边、前后方或桌上也可判完全在外；高出容器但已稳稳置于内部不算跨边。'
            '用途和材质不决定结果。若遮挡、仍被夹持或多个相似物品无法区分，选无法判断。'
            '先选择结论，再填写与该结论一致的可见依据。完全在外指整件落在该容器外，完全在内指整件已由该容器盛着。'
            '最后给物品和容器各自的紧致边界框，坐标为[左,上,右,下]，范围0到1000。')
    ref=goal.get('reference_photo')
    if ref:
        prompt=('第一张是动作前该物品特写。第二张是动作后全景。先在第二张的整张图中找回与特写外观相符的实物，'
                '包括桌面和容器外，所有框只用第二张图的坐标。无法认回时选无法判断。'+prompt)
    raw,finish=ask(goal['endpoint'],prompt,jpeg,220,obj(结论=either('完全在内','部分在内部分在外','完全在外','无法判断'),物品框=BOX,容器框=BOX,依据=TEXT),
                   timeout=(.6,12),reference=base64.b64decode(ref) if ref else None)
    if finish!='stop':
        details['reason']='视觉回复不完整';return 'unknown'
    reply=json.loads(raw)
    details.update(relation=reply.get('结论'),evidence=str(reply.get('依据',''))[:180])
    item,basket=(np.asarray(reply[key],dtype=float)/1000 for key in ('物品框','容器框'))
    if any(box.shape!=(4,) or not np.all((box>=0)&(box<=1)) or np.any(box[:2]>=box[2:]) for box in (item,basket)):
        details['reason']='模型外框无效';return 'unknown'
    covered=box_coverage(item,basket)
    details['overlap_fraction']=round(float(covered),3)
    details['observed_boxes']=[item.tolist(),basket.tolist()]
    relation=reply.get('结论')
    if relation=='完全在内' and covered>=.85:return 'achieved'
    if relation in ('完全在外','部分在内部分在外'):return 'correctable'
    if relation=='完全在内':
        details['reason']='视觉结论与外露轮廓不一致'
        return 'verify_geometry'
    details['reason']='无法确认同一物品与容器的关系'
    return 'unknown'


def measured_rim(container):
    rim = container[container[:,2] >= np.percentile(container[:,2],88), :2]
    hull = cv2.convexHull(rim.astype(np.float32))
    m = cv2.moments(hull)
    if m['m00'] <= 0:
        raise ValueError('实测篮沿无法确定篮口')
    mouth=np.array([m['m10']/m['m00'],m['m01']/m['m00'],np.percentile(container[:,2],96)])
    return hull,mouth


def container_boundary(uv,cloud,item_mask,rim):
    """Use the visible container body for membership even if a handle defines its highest points."""
    wall=cloud[~item_mask[uv[:,1],uv[:,0]].astype(bool),:2]
    if len(wall)<3:return rim
    lo,hi=np.percentile(wall,[1,99],axis=0)
    wall=wall[np.all((wall>=lo)&(wall<=hi),axis=1)]
    return cv2.convexHull(np.vstack((rim.reshape(-1,2),wall)).astype(np.float32))


def distances_to_boundary(cloud,hull):
    return np.fromiter((cv2.pointPolygonTest(hull,(float(x),float(y)),True)
                        for x,y in cloud[:,:2]),dtype=float,count=len(cloud))


def exterior_patch(frame,camera,cfg,layers,goal):
    """Return a contact for a straddling item, or None to re-grasp a whole outside item normally."""
    item,basket=layers
    if 'observed_boxes' in goal:
        h,w=frame['depth'].shape
        for layer,observed in zip(layers,goal['observed_boxes']):
            box=np.asarray(layer['box'])/[w,h,w,h]
            common=np.maximum(0,np.minimum(box[2:],observed[2:])-np.maximum(box[:2],observed[:2]))
            if np.prod(common)<.35*min(np.prod(box[2:]-box[:2]),np.prod(np.subtract(observed[2:],observed[:2]))):
                raise ItemUnavailable('复核后目标或容器已离开对应区域')
    count,components,stats,_=cv2.connectedComponentsWithStats(item['mask'].astype(np.uint8))
    if count<2:raise ItemUnavailable('未找到连续物品区域')
    component=components==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    uv,xyz=surface(component,frame,camera,cfg)
    container_uv,container=surface(basket['mask'],frame,camera,cfg)
    hull,mouth=measured_rim(container)
    if np.linalg.norm(mouth-goal['mouth'])>.05:
        raise ItemUnavailable('容器已移动或篮沿被遮挡')
    previous=np.asarray(goal['rim'],np.float32).reshape(-1,1,2)
    now=distances_to_boundary(xyz,container_boundary(container_uv,container,component,hull))
    prior=distances_to_boundary(xyz,previous)
    if 'observed_boxes' in goal and np.percentile(np.maximum(now,prior),95)<-.01:
        return None
    if not np.any(now>.005):raise ItemUnavailable('未确认同件物品跨过容器边缘')
    outside=(now<-.025)&(prior<-.025)
    patch=np.zeros_like(item['mask'],dtype=np.uint8)
    u,v=uv[outside].T
    patch[v,u]=1
    count,labels,stats,_=cv2.connectedComponentsWithStats(patch)
    if count<2:raise ItemUnavailable('未找到可分离的外露部分')
    label=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    patch=labels==label
    if not cv2.erode(patch.astype(np.uint8),np.ones((3,3),np.uint8)).any():
        raise ItemUnavailable('外露部分缺乏连续深度')
    y,x=np.nonzero(patch)
    if goal.get('grip')=='body':
        item['body_mask']=component
    item.update(mask=patch,box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
    # Select a measured surface on the accessible portion of the item.
    keep=patch[uv[:,1],uv[:,0]]
    pixels,cloud=uv[keep],xyz[keep]
    if goal.get('grip')=='body':
        center=np.median(cloud,axis=0)
        contact=cloud[np.argmin(np.linalg.norm(cloud-center,axis=1))]
        return (contact-camera[:3,3])@camera[:3,:3]
    u,v=pixels.T
    heights=cloud[:,2]
    # Work on the cropped patch. A local high spot and distance from frayed edges
    # favour a fold without requiring every fabric to have a visible crease.
    xmin,ymin=x.min(),y.min()
    crop=patch[ymin:y.max()+1,xmin:x.max()+1].astype(np.uint8)
    inside=cv2.distanceTransform(np.pad(crop,1),cv2.DIST_L2,5)[1:-1,1:-1]
    u,v=u-xmin,v-ymin
    low,upper=np.percentile(heights,[15,78])
    span=max(upper-low,.008)
    height_map=np.full(crop.shape,np.nan,np.float32)
    height_map[v,u]=heights
    weight=cv2.GaussianBlur(crop.astype(np.float32),(0,0),4)
    mean=cv2.GaussianBlur(np.nan_to_num(height_map),(0,0),4)/np.maximum(weight,1e-6)
    smooth=cv2.medianBlur(np.nan_to_num(height_map,nan=float(np.median(heights))),5)[v,u]
    edge=inside[v,u]
    score=(np.minimum(edge/8,1)-np.abs(smooth-upper)/span
           +np.clip((smooth-mean[v,u])/.012,-1,1)*.4
           -np.minimum(np.abs(heights-smooth)/.004,5))
    contact=cloud[np.argmax(score)]
    return (contact-camera[:3,3])@camera[:3,:3]


def destination(frame, camera, cfg, item, basket, grip='pinch', body_mask=None, release_sites=(), *, holder_contact=None, table_geometry=None):
    """Measure the rim and item bottom; the grasp planner owns the contact point."""
    if item.shape != frame['depth'].shape or basket.shape != item.shape:
        raise ValueError('彩色分割与配对深度尺寸不同')
    try:
        _, cloud = surface(item, frame, camera, cfg)
    except ValueError as exc:
        raise ItemUnavailable(str(exc)) from exc
    offset=None
    geometry=dict(table_geometry or {})
    if table_geometry is not None:
        hull,mouth=table_geometry['hull'],table_geometry['mouth']
    else:
        container_uv, container = surface(basket, frame, camera, cfg)
        hull,mouth=measured_rim(container)
        from .visual_sketch import release_point
        if holder_contact is None:
            preferred=release_point(release_sites,frame,camera,mouth,hull)
            if not np.allclose(preferred,mouth):
                geometry['landings']=[preferred,mouth]
        else:
            # A rim grip is off-centre. Align the observed load with the opening.
            lo,hi=np.percentile(cloud[:,:2],[2,98],axis=0)
            center=(lo+hi)/2
            contact=camera[:3,:3]@holder_contact+camera[:3,3]
            offset=center-contact[:2]
            body=cloud[np.all((cloud[:,:2]>=lo)&(cloud[:,:2]<=hi),axis=1),:2]
            if len(body)<3:raise ItemUnavailable('当前深度不足以确认被搬容器的轮廓')
            outline=cv2.convexHull((body-center+mouth[:2]).astype(np.float32)).reshape(-1,2)
            if any(cv2.pointPolygonTest(hull,(float(x),float(y)),False)<0 for x,y in outline):
                raise ItemUnavailable('按当前可见轮廓无法确认所搬容器能够放入目标开口')
        boundary=container_boundary(container_uv,container,item,hull)
        sample=cloud[::max(1,len(cloud)//256)]
        distances=distances_to_boundary(sample,boundary)
        if np.median(distances)>=-.003:
            raise ItemUnavailable('所选物品已在容器开口投影内或贴近边缘')
        if np.count_nonzero(item & basket) > .45 * min(item.sum(), basket.sum()):
            if np.mean(distances<-.01)<.95:raise ItemUnavailable('重叠区域无法确认独立抓取部位')
    xy = np.median(cloud[:,:2], axis=0)
    # Width is measured across the bottle body, excluding the neck and edge returns.
    band = None
    if grip == 'body':
        if body_mask is not None:
            _,cloud=surface(body_mask,frame,camera,cfg)
        ray=xy-camera[:2,3]
        along=cloud[:,:2]@(ray/max(np.linalg.norm(ray),1e-9))
        lo,hi=np.percentile(along,[25,75])
        margin=1.5*max(hi-lo,.004)
        cloud=cloud[(along>=lo-margin)&(along<=hi+margin)]
        z = cloud[:,2]; mid = np.median(z)
        core = cloud[np.abs(z-mid) <= max(.015,.15*np.ptp(z)), :2]
        if len(core) >= 2:
            band = core[::max(1,len(core)//256)]
    return dict(geometry,grip=grip,body_xy=band,hull=hull,mouth=mouth,payload_xy_from_grip=offset,
                bottom=float(np.percentile(cloud[:,2],5)))


def observe(perception, frame, camera, cfg, instruction, store, candidate=None):
    from ..core import crop_object, match
    from ..grounded_sam2 import normalize_prompt
    coords = (locate(perception, frame, instruction) if candidate is None else
              verify_item(perception, frame, candidate, candidate.get('verify_name',candidate['item_name']), instruction))
    boxes=[coords['item'],coords['container']]
    if 'origin' in coords:boxes.append(coords['origin'])
    layers=segment_boxes(perception,frame,boxes)
    if len(boxes)==3:
        origin=layers.pop()
        if isinstance(origin,ValueError):raise ItemUnavailable('无法分出来源容器') from origin
        if not isinstance(layers[0],ValueError):layers[0]['origin_mask']=origin['mask']
    if isinstance(layers[0], ValueError):
        raise ItemUnavailable(str(layers[0])) from layers[0]
    for layer, label in zip(layers, (coords['item_name'], coords['container_name'])):
        if isinstance(layer, ValueError):
            raise layer
        perception.counter += 1
        layer.update(name=label, id=perception.counter)
    item, basket = layers
    from .visual_sketch import propose
    if not coords.get('rim_pick') and not coords.get('surface_release'):
        basket['release_sites']=propose(perception.qwen,frame['image'],basket['box'],
            f"将{item['name']}放进{basket['name']}。在可见开口内空闲、远离边沿和提手的落点处画短线。")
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
