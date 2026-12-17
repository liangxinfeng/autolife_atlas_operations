"""Ground a transfer instruction and plan its grasp and release in the base frame."""
import base64
import json
import math
import re

import cv2
import numpy as np

from .transfer_request import ItemUnavailable,box_coverage
from . import grip_guide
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
                 container=nullable(BOX), grip=either(*grip_guide.GRIPS))
    prompt = (
        'Find the requested pickup object and the open receiving container in this photograph. '
        'Pickup description: '+json.dumps(item,ensure_ascii=False)+'. Receiving container: '
        +json.dumps(container,ensure_ascii=False)+'. Respect all color and position modifiers. '
        'Give each visible object a short name in Chinese and its tight whole-object bounding box '
        '[left,top,right,bottom] on 0..1000. Return null for any missing object. '
        'For waste, pick one visibly discarded scrap or wrapper; preserve intact belongings, towels '
        'and unopened supplies. A container cannot be its own pickup. Use pinch for loose soft material only.'+grip_guide.GRIP_PROMPT)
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
    if coords.get('scene_grip') in grip_guide.GRIPS and coords.get('item_name'):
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
              'paper scraps and torn wrappers qualify; intact belongings do not. Choose pinch for deformable soft material such as cloth or crumpled sheets, '
              'body for rigid objects, shell for fragile thin-walled vessels.')
    if coords.get('exclude'):
        verify+=' Return match=no for any pickup matching this explicit exclusion: '+json.dumps(coords['exclude'],ensure_ascii=False)
    raw, finish = ask(qwen.endpoint,verify+grip_guide.GRIP_PROMPT+grip_guide.PROMPT,cv2.imencode('.jpg',detail)[1].tobytes(),84,
                      obj(visible=TEXT,match=either('yes','no'),grip=either(*grip_guide.GRIPS),合爪方向=grip_guide.FIELD))
    checked = json.loads(raw) if finish=='stop' else {}
    if finish!='stop': raise ValueError('局部识别结果未完整返回')
    if checked.get('match')!='yes' or not str(checked.get('visible','')).strip():
        raise ItemUnavailable(f'{instruction} · 所选区域未确认匹配所指物品')
    coords.update(item_name=checked['visible'],grip=checked['grip'],grip_advice=grip_guide.advice(checked))
    return coords


def surface(mask, frame, camera, cfg):
    cache = frame.get('_item_surface')
    shared = cache is not None and cache[0] is mask
    if shared and cache[1] is not None:
        return cache[1]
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
    if shared:
        cache[1] = uv, xyz
    return uv, xyz


def reference_photo(crop):
    scale=min(1.,160/max(crop.shape[:2]))
    photo=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),interpolation=cv2.INTER_AREA)
    ok,data=cv2.imencode('.jpg',photo)
    return base64.b64encode(data).decode('ascii') if ok else None


def _marked_review(goal,jpeg,reference):
    """Keep only stable, distinct detections. A new image can invalidate both boxes."""
    boxes=goal['recheck'].get('observed_boxes')
    target=goal.get('receiver_box')
    if not (boxes and reference and goal.get('previous_frame')) or target is None:return
    item,basket=boxes
    if box_coverage(basket,item)>.85 or min(box_coverage(basket,target),box_coverage(target,basket))<.5:return
    def image(data):return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    now,old,ref=map(image,(jpeg,goal['previous_frame'],reference))
    if any(a is None for a in (now,old,ref)) or now.shape!=old.shape:return
    h,w=now.shape[:2]
    def pixels(box):return np.rint(np.asarray(box)*[w,h,w,h]).astype(int)
    x,y,r,b=pixels(item)
    crop=now[y:b,x:r]
    if not crop.size or np.median(cv2.absdiff(crop,old[y:b,x:r]))>18:return
    # A different item sitting inside the same basket is not a successful transfer.
    from scipy.spatial import cKDTree
    palette=cv2.resize(ref,(16,16),interpolation=cv2.INTER_AREA).reshape(-1,3)
    distances=cKDTree(palette).query(crop.reshape(-1,3))[0]
    if np.median(distances)>31:return
    l,t,u,v=pixels(target)
    cv2.rectangle(now,(x-3,y-3),(r+3,b+3),(0,0,255),2)
    cv2.rectangle(now,(l,t),(u,v),(255,0,255),2)
    return cv2.imencode('.jpg',now)[1].tobytes()


def assess_containment(goal,jpeg,details=None):
    details={} if details is None else details
    prompt=('图中'+json.dumps(goal['item'],ensure_ascii=False)+'与'+json.dumps(goal['container'],ensure_ascii=False)
            +'的空间关系是什么？沿同一件物品的整体轮廓判断：完全落入开口、部分跨在容器边缘，还是整件留在容器外。'
            '物品在容器旁边、前后方或桌上也可判完全在外；高出容器但已稳稳置于内部不算跨边。'
            '用途和材质不决定结果。若遮挡、仍被夹持或多个相似物品无法区分，选无法判断。'
            '先框物品和接收容器，再看实物归属，依据限12字，最后给结论。完全在外指整件落在该容器外，完全在内指整件已由该容器盛着。'
            '最后给物品和容器各自的紧致边界框，坐标为[左,上,右,下]，范围0到1000。')
    support={'容器内部':'完全在内','跨过边沿':'部分在内部分在外','容器外部':'完全在外','看不清':'无法判断'}
    recheck=goal.get('recheck')
    if recheck:
        prompt=(f'仅找回本次搬运的「{goal["item"]}」。哪一处实际承托这件物品？目标是「{goal["container"]}」。'
                '先辨认同一实物，再看开口和前沿遮挡。由目标盛着选容器内部，搭在内外两侧选跨过边沿，'
                '在桌上或别处选容器外部。相似物或遮挡无法区分选看不清。二维框重叠不足以判断。'
                '分别紧框物品本体和目标容器整体，xyxy 0至1000。')
    ref=goal.get('reference_photo')
    if ref:
        prompt=('第一张是动作前该物品特写。第二张是动作后全景。先在第二张的整张图中找回与特写外观相符的实物，'
                '包括桌面和容器外，所有框只用第二张图的坐标。无法认回时选无法判断。'+prompt)
    schema=(obj(物品框=BOX,容器框=BOX,承托位置=either(*support)) if recheck else
            obj(物品框=BOX,容器框=BOX,依据=TEXT,结论=either(*support.values())))
    reference=base64.b64decode(ref) if ref else None
    marked=_marked_review(goal,jpeg,reference) if recheck else None
    if marked:
        prompt=(f'第一张是被搬运的「{goal["item"]}」特写。只核对第二张全景中红框标出的物品。'
                '先看红框内物品能否与特写对应，再判断这件物品实际由哪里承托。'
                f'紫框指示指定{goal["container"]}的位置。若由指定{goal["container"]}盛着选容器内部，'
                '搭在内外选跨过边沿，桌上或别处选容器外部，目标不符或无法分辨选看不清。')
        schema=obj(与特写相同=either('是','否','不确定'),承托位置=either(*support))
    raw,finish=ask(goal['endpoint'],prompt,marked or jpeg,170,schema,timeout=(.6,goal.get('review_timeout',12)),
                   reference=reference)
    if finish!='stop':
        details['reason']='视觉回复不完整';return 'unknown'
    reply=json.loads(raw)
    relation=support.get(reply.get('承托位置'),'无法判断') if recheck else reply.get('结论')
    details.update(relation=relation,evidence=str(reply.get('依据') or reply.get('承托位置',''))[:180])
    if marked:
        details['method']='新画面核对承托位置'
        if reply.get('与特写相同')!='是':
            details['reason']='未能认回本次物品';return 'unknown'
        item,basket=map(np.asarray,recheck['observed_boxes'])
    else:
        item,basket=(np.asarray(reply[key],dtype=float)/1000 for key in ('物品框','容器框'))
    if any(box.shape!=(4,) or not np.all((box>=0)&(box<=1)) or np.any(box[:2]>=box[2:]) for box in (item,basket)):
        details['reason']='模型外框无效';return 'unknown'
    covered=box_coverage(item,basket)
    details['overlap_fraction']=round(float(covered),3)
    details['observed_boxes']=[item.tolist(),basket.tolist()]
    expected=goal.get('receiver_box')
    if expected is not None and min(box_coverage(basket,expected),box_coverage(expected,basket))<.5:
        details['reason']='所见容器与目标容器不一致';return 'unknown'
    if box_coverage(basket,item)>.85 or (relation=='完全在外' and covered>.7):
        details['reason']='定位框与物品归属不一致';return 'unknown'
    if relation=='完全在内' and covered>=.85:return 'achieved'
    if relation in ('完全在外','部分在内部分在外'):return 'correctable'
    if relation=='完全在内':
        details['reason']='视觉结论与外露轮廓不一致'
        return 'verify_geometry'
    details['reason']='无法确认同一物品与容器的关系'
    return 'unknown'


def measured_rim(container):
    # A narrow upright handle can account for the highest depth samples.
    # Locate the opening from a band spanning the container in both axes.
    span=np.ptp(np.percentile(container[:,:2],[5,95],axis=0),axis=0)
    for percentile in (88,80,70):
        height=np.percentile(container[:,2],percentile)
        rim=container[container[:,2]>=height,:2]
        if np.all(np.ptp(np.percentile(rim,[5,95],axis=0),axis=0)>=.65*span):break
    hull = cv2.convexHull(rim.astype(np.float32))
    m = cv2.moments(hull)
    if m['m00'] <= 0:
        raise ValueError('实测篮沿无法确定篮口')
    # Retain the tallest observed clearance for the transfer.
    mouth=np.array([m['m10']/m['m00'],m['m01']/m['m00'],np.percentile(container[:,2],96)])
    return hull,mouth


def receiver_surface(mask,frame,camera,cfg,item):
    """Exclude the foreground object's mixed edge pixels from the receiver fit."""
    uv,cloud=surface(mask,frame,camera,cfg)
    _,_,w,h=cv2.boundingRect(item.astype(np.uint8))
    if w and h:
        # A silhouette breaking the outer contour can occlude part of the rim.
        # Preserve the complete outline around objects already inside.
        outline=cv2.convexHull(uv.astype(np.int32))
        inside=cv2.fillConvexPoly(np.zeros(item.shape,np.uint8),outline,1)
        if np.count_nonzero(item & inside)<.75*np.count_nonzero(item):
            radius=max(2,round(min(w,h)*.10))
            band=cv2.dilate(item.astype(np.uint8),np.ones((2*radius+1,)*2,np.uint8))
            keep=band[uv[:,1],uv[:,0]]==0
            if keep.sum()>=max(3,.65*len(uv)):
                uv,cloud=uv[keep],cloud[keep]
    return uv,cloud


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


def outside_receiver(distances):
    """Signed distances are positive inside the measured rim."""
    return np.median(distances)<-.003


def exterior_patch(frame,camera,cfg,layers,goal):
    """Return a contact for a straddling item, or None to re-grasp a whole outside item normally."""
    item,basket=layers
    if 'observed_boxes' in goal:
        h,w=frame['depth'].shape
        for layer,observed in zip(layers,goal['observed_boxes']):
            box=np.asarray(layer['box'])/[w,h,w,h]
            common=np.maximum(0,np.minimum(box[2:],observed[2:])-np.maximum(box[:2],observed[:2]))
            if np.prod(common)>=.35*min(np.prod(box[2:]-box[:2]),np.prod(np.subtract(observed[2:],observed[:2]))):
                continue
            # A coarse after-photo can miss a stationary item. Use the original
            # 3-D anchor only for that item, never in place of a receiver match.
            anchor=goal.get('source_anchor')
            if layer is item and goal.get('outside') and anchor and anchor.get('box') is not None:
                from .transfer_request import visited
                if visited(box,[anchor],frame,camera):continue
            raise ItemUnavailable('复核后目标或容器已离开对应区域')
    count,components,stats,_=cv2.connectedComponentsWithStats(item['mask'].astype(np.uint8))
    if count<2:raise ItemUnavailable('未找到连续物品区域')
    component=components==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    uv,xyz=surface(component,frame,camera,cfg)
    container_uv,container=receiver_surface(basket['mask'],frame,camera,cfg,component)
    hull,mouth=measured_rim(container)
    if np.linalg.norm(mouth-goal['mouth'])>.05:
        raise ItemUnavailable('容器已移动或篮沿被遮挡')
    previous=np.asarray(goal['rim'],np.float32).reshape(-1,1,2)
    now=distances_to_boundary(xyz,container_boundary(container_uv,container,component,hull))
    prior=distances_to_boundary(xyz,previous)
    if 'observed_boxes' in goal:
        if np.percentile(np.maximum(now,prior),95)<-.01:return None
        # A failed pickup can leave the object beside the rim, still fully outside.
        if goal.get('outside') and outside_receiver(now):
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
    if goal.get('grip') in ('body','shell'):
        item['body_mask']=component
    item.update(mask=patch,box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
    # Select a measured surface on the accessible portion of the item.
    keep=patch[uv[:,1],uv[:,0]]
    pixels,cloud=uv[keep],xyz[keep]
    if goal.get('grip') in ('body','shell'):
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
        pixels, cloud = surface(item, frame, camera, cfg)
    except ValueError as exc:
        raise ItemUnavailable(str(exc)) from exc
    offset=None
    geometry=dict(table_geometry or {})
    if table_geometry is not None:
        hull,mouth=table_geometry['hull'],table_geometry['mouth']
    else:
        container_uv, container = receiver_surface(basket,frame,camera,cfg,item)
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
        if not outside_receiver(distances):
            raise ItemUnavailable('所选物品已在容器开口投影内或贴近边缘')
        if np.count_nonzero(item & basket) > .45 * min(item.sum(), basket.sum()):
            if np.mean(distances<-.01)<.95:raise ItemUnavailable('重叠区域无法确认独立抓取部位')
    xy = np.median(cloud[:,:2], axis=0)
    if holder_contact is None:
        # The source approach is planned before this frame is released; no image history.
        geometry['grip_region']=(item,camera,frame['K'],frame['D'],cloud[::max(1,len(cloud)//1024)])
    if grip=='pinch' and holder_contact is None:
        geometry['raised_contact']=grip_guide.raised_contact(pixels,cloud,item.shape)
    # Width is measured across the bottle body, excluding the neck and edge returns.
    band = None
    if grip in ('body','shell'):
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
    if 'adjacent_support' in coords:boxes.append(coords['adjacent_support'])
    layers=segment_boxes(perception,frame,boxes)
    if len(layers)==4:
        second=layers.pop()
        if not isinstance(second,ValueError) and not isinstance(layers[0],ValueError):
            layers[0]['adjacent_mask']=second['mask']
    if len(layers)==3:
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
    item['grip_advice']=coords.get('grip_advice')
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
