"""Ground a table transfer in one observation and reuse the ordinary placement surface fitter."""
import base64
import json

import cv2
import numpy as np

from ..qwen_rules import BOX, TEXT, ask, either, obj, array
from .transfer_request import box_coverage, grounded_contents, normalized_box, remember, visited


def survey_table(perception,frame,camera,cfg,phase,history):
    perception.qwen.start()
    item,origin,dest=phase['select'],phase.get('origin',''),phase['destination']
    prompt=(f'定位用户指定的接收平面和物品。找出{item}，接收面是{dest}。只找可移动、符合要求的独立物品。'
            f'指定来源：{origin or "无"}；排除：{phase.get("exclude") or "无"}。'
            '桌面框标出指定的近水平承托面（可以是台、案或几）的可见整体，只标被指的那个。有来源时标出来源容器外框。为每件标紧框，判断其实际由哪里承托。'
            '物品在篮内即使和桌面像素重叠也属来源容器内。没看到匹配物品返回空列表，不猜测。坐标xyxy，0至1000。')
    nullable={'anyOf':[BOX,{'type':'null'}]}
    schema=obj(桌面框=nullable,来源框=nullable,物品=array(obj(名称=TEXT,框=BOX,承托=either('来源容器内','直接在桌面','其他','不确定'))))
    encoded=cv2.imencode('.jpg',frame['image'])[1]
    raw,finish=ask(perception.qwen.endpoint,prompt,encoded.tobytes(),700,schema)
    if finish!='stop':return None,None,'桌面观察未完整返回'
    reply=json.loads(raw)
    table=normalized_box(reply['桌面框']);observed_source=normalized_box(reply['来源框'])
    if table is None:return None,None,'当前画面未确认所指承托面'
    uncertain=False
    checked_contents={}
    def same_box(a,b):
        return min(box_coverage(a,b),box_coverage(b,a))>.82
    for entry in reply['物品']:
        source=observed_source
        name=entry['名称']
        target=normalized_box(entry['框']);relation=entry['承托']
        if target is None or not entry['名称'].strip():uncertain=True;continue
        if origin:
            repeated_item=source is not None and same_box(target,source)
            repeated_source=source is not None and same_box(source,table)
            disputed=(relation!='直接在桌面' and
                      (source is None or relation!='来源容器内' or box_coverage(target,source)<.5))
            if repeated_item or repeated_source or disputed:
                name=entry['名称'] if phase['count']!=1 else item
                if name not in checked_contents:
                    checked_contents[name]=grounded_contents(perception.qwen,frame['image'],name,origin,phase.get('exclude',''))
                target,source=checked_contents[name]
                if source is None or same_box(source,table):uncertain=True;continue
                relation='来源容器内'
        if relation=='直接在桌面':
            if (not origin and phase['count']==1 and len(reply['物品'])==1
                    and box_coverage(target,table)>.5):
                return None,dict(already_inside=True,destination=remember(table,frame,camera,cfg)),item+'已在所指桌面上'
            continue
        if relation=='不确定' or (relation=='来源容器内' and source is None):
            uncertain=True;continue
        pinned=phase.get('bound_boxes',{})
        if 'origin' in pinned and (source is None or box_coverage(target,pinned['origin'])<=.5):
            uncertain=True;continue
        if 'item' in pinned and min(box_coverage(target,pinned['item']),box_coverage(pinned['item'],target))<=.5:
            uncertain=True;continue
        if visited(target,history,frame,camera):continue
        candidate=dict(item=target,item_name=name,container=table,container_name=dest,
                       surface_release=True,verify_name=item,exclude=phase.get('exclude',''))
        if origin or relation=='来源容器内':candidate['origin']=source
        return candidate,remember(target,frame,camera,cfg),None
    if uncertain:return None,None,'当前画面未确认物品的实际承托位置'
    return None,None,('来源中未见待取的'+item if phase['count'] else '')


def release_geometry(frame,view,cfg,item_mask,table_mask,source_mask,settings):
    from ..demo_surface import surfaces
    from .basket_transfer import surface
    _,payload=surface(item_mask,frame,view,cfg)
    seed=table_mask.copy()
    seed[item_mask]=False
    if source_mask is not None:seed[source_mask]=False
    _,support=surface(seed,frame,view,cfg)
    _,environment=surface(frame['depth']>0,frame,view,cfg)
    if source_mask is not None:
        _,container=surface(source_mask,frame,view,cfg)
        lo,hi=np.percentile(container[:,:2],[1,99],axis=0)
        support=support[np.any((support[:,:2]<lo)|(support[:,:2]>hi),axis=1)]
    lo,hi=np.percentile(payload[:,:2],[1,99],axis=0)
    center=(lo+hi)/2
    radius=float(np.linalg.norm(hi-lo)/2)
    # The wrist keeps the grasp orientation through release. Fit the observed footprint
    # at that heading; TCP calibration translates the wrist, not the object boundary.
    xy=payload[np.all((payload[:,:2]>=lo)&(payload[:,:2]<=hi),axis=1),:2]-center
    if len(xy)<3:raise ValueError('物品有效投影不足以确定支撑轮廓')
    outline=cv2.convexHull(xy.astype(np.float32)).reshape(-1,2)
    angles=np.arange(16)*np.pi/8
    margin=max(.025,float(settings.get('minimum_edge_margin_m',.01)))
    ring=np.c_[np.cos(angles),np.sin(angles)]*(margin/np.cos(np.pi/16))
    outline=cv2.convexHull((outline[:,None,:]+ring).reshape(-1,2).astype(np.float32)).reshape(-1,2)
    points,table=surfaces(environment,settings,radius,support_points=support,support_outline=outline,support_headings=(0,))
    from ..placement_support import placement_candidates
    options=placement_candidates(points,np.r_[center,np.median(payload[:,2])],limit=3,cover_surface=True)
    if not len(options):raise ValueError('所指桌面没有可用落点')
    return dict(mouth=np.asarray(options[0]).copy(),landings=options[:3],hull=cv2.convexHull(support[:,:2].astype(np.float32)),
                surface_release=True,clearance=settings['place_clearance_m'],payload_center=center,
                payload_radius=radius+margin,obstacle_cloud=environment,coef=np.asarray(table['coef']))


def transport_height(pick,drop,basket):
    cloud=basket['obstacle_cloud']
    v=drop[:2]-pick[:2]
    t=np.clip((cloud[:,:2]-pick[:2])@v/max(v@v,1e-12),0,1)
    corridor=np.linalg.norm(cloud[:,:2]-pick[:2]-t[:,None]*v,axis=1)<=basket['payload_radius']+.035
    if not np.any(corridor):return max(pick[2],drop[2])+.065
    return float(np.max(cloud[corridor,2]))+max(0.,pick[2]-basket['bottom'])+.04


def assess_table(goal,jpeg,details):
    prompt=(f'找动作后的{goal["item"]}，判断是否直接由所指的{goal["container"]}的平面承托。'
            '放在桌上容器内仍是未放到桌面。仍在原容器须看清同一物品。遮挡或身份不清选无法确认。')
    ref=goal.get('reference_photo')
    raw,stop=ask(goal['endpoint'],prompt,jpeg,140,obj(状态=either('直接在桌面','仍在原容器','无法确认'),依据=TEXT),
                 timeout=(.6,12),reference=base64.b64decode(ref) if ref else None)
    if stop!='stop':return 'unknown'
    result=json.loads(raw);details['reason']=result['依据']
    if result['状态']=='直接在桌面':return 'achieved'
    if result['状态']=='仍在原容器' and goal['phase'].get('origin'):return 'correctable'
    return 'unknown'
