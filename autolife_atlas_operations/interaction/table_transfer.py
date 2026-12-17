"""Ground a table transfer in one observation and reuse the ordinary placement surface fitter."""
import base64
import json

import cv2
import numpy as np

from ..qwen_rules import BOX, TEXT, ask, either, obj, array
from .transfer_request import box_coverage, grounded_contents, normalized_box, remember, visited, deferred, distinct_holder


def survey_table(perception,frame,camera,cfg,phase,history):
    perception.qwen.start()
    item,origin,dest=phase['select'],phase.get('origin',''),phase['destination']
    prompt=(f'定位用户指定的接收平面和物品。找出{item}，接收面是{dest}。只找可移动、符合要求的独立物品。'
            f'指定来源：{origin or "无"}；排除：{phase.get("exclude") or "无"}。'
            '桌面框标出指定的近水平承托面（可以是台、案或几）的可见整体，只标被指的那个。有来源时标出来源容器外框。为每件标紧框，判断其实际由哪里承托。'
            '放在容器内、搭在边沿上都属来源容器内，来源框标出支撑物品的完整容器。跨两个容器时，另一个也单独标到相邻承托框，否则填null。'
            '容器里的物品即使与桌面重叠也不是直接在桌面。没看到匹配物品返回空列表，不猜测。坐标xyxy，0至1000。')
    if origin:
        prompt=(f'在「{origin}」开口里面找「{item}」，把符合要求的独立实物逐件搬到「{dest}」。'
                f'排除「{phase.get("exclude") or "无"}」。来源框只标盛物容器整体，桌面框标整个接收面。'
                '仅列出来源内部能单独拿出来的东西。每件写具体外观名称并紧框其可见部分，绝不能把盛物容器、提手、桌面或整堆当成一件。'
                +('优先寻找其余未处理物品，最多列出三件。' if phase.get('deferred') or history else '仅返回一件最清楚、优先拿取的目标。')+
                '来源外面和直接在桌上的东西不列。无匹配物品返回空数组。相邻承托框仅在物品跨两容器时填写。坐标xyxy 0到1000。')
    nullable={'anyOf':[BOX,{'type':'null'}]}
    schema=obj(桌面框=nullable,来源框=nullable,相邻承托框=nullable,物品=array(obj(名称=TEXT,框=BOX,承托=either('来源容器内','直接在桌面','其他','不确定'))))
    if origin:
        multiple=bool(phase.get('deferred') or history)
        schema['properties']['物品']['maxItems']=3 if multiple else 1
    encoded=cv2.imencode('.jpg',frame['image'])[1]
    raw,finish=ask(perception.qwen.endpoint,prompt,encoded.tobytes(),700,schema)
    if finish!='stop':return None,None,'桌面观察未完整返回'
    reply=json.loads(raw)
    table=normalized_box(reply['桌面框']);observed_source=normalized_box(reply['来源框'])
    if table is None:return None,None,'当前画面未确认所指承托面'
    # A batch keeps the original source identity. Never drift to the next bowl
    # just because the selected one is now empty.
    first=next((e['origin_anchor'] for e in history if e.get('origin_anchor')),None)
    if first and (observed_source is None or not visited(observed_source,[first],frame,camera)):
        return None,None,'画面未能对应本阶段取物的原容器'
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
            if (observed_source is not None and phase['count']!=1 and
                    box_coverage(target,observed_source)<.5 and relation=='来源容器内'):
                uncertain=True;continue
            if name.strip()==origin and item!=origin:
                uncertain=True;continue
            repeated_item=source is not None and same_box(target,source)
            repeated_source=source is not None and same_box(source,table)
            disputed=(relation!='直接在桌面' and
                      (source is None or relation!='来源容器内' or box_coverage(target,source)<.5))
            if repeated_item or repeated_source or disputed:
                name=entry['名称'] if phase['count']!=1 else item
                if name not in checked_contents:
                    checked_contents[name]=grounded_contents(perception.qwen,frame['image'],name,origin,phase.get('exclude',''))
                target,source=checked_contents[name]
                if target is None or source is None or same_box(source,table):uncertain=True;continue
                relation='来源容器内'
        if relation=='直接在桌面':
            if (not origin and phase['count']==1 and len(reply['物品'])==1
                    and box_coverage(target,table)>.5):
                return None,dict(already_inside=True,destination=remember(table,frame,camera,cfg)),item+'已在所指桌面上'
            continue
        if relation=='不确定' or (relation=='来源容器内' and source is None):
            uncertain=True;continue
        if origin and distinct_holder(target,source) is None:
            uncertain=True;continue
        pinned=phase.get('bound_boxes',{})
        if 'origin' in pinned and (source is None or box_coverage(target,pinned['origin'])<=.5):
            uncertain=True;continue
        if 'item' in pinned and min(box_coverage(target,pinned['item']),box_coverage(pinned['item'],target))<=.5:
            uncertain=True;continue
        if visited(target,history,frame,camera):
            uncertain=True;continue
        if deferred(target,phase,frame,camera):continue
        candidate=dict(item=target,item_name=name,container=table,container_name=dest,
                       surface_release=True,verify_name=name if origin and phase['count']!=1 else item,exclude=phase.get('exclude',''))
        if origin or relation=='来源容器内':
            candidate['origin']=source
            other=normalized_box(reply.get('相邻承托框'))
            if (other is not None and not same_box(other,source) and not same_box(other,table)
                    and not same_box(other,target) and box_coverage(target,other)>.05):
                candidate['adjacent_support']=other
        anchor=remember(target,frame,camera,cfg)
        if origin and phase['count']!=1:
            if first and not visited(source,[first],frame,camera):uncertain=True;continue
            anchor['origin_anchor']=first or remember(source,frame,camera,cfg)
        return candidate,anchor,None
    if origin and observed_source is None:return None,None,'画面未确认指定来源，无法判定是否已取完'
    if uncertain:return None,None,'当前画面未确认物品的实际承托位置'
    return None,None,('来源中未见待取的'+item if phase['count'] else '')


def ranked_landings(points,table,obstacle,pick):
    """Rank only measured, supported cells. Keep near-side reach alternatives."""
    from scipy.spatial import cKDTree
    xy=points[:,:2]
    center=(np.asarray(table['minimum'])[:2]+np.asarray(table['maximum'])[:2])*.5
    # Distance to unsupported cells also captures concave edges and holes.
    res=table.get('resolution_m',.005)
    cells=np.rint((xy-xy.min(axis=0))/res).astype(int)+1
    grid=np.zeros(tuple(cells.max(axis=0)+2),np.uint8)
    ij=tuple(cells.T)
    grid[ij]=1
    clearance=cv2.distanceTransform(grid,cv2.DIST_L2,5)[ij]*res
    if len(obstacle):
        clearance=np.minimum(clearance,cKDTree(obstacle[:,:2]).query(xy)[0])
    reach=np.linalg.norm(xy-pick,axis=1)
    cost=np.linalg.norm(xy-center,axis=1)+.12*reach+3.*np.maximum(.09-clearance,0.)
    first=int(np.argmin(cost))
    selected=[first]
    spacing=np.linalg.norm(xy-xy[first],axis=1)
    # Two central options, a short transfer and a different reachable region.
    for preference in (cost,reach+2.*np.maximum(.07-clearance,0.),.45*cost):
        score=preference-np.minimum(spacing,.18)*.65
        score[spacing<.065]=np.inf
        if not np.isfinite(score).any():score=preference-np.minimum(spacing,.06)
        score[spacing<.015]=np.inf
        k=int(np.argmin(score))
        if not np.isfinite(score[k]):break
        selected.append(k)
        spacing=np.minimum(spacing,np.linalg.norm(xy-xy[k],axis=1))
    return [points[i] for i in selected]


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
    # A flat/deformable article can drape beyond its local support patch.
    # Rank actual clear table samples, without dilating by the whole silhouette.
    from ..demo_surface import surface_obstacles
    diagnostics={}
    points,table=surfaces(environment,settings,.012,diagnostics=diagnostics,support_points=support)
    obstacle=surface_obstacles(environment,table['coef'])
    table['resolution_m']=diagnostics['grid_resolution_m']
    options=ranked_landings(points,table,obstacle,center)
    if not len(options):raise ValueError('所指桌面没有可用落点')
    return dict(mouth=np.asarray(options[0]).copy(),landings=options,hull=cv2.convexHull(support[:,:2].astype(np.float32)),
                surface_release=True,clearance=settings['place_clearance_m'],payload_center=center,
                obstacle_cloud=obstacle,coef=np.asarray(table['coef']))


def transport_height(pick,drop,basket):
    cloud=basket['obstacle_cloud']
    v=drop[:2]-pick[:2]
    t=np.clip((cloud[:,:2]-pick[:2])@v/max(v@v,1e-12),0,1)
    corridor=np.linalg.norm(cloud[:,:2]-pick[:2]-t[:,None]*v,axis=1)<=.065
    if not np.any(corridor):return max(pick[2],drop[2])+.065
    return float(np.max(cloud[corridor,2]))+max(0.,pick[2]-basket['bottom'])+.04


def assess_table(goal,jpeg,details):
    ref=goal.get('reference_photo')
    dest=goal['container']
    origin=goal['phase'].get('origin','')
    prompt=(('第一张是目标特写，只判断第二张全景中的同一件物品。' if ref else '')+
            f'定位「{goal["item"]}」，原来装它的是「{origin or "未指定"}」，目标承托面是「{dest}」。'
            '先选择目前直接支撑它的物体。仍由原容器盛着就选原容器，即使容器在桌上。'
            '物品底部直接接触目标面才选指定平面。挂在边沿、被夹着或在其他容器内选其他。'
            '找不到同件物品或遮挡不清才选看不清。紧框物品本身和目标平面，xyxy 0到1000。')
    if goal.get('recheck'):
        prompt+='换个角度核对，沿同件物品的底边辨认其直接接触的表面。物品框不包含周围容器。'
    box={'anyOf':[BOX,{'type':'null'}]}
    raw,stop=ask(goal['endpoint'],prompt,jpeg,145,obj(当前承托=either('原容器','指定平面','其他','看不清'),
                 物品框=box,承托面框=box),timeout=(.6,goal.get('review_timeout',12)),reference=base64.b64decode(ref) if ref else None)
    if stop!='stop':
        details['reason']='复核输出不完整';return 'unknown'
    result=json.loads(raw)
    state=result['当前承托']
    reason={'原容器':'物品仍在原容器内','指定平面':'物品直接放在指定面上',
            '其他':'物品未直接放在指定面上','看不清':'未看清同一件物品的承托位置'}[state]
    details.update(reason=reason,relation=reason)
    item=normalized_box(result.get('物品框'))
    table=normalized_box(result.get('承托面框'))
    if item is None:
        details['reason']='未找回本次搬运的物品';return 'unknown'
    if state=='原容器' and origin:
        source=goal.get('origin_box')
        if source is not None and distinct_holder(item,np.asarray(source)) is None:
            # The VLM may box the whole holder. Never use that box to grasp.
            # The correction planner must re-ground the item at its original anchor.
            details['reason']='疑似仍在来源中，需重新定位原物品'
            details['relation']=details['reason']
            return 'verify_geometry'
        return 'correctable'
    if state!='指定平面':return 'unknown'
    expected=goal.get('receiver_box')
    if (table is None or box_coverage(table,item)>.85 or box_coverage(item,table)<.35 or
            (expected is not None and min(box_coverage(expected,table),box_coverage(table,expected))<.5)):
        details['reason']='未确认物品落在指定承托面上';return 'unknown'
    return 'achieved'
