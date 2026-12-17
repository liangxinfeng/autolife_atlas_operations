"""Turn a transfer request into ordered clauses and select one visible source at a time."""
import json
import re

import cv2
import numpy as np

from ..qwen_rules import BOX, TEXT, array, ask, either, obj
from .task_semantics import ARM_NAMES, InstructionError, contact_part, interpret
from . import grip_guide


TABLE_ORIGINS=('桌面','桌子','桌上','桌子上','桌面上')
OTHER_CONTAINER=re.compile(r'(?:另外的|另外|另)(?:一)?(?:个|只|件|张|座)?(.+?)(?:里面|里|内)?')


class ItemUnavailable(ValueError):
    """This particular pickup cannot be used before motion is dispatched."""


def requires_missing_output(steps,index,unfulfilled):
    """Only propagate a miss when the next pickup requires that missing output."""
    if not index or not unfulfilled:return False
    phase=steps[index]
    if phase.get('refs'):
        return any(abs(i)-1 in unfulfilled for i in [*phase['refs'].values(),*phase.get('other_receivers',[])])
    if phase.get('source') in ('receiver_as_pickup','previous_destination') and index-1 in unfulfilled:
        return True
    origin=phase.get('origin')
    if not origin:return False
    producer=next((i for i in reversed(range(index)) if steps[i].get('destination')==origin
                   and steps[i]['select']==phase['select']),None)
    return producer in unfulfilled


def live_phase(steps,index,unfulfilled=()):
    """Resolve a discourse reference into roles to be found again in this observation."""
    phase=dict(steps[index])
    part=phase.get('part','')
    if not phase.get('arm') and part in ARM_NAMES:
        phase['arm']=ARM_NAMES[part]
    phase['part']=contact_part(phase.get('select',''),part)
    if phase.get('refs'):
        return phase
    role=phase.get('source')
    if not index:
        phase['source']='scene'
        return phase
    prev={} if index-1 in unfulfilled else steps[index-1]
    if phase.get('origin') and role in ('scene','receiver_as_origin'):
        matched=next((s for i,s in reversed(list(enumerate(steps[:index]))) if i not in unfulfilled and s.get('goal','inside')=='inside'
                      and s['destination']==phase['origin'] and s['select']==phase['select']),None)
        if matched:
            prev=matched;role='receiver_as_origin'
    if not prev or prev.get('goal','inside')!='inside':return phase
    content,holder=prev['select'],prev['destination']
    if (phase.get('destination')==holder and phase['select']!=holder and not phase.get('origin')
            and role=='receiver_as_pickup'):
        role='receiver_as_destination'
    if role=='previous_destination':  # persisted plans used one ambiguous reference
        role='receiver_as_origin' if phase['select']==content else 'receiver_as_pickup'
    if role=='receiver_as_destination' or (phase.get('destination')==holder and role=='scene'):
        phase['destination']=f'当前装有{content}的{holder}'
    elif role in ('receiver_as_pickup','receiver_as_origin'):
        phase['origin']=holder
        if role=='receiver_as_origin' and any(s['select']==phase['select'] and s['destination']==holder for s in steps[:index]):
            content=phase['select']
        phase['reference_content']=content
        phase['move_holder']=role=='receiver_as_pickup'
        if phase.get('goal')=='held' and phase['move_holder']:
            phase.update(select=f'当前装有{content}的{holder}本体',origin='')
    return phase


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


def note_plan_result(batch, source, reason):
    """A planning failure is retryable, never a receipt for moving the object."""
    misses=batch.setdefault('plan_failures',[])
    def matches(previous):
        if 'box' not in source or 'box' not in previous:
            return source['name']==previous['name']
        if source.get('xyz') is not None and previous.get('xyz') is not None:
            if np.linalg.norm(np.subtract(source['xyz'],previous['xyz']))<.035:
                return True
        a,b=np.asarray(source['box']),np.asarray(previous['box'])
        return min(box_coverage(a,b),box_coverage(b,a))>.5
    entry=next((v for v in misses if matches(v)),None)
    if reason is None:
        if entry is not None:misses.remove(entry)
        return
    if entry is None:
        misses.append(dict(source,reason=source['name']+'：'+reason,attempts=1))
    else:
        entry['attempts']+=1


def deferred(box, phase, frame, camera):
    return visited(box,phase.get('deferred',()),frame,camera)


def box_coverage(item,container):
    item=np.asarray(item)
    overlap=np.maximum(0,np.minimum(item[2:],container[2:])-np.maximum(item[:2],container[:2]))
    return float(np.prod(overlap)/np.prod(item[2:]-item[:2]))


def normalized_box(value):
    b=np.asarray(value,float)
    if b.shape==(4,) and np.isfinite(b).all() and np.all(b>=0) and np.all(b<=1000) and np.all(b[:2]<b[2:]):
        return b/1000.


def grounded_contents(qwen,image,name,origin,exclude=''):
    """Find the item once, then ask which actual vessel contains the marked item."""
    nullable={'anyOf':[BOX,{'type':'null'}]}
    question=('Detect '+name+'. Return the tight bounding box around only the requested object (exclude its container). '
              'Coordinates xyxy 0-1000. Return null if not visible.')
    if exclude:question+=' Exclude '+exclude+'.'
    answer,stop=ask(qwen.endpoint,question,cv2.imencode('.jpg',image)[1].tobytes(),100,obj(bbox_2d=nullable))
    target=normalized_box(json.loads(answer)['bbox_2d']) if stop=='stop' else None
    if target is None:return None,None
    holder=grounded_holder(qwen,image,target,name,origin)
    return (target,holder) if holder is not None else (None,None)


def grounded_holder(qwen,image,target,name,origin=''):
    """Check a marked instance in context so transparent and occluded baskets are visible."""
    nullable={'anyOf':[BOX,{'type':'null'}]}
    h,w=image.shape[:2];marked=image.copy()
    l,t,r,b=np.rint(target*[w,h,w,h]).astype(int)
    cv2.rectangle(marked,(l,t),(r,b),(255,0,255),2)
    support=origin or '任意敞口篮、筐或透明塑料盒'
    question=(f'紫框内是{name}。它是否确实装在{support}里面？若在里面，只框出直接盛着它的整个容器，包含四壁。'
              '若在桌板上、容器旁或看不清，返回null。不得返回紫框本身或桌面。坐标左上右下0至1000。')
    answer,stop=ask(qwen.endpoint,question,cv2.imencode('.jpg',marked)[1].tobytes(),160,obj(盛它的容器=nullable))
    holder=normalized_box(json.loads(answer)['盛它的容器']) if stop=='stop' else None
    return distinct_holder(target,holder)


def distinct_holder(target, holder):
    if holder is None or box_coverage(target,holder)<=.65:
        return None
    overlap=box_coverage(holder,target)
    dimensions=(holder[2:]-holder[:2])/(target[2:]-target[:2])
    if overlap>.84 or (overlap>.60 and np.min(dimensions)<1.15):
        return None
    return holder


def container_owner(item,source,receiver):
    """Use exclusive centre and majority support, tolerating overlapping box margins."""
    center=(item[:2]+item[2:])*.5
    def owns(box):
        return bool(np.all(box[:2]<=center) and np.all(center<=box[2:]))
    sides=owns(source),owns(receiver)
    if sides[0]==sides[1]:return None
    index=0 if sides[0] else 1
    return index if box_coverage(item,(source,receiver)[index])>.5 else None


def interchangeable(phase):
    """Only exchange unnamed peers; a named, coloured or directional source stays fixed."""
    # Model flags cannot turn a named or directional destination into a relative one.
    dest=phase['destination'].strip()
    other=OTHER_CONTAINER.fullmatch(dest)
    if not other:return False
    origin=re.sub(r'^(?:其中)?(?:一|某一?)(?:个|只|件|张|座)', '',phase.get('origin','').strip())
    kind=other[1]
    if origin==kind:return True
    item=phase.get('select','')
    return bool(item and origin in [verb+item+'的'+kind for verb in ('装着','装有','放着','有')])


def focused_survey(qwen, frame, camera, cfg, instruction, phase, history):
    """Locate one pickup independently of the receiving vessel."""
    jpeg=cv2.imencode('.jpg',frame['image'])[1].tobytes()
    nullable={'anyOf':[BOX,{'type':'null'}]}
    description=phase['select']+'；附加位置或部位：'+(phase.get('part') or '无')
    if phase.get('single_instruction'):description+='；用户原话：'+instruction
    prompt=(f"定位当前照片里的物品「{description}」，排除「{phase.get('exclude') or '无'}」。只找符合方位、身份的独立实物。"
            "物品框仅包住物品。当前来源容器框回答：拍照这一刻它在哪个容器里？若容器前沿遮住物品下部且物品整体在开口内，填盛着它的整个容器框，即使它正是用户说的目的地。"
            "直接放在容器外的桌面才填null。不要因指令说要移动就把当前来源填空。若物品不可见，物品框填null。"
            "垃圾须有可见废弃迹象。不清楚选unknown。坐标xyxy，0至1000。")
    raw,stop=ask(qwen.endpoint,prompt+grip_guide.GRIP_PROMPT+grip_guide.PROMPT,jpeg,248,obj(名称=TEXT,物品框=nullable,当前来源容器框=nullable,
                                                         抓法=either(*grip_guide.GRIPS,'unknown'),合爪方向=grip_guide.FIELD))
    if stop!='stop':return None,None,'未完整定位待取物品'
    answer=json.loads(raw);item=normalized_box(answer['物品框'])
    if item is None:return None,None,'当前画面未找到符合要求的'+phase['select']
    dest=phase.get('bound_boxes',{}).get('destination')
    if dest is None:
        question=('只定位接收位置：'+phase['destination']+'。框出一个完整的接收容器，勿框桌面或内容物。'
                  '有多个同样合适且没指定哪只时任选一个。都不符合才填null。xyxy坐标0至1000。')
        raw,stop=ask(qwen.endpoint,question,jpeg,90,obj(接收框=nullable))
        dest=normalized_box(json.loads(raw)['接收框']) if stop=='stop' else None
    if dest is None:return None,None,'当前画面未定位到接收位置：'+phase['destination']
    name=answer['名称'] or phase['select']
    source=normalized_box(answer['当前来源容器框'])
    if source is not None and box_coverage(item,source)>.5:
        same=min(box_coverage(source,dest),box_coverage(dest,source))>.65
        if same and box_coverage(item,dest)>=.85:
            return None,dict(already_inside=True,inside_box=item.tolist(),destination=remember(dest,frame,camera,cfg)),name+'已在指定容器内'
        if phase.get('origin') in TABLE_ORIGINS:
            return None,None,'所指物品未确认在桌面上'
    else:source=None
    if deferred(item,phase,frame,camera):return None,None,''
    if visited(item,history,frame,camera):return None,None,'该物品在本阶段已经处理'
    row=dict(item=item,item_name=name,container=dest,container_name=phase['destination'],exclude=phase['exclude'],
             vertical_departure=source is not None,scene_grip=answer['抓法'],grip_advice=grip_guide.advice(answer))
    if source is not None:row['origin']=source
    return row,remember(item,frame,camera,cfg),None


def verify_arrival(perception, frame, camera, cfg, instruction, phase, history, result):
    """One occupied receiver cannot prove that no other eligible pickup remains."""
    row, anchor, note = result
    if row is not None or not (anchor and anchor.get('already_inside')):
        return result
    dest = np.asarray(anchor['destination']['box'],dtype=float)
    known=anchor.get('inside_box')
    if known is None:
        return None,None,'未记录可核对的篮内物品'
    known=np.asarray(known,dtype=float)
    marked=frame['image'].copy()
    h,w=marked.shape[:2]
    l,t,r,b=np.rint(known*[w,h,w,h]).astype(int)
    cv2.rectangle(marked,(l,t),(r,b),(255,0,255),2)
    jpeg = cv2.imencode('.jpg',marked)[1].tobytes()
    nullable = {'anyOf':[BOX,{'type':'null'}]}
    prompt=(f"紫框标的是已在接收容器「{phase['destination']}」里的一个物品。要找的是「{phase['select']}」。"
            f"指定来源「{phase.get('origin') or '未指定'}」；排除「{phase.get('exclude') or '无'}」。"
            "先确认紫框里的东西是否属于所指物品。再扫描整个桌面，找紫框以外、接收容器以外的另一件匹配物品。"
            "有则填外部名称、紧框；没有填空名和null。紫框那件绝不能重复列为外部候选。"
            "外部候选确实在一个来源容器内才填来源框，否则null。框xyxy 0至1000。")
    schema=obj(框内物品匹配={'type':'boolean'},外部名称=TEXT,外部框=nullable,来源框=nullable)
    raw,finish=ask(perception.qwen.endpoint,prompt,jpeg,180,schema)
    if finish!='stop':
        return None,None,'未能核实是否还有待搬物品'
    reply=json.loads(raw)
    outside=normalized_box(reply['外部框'])
    if outside is not None:
        src=normalized_box(reply['来源框'])
        origin=phase.get('origin')
        valid_source=not origin or (src is not None and box_coverage(outside,src)>.5 and
                                    min(box_coverage(src,dest),box_coverage(dest,src))<.65)
        for role,observed in (('item',outside),('origin',src)):
            expected=phase.get('bound_boxes',{}).get(role)
            if expected is not None and (observed is None or min(box_coverage(expected,observed),box_coverage(observed,expected))<.5):
                valid_source=False
        if valid_source and box_coverage(outside,dest)<.5 and not visited(outside,history,frame,camera) and not deferred(outside,phase,frame,camera):
            candidate=dict(item=outside,item_name=reply['外部名称'] or phase['select'],container=dest,
                           container_name=phase['destination'],exclude=phase.get('exclude',''),
                           vertical_departure=src is not None)
            if src is not None:candidate['origin']=src
            from .basket_transfer import verify_item
            try:
                checked=verify_item(perception,frame,candidate,phase['select'],instruction)
            except ItemUnavailable:
                pass  # The proposed second instance belongs to a different class.
            else:
                checked['scene_grip']=checked['grip']
                return checked,remember(outside,frame,camera,cfg),None
        elif box_coverage(outside,dest)<.85:
            return None,None,'另有疑似匹配物，当前位置或归属还不能确认'
        # The model can repeat the same inside instance in both boxes.

    if phase.get('origin') or phase['count']!=1:
        return None,None,'未找到本步指定来源的待搬物品'
    if reply['框内物品匹配'] is not True or box_coverage(known,dest)<.85 or box_coverage(dest,known)>.85:
        return None,None,'篮内已有物未确认是本步所指的物品'
    question=('仅区分本子任务的数量要求。A=用户要达到一个摆放状态。B=明确要求在已有以外另外搬入一件。'
              '例：把抹布放入盒中→A；往盒里再添一块抹布→B；如果抹布已经在盒子里就好→A；'
              '先放瓶再放毛巾→第二步是顺序，不单凭先后要求额外一条毛巾。'
              '原话：'+instruction+'。当前搬运对象：'+phase['select']+'。')
    raw,finish=ask(perception.qwen.endpoint,question,None,30,obj(类型=either('A','B')))
    if finish!='stop' or json.loads(raw)['类型']!='A':
        return None,None,'未找到可供本轮新增搬运的物品'
    return result


def next_pickup(perception, frame, camera, cfg, instruction, phase, history, pending):
    """Consume a phase's inventory in order; every motion still uses a live observation."""
    if phase['count'] == 1 or phase['goal'] != 'inside' or phase.get('refs'):
        result=survey(perception, frame, camera, cfg, instruction, phase, history)
        if phase['goal']=='inside':
            return verify_arrival(perception,frame,camera,cfg,instruction,phase,history,result)
        return result

    if pending and not phase.get('broad_retry') and not phase.get('deferred'):
        target = pending['items'][0]
        # The saved anchor identifies the instance. Only a fresh pair of boxes can reach IK.
        focused = dict(phase, select=target['name'], count=1, single_instruction=False)
        if phase.get('origin') and phase['origin'] not in TABLE_ORIGINS:
            row, anchor, _ = survey(perception, frame, camera, cfg, instruction, focused, history)
        else:
            row, anchor, _ = focused_survey(perception.qwen, frame, camera, cfg, instruction, focused, history)
        if (row is not None and (phase.get('origin') or 'origin' not in row)
                and visited(row['item'], [target], frame, camera)
                and visited(row['container'], [pending['receiver']], frame, camera)):
            rest = pending['items'][1:]
            if rest:
                anchor['pending'] = dict(items=rest, receiver=pending['receiver'])
            return row, anchor, None

    # A missing, moved or ambiguous target invalidates the ranking for this observation.
    result=survey(perception, frame, camera, cfg, instruction, dict(phase, inventory=True), history)
    return verify_arrival(perception,frame,camera,cfg,instruction,phase,history,result)


def survey(perception, frame, camera, cfg, instruction, phase, history):
    bound_item=phase.get('bound_boxes',{}).get('item')
    if bound_item is not None and phase.get('goal')=='inside' and 'destination' in phase['bound_boxes']:
        if deferred(bound_item,phase,frame,camera):return None,None,''
        container=phase['bound_boxes']['destination']
        if min(box_coverage(bound_item,container),box_coverage(container,bound_item))>.65:
            return None,None,'当前未能分开被移动容器与接收容器'
        return dict(item=bound_item,item_name=phase['select'],container=container,container_name=phase['destination'],
                    rim_pick=True,exclude=phase['exclude']),remember(bound_item,frame,camera,cfg),None
    # For an unbound "another", locate the real holder and receiver together.
    if (not phase.get('origin') and not phase.get('refs') and not phase.get('bound_boxes')
            and phase.get('goal')=='inside' and (other:=OTHER_CONTAINER.fullmatch(phase['destination']))):
        phase=dict(phase,origin=other[1])
    if phase.get('goal')=='on':
        from .table_transfer import survey_table
        return survey_table(perception,frame,camera,cfg,phase,history)
    perception.qwen.start()
    origin=phase.get('origin','').strip()
    if ((not origin or origin in TABLE_ORIGINS) and bound_item is None and phase['count']==1 and not phase.get('broad_retry') and
            (phase.get('single_instruction') or phase.get('bound_boxes') or (phase.get('goal')=='inside' and origin in TABLE_ORIGINS))):
        return focused_survey(perception.qwen,frame,camera,cfg,instruction,phase,history)
    ok,image = cv2.imencode('.jpg',frame['image'])
    if not ok: raise ValueError('无法编码收纳画面')
    schema = obj(items=array(obj(item_name=TEXT,item=BOX,container_name=TEXT,container=BOX,support=either('桌面或容器外','容器内','其他容器内','跨在容器边缘','无法确认'))),
                 status=either('ok','already_satisfied','uncertain','unsupported'), reason=TEXT)
    prompt=(f"看当前照片，登记{phase['select']}与指定接收容器{phase['destination']}的现状。排除：{phase.get('exclude') or '无'}。"
            "先找指定容器完整外框，再看目标的最低可见部分、篮口近侧边沿及承托面。只按照片填写，指令不表示物品当前在外面。"
            "support：位于接收容器内，前沿在物品前方且未见伸到外侧的部分，填容器内；确有一段跨过边沿填跨在容器边缘；"
            "由另一个容器盛装填其他容器内；直接由外面的桌面承托填桌面或容器外；证据不足填无法确认。"
            "接收容器内的目标仍要列出并填 already_satisfied。只有外面的匹配物品待放时才填 ok。"
            "每个独立目标只写一次。item 是物品紧框，container 是指定容器整体外框，xyxy、0至1000；reason 用短语。")
    if phase.get('part'):prompt+='。抓取目标的补充描述：'+phase['part']
    if phase.get('single_instruction'):
        prompt+='。用户原话仅用于明确抓取对象、方位和排除条件：'+instruction
    compact = phase.get('inventory') and (not origin or origin in TABLE_ORIGINS)
    if compact:
        origin=''
        image_box=array({'type':'integer','minimum':0,'maximum':1000},4)
        schema=obj(receiver=image_box,other_holders=array(image_box),items=array(obj(name=TEXT,box=image_box)))
        prompt = (f"在图里找接收容器「{phase['destination']}」和当前仍待移入的「{phase['select']}」。"
                  f"排除「{phase.get('exclude') or '无'}」。receiver 给接收容器整体紧框。"
                  "items 只列容器外由桌面承托且符合描述的独立物品。other_holders 只填桌上其他盛物篮或收纳盒的外框。不要列桌板、容器里的东西或接收容器本身。"
                  "每件给简短可辨外观名和紧框，不重复，按从左到右排列。没有候选填[]。框坐标xyxy 0至1000。")
        if phase.get('broad_retry'):
            prompt+='重新分区检查桌面中央和四周。只列符合要求、仍在桌上的独立物品，已入容器和归属不明的不要列入。'
    if origin:
        schema=obj(source_kind=either('承托面','容器'),source_receptacle=BOX,receiving_receptacle=BOX,receiving_name=TEXT,
                   pickups=array(obj(name=TEXT,bbox_2d=BOX)),status=either('ok','missing'))
        prompt=(f"请在照片上定位要移动的「{phase['select']}」。从「{origin}」取出，送到「{phase['destination']}」，排除「{phase.get('exclude') or '无'}」。"
                "先按画面确定来源和接收容器，再在来源内找指定物品。左侧框中心横坐标小于右侧框。"
                "来源框包括完整容器外壁、上沿及提手，用于测量越障高度。若来源是桌面，找直接承托它的台面。"
                "「另一个」指除实际来源之外的另一个独立实物。来源有东西、目的地也有东西，都可以定位。"
                "source_receptacle 填来源整体框；receiving_receptacle 填目的容器整体框；receiving_name 填目的容器外观名。"
                "source_kind 按来源选容器或承托面。pickups 只列来源中匹配的物品，每件一次，框物品本身。"
                "能指出这三者填 ok，关键实物不可见填 missing。框均为左上右下 xyxy，0至1000。")
    content=phase.get('reference_content')
    live_pair=bool(content and (phase.get('move_holder') or content==phase['select']))
    if live_pair:
        box_or_null={'anyOf':[BOX,{'type':'null'}]}
        schema=obj(装内容物的容器框=box_or_null,接收容器框=box_or_null)
        prompt=('指出相关的两个独立容器的整体外框。一个是装着'+content+'的'+origin+'，另一个是'+phase['destination']+
                '。只给容器框，包含四边；看不到、不唯一填null。坐标左上右下0至1000。')
    elif content:
        # Bind the two vessels via a visible witness, not a coordinate saved before the action.
        prompt+=' Identify the source by visible contents: '+content+'. Label that content as pickup when moving its whole holder. If the relation is not visible, return missing.'
        if not phase.get('move_holder') and content!=phase['select']:
            schema['properties']['witness']=BOX
            schema['required'].append('witness')
            prompt+=' Box the identifying content '+content+' separately in witness; pickups must contain only '+phase['select']+'.'
    schema['properties']['departure']=either('先竖直提离','可边提边移')
    schema['required'].append('departure')
    prompt+=' 根据所选物体与邻近容器边沿的实际关系，标记拿起后的草图方向departure：物体在容器内或紧靠高边时先竖直提离，开放桌面可边提边移。'
    if history:
        prompt += '本阶段已放置的物品有'+ '、'.join(entry['name'] for entry in history if 'name' in entry)+ '。同名但位于其他位置的独立物品仍须列出。'
    raw,finish=ask(perception.qwen.endpoint,prompt,image.tobytes(),1200,schema)
    if finish!='stop': raise ValueError('收纳识别结果未完整返回')
    result=json.loads(raw)
    if compact:
        receiver = normalized_box(result['receiver'])
        if receiver is None:
            raw,finish=ask(perception.qwen.endpoint,'只框出一个符合「'+phase['destination']+'」的完整接收容器，紧框xyxy 0到1000。',
                           image.tobytes(),70,obj(目标框=image_box))
            receiver=normalized_box(json.loads(raw)['目标框']) if finish=='stop' else None
            if receiver is None:return None,None,'当前画面未定位到接收容器'
            result['receiver']=np.rint(receiver*1000).astype(int).tolist()
        holders=[normalized_box(value) for value in result['other_holders']]
        result = dict(status='ok', departure=result.get('departure'), items=[
            dict(item_name=entry['name'], item=entry['box'], container_name=phase['destination'],
                 container=result['receiver'], support='桌面或容器外') for entry in result['items']
        ])
    vertical_departure=result.get('departure')=='先竖直提离'
    if live_pair:
        holder,receiver=result['装内容物的容器框'],result['接收容器框']
        def valid(box):
            return box is not None and len(box)==4 and 0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000
        if not all(valid(b) for b in (holder,receiver)):
            return None,None,'当前画面未同时确认来源容器和接收容器'
        # Independent content grounding prevents the model copying the outer box to both roles.
        question=('Detect '+content+'. Return the tight bounding box around only the requested object (exclude its container). '
                  'Coordinates xyxy 0-1000. Return null if not visible.')
        answer,stop=ask(perception.qwen.endpoint,question,image.tobytes(),100,obj(bbox_2d=box_or_null))
        visible=json.loads(answer)['bbox_2d'] if stop=='stop' else None
        if not valid(visible):return None,None,'当前画面未确认所指内容物'
        if any(min(box_coverage(np.array(visible),np.array(b)),box_coverage(np.array(b),np.array(visible)))>.90 for b in (holder,receiver)):
            return None,None,'当前画面无法分清内容物与容器边缘'
        result=dict(status='ok',source_receptacle=holder,receiving_receptacle=receiver,
                    receiving_name=phase['destination'],pickups=[dict(name=content,bbox_2d=visible)])
    # Bind the receiving and source boxes to the instances observed for this stage.
    if phase.get('bound_boxes') and result.get('status') in ('ok','already_satisfied'):
        boxes=phase['bound_boxes']
        if origin:
            if 'origin' in boxes:result['source_receptacle']=(boxes['origin']*1000).tolist()
            if 'destination' in boxes:result['receiving_receptacle']=(boxes['destination']*1000).tolist()
        elif 'destination' in boxes:
            for entry in result['items']:
                predicted=normalized_box(entry['container'])
                if predicted is None or min(box_coverage(predicted,boxes['destination']),box_coverage(boxes['destination'],predicted))<.5:
                    if entry['support'] in ('容器内','跨在容器边缘'):entry['support']='无法确认'
                entry['container']=(boxes['destination']*1000).tolist()
    if bound_item is not None and not origin:
        for entry in result.get('items',[]):
            entry.update(item=(bound_item*1000).tolist(),item_name=phase['select'])
    if result['status']=='unsupported': raise ValueError('当前步骤仅支持将物品放入敞口容器：'+result['reason'])
    peers=bool(origin and (interchangeable(phase) or (phase.get('move_holder') and interchangeable(dict(phase,select=content)))))
    if result['status'] in ('uncertain','missing'):
        return None,None,result.get('reason') or '未能确认物品或接收容器'
    surface_origin=bool(origin and 'origin' not in phase.get('bound_boxes',{}) and not content and not peers and (result.get('source_kind')=='承托面' or origin in TABLE_ORIGINS))
    if origin:
        result['items']=[dict(item_name=p['name'],item=p['bbox_2d'],origin=result['source_receptacle'],
            container=result['receiving_receptacle'],container_name=result['receiving_name']) for p in result['pickups']]
    pinned=next((h['destination'] for h in history if h.get('destination')),None) if peers and not content else None
    binding_issue=False
    had_outside=False
    candidates=[]
    overlap_pending=False
    for row in result['items']:
        for role in (('item','container','origin') if origin else ('item','container')):
            box=np.asarray(row[role],float)/1000.
            if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[:2]>=box[2:]) or np.any((box<0)|(box>1)):
                raise ValueError('收纳视觉框无效')
            row[role]=box
        if not row['item_name'].strip() or not row['container_name'].strip():raise ValueError('收纳目标描述为空')
        item,container=row['item'],row['container']
        if compact and any(holder is not None and box_coverage(item,holder)>.85 and box_coverage(holder,item)<.65 for holder in holders):
            continue
        if compact and box_coverage(item,container)>.5:
            # Overlap alone cannot establish whether a target crosses the rim. Use
            # the original relation-aware survey on this frame instead of guessing.
            overlap_pending=True
            continue
        if surface_origin:
            support=row.pop('origin')
            if box_coverage(item,support)<.5 or box_coverage(item,container)>.5:
                binding_issue=True;continue
        elif origin:
            src=row['origin']
            # Corroborate instance roles against the same observation, never just the class name.
            if min(box_coverage(src,container),box_coverage(container,src))>.65:
                binding_issue=True;continue
            owner=container_owner(item,src,container)
            if owner is None:
                binding_issue=True;continue
            if 'witness' in schema['properties']:
                witness=np.asarray(result.get('witness',[]),float)/1000.
                if (witness.shape!=(4,) or not np.isfinite(witness).all() or np.any(witness[:2]>=witness[2:])
                        or np.any((witness<0)|(witness>1)) or box_coverage(witness,src)<=.5):
                    binding_issue=True;continue
            if peers:
                # The first observation binds direction for this run. Once bound, never
                # carry an item back merely because it now sits in the receiving container.
                if pinned:
                    matches=[visited(box,[pinned],frame,camera) for box in (src,container)]
                    if matches.count(True)!=1:binding_issue=True;continue
                    swap=matches[0]
                else:
                    swap=owner==1
                if swap:
                    src,container=container,src
                    row.update(origin=src,container=container,container_name=phase['destination'])
                    owner=1-owner
                if pinned and owner==1:continue
            if not peers and not content and owner==1:
                if phase['count']==1 and len(result['items'])==1:
                    return None,dict(already_inside=True,inside_box=item.tolist(),destination=remember(container,frame,camera,cfg)),row['item_name']+'已在指定目的容器内'
            if owner!=0:
                binding_issue=True;continue
        elif row['support']!='桌面或容器外':
            # A batch reply can repeat "inside" for every item. A box beside or
            # below the basket can still be checked by the measured footprint.
            bottom=np.array([(item[0]+item[2])/2,item[3]])
            off_basket=np.any((bottom<container[:2]-.01)|(bottom>container[2:]+.01))
            if row['support']!='容器内' or not off_basket or box_coverage(item,container)>.25:
                continue
        if phase.get('move_holder'):
            row['item']=row.pop('origin');row['item_name']=phase['origin'];row['rim_pick']=True
        had_outside=True
        if not visited(row['item'],history,frame,camera) and not deferred(row['item'],phase,frame,camera):
            row['exclude']=phase['exclude']
            row['vertical_departure']=vertical_departure
            if bound_item is not None:row['rim_pick']=True
            anchor=remember(row['item'],frame,camera,cfg)
            if not phase.get('inventory'):
                return row,anchor,None
            candidates.append((row,anchor))
    if candidates:
        first,anchor=candidates[0]
        if len(candidates)>1:
            anchor['pending']=dict(receiver=remember(first['container'],frame,camera,cfg),
                                   items=[dict(a,name=r['item_name']) for r,a in candidates[1:]])
        return first,anchor,None
    if overlap_pending:
        return survey(perception,frame,camera,cfg,instruction,dict(phase,inventory=False),history)
    seen_again = had_outside and any(entry.get('placed') for entry in history)
    if binding_issue:return None,None,'当前视角未能区分取物位置和接收位置'
    if (not origin and not had_outside and phase['count']==1 and result['items']
            and all(r['support']=='容器内' and box_coverage(r['item'],r['container'])>=.85 for r in result['items'])):
        row=result['items'][0]
        return None,dict(already_inside=True,inside_box=row['item'].tolist(),destination=remember(row['container'],frame,camera,cfg)),row['item_name']+'已在指定容器内，跳过本次抓放'
    return None,None,'已操作位置仍被识别为候选，本轮未重复抓取' if seen_again else ('当前画面未找到来源容器中符合指令的物品' if origin and not history else '')

