"""Ground a named object and a pinching site in the same observation."""
import json
import re

import cv2
import numpy as np

from ..qwen_rules import BOX, POINT, TEXT, ask, either, obj
from ..visual_box_selection import segment_box
from . import grip_guide


def query(qwen, image, prompt, schema):
    ok, jpeg = cv2.imencode('.jpg', image)
    if not ok:
        raise ValueError('无法读取交互画面')
    raw, finish = ask(qwen.endpoint, prompt, jpeg.tobytes(), 240, schema)
    if finish != 'stop':
        raise ValueError('交互目标定位结果不完整')
    return json.loads(raw)


def side_box(qwen,image,item):
    """Use a side crop only for unambiguous image-relative requests."""
    from .transfer_request import normalized_box
    side=re.search(r'([左右])(?:边|侧|方|手边)',item)
    if not side:return None
    width=image.shape[1]
    start,end=(0,round(width*.58)) if side[1]=='左' else (round(width*.42),width)
    prompt=(f'只定位「{item}」。返回整个实物的紧框，包含自身外伸把手。遵守指定的颜色、材质，未指定时允许同类不同外观。'
            '不存在填null。归一化xyxy，0到1000。')
    result=query(qwen,image[:,start:end],prompt,obj(bbox_2d={'anyOf':[BOX,{'type':'null'}]}))
    box=normalized_box(result.get('bbox_2d'))
    if box is not None and box[0]>.005 and box[2]<.995:
        box[[0,2]]=(start+box[[0,2]]*(end-start))/width
        return box

RIM = '露出且可从上方跨夹的上沿'

def ground_pick(qwen,image,phase):
    """Locate a movable item, using its source as a search region when specified."""
    item,origin=phase['select'],phase.get('origin')
    from .transfer_request import TABLE_ORIGINS, box_coverage, distinct_holder, grounded_holder, normalized_box
    bindings=phase.get('bound_boxes',{})
    if 'item' in bindings:
        box=bindings['item']
        holder=bindings.get('origin')
        if holder is None and origin not in TABLE_ORIGINS:
            holder=grounded_holder(qwen,image,box,item,origin)
        return item,box,holder
    if not origin or origin in TABLE_ORIGINS:
        box=side_box(qwen,image,item) if not phase.get('exclude') else None
        if box is not None:return item,box,grounded_holder(qwen,image,box,item)
        prompt=(f"在当前照片中框出一个「{item}」。如果是篮、筐、盒等容器，框住容器四壁和篮沿组成的整个实物，"
                "不能用其内容物代替；指定透明、材质、方位时遵循描述，泛指时任选一个符合的实物。"
                f"排除：{phase['exclude'] or '无'}。只找可拿的独立实物，排除机器人本体、末端和已拿在手里的东西。"
                "先核对目标类别再填框。不可用相似物品凑数，如有螺纹瓶盖的小口水瓶不是敞口饮水杯。"
                "找不到符合目标的独立物品就填null。坐标为紧框xyxy，0至1000。"
                )
        prompt+=('另外标出直接盛着所选实物的敞口容器，框完整外壁。仅相邻、在前后方、'
                 '或只是画面重叠时，来源框填null。不要把桌面、物品自身或其内容物当成来源。'
                 + ('要求桌面上的实物，排除容器内的物品。' if origin else ''))
        nullable={'anyOf':[BOX,{'type':'null'}]}
        if phase.get('part'):
            prompt+=f"指定抓持「{phase['part']}」，目标框应含这个部位和与它连接的整个物体，后续再单独定位部位。"
        reply=query(qwen,image,prompt,obj(目标框=nullable,来源框=nullable))
        box=normalized_box(reply['目标框'])
        holder=normalized_box(reply.get('来源框'))
        if box is not None:
            holder=distinct_holder(box,holder)
            if holder is None:
                holder=grounded_holder(qwen,image,box,item)
            return item,box,holder
    else:
        from .transfer_request import grounded_contents
        box,holder=grounded_contents(qwen,image,item,origin,phase['exclude'])
        fixed=phase.get('bound_boxes',{}).get('origin')
        if box is not None and fixed is not None:
            if min(box_coverage(holder,fixed),box_coverage(fixed,holder))<.5:box=None
        if box is not None:return item,box,holder
    raise ValueError('当前画面未确认'+(('「'+origin+'」内的') if origin else '')+item)


def classify_pick(qwen,image,name,box,advice=None):
    """Check the proposed instance with local visual evidence before choosing its contact."""
    height,width=image.shape[:2]
    x,y,r,b=np.rint(np.asarray(box)*[width,height,width,height]).astype(int)
    dx,dy=max(6,(r-x)//7),max(6,(b-y)//7)
    l,top=max(0,x-dx),max(0,y-dy)
    crop=image[top:min(height,b+dy),l:min(width,r+dx)].copy()
    if not crop.size:raise ValueError('目标框无有效图像')
    cv2.rectangle(crop,(x-l,y-top),(r-l-1,b-top-1),(0,165,255),1)
    prompt=f'橙框标出待拿物体。按可见实物核对「{name}」，只看框中主体，不以周围物品替代。若目标是敞口收纳器具，允许同类不同材质。请给出物品的实际名称并核实类别。夹爪已夹住的才填机械手，放在桌上、地面或容器中都填场景。目标自身有专用握柄、把手则选独立握持部。无柄收纳器具才选宽筐边框。杯、瓶、罐、布和一般实物均为常规。'
    result=query(qwen,crop,prompt+grip_guide.PROMPT,obj(实物类别=TEXT,类别相符=either('否','是'),承托=either('机械手','场景','不明'),
                                       抓法=either('常规','宽筐边框','独立握持部'),合爪方向=grip_guide.FIELD))
    if advice is not None:advice['grip_advice']=grip_guide.advice(result)
    if result['类别相符']=='否' or result['承托']=='机械手':
        raise ValueError(f'当前画面未确认可拿取的「{name}」：'+result['实物类别']+' / '+result['承托'])
    return result['抓法']


def part_lines(mask):
    """Follow the long axis of a local graspable patch, away from its edges."""
    xy=np.column_stack(np.nonzero(mask)[::-1])
    if len(xy)<12:return []
    _,axes=np.linalg.eigh(np.cov(xy.T))
    axis=axes[:,-1]
    if axis[np.argmax(np.abs(axis))]<0:axis=-axis
    along=xy@axis
    lo,hi=np.percentile(along,[3,97])
    length=min(32.,.55*(hi-lo))
    if length<6:return []
    result=[]
    # Sample the middle of the shaft before moving to its bends or anchors.
    for t in (.5,.46,.54,.42,.58,.34,.67):
        mid=lo+t*(hi-lo)
        stripe=xy[np.abs(along-mid)<3]
        if len(stripe)<3:continue
        center=np.median(stripe,axis=0)
        line=center+np.array([[-.5],[.5]])*length*axis
        uv=np.rint(np.linspace(*line,9)).astype(int)
        if np.all((uv>=0)&(uv<mask.shape[::-1])) and mask[uv[:,1],uv[:,0]].all():
            result.append(line.tolist())
    return result


def has_extension(mask):
    """Only pay for a second look if a narrow extension leaves the main body."""
    a=mask.astype(np.uint8)
    x,y,w,h=cv2.boundingRect(a)
    if min(w,h)<12:return False
    crop=a[y:y+h,x:x+w]
    radius=max(3,round(min(w,h)*.15))
    d=radius*2+1
    solid=cv2.morphologyEx(crop,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(d,d)),
                           borderType=cv2.BORDER_CONSTANT,borderValue=0)
    if not solid.any():return False
    gap=cv2.distanceTransform(1-solid,cv2.DIST_L2,5)
    return np.count_nonzero((gap>1.5*radius)&(crop>0))>.01*crop.sum()


def select_part(perception,frame,layer,requested='',strategy='常规'):
    """Explicit part wins. Auto selection needs a distinct, attached grip."""
    fallback=requested or (RIM if strategy=='宽筐边框' else '')
    if not requested and strategy=='常规' and not has_extension(layer['mask']):return ''
    if not hasattr(perception,'segmenter'):return fallback
    from .transfer_request import normalized_box
    x,y,r,b=np.asarray(layer['box'],int)
    dx,dy=max(24,int((r-x)*.44)),max(24,int((b-y)*.44))
    l,t=max(x-dx,0),max(y-dy,0)
    image=frame['image']
    crop=image[t:b+dy,l:r+dx].copy()
    cv2.rectangle(crop,(x-l,y-t),(r-l-1,b-t-1),(0,165,255),1)
    prompt=(f'橙框是要提起的{layer["name"]}。查找指定抓取部位「{requested}」。如果未指定，仅选择物体自身突出可握的提手或手柄，否则选本体。'
            '看清橙框外的连接结构。只框选部位本身，不框住整个物品。坐标xyxy归一化0至1000。')
    try:
        reply=query(perception.qwen,crop,prompt,obj(描述=TEXT,部位=TEXT,部件框={'anyOf':[BOX,{'type':'null'}]}))
    except (ValueError,TimeoutError,OSError):
        return fallback
    name=reply['部位'].strip()
    box=normalized_box(reply['部件框'])
    if box is None or not name or '本体' in name:return fallback
    if not requested and not re.search(r'把手|提手|拉手|握|柄|提环|抓手|handle|grip',name,re.I):return fallback
    h,w=crop.shape[:2]
    box=(box*[w,h,w,h]+[l,t,l,t])/np.tile(image.shape[1::-1],2)
    try:piece=segment_box(perception,frame,box)['mask']
    except ValueError:return fallback
    # SAM may return the entire tool for a small handle, or an adjacent item.
    whole=layer['mask']
    if piece.sum()>.68*whole.sum() or not (piece & cv2.dilate(whole.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)).any():
        return fallback
    # A small ROI can invert foreground/background. Recover the section
    # of the already segmented owner inside the requested part box.
    overlap=np.count_nonzero(piece & whole)
    if 0 < overlap < .75*piece.sum():
        from ..visual_box_selection import dominant_component
        a,c,d,e=np.rint(box*np.tile(image.shape[1::-1],2)).astype(int)
        patch=np.zeros_like(whole)
        patch[c:e,a:d]=whole[c:e,a:d]
        patch=dominant_component(patch)
        if max(12,.5*overlap)<=patch.sum()<.68*whole.sum():
            piece=patch
    lines=part_lines(piece)
    if not lines:return fallback
    combined=whole|piece
    x,y,w,h=cv2.boundingRect(combined.astype(np.uint8))
    layer.update(part_lines=lines,mask=combined,box=[x,y,x+w,y+h])
    return requested or name


def locate(perception, frame, phase, transform, cfg):
    qwen=perception.qwen
    qwen.start()
    name,box,holder=ground_pick(qwen,frame['image'],phase)
    advice={}
    strategy=classify_pick(qwen,frame['image'],name,box,advice)
    from .transfer_request import TABLE_ORIGINS
    origin=phase.get('origin')
    if holder is None:
        layer=segment_box(perception,frame,box)
    else:
        from ..visual_box_selection import segment_boxes
        from .source_container import measure_source
        layer,container=segment_boxes(perception,frame,[box,holder])
        if isinstance(layer,ValueError):raise layer
        if isinstance(container,ValueError):
            raise ValueError('来源容器轮廓未确认，请重新观察') from container
        source=measure_source(frame,transform,cfg,layer['mask'],container['mask'])
        layer['source_container_box']=container['box']
        if source is not None:
            if origin in TABLE_ORIGINS:raise ValueError('物品在容器内，不在所指定的桌面')
            layer['source_container']=source
    if origin and origin not in TABLE_ORIGINS and 'source_container' not in layer:
        raise ValueError('未从深度确认所指物品在来源容器内')
    layer.update(name=name, product=None, match={'score':0.},**advice)
    from ..core import crop_object
    layer['crop']=crop_object(frame['image'],layer['mask'])
    layer['feature']=perception.embed([layer['crop']])[0]
    part=select_part(perception,frame,layer,phase.get('part') or '',strategy)
    from .inspection import active
    ctx=active.get()
    if ctx:
        ctx.event('handoff',title='抓法选择',detail=dict(物品=name,视觉判断=strategy,
                  指令部位=phase.get('part') or '',实际夹取部位=part or '',
                  来源='容器内' if 'source_container' in layer else '普通场景',
                  选择='上方进出容器' if 'source_container' in layer else ('指定部位' if phase.get('part') else part or strategy)))
    if part:
        sites=contact_sites(qwen,frame,layer,part,transform,cfg)
        layer['contact_segment_px']=sites[0][0]
        layer['contact_sites_px']=[row[0] for row in sites]
    return layer


def scene_changed(image,old,item):
    if image.shape!=old.shape:return True
    x,y,r,b=map(int,item['box'])
    regions=[(x,y,r,b)]
    if item.get('source_container_box') is not None:
        regions.append(tuple(map(int,item['source_container_box'])))
    for site in item.get('contact_sites_px',[]):
        u,v=np.rint(np.mean(site,axis=0)).astype(int)
        regions.append((max(x,u-12),max(y,v-12),min(r,u+13),min(b,v+13)))
    return any(i>=k or j>=l or np.abs(image[j:l,i:k].astype(np.int16)-old[j:l,i:k]).mean()>5
               for i,j,k,l in regions)


def choose_contact(qwen,frame,layer,part,view,cfg):
    return contact_sites(qwen,frame,layer,part,view,cfg)[0]


def contact_sites(qwen,frame,layer,part,view,cfg):
    from ..bottle import object_points
    points,pixels,_=object_points(frame,layer['mask'],view,cfg,False)
    candidates=[]
    for site in layer.get('part_lines') or segment(qwen,frame['image'],layer,part):
        try:point,geometry=measure(points,pixels,site)
        except ValueError:continue
        candidates.append((site,point,geometry['part_model']))
    if layer.get('part_lines') and candidates:
        # Prefer exposed points near the centre of the measured shaft.
        middle=candidates[0][1]
        def cost(row):
            offset=np.linalg.norm(row[1]-middle)
            return np.linalg.norm(row[1][:2])+.23*offset
        local=[row for row in candidates if np.linalg.norm(row[1]-middle)<=.022]
        primary=min(local,key=cost)
        backup=next((row for row in sorted(local,key=cost)
                     if np.linalg.norm(row[1]-primary[1])>=.007),None)
        if backup is not None:return [primary,backup]
        candidates=[primary,*candidates]
    return rank_contacts(candidates)


def rank_contacts(candidates):
    if not candidates:raise ValueError('指定部位没有连续的可测夹持表面')
    # Rank only visually accepted segments. Prefer the near side; preserve semantic
    # ordering within each 3 cm band. One distinct backup suffices.
    ranges=[np.linalg.norm(p[:2]) for _,p,_ in candidates]
    nearest=min(ranges)
    ranked=sorted(zip(ranges,candidates),key=lambda pair:int((pair[0]-nearest)/.03))
    best=ranked[0][1]
    backup=next((row for _,row in ranked[1:] if np.linalg.norm(row[1]-best[1])>=.035),None)
    return [best,backup] if backup is not None else [best]


def segment(qwen, image, layer, part):
    x,y,r,b = np.asarray(layer['box'], int)
    crop = image[y:b,x:r].copy()
    mask=layer['mask'][y:b,x:r]
    lines=cv2.createLineSegmentDetector().detect(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY))[0]
    sites=[]
    for line in sorted([] if lines is None else lines[:,0].reshape(-1,2,2),
                       key=lambda p:-np.linalg.norm(p[1]-p[0])):
        length=np.linalg.norm(line[1]-line[0])
        if length<10:break
        center=line.mean(axis=0)
        i,j=center.astype(int)
        if not mask[max(0,j-3):j+4,max(0,i-3):i+4].any():continue
        if any(np.linalg.norm(center-s.mean(axis=0))<min(crop.shape[:2])*.12 for s in sites):continue
        sites.append(center+(line-center)*min(1.,20/length))
        if len(sites)==9:break
    if sites:
        from .visual_sketch import propose
        accepted=propose(qwen,image,layer['box'],'在'+layer['name']+'的'+part+
            '上选择两指能跨夹的实体位置。只能选指定部位本身，不能用其他部位代替。排除遮挡和桌面',sites)
        if accepted:return accepted
    prompt = ('This crop shows '+layer['name']+'. Choose one accessible solid segment of the requested part: '
              +json.dumps(part, ensure_ascii=False)+'. Prefer an exposed side facing the camera with finger space '
              'on both sides. Use only the requested part. Never substitute a different part. '
              'Mark two nearby points ALONG the same solid edge or grip; their midpoint is the '
              'actual pinch site. Avoid the interior, objects inside, table, and occlusions. '
              'Use xy coordinates 0..1000 relative to THIS crop. If unavailable answer missing.')
    reply = query(qwen, crop, prompt, obj(status=either('found','missing'), start=POINT, end=POINT))
    line = np.array([reply['start'],reply['end']],float)/1000.
    if reply['status']!='found' or np.any((line<0)|(line>1)):
        raise ValueError('当前视角无法确认所指夹持部位：'+part)
    return [(line*[r-x,b-y]+[x,y]).tolist()]


def measure(points, pixels, line):
    """Contact is local; the carried volume covers the observed whole object."""
    line=np.asarray(line,float)
    tangent=line[1]-line[0]
    length=np.linalg.norm(tangent)
    if length<3:
        raise ValueError('所选夹持部位的方向不明确')
    along=(pixels-line[0])@(tangent/length)
    across=np.abs((pixels-line[0])@np.array([-tangent[1],tangent[0]])/length)
    ends=[]
    for fraction in (.25,.75):
        nearby=(np.abs(along-length*fraction)<=max(3.,length*.2)) & (across<=5)
        if np.count_nonzero(nearby)<3:
            raise ValueError('指定部位缺少同物体的实测深度')
        ends.append(np.median(points[nearby],axis=0))
    axis=ends[1]-ends[0]
    norm=np.linalg.norm(axis)
    if not .004<norm<.20:
        raise ValueError('指定部位的两端不在同一段可夹表面')
    center=np.mean(ends,axis=0)
    strip=points[(along>=0)&(along<=length)&(across<=5)]
    strip=strip[np.linalg.norm(strip-center,axis=1)<norm+.012]
    if len(strip)<4:
        raise ValueError('未测到连续的夹持表面')
    perp=strip-center-np.outer((strip-center)@(axis/norm),axis/norm)
    width=max(.003,float(2*np.percentile(np.linalg.norm(perp,axis=1),85)))
    lo,hi=np.percentile(points,[1,99],axis=0)
    size=np.maximum(hi-lo,.008)
    model=dict(diameter_m=width,depth_m=width,height_m=float(size[2]),part_axis=(axis/norm).tolist(),
               payload_size=(size+.012).tolist(),payload_offset=((hi+lo)/2-center).tolist())
    # A five-pixel centre strip estimates the tangent, not the shaft thickness.
    # Store a small measured cross-section so each wrist can project its own width.
    band=points[(along>=0)&(along<=length)&(across<=length)]-center
    band-=np.outer(band@(axis/norm),axis/norm)
    band=band[np.linalg.norm(band,axis=1)<.055]
    if len(band)>=12:
        model['part_band']=band[::max(1,len(band)//128)].round(5).tolist()
    from .source_container import sampled_points
    if len(points)>=32:
        model['part_surface']=sampled_points(points,.008).round(4).tolist()
    return center,dict(center_source='semantic_part',geometry='part_contact',points=len(strip),
                       observed_height_mm=size[2]*1000,part_model=model)
