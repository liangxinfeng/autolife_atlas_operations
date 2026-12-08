"""Recognize disposable items on the visible tabletop; this module never moves the robot."""
from .cleanup_catalog import checked_types,library
import random
import time

import numpy as np

from .cleanup_identity import STATE_PROMPT, TaughtCategories, waste_family, review_family, LOCAL_REVIEW, KEEP
from .perception import duplicate_mask
from .cleanup_surface import overlaps_table, is_table_surface


CONTRAST = ('sponge', 'cleaning cloth', 'phone', 'wallet', 'keys')

def comparison_prompts(kinds):
    """Each detector query offers both disposal and retention alternatives."""
    protected = [word for word in CONTRAST if word not in kinds]
    group = []
    for phrase in kinds:
        words = [*group, phrase, *protected]
        if group and (len(words) > 16 or len('. '.join(words)) + 1 > 300):
            yield '. '.join([*group, *protected]) + '.'
            group = []
        group.append(phrase)
    if group:
        yield '. '.join([*group, *protected]) + '.'


def same_instance(first, second):
    largest = max(np.count_nonzero(first), np.count_nonzero(second))
    return largest > 0 and 2 * np.count_nonzero(first & second) >= largest


def disposal_names(labels,kinds):
    return [name.partition('=')[0].strip() for phrase,name in kinds.items()
            if any(' '+phrase+' ' in label for label in labels)]


def missed_table_regions(segment,frame,tables,items):
    """Search an empty tabletop in RGB and return instance masks in original pixels."""
    image=frame.get('image')
    if image is None:return []
    h,w=image.shape[:2];found=[]
    for table in tables:
        x,y=np.maximum(0,np.floor(table['box'][:2]).astype(int))
        r,b=np.minimum([w,h],np.ceil(table['box'][2:]).astype(int))
        # A background mask grazing the rim can be eligible by the loose overlap
        # rule, but it is no evidence that the interior has been searched well.
        if any(x<=(v['box'][0]+v['box'][2])/2<r and y<=(v['box'][1]+v['box'][3])/2<b for v in items+found):continue
        if r<=x or b<=y or (x==0 and y==0 and r==w and b==h):continue
        for v in segment({'image':image[y:b,x:r]},'all',prompt='discarded trash. litter.'):
            # A crop-wide "trash" mask is the search window itself.
            if np.allclose(v['box'],[0,0,r-x,b-y],rtol=0,atol=1):continue
            mask=np.zeros((h,w),bool)
            mask[y:b,x:r]=v['mask']
            box=(np.asarray(v['box'])+[x,y,x,y]).tolist()
            obj=dict(v,box=box,mask=mask)
            if not is_table_surface(obj,tables) and not duplicate_mask(mask,box,items+found):
                found.append(obj)
    return found


def review_region(perception,frame,item,state_labels,kinds,open_waste):
    family=review_family(state_labels)
    if 'image' not in frame:return {}
    labels={label.strip() for label in state_labels}
    if labels.intersection(KEEP) or any(set(label.split()) & {'phone','wallet','keys','plant'} for label in labels):return {}
    image=frame['image'];height,width=image.shape[:2]
    x,y,right,bottom=map(int,item['box']);pad=max(right-x,bottom-y)
    x=max(0,x-pad);y=max(0,y-pad);right=min(width,right+pad);bottom=min(height,bottom+pad)
    if right<=x or bottom<=y:return {}
    crop={'image':image[y:bottom,x:right]}
    mask=item['mask'][y:bottom,x:right]
    if not family:
        # Small items can be segmented as litter without a class in the full image.
        # Query this instance at crop scale, then challenge the proposed class below.
        queries=[word for words,_ in LOCAL_REVIEW.values() for word in words if open_waste or word in kinds]
        if not queries:return {}
        regions=perception.segmenter.proposals(crop,'all',prompt='. '.join(queries)+'.')
        local={v['semantic_label'] for v in regions
               if v['mask'].shape==mask.shape and same_instance(mask,v['mask'])}
        family=review_family(local)
        if not family:return {}
    positives,retained=LOCAL_REVIEW[family]
    if labels.intersection(retained):return {}
    enabled=[phrase for phrase in positives if phrase in kinds]
    if not enabled and not open_waste:return {}
    def best(prompt,required_phrase=None):
        score=0.
        for region in perception.segmenter.proposals(crop,'all',prompt=prompt):
            if region['mask'].shape!=mask.shape or not same_instance(mask,region['mask']):continue
            if required_phrase and ' '+required_phrase+' ' not in ' '+region['semantic_label'].strip().lower()+' ':continue
            score=max(score,float(region['detection_score']))
        return score
    phrase=(enabled or positives)[0]
    support=best(phrase+'.',phrase)
    if not support:return {}
    alternatives=tuple(dict.fromkeys((*retained,*KEEP))) if not state_labels else retained
    opposition=best('. '.join(alternatives)+'.')
    approved=support-opposition>=perception.cfg['match_margin'] and support>opposition
    name=kinds[phrase].partition('=')[0].strip() if enabled else family
    return dict(accepted=approved,kind=name,family=family,query=phrase,support=support,opposition=opposition)


def inspect_scene(perception, frame, store, request):
    started = time.monotonic()
    active=request['types']
    samples={k:v for k,v in library(store.root.parent)['samples'].items() if k in active}
    kinds = checked_types(active,samples)
    segment = perception.segmenter.proposals
    tables = segment(frame,'all',prompt='table. tabletop.')
    request['table_confirmed'] = bool(tables)
    request['table_boxes']=[list(t['box']) for t in tables]
    if not tables:
        perception.previous=[]
        return [],round((time.monotonic()-started)*1000,1)
    items, _ = perception.infer(frame, store, 'all', prompt='discarded trash. litter.')
    excluded = set()
    def distinct_objects(proposals):
        for item in proposals:
            if is_table_surface(item, tables):
                excluded.add(item.get('semantic_label', 'object'))
            else:
                yield item
    items = list(distinct_objects(items))
    extras=missed_table_regions(segment,frame,tables,items)
    generic_masks=[item['mask'] for item in items+extras]
    references=TaughtCategories(samples)
    states=list(distinct_objects(segment(frame,'all',prompt=STATE_PROMPT))) if request.get('open_waste') or references.profiles else []
    hints=list(dict.fromkeys(e['hint'] for examples in samples.values() for e in examples))
    hinted=[]
    for i in range(0,len(hints),5):
        hinted.extend(distinct_objects(segment(frame,'all',prompt='. '.join(hints[i:i+5])+'.')))
    evidence = []
    for prompt in comparison_prompts(kinds):
        for proposal in distinct_objects(segment(frame,'all',prompt=prompt)):
            evidence.append(proposal)
            label=' '+proposal['semantic_label'].lower().strip()+' '
            if (disposal_names([label],kinds) and overlaps_table(proposal,tables)
                    and not duplicate_mask(proposal['mask'],proposal['box'],items)
                    and not duplicate_mask(proposal['mask'],proposal['box'],extras)):
                extras.append(proposal)
    semantic_count=len(extras)
    if references.groups:
        for v in [*hinted,*states]:
            if (overlaps_table(v,tables) and not duplicate_mask(v['mask'],v['box'],items)
                    and not duplicate_mask(v['mask'],v['box'],extras)):
                extras.append(v)
    if extras:
        for index,(proposal,feature) in enumerate(zip(extras,perception.embed([v['crop'] for v in extras]))):
            if index>=semantic_count and not references.profiles and not references.lookup(feature,perception.cfg).get('id'):
                continue
            perception.counter+=1
            items.append(dict(proposal,id=perception.counter,feature=feature,name=proposal['semantic_label'],
                              product=None,match=dict(score=0),appearance_only=index>=semantic_count))
    if items:
        for item in items:
            mask = item['mask']
            labels = {' '+v['semantic_label'].lower().strip()+' ' for v in evidence
                      if same_instance(mask,v['mask'])}
            matched = disposal_names(labels,kinds)
            state_labels={' '+v['semantic_label'].lower().strip()+' ' for v in states if same_instance(mask,v['mask'])}
            sample=references.lookup(item['feature'],perception.cfg)
            alternate=references.alternate_view(perception,item,state_labels,sample)
            if alternate:sample=alternate
            example=sample.get('id')
            taught_hints={e['hint'] for e in samples.get(example,[])}
            localized=any(same_instance(mask,v['mask']) and any(
                set(h.split()) <= set(v['semantic_label'].lower().split()) for h in taught_hints if h!='object')
                for v in hinted) if example else False
            retained=[phrase for phrase in CONTRAST if phrase not in kinds
                      and any(' '+phrase+' ' in label for label in labels)]
            novel=waste_family(state_labels) if request.get('open_waste') and any(same_instance(mask,m) for m in generic_masks) else ''
            kind=example.partition('=')[0].strip() if example else ' / '.join(matched) or novel
            support = '' if overlaps_table(item,tables) else '图像中与桌面没有重叠'
            review={}
            if (not kind and not support and not retained and
                    any(same_instance(mask,m) for m in generic_masks)):
                review=review_region(perception,frame,item,state_labels,kinds,request.get('open_waste',False))
                if review.get('accepted'):kind=review['kind']
            reason = support or (
                '识别到保留类别（'+' / '.join(retained)+'）' if retained and not localized and
                (not alternate or any(k in retained for k in ('phone','wallet','keys')))
                else '局部复核未能区分垃圾和保留物' if review and not review['accepted']
                else '种类不明确或未列入清单' if not kind else '')
            if kind and not reason:
                item['name']=kind
            item['cleanup'] = dict(kind=kind or '疑似垃圾', reason=reason, on_table=not support,
                source='sample' if example else 'catalog' if matched else 'waste_state' if novel else 'region_review' if kind else '',
                state_labels=sorted(label.strip() for label in state_labels),
                labels=sorted(label.strip() for label in labels),retained=retained,sample=sample,
                sample_localized=localized)
            if 'image' in frame:
                box=item['box'];height,width=frame['image'].shape[:2]
                col=min(2,max(0,int(1.5*(box[0]+box[2])/width)))
                row=min(2,max(0,int(1.5*(box[1]+box[3])/height)))
                item['cleanup'].update(box=list(box),image_region=(('左上','上方','右上'),('左侧','中央','右侧'),('左下','下方','右下'))[row][col])
            if review:item['cleanup']['region_review']=review
    items=[v for v in items if not v.get('appearance_only') or v['cleanup']['sample'].get('id')]
    request['excluded_table_labels'] = sorted(excluded)
    return items, round((time.monotonic()-started)*1000, 1)


def skip_reason(item):
    info=item.get('cleanup') or {}
    if not info.get('on_table'):
        return info.get('reason') or '未确认物品与桌面重叠'
    if info.get('decision') in ('KEEP','REVIEW'):
        return info.get('reason') or '未确认是垃圾'
    return info.get('reason','未确认是垃圾')


def previous_failures(previous,failures,current):
    """Carry a failed attempt across one stationary rescan even if IDs change."""
    result={}
    for old in previous:
        if old['id'] not in failures or 'box' not in old:continue
        a,b,c,d=old['box']
        for item in current:
            if 'box' not in item or old.get('cleanup',{}).get('kind')!=item.get('cleanup',{}).get('kind'):continue
            x,y,r,s=item['box']
            overlap=max(0,min(c,r)-max(a,x))*max(0,min(d,s)-max(b,y))
            union=(c-a)*(d-b)+(r-x)*(s-y)-overlap
            if union>0 and overlap/union>=.75:
                result[item['id']]=failures[old['id']]
    return result


def candidates(items):
    ids = [v['id'] for v in items if not skip_reason(v)]
    random.shuffle(ids)
    return ids


def prioritize_dock_target(ids, items, history):
    """Promote one fresh eligible item. The remaining random order stays intact."""
    if not ids or not history:
        return None
    pixel = history.get('pixel')
    old = np.asarray(history.get('appearance') or [], dtype=float)
    by_id = {item['id']: item for item in items}
    def cost(ident):
        item = by_id[ident]
        left, top, right, bottom = item['box']
        distance = 0.
        if pixel is not None:
            center = np.array([(left + right)/2, (top + bottom)/2])
            diagonal = max(1., np.hypot(right-left, bottom-top))
            distance = .20 * np.log1p(np.linalg.norm(center-pixel)/diagonal)
        current = np.asarray(item.get('cleanup_feature') or [], dtype=float)
        if old.size and current.shape == old.shape:
            similarity = old @ current / max(1.e-12, np.linalg.norm(old)*np.linalg.norm(current))
            return distance + 1. - similarity
        return distance + (1. if old.size else 0.)
    if pixel is None and not old.size:
        return None
    best = min(ids, key=cost)
    ids.remove(best)
    ids.insert(0, best)
    return best


def reobserve_target(perception,frame,store,chosen,scene_items,*,cleanup=False):
    """Use the scan as an RGB prompt. Only a fresh, matched mask can supply grasp geometry."""
    from .point_selection import NoPointMask,reobserve
    from .selection import resolve_selected

    detail=dict(method='local_sam2',selected_id=chosen['id'],frame_id=frame['frame_id'])
    if chosen['mask'].shape!=frame['image'].shape[:2]:
        return None,dict(detail,reason='复核画面尺寸已变化，无法定位原目标')
    try:
        fresh=reobserve(perception,frame,store,chosen,box=chosen['box'])
    except NoPointMask:
        return None,dict(detail,reason='原目标位置未分出有效轮廓',candidates=[])
    nearby=[item for item in scene_items if np.any(item['mask'] & fresh[0]['mask'])]
    isolated=(cleanup and len(nearby)==1 and nearby[0]['id']==chosen['id'] and not skip_reason(chosen))
    selected,identity=resolve_selected(chosen,fresh,isolated_trash=isolated)
    detail.update(identity)
    if selected is None:return None,detail

    # If two original objects overlap this new mask, check which one it belongs to.
    if len(nearby)>1:
        origin,reverse=resolve_selected(fresh[0],nearby)
        detail['nearby']=reverse['candidates']
        if origin is None or reverse['detector_id']!=chosen['id']:
            return None,dict(detail,reason='局部轮廓与邻近物体重叠，无法唯一确认原目标')
    selected['semantic_label']=chosen.get('semantic_label','')
    if 'cleanup' in chosen:selected['cleanup']=chosen['cleanup']
    return selected,detail


def confirm_rescanned_trash(chosen,items):
    """A new table classification must confirm this individual before trying the free arm."""
    from .selection import resolve_selected
    nearby=[item for item in items if np.any(item['mask'] & chosen['mask'])]
    isolated=len(nearby)==1 and not skip_reason(nearby[0])
    selected,detail=resolve_selected(chosen,nearby,isolated_trash=isolated)
    if selected is not None and (reason:=skip_reason(selected)):
        return None,dict(detail,reason=reason)
    return selected,detail


def grasp_shape(perception,frame,selected):
    """Trash is a disposal decision. Recover the physical shape of this specific mask for planning."""
    if not selected.get('cleanup'):return ''
    mask=selected['mask']
    if selected['cleanup'].get('source')=='qwen':
        words=set(selected.get('semantic_label','').lower().split())
        return 'cylinder' if words & {'bottle','can'} else ''
    for proposal in perception.segmenter.proposals(frame,'all',prompt='bottle. beverage can.'):
        other=proposal['mask']
        words=set(proposal['semantic_label'].lower().split())
        if (words & {'bottle','can'} and
                np.count_nonzero(mask & other)>.5*max(np.count_nonzero(mask),np.count_nonzero(other))):
            return 'cylinder'
    return ''


def report(items, failures, picked):
    entries = []
    for item in items:
        ident = item['id']
        info = item.get('cleanup') or {}
        reason = failures.get(ident) or skip_reason(item)
        entries.append(dict(id=ident, name=info.get('kind','疑似垃圾'), reason=reason,on_table=bool(info.get('on_table')),
                            state='picked' if ident==picked else 'skipped' if reason else 'remaining'))
    left = [e for e in entries if e['state']!='picked' and e['on_table']]
    outside=[f"#{e['id']} {e['name']}"+('（画面'+v['cleanup']['image_region']+'）'
             if (v.get('cleanup') or {}).get('image_region') else '') for e,v in zip(entries,items) if not e['on_table']]
    details = '；'.join(f"#{e['id']} {e['name']}"+(f"（{e['reason']}）" if e['reason'] else '') for e in left)
    outcome = f'已完成抓取 #{picked}' if picked is not None else '本次未抓取'
    text = f'桌面清理：{outcome}。本轮画面剩余 {len(left)} 项'+('：'+details if details else '。')
    if outside:text=text.rstrip('。')+'。桌面框外已跳过：'+'、'.join(outside)+'。'
    return dict(picked=picked, remaining=len(left),items=entries, text=text)
