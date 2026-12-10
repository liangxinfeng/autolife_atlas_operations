"""Resolve cross-step references against visible receptacles before motion planning."""
import json

import cv2
import numpy as np

from ..qwen_rules import BOX, TEXT, array, ask, obj
from .transfer_request import box_coverage, grounded_contents, normalized_box, visited


class UnresolvedReference(ValueError):
    pass


def record_receiver(batch, phase, anchor):
    """Commit physical effects only after a placement, hold or confirmed existing result."""
    entries = batch.setdefault('receivers', {})
    refs = phase.get('refs', {})
    source = entries.get(str(refs.get('origin')))
    if source:
        for entry in entries.values():
            if entry['instance'] == source['instance']:
                entry['contents'] = [s for s in entry['contents'] if s != phase['select']]
    if phase['goal'] != 'inside' or not anchor:
        return
    index = batch['phase'] + 1
    previous = entries.get(str(refs.get('destination')))
    instance = previous['instance'] if previous else index
    contents = list(dict.fromkeys([*(previous['contents'] if previous else []), phase['select']]))
    record = dict(instance=instance, anchor=anchor, contents=contents, name=phase['destination'])
    for key, entry in list(entries.items()):
        if entry['instance'] == instance:
            entries[key] = dict(record)
    entries[str(index)] = record


def choose(phase, entries, candidates, frame, camera, base=None):
    """Match prior instances first. Select a different receiver only among remaining objects."""
    refs = phase['refs']
    selected = {}
    for stage in sorted({abs(value) for value in refs.values()} | set(phase.get('other_receivers',[]))):
        entry = entries.get(str(stage))
        if not entry:
            raise UnresolvedReference(f'第{stage}步尚无已确认的接收位置')
        instance = entry['instance']
        if instance in selected:
            continue
        hits = [i for i,c in enumerate(candidates) if instance in c['witnesses']]
        anchor=entry['anchor']
        same_base=base is None or ('base_anchor' in anchor and np.allclose(base,anchor['base_anchor'],atol=.01))
        if not hits and same_base:
            hits = [i for i,c in enumerate(candidates) if not c['witnesses'] and
                    visited(c['box'], [entry['anchor']], frame, camera)]
        if len(hits) != 1 or hits[0] in selected.values():
            raise UnresolvedReference(f'请让第{stage}步的容器和当前目标同时入镜')
        selected[instance] = hits[0]

    phase = dict(phase, bound_boxes={})
    for role, value in refs.items():
        instance = entries[str(abs(value))]['instance']
        old = selected[instance]
        if value < 0:
            excluded={old,*(selected[entries[str(n)]['instance']] for n in phase.get('other_receivers',[]))}
            permitted = [i for i,c in enumerate(candidates) if i not in excluded and c['eligible']]
            if not permitted:
                raise UnresolvedReference('画面中还未找到区别于先前容器的接收位置')
            old_box=candidates[old]['box']
            area=np.prod(old_box[2:]-old_box[:2])
            chosen=min(permitted,key=lambda i:abs(np.log(np.prod(candidates[i]['box'][2:]-candidates[i]['box'][:2])/area)))
        else:
            chosen = old
        c = candidates[chosen]
        phase['bound_boxes'][role] = c['box']
        phase['select' if role=='item' else role] = c['name']
    return phase


def bind_scene(qwen, phase, entries, frame, camera, base=None):
    refs = phase['refs']
    known = {}
    for n in [*refs.values(),*phase.get('other_receivers',[])]: 
        entry = entries.get(str(abs(n)))
        if not entry:
            raise UnresolvedReference(f'第{abs(n)}步尚无已确认的接收位置')
        known[entry['instance']] = dict(曾接收=entry['contents'],容器描述=entry['name'])
    prompt = ('逐一扫描整张图，列出桌上所有可以盛装物品的独立敞口容器，包括透明、半透明和编织材质。不要只返回最像篮子的一个。按实际盛装功能理解泛称。每个实物只列一次，紧框整个容器，不框内部物品。'
              '给可辨别的名称（材质颜色和当前左右位置）。witnesses只列其可见内容物能证明的历史容器编号；'
              '不得照搬历史位置或猜测，看不见证据就填[]。eligible表示符合接收容器种类或明确外观要求；'
              'eligible只给实际属于本任务所指收纳用具的物体。泛称篮筐时，独立的收纳篮或塑料收纳盒都符合；不能仅因有凹口就选为收纳用具。内容物、用过的包装、待收物本身不符合。用用户明确指定的材质颜色进一步筛选。另一个或同一个由程序处理。'
              '坐标为左上右下0到1000。历史：'+json.dumps(known,ensure_ascii=False)+
              '。本步要求：'+json.dumps({k:phase[k] for k in ('select','origin','destination')},ensure_ascii=False))
    schema = obj(containers=array(obj(name=TEXT,box=BOX,witnesses=array({'type':'integer'}),
                                      eligible={'type':'boolean'})))
    jpeg = cv2.imencode('.jpg',frame['image'])[1].tobytes()
    raw, stop = ask(qwen.endpoint,prompt,jpeg,650,schema)
    if stop != 'stop':
        raise UnresolvedReference('容器观察未完整返回')
    candidates = []
    for row in json.loads(raw)['containers']:
        box = normalized_box(row['box'])
        if box is None or not row['name'].strip():
            continue
        if any(min(box_coverage(box,c['box']),box_coverage(c['box'],box))>.65 for c in candidates):
            continue
        candidates.append(dict(row,box=box))
    for instance,description in known.items():
        if description['曾接收'] and not any(instance in c['witnesses'] for c in candidates):
            _,holder=grounded_contents(qwen,frame['image'],description['曾接收'][-1],'直接盛着它的敞口容器')
            if holder is not None:
                matches=[c for c in candidates if min(box_coverage(holder,c['box']),box_coverage(c['box'],holder))>.5]
                if len(matches)==1:matches[0]['witnesses'].append(instance)
    return choose(phase,entries,candidates,frame,camera,base)
