"""Standalone image review against a local llama.cpp vision server. No robot interfaces."""
import base64
import io
import json
import math
import time

import requests
from PIL import Image



TEXT={'type':'string'}
def obj(**fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
def array(item,size=None):
    spec={'type':'array','items':item}
    if size:spec.update(minItems=size,maxItems=size)
    return spec
def either(*values):
    return {'type':'string','enum':list(values)}
POINT=array({'type':'integer'},2)
BOX=array({'type':'integer'},4)
ITEM=obj(name=TEXT,decision=either('clear','review'),point_2d=POINT)
SCHEMA={
    'T':obj(table={'anyOf':[BOX,{'type':'null'}]}),
    'L':obj(remove=array(obj(item=TEXT,point_2d=POINT))),
    'N':obj(items=array(ITEM)), 'Q':array(ITEM),
    'X':obj(appearance=TEXT,decision=either('clear','keep','review')),
    'W':obj(外观=TEXT,处置=either('清理','保留','待确认')),
    'B':obj(items=array(obj(name=TEXT,bbox_2d=BOX))),
    'C':obj(category={'anyOf':[TEXT,{'type':'null'}]})
}
LISTS={'L':'remove','N':'items','B':'items','Q':None}

def ask(endpoint,prompt,content,max_tokens=240,schema=None,*,timeout=(2,45),reference=None):
    message=[]
    for image in (reference,content):
        if image is not None:
            encoded=base64.b64encode(image).decode()
            message.append(dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+encoded)))
    message.append(dict(type='text',text=prompt))
    req=dict(model='qwen-test',temperature=0,seed=42,max_tokens=max_tokens,cache_prompt=False,
             messages=[dict(role='user',content=message)])
    if schema is not None:
        req['response_format']={'type':'json_schema','json_schema':{'name':'visual_result','schema':schema,'strict':True}}
    from autolife_atlas_operations.interaction.inspection import active, traced_reply
    ctx = active.get()
    if ctx is not None:
        return traced_reply(ctx,endpoint,prompt,content,req,timeout,reference,schema)
    res=requests.post(endpoint.rstrip('/')+'/v1/chat/completions',json=req,timeout=timeout)
    res.raise_for_status()
    packet=res.json()
    choices=packet.get('choices') if isinstance(packet,dict) else None
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
        return '', 'invalid_reply'
    choice=choices[0];message=choice.get('message')
    raw=message.get('content') if isinstance(message,dict) else None
    return (raw if isinstance(raw,str) else ''),choice.get('finish_reason')

def unpack(raw,rule):
    """Only commit closed JSON values. Never invent coordinates, labels or votes."""
    import re
    raw=raw.strip()
    if raw.startswith('```'):
        raw=raw.partition('\n')[2].strip().removesuffix('```').rstrip()
    decoder=json.JSONDecoder()
    try:
        value,end=decoder.raw_decode(raw)
    except ValueError:
        value=None
    else:
        if isinstance(value,dict) and set(SCHEMA[rule].get('required',[]))<=value.keys() and SCHEMA[rule]['type']=='object':
            if rule not in LISTS or isinstance(value.get(LISTS[rule]),list):return value,True
        if rule=='Q' and isinstance(value,list):return value,True
    if rule not in LISTS:return None,False
    key=LISTS[rule]
    prefix=(r'^\{\s*"'+key+r'"\s*:\s*\[') if key else r'^\['
    opening=re.match(prefix,raw)
    rows=[]
    if opening:
        rest=raw[opening.end():].lstrip()
        while rest.startswith('{'):
            try:row,pos=decoder.raw_decode(rest)
            except ValueError:break
            if isinstance(row,dict):rows.append(row)
            rest=rest[pos:].lstrip()
            if not rest.startswith(','):break
            rest=rest[1:].lstrip()
    return ({key:rows} if key else rows),False

def structured(endpoint,prompt,content,rule,notes):
    if any(n.get('finish')=='service_unavailable' for n in notes):return None
    schema=SCHEMA[rule]
    if rule in LISTS:
        prompt+=' One entry per physical object, one center or box per instance. Do not trace points along its edges. Use brief names.'
    if rule=='L':
        prompt+=' Keep item names to one word such as scrap, foil, paper or wrapper. End immediately after the last distinct piece.'
    limit=800 if rule=='B' else 384 if rule in LISTS else 150
    first_rows=[]
    for attempt in range(2):
        try:
            raw,finish=ask(endpoint,prompt,content,limit,schema)
        except requests.RequestException as exc:
            notes.append(dict(stage=rule,finish='service_unavailable',error=str(exc)[:200]))
            return None
        value,complete=unpack(raw,rule)
        if complete:return value
        rows=value.get(LISTS[rule]) if isinstance(value,dict) and rule in LISTS else value
        if rows and rule=='L' and not attempt:
            # A truncated scrap list may walk along a single thin object.
            # Request an independent concise inventory before trusting these centers.
            first_rows=rows
            prompt=('Inspect the entire table once. List detached pieces of waste sheet material, from left to right. '
                    'Give each whole piece a short material name and just one center. Intact belongings, tools, credentials '
                    'and unopened supplies stay. Output compact JSON.')
            continue
        if rows or attempt:
            if not rows and first_rows:
                value={'remove':first_rows}
                rows=first_rows
            notes.append({'stage':rule,'finish':finish,'kept_rows':len(rows) if isinstance(rows,list) else 0})
            return value
        prompt+=' Return only the requested concise JSON.'
        limit=min(limit*2,1600)


def review_image(data, endpoint, rules_path, notes=None):
    started = time.monotonic()
    found = []
    confirmed_containers = set()
    notes = [] if notes is None else notes
    rules=rules_path if isinstance(rules_path,dict) else json.loads(rules_path.read_text(encoding='utf8'))
    picture = Image.open(io.BytesIO(data)).convert('RGB')
    width, height = picture.size

    def query(rule,content):
        return structured(endpoint,rules[rule],content,rule,notes)

    def closeup(point):
        x, y = round(point[0]*width/1000), round(point[1]*height/1000)
        half = max(3, round(min(width,height)*.055))
        crop = picture.crop((max(0,x-half),max(0,y-half),min(width,x+half),min(height,y+half)))
        buf = io.BytesIO()
        crop.resize((crop.width*4,crop.height*4), Image.Resampling.BICUBIC).save(buf,'JPEG',quality=93)
        return buf.getvalue()

    def slender_decision(point):
        patch = closeup(point)
        detail = query('X',patch)
        if not isinstance(detail,dict):return 'REVIEW'
        vote = str(detail.get('decision','')).strip().lower()
        if vote in ('keep','clear'):return vote.upper()
        if vote != 'review':return 'REVIEW'
        other = query('W',patch)
        if not isinstance(other,dict):return 'REVIEW'
        return {'清理':'CLEAR','保留':'KEEP'}.get(other.get('处置'),'REVIEW')

    region = query('T',data)
    box = region.get('table') if isinstance(region,dict) else None
    visible = (isinstance(box,list) and len(box)==4 and
               all(type(v) in (float,int) and 0<=v<=1000 for v in box)
               and box[0]<box[2] and box[1]<box[3])
    if visible:
        for rule,key in [('L','remove'),('N','items'),('Q','items')]:
            parsed = query(rule,data)
            rows = parsed.get(key) if isinstance(parsed,dict) else parsed
            if not isinstance(rows,list):continue
            for row in rows:
                if not isinstance(row,dict):continue
                pt = row.get('point_2d')
                if not isinstance(pt,list) or len(pt)!=2 or not all(type(n) in (int,float) and 0<=n<=1000 for n in pt):continue
                if not (box[0]<=pt[0]<=box[2] and box[1]<=pt[1]<=box[3]):continue
                name = row.get('name') or row.get('item') or ''
                if not isinstance(name,str) or not name.strip():continue
                decision = 'CLEAR' if rule=='L' else str(row.get('decision','review')).upper()
                if rule=='L' and any(n['stage']=='L' for n in notes):decision='REVIEW'
                if rule=='Q':decision=slender_decision(pt)
                if decision not in ('CLEAR','KEEP','REVIEW'):decision='REVIEW'
                same = next((item for item in found if math.hypot((item['point'][0]-pt[0])*width/1000,
                            (item['point'][1]-pt[1])*height/1000)<=min(width,height)*.035),None)
                if same is None:
                    same=dict(name=name,point=pt,decision=decision)
                    found.append(same)
                elif same['decision']=='KEEP':
                    continue
                elif rule=='Q':
                    # A strip close-up may show only part of a larger wrapper.
                    # An inconclusive crop does not invalidate the whole-object
                    # classification. An identified reusable part still takes priority.
                    if decision!='REVIEW' or tuple(same['point']) not in confirmed_containers:
                        same.update(decision=decision)
                elif same['decision']=='REVIEW' and decision=='CLEAR':
                    same.update(decision=decision)
                if rule=='N' and decision=='CLEAR':
                    confirmed_containers.add(tuple(same['point']))
    return dict(table_box=box if visible else None, seconds=round(time.monotonic()-started,3), items=found)

