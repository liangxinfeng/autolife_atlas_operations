"""One demonstrated observation pose per map and chain, used only as a preference."""
import hashlib
import json
import math
from pathlib import Path

from .core import atomic_json


def record_path(data,map_key,name):
    key=hashlib.sha256(json.dumps([map_key,name],ensure_ascii=False).encode()).hexdigest()
    return Path(data)/'cleanup_observations'/(key+'.json')


def save_arrival(data,run,result,step_id):
    """Bind the last completed dock and the new, completed grasp to this cleanup."""
    run=Path(run)
    try:
        if result.get('status')!='completed' or 'grip_command_started' not in result.get('effects',()):return
        plan_id=result['plan_id']
        if not isinstance(plan_id,str) or len(plan_id)!=32 or not all(c in '0123456789abcdef' for c in plan_id):return
        plan=json.loads((run/f'plan_{plan_id}.json').read_text())
        req=json.loads((run/'mobile_reach_request.json').read_text())
        receipt=json.loads((run/'mobile_reach_result.json').read_text())
        if (receipt.get('status')!='completed' or receipt['token']!=req['token'] or
            req['resume'].get('cleanup_step')!=step_id or req.get('kind')!='grasp' or
            plan['plan_id']!=plan_id or plan['run_id']!=run.name or plan['request_id']<=req['request_id']):return
        item=req['candidates'][0]
        pref=dict(map=req['map'],name=req['chain_name'],chain_sha256=req['chain_sha256'],
                  index=item['index'],yaw=item['yaw'])
        path=record_path(data,pref['map'],pref['name'])
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(path,pref)
        return pref
    except (KeyError,IndexError,TypeError,ValueError,OSError):
        return None


def load_preference(data,map_key,name):
    try:
        pref=json.loads(record_path(data,map_key,name).read_text())
        if (pref['map']==map_key and pref['name']==name and type(pref['index']) is int and
            pref['index']>=0 and len(pref['chain_sha256'])==64 and math.isfinite(pref['yaw'])):return pref
    except (ValueError,TypeError,OSError,KeyError):pass
    return None

