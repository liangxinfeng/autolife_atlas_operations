import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from autolife_atlas_operations.cleanup_observation import load_preference,save_arrival


def receipt(tmp):
    plan_id='1'*32
    r=tmp/'session_x';r.mkdir()
    req=dict(kind='grasp',resume={'cleanup_step':'clean1'},token='same',request_id=2,map='floor-a',chain_name='desk',
             chain_sha256='b'*64,candidates=[dict(index=6,yaw=.3)])
    files={'mobile_reach_request':req,'mobile_reach_result':dict(status='completed',token='same'),
           'plan_'+plan_id:dict(run_id=r.name,plan_id=plan_id,request_id=4)}
    for k,v in files.items():(r/(k+'.json')).write_text(json.dumps(v))
    return r,dict(status='completed',plan_id=plan_id,effects=['grip_command_started'])


def test_record_only_completed_grasp_after_its_own_dock(tmp_path):
    run,result=receipt(tmp_path)
    assert not save_arrival(tmp_path,run,result,'other-step')
    assert not save_arrival(tmp_path,run,dict(result,effects=[]),'clean1')
    assert save_arrival(tmp_path,run,result,'clean1')['index']==6
    assert load_preference(tmp_path,'floor-a','desk')['yaw']==.3
    assert not load_preference(tmp_path,'floor-b','desk')
    assert not load_preference(tmp_path,'floor-a','other')
    (run/'mobile_reach_result.json').write_text('{"status":"completed","token":"late"}')
    assert not save_arrival(tmp_path,run,result,'clean1')

