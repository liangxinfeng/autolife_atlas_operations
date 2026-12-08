import json
import pytest
from types import SimpleNamespace as NS
from autolife_atlas_operations import tactile_grip as tg
from autolife_atlas_operations import grip_width
from autolife_atlas_operations.parallel_prepare import opening_ramp


def packet(left,right,stamp=100):
    return {f'{i}:0':dict(sensor_id=i,board_id=0,status=0,model_id=254,timestamp=stamp,
                         point_count=4,nf_value=v) for i,v in enumerate((left,right))}


def test_two_fingers_and_health():
    data=packet([0.,0.,.57633,0.],[.457,0.,.8172,0.])
    assert tg.sample(data,100)[0]==.57633
    data['1:0']['nf_value']=[0.]*4
    assert tg.sample(data,100)[0]==0
    with pytest.raises(ValueError):tg.sample(data,101)
    data['0:0']['status']=1
    with pytest.raises(ValueError):tg.sample(data,100)


def test_reference_and_rated_limits():
    cfg=dict(model_id=254,metric=tg.METRIC,target=.57633,taught_target=.57633)
    assert tg.checked_settings(cfg)==.57633
    assert tg.checked_settings(dict(cfg,target=0.75))==0.75
    for invalid in (0.,-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):tg.checked_settings(dict(cfg,target=invalid))
    assert tg.checked_settings(dict(cfg,rated_range=[0.,3.],target=2.))==2.
    with pytest.raises(ValueError):tg.checked_settings(dict(cfg,rated_range=[0.,3.],target=4.))


@pytest.mark.parametrize('case',['success','endpoint','one_side','blocked','delayed','over_range','missing','stale','duplicate','edge_contact','frozen'])
def test_tactile_close(case,monkeypatch):
    monkeypatch.setattr(grip_width,'load_curve',lambda cfg:([0,90],[255,10],None))
    commands=[];reports=[];now=[0.];actual=[8.69903564453125 if case=='edge_contact' else 242.]
    def publish(_,data):
        assert list(data)==['left_gripper_target_joints_position']
        value=data['left_gripper_target_joints_position'][0]
        assert 10<=value<=255
        commands.append(value)
        if case!='blocked' and (case!='delayed' or now[0]>.7):actual[0]=value
    def checked():
        now[0]+=.02
        return {'Joint_Left_Gripper':actual[0]}
    def fresh():
        t=now[0]
        if case=='over_range' and t>.07:raise ValueError('over-range')
        if case=='missing' or case=='stale' and t>.08 or case=='duplicate' and t>.28:return None
        force=(1. if (case=='success' and t>.08 or case=='edge_contact') else .2 if case=='one_side' else 0.)
        return force,((0.,0.) if case in ('duplicate','frozen') else (t,t))
    args=(NS(_gripper_pub=None,_publish_vendor=publish),dict(gripper_closed_deg=255),'left',
          NS(fresh=fresh),.57633,checked,lambda:now[0],reports.append)
    if case in ('success','edge_contact'):
        assert tg.close_to_contact(*args,position_target=249.)=='tactile_threshold_reached'
        assert reports[-1]['measured']>=.57633 and max(commands)<255
    elif case in ('endpoint','one_side','delayed'):
        assert tg.close_to_contact(*args,position_target=249.)=='closed_endpoint_unconfirmed'
        assert reports[-1]['measured']<.57633 and commands[-1]==actual[0]==255
        if case=='delayed':assert now[0]>.7
    elif case=='blocked':
        assert tg.close_to_contact(*args,position_target=249.)=='position_command_unconfirmed'
        assert reports[-1]['measured']==0 and not reports[-1]['physical_grip_verified']
        assert commands[-1]==actual[0]==242.
    elif case in ('missing','stale','duplicate','frozen'):
        assert tg.close_to_contact(*args,position_target=249.)=='position_command_unconfirmed'
        assert reports[-1]['measured'] is None and not reports[-1]['physical_grip_verified']
    else:
        with pytest.raises(ValueError):tg.close_to_contact(*args,position_target=249.)
        assert not reports


@pytest.mark.parametrize('side',['left','right'])
def test_open_only_chosen_finger(monkeypatch,side):
    monkeypatch.setattr(grip_width,'load_curve',lambda cfg:([0,90],[255,10],None))
    from autolife_atlas_operations import teaching_motion
    monkeypatch.setattr(teaching_motion,'measured_position',lambda n,v:v)
    q={'Joint_Left_Gripper':220.,'Joint_Right_Gripper':230.}
    ramp,end=opening_ramp({},q,side)
    sent,ready=ramp(end,q)
    assert sent=={side+'_gripper_target_joints_position':[10.]} and ready



@pytest.mark.parametrize('side',['left','right'])
def test_opening_ramp_normalizes_observed_endpoint(side,monkeypatch):
    monkeypatch.setattr(grip_width,'load_curve',lambda cfg:([0,90],[255,10],None))
    jaw='Joint_'+side.title()+'_Gripper'
    q={jaw:8.69903564453125}
    ramp,end=opening_ramp({},q,side)
    for elapsed in (0.,.05,end):
        assert ramp(elapsed,q)[0]=={side+'_gripper_target_joints_position':[10.]}

@pytest.mark.parametrize('ids', [(0,1),(2,3),(6,9)])
def test_tactile_ids_are_local_to_hand_topic(ids):
    raw = packet([.9,0,0,0],[0,.65,0,0])
    records = [dict(row,sensor_id=sensor) for row,sensor in zip(raw.values(),ids)]
    records[1]['timestamp'] += .02
    data = {f'{row["sensor_id"]}:0':row for row in reversed(records)}
    assert tg.sample(data,100.03) == (.65,(100.,100.02))


def test_incomplete_and_invalid_frames_identify_hand(monkeypatch):
    clock=[100.]
    monkeypatch.setattr(tg.time,'time',lambda:clock[0])
    monkeypatch.setattr(tg.time,'monotonic',lambda:clock[0])
    reader=tg.TactileFeedback(NS(create_subscription=lambda *a:None),'right','0_343')
    def feed(data):
        reader.receive(NS(data=json.dumps(data)))
    data=packet([1]*4,[1]*4)
    feed(data)
    assert reader.fresh()[0]==1.
    feed({'one':data['0:0']})
    assert reader.fresh() is None
    feed(data)
    assert reader.fresh()[0]==1.
    feed({})
    clock[0]+=.26
    with pytest.raises(ValueError,match='右爪.*0/2'):
        reader.fresh()
    data['0:0'].pop('nf_value')
    feed(data)
    with pytest.raises(ValueError,match='右爪.*nf_value'):
        reader.fresh()


def test_repeated_sensor_cannot_claim_two_fingers():
    data=packet([1]*4,[1]*4)
    data['1:0']['sensor_id']=0
    with pytest.raises(ValueError,match='重复'):
        tg.sample(data,100)



def test_early_open_only_empty_selected_hand(tmp_path):
    from autolife_atlas_operations.held_receipt import may_preopen
    assert may_preopen(tmp_path, 'left')
    receipt = tmp_path/'held_object.json'
    receipt.write_text(json.dumps({'arm':'left','status':'completed'}))
    assert may_preopen(tmp_path, 'right')
    assert not may_preopen(tmp_path, 'left') and not may_preopen(tmp_path, None)
    receipt.write_text('broken')
    assert not may_preopen(tmp_path, 'right')


@pytest.mark.parametrize('case',['stale','future','missing','frozen','short_gap','past_target','stop','bad_board'])
def test_right_hand_timing_fallback(case,monkeypatch):
    now=[100.];actual=[180. if case=='past_target' else 10.];commands=[];reports=[]
    monkeypatch.setattr(tg.time,'time',lambda:now[0]);monkeypatch.setattr(tg.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(grip_width,'load_curve',lambda cfg:([0,90],[255,10],None))
    reader=tg.TactileFeedback(NS(create_subscription=lambda *a:None),'right','0_343')
    def check():
        now[0]+=.02;t=now[0]
        if case=='stop' and t>100.9:raise ValueError('用户停止')
        stamp=(t if case=='short_gap' and t>100.12 or case=='bad_board' else
               t+1 if case=='future' else 100. if case=='frozen' else t-.8)
        data=packet([2.]*4,[2.]*4,stamp)
        for rec in data.values():rec['sensor_id']+=2
        if case=='missing':data={}
        if case=='bad_board':data['0:0']['status']=1
        reader.receive(NS(data=json.dumps(data)))
        return {'Joint_Right_Gripper':actual[0]}
    def publish(_,body):
        assert list(body)==['right_gripper_target_joints_position']
        actual[0]=body['right_gripper_target_joints_position'][0];commands.append(actual[0])
    def close():
        return tg.close_to_contact(NS(_gripper_pub=None,_publish_vendor=publish),dict(gripper_closed_deg=255),
            'right',reader,1.2,check,lambda:now[0],reports.append,position_target=168.9328745548422)
    if case in ('stop','bad_board'):
        with pytest.raises(ValueError,match='用户停止' if case=='stop' else '状态'):close()
        assert not reports
    elif case=='short_gap':
        assert close()=='tactile_threshold_reached' and reports[-1]['measured']==2.
    else:
        assert close()=='position_command_unconfirmed'
        if case=='frozen':assert max(commands)==10.
        else:assert commands[-1]==pytest.approx(180. if case=='past_target' else 168.9328745548422)
        assert reports[-1]['physical_grip_verified'] is False
