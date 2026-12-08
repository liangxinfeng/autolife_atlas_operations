"""Inventory identity, observable absence and direct return. No actuator calls."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autolife_atlas_operations import return_pick as ret, table_visits as visit
from autolife_atlas_operations.planning_control import PlanningCancelled


def cursor():
    return SimpleNamespace(index=0,step_id='first',step={'tables':['A','B']},
                           metadata={'automatic':{'mode':'loop'}})


def obj(i, x, box):
    return dict(id=i,cleanup={'kind':'scrap'},box=box,return_target=dict(
        map='map',chain='A',fingerprint='abc',point=[x,0,1.]))


def test_dock_relabel_and_old_receipt_cannot_clear_a_neighbour():
    c=cursor()
    a,b=obj(1,0,[5,0,15,10]),obj(2,.05,[18,0,28,10])
    visit.observe(c,[1,2],[a,b],False)
    # Strong one-to-one map evidence for the other slot overrides a stale projected pixel.
    other=obj(220,.052,[30,0,40,10])
    visit.observe(c,[220],[other],False,dock={'track_id':a['cleanup_track'],'pixel':[35,5]})
    assert other['cleanup_track']==b['cleanup_track']
    # A viewpoint change, different label and 18 cm shift, but a unique dock projection.
    fresh=obj(23,.24,[100,0,120,10]);fresh['cleanup']['kind']='wrapper'
    visit.observe(c,[23],[fresh],False,dock={'track_id':a['cleanup_track'],'pixel':[111,5]})
    assert fresh['cleanup_track']==a['cleanup_track']
    visit.picked_one(c,'left',220,a['cleanup_track'])
    visit.picked_one(c,'left',220,a['cleanup_track'])
    assert [s['track_id'] for s in visit.table(c)['targets']]==[b['cleanup_track']]


def test_projection_cannot_join_two_objects_under_one_pixel():
    c=cursor();old=obj(1,0,[0,0,10,10]);visit.observe(c,[1],[old],False)
    one,two=obj(2,.24,[15,0,40,10]),obj(3,.29,[20,0,50,10])
    visit.observe(c,[2,3],[one,two],False,dock=dict(track_id=old['cleanup_track'],pixel=[28,6]))
    assert len({v['cleanup_track'] for v in (old,one,two)})==3


def test_failed_plan_keeps_last_fused_position_and_distinct_target_can_still_be_tried():
    c=cursor()
    a,b=obj(1,.23,[0,0,10,10]),obj(2,.58,[50,0,60,10])
    visit.observe(c,[1,2],[a,b],False)
    fused=dict(a['return_target'],point=[.26,.01,1.])
    visit.update_measured(c,a['cleanup_track'],fused)
    visit.failed(c,1,'原地不可达')
    visit.observe(c,[1,2],[a,b],False)
    info=visit.table(c);info['receipt']=c.step_id
    first,second=ret.pending_targets(info,'map','A')
    assert first['point']==fused['point'] and first['fused'] and first['track_id']==a['cleanup_track']
    assert second['track_id']==b['cleanup_track']
    # Moving this item to a new location requires a new measurement, not a stale point.
    a['return_target']['point']=[.34,0,1.]
    visit.observe(c,[1],[a],False)
    assert not next(s for s in info['targets'] if s['track_id']==a['cleanup_track'])['return_target'].get('fused')


def test_free_hand_filter_preserves_outstanding_object_without_adding_the_carried_item():
    c=cursor();left,right=obj(1,0,[5,0,15,10]),obj(2,.3,[20,0,30,10])
    visit.observe(c,[1,2],[left,right],False)
    visit.picked_one(c,'left',1,left['cleanup_track'])
    carried,remainder=obj(8,.7,[3,0,8,10]),obj(9,.301,[19,0,30,10])
    assert visit.observe(c,[8,9],[carried,remainder],False,actionable=[])==[]
    assert 'cleanup_track' not in carried and remainder['cleanup_track']==right['cleanup_track']
    slot,=visit.table(c)['targets']
    assert slot['frame_id']==9 and slot['seen']==c.step_id


@pytest.mark.parametrize('depth,block,boxes,expected',[
    (1050,[],[[0,0,100,100]],True), (800,[],[[0,0,100,100]],False),
    (1050,[{'box':[45,45,53,53]}],[[0,0,100,100]],False),
    (0,[],[[0,0,100,100]],False), (1050,[],[[0,0,25,25]],False),
])
def test_clear_test_requires_table_coverage_valid_depth_and_no_foreground(depth,block,boxes,expected):
    key=dict(map='map',chain='A',fingerprint='abc')
    view=dict(camera_ground=np.eye(4).tolist(),K=[[100.,0,50],[0,100.,50],[0,0,1]],D=[0.]*5,width=100,height=100)
    ref=dict(key,view=view,pose=[0.,0.,0.])
    frame=dict(depth=np.full((100,100),depth,dtype=np.uint16))
    evidence=ret.cleared_positions([dict(key,point=[0,0,1.],track_id=2)],(ref,),frame,.001,boxes,block)
    assert evidence==([dict(track=2,pose=ref['pose'],behind=True)] if expected else [])


def test_flat_item_requires_two_distinct_clear_views_and_fresh_positive_wins():
    c=cursor();a=obj(1,0,[0,0,10,10]);visit.observe(c,[1],[a],False)
    info=visit.table(c);track=a['cleanup_track']
    def scan(x,items=()):
        evidence=dict(track=track,pose=[x,0,0],behind=False)
        visit.observe(c,[i['id'] for i in items],items,False,cleared=[evidence])
    scan(.1);scan(.1)
    assert len(info['targets'])==1
    scan(.3,[obj(7,0,[0,0,10,10])])
    scan(.4)
    assert len(info['targets'])==1
    scan(.6)
    assert info['targets']==[]


def test_multiple_returns_share_time_and_user_stop_never_dispatches_an_alternative(monkeypatch):
    commands=[]
    def candidate(_run,cmd,*args):
        commands.append(cmd);assert set(cmd['hands'])=={'left','right'}
        if cmd['target']['track_id']==1:raise ValueError('inaccessible')
        return dict(index=7,track_id=2)
    monkeypatch.setattr(ret,'preview_target',candidate)
    cmd=dict(target=dict(track_id=1),alternate_targets=[dict(track_id=2)],hands=['left','right'])
    assert ret.preview(None,cmd,None,None,None,lambda:False)==dict(index=7,track_id=2)
    assert len(commands)==2 and commands[1]['_return_deadline']-commands[0]['_return_deadline']<=5.1
    with pytest.raises(PlanningCancelled):ret.preview(None,cmd,None,None,None,lambda:True)
    assert len(commands)==2


def test_companion_coverage_only_reorders_existing_chain_points():
    from autolife_atlas_operations import operation_docking as dock
    ctx=dict(pose=[0.,0.,0.],return_from=[0.,-1.,0.],grasp=True,cleanup=True,
             samples=[dict(index=i,x=0.,y=y,yaw=0.) for i,y in enumerate((0.,.2,.45))],
             cleanup_offsets={'left':np.zeros(3)},approach={'left':np.zeros(3)})
    args=(np.eye(4),{'left':np.array([.72,0.,.3])},{'left':(np.array([0.,0.,.3]),1.)})
    single=[r['candidate']['index'] for r in dock.shortlist(ctx,*args)]
    ctx['return_peers']=[np.array([.72,.45,.3,1.])]
    together=[r['candidate']['index'] for r in dock.shortlist(ctx,*args)]
    assert single[0]==0 and together[0]==1 and set(single)==set(together)


@pytest.mark.parametrize('arm',['right','left'])
def test_identity_survives_large_view_shift_but_hand_and_seeds_do_not(arm):
    dock=dict(track_id=12,point=[1.,2.,.7],arm=arm,contact_seed={'elbow':5.},pregrasp_seed={'elbow':7.})
    item=dict(id=210,cleanup_track=12,return_target=dict(point=[1.,2.18,.7]))
    assert ret.preferred([210],[item],dock)==210
    assert ret.compatible_hint(dock,dock['point'],item['return_target']['point']) is None
    assert ret.compatible_hint(dock,dock['point'],None) is None
    seed=ret.compatible_hint(dock,dock['point'],[1.,2.025,.7])
    assert seed=={k:dock[k] for k in ('arm','contact_seed','pregrasp_seed')}


def test_dec4_two_tables_recorded_receipts_and_branch_replay():
    # Pose files are operator-run records kept outside the installed package.
    # The source did not archive every RGB-D frame. Explicitly inject two clear
    # observations for the missing frames; they test policy, not historic visibility.
    fixture=json.loads((Path(__file__).resolve().parents[1]/'fixtures/two_table_receipts.json').read_text())
    plans={v['request_id']:v for v in fixture['plans']}
    map_name,sites=next(iter(fixture['sites'].items()))
    a,b='餐桌1停靠区','餐桌2停靠区'
    c=cursor();c.step['tables']=[a,b]
    def item(plan, target):
        return dict(id=plan['instance_id'],cleanup={'kind':'scrap'},
                    return_target=target)
    def finish(site,picks):
        visit.record_result(c,dict(site=site,picked=picks[-1],picked_count=len(picks),items=[],text='done'),False)
    def take(plan,it):
        visit.picked_one(c,plan['plan_id'],it['id'],it['cleanup_track'])
    targetA,targetB=(s['return_target'] for s in sites[a]['targets'])
    first=item(plans[2],dict(targetA,point=[9.16,-13.0,.70]))
    second=item(plans[8],dict(targetA,point=[9.22,-12.81,.70]))
    rest,alias=(dict(id=i,cleanup={'kind':name},return_target=t)
                for i,name,t in [(90,'flexible sachet',targetA),(91,'scrap',targetB)])
    observed=[first,second,rest,alias]
    visit.observe(c,[s['id'] for s in observed],observed,False)
    take(plans[2],first);take(plans[8],second);finish(a,[first['id'],second['id']])
    memory=ret.pending_targets(visit.table(c),map_name,a)
    assert len(memory)==2 and {s['track_id'] for s in memory}=={rest['cleanup_track'],alias['cleanup_track']}
    assert fixture['return_point']==pytest.approx(targetB['point'])
    c.step_id='second'
    third=item(plans[12],targetB)
    dock=fixture['dock']
    assert dock['chain_index']==31 and dock['selected_arm']=='left'
    empty=dict(track=rest['cleanup_track'],pose=dock['source_map_pose'],behind=False)
    visit.observe(c,[third['id']],[third],False,cleared=[empty])
    visit.observe(c,[third['id']],[third],False,cleared=[dict(empty,pose=dock['selected_pose'])])
    take(plans[12],third);finish(a,[third['id']])
    assert visit.active_site(visit.state(c))==b
    second_table=sites[b]['targets'][0]['return_target']
    c.step_id='third';cup=item(plans[16],dict(second_table,point=[8.01,-14.1,.67]))
    paper=item(plans[18],second_table)
    visit.observe(c,[cup['id'],paper['id']],[cup,paper],False);take(plans[16],cup)
    visit.failed(c,paper['id'],'执行期左前臂与腰部模型自碰撞')
    finish(b,[cup['id']])
    assert len(ret.pending_targets(visit.table(c),map_name,b))==1
    c.step_id='fourth';last=item(plans[23],second_table)
    visit.observe(c,[last['id']],[last],False);take(plans[23],last);finish(b,[last['id']])
    summary=visit.state(c)
    assert visit.active_site(summary) is None
    assert [(summary['tables'][k]['picked'],summary['tables'][k]['outstanding']) for k in (a,b)]==[(3,0),(2,0)]
