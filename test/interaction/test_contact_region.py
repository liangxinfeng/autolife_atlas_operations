import numpy as np
import pytest

from autolife_atlas_operations.interaction.contact_region import measure


def test_binding_survives_phase_change_and_a_moved_container():
    from autolife_atlas_operations.interaction.instance_binding import choose, record_receiver, UnresolvedReference
    from autolife_atlas_operations.interaction.transfer_request import remember
    frame=dict(depth=np.zeros((80,80),np.uint16));camera=np.eye(4)
    a=np.array([.1,.2,.4,.8]);b=np.array([.6,.2,.9,.8])
    def anchor(box):
        return remember(box,frame,camera,dict(depth_scale_m=.001,depth_range_m=(.1,3)))
    batch=dict(phase=0)
    record_receiver(batch,dict(goal='inside',select='cup',destination='basket'),anchor(a))
    vessel=lambda box,w:dict(name='basket',box=box,witnesses=w,eligible=True)
    phase=dict(refs={'destination':-1},select='towel',origin='',destination='basket',goal='inside')
    # The previous cup moved from A to B. Its current contents take precedence over its old coordinates.
    seen=[vessel(a,[]),vessel(b,[1])]
    np.testing.assert_equal(choose(phase,batch['receivers'],seen,frame,camera)['bound_boxes']['destination'],a)
    with pytest.raises(UnresolvedReference):choose(phase,batch['receivers'],seen[1:],frame,camera)
    batch['phase']=1
    record_receiver(batch,phase,anchor(a))
    seen[0]['witnesses']=[2]
    third=dict(phase,refs={'origin':2,'destination':1})
    bound=choose(third,batch['receivers'],seen,frame,camera)['bound_boxes']
    np.testing.assert_equal(bound['origin'],a)
    np.testing.assert_equal(bound['destination'],b)
    batch['phase']=2
    record_receiver(batch,third,anchor(b))
    assert batch['receivers']['2']['contents']==[]
    assert batch['receivers']['1']['contents']==['cup','towel']


def test_release_sketch_uses_measured_plane_and_skips_outside_site():
    from autolife_atlas_operations.interaction.visual_sketch import release_point
    frame=dict(K=np.diag([100.,100.,1.]),D=np.zeros(5))
    hull=np.array([[[0.,0.]],[[1.,0.]],[[1.,1.]],[[0.,1.]]],np.float32)
    mouth=np.array([.5,.5,1.])
    outside=[[110,60],[112,60]]
    inside=[[20,35],[24,35]]
    np.testing.assert_allclose(release_point([outside,inside],frame,np.eye(4),mouth,hull),[.22,.35,1.])
    np.testing.assert_allclose(release_point([outside],frame,np.eye(4),mouth,hull),mouth)


@pytest.mark.parametrize('heading',[0.,np.pi])
def test_contact_enters_vertically_with_jaws_across_edge(heading):
    from autolife_atlas_operations.gripper_contact_geometry import overhead_attitude,overhead_standoff
    from autolife_atlas_operations.core import stages
    up=np.array([.03,.01,1.])
    up/=np.linalg.norm(up)
    edge=np.array([.98,.18,.04])
    frame=overhead_attitude(edge,up,heading)
    assert abs(frame[:,1]@edge)<1e-8
    assert frame[:,0]@up==pytest.approx(-np.sin(np.deg2rad(35)))
    cfg=dict(pregrasp_m=.125,up_torso=up,grasp_tool_axis=-up,lift_m=.1,withdraw_m=.1)
    cfg['pregrasp_m']=overhead_standoff(cfg)
    pre,contact,*_=stages([.4,-.1,.2],heading,cfg)
    np.testing.assert_allclose(pre[1]-contact[1],.075*up,atol=1e-9)


@pytest.mark.parametrize('width,height,angle',[(60,35,0),(100,55,25),(42,80,75)])
def test_named_grip_preserves_payload_extent(width,height,angle):
    y,x=np.mgrid[:height,:width]
    uv=np.column_stack((x.ravel(),y.ravel()))
    xyz=np.column_stack((.35+x.ravel()*.002,y.ravel()*.002,np.full(x.size,.6)))
    a=np.deg2rad(angle)
    rot=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    line=[[8,4],[25,4]]
    pt,g=measure(xyz@rot.T,uv,line)
    model=g['part_model']
    np.testing.assert_allclose(pt,np.array([.383,.009,.6])@rot.T,atol=.003)
    assert model['diameter_m']<.03 and max(model['payload_size'])>.09
    assert np.linalg.norm(model['payload_offset'])>.025
    with pytest.raises(ValueError):measure(xyz@rot.T,uv,[[8,-30],[25,-30]])


def test_source_requires_three_dimensional_containment(monkeypatch):
    from autolife_atlas_operations.interaction import source_container as sc
    t=np.linspace(.0,.3,30)
    wall=np.array([(x,y,z) for z in (.02,.10,.18)
                   for d in t for x,y in ((d,0),(0,d),(d,.3),(.3,d))])
    item=np.array([(.15,.15,z) for z in (.08,.10,.12)])
    def surfaces(mask,*args):return None,(item if mask.sum()==1 else wall)
    monkeypatch.setattr(sc,'surface',surfaces)
    mask=np.array([[True,False],[False,False]])
    source=sc.measure_source({},None,{},mask,np.ones_like(mask))
    assert source is not None and sc.clear_height(source,.1)>.24
    item[:,:2]+=.3
    assert sc.measure_source({},None,{},mask,np.ones_like(mask)) is None
    item[:,:2]-=.3
    item[:,2]-=.12
    assert sc.measure_source({},None,{},mask,np.ones_like(mask)) is None


def test_only_gripper_sweep_blocks_extraction(monkeypatch):
    from autolife_atlas_operations import low_object_grasp
    from autolife_atlas_operations.interaction import source_container as sc
    from itertools import product
    cube=np.asarray(list(product((-.012,.012),repeat=3)))
    monkeypatch.setattr(low_object_grasp,'gripper_vertices',lambda planner:cube)
    source=dict(walls=[[.08,0,.10],[.08,0,.16],[.08,0,.22]],item=[[.04,0,.12],[.04,0,.13]])
    check=sc.SourceClearance(None,np.zeros(3),source)
    check.check(np.array([0.,0.,.1]),np.eye(3))
    with pytest.raises(ValueError,match='夹爪'):
        check.check(np.array([.08,0,.1]),np.eye(3))
    # The recorded object touches the wall here while the jaws remain clear.
    check.check(np.array([.04,0,.08]),np.eye(3))
    check.check(np.array([.08,0,.30]),np.eye(3))


def test_container_geometry_keeps_vertical_waypoints(monkeypatch):
    from types import SimpleNamespace
    from autolife_atlas_operations import low_object_grasp
    from autolife_atlas_operations.planning import Planner
    monkeypatch.setattr(low_object_grasp,'enabled',lambda *a:False)
    monkeypatch.setattr(low_object_grasp,'orientation',lambda *a,**kw:(np.eye(3),np.array([1.,0.,0.]),0.,None,0.))
    cfg=dict(up_torso=[0.,0.,1.],approach_yaw_deg=0.,T_wrist_tool_quat_xyzw=[0.,0.,0.,1.],
             pregrasp_m=.055,lift_m=.10,withdraw_m=.12)
    fake=SimpleNamespace(cfg=cfg,guard=SimpleNamespace(cache=set()))
    center=np.array([.4,.0,.14]); product=dict(diameter_m=.07,height_m=.1)
    def waypoints(obj):return Planner.route_geometry(fake,{},np.zeros(3),center,obj,False)[15]
    plain=waypoints(product)
    basket=waypoints(dict(product,source_container=dict(rim_height=.23,bottom=.08)))
    assert not np.allclose(plain[0][1][:2],center[:2])
    np.testing.assert_allclose(basket[0][1][:2],center[:2])
    np.testing.assert_allclose(basket[2][1],basket[0][1])
    assert basket[0][1][2]==pytest.approx(.355)


@pytest.mark.parametrize('requested,angle',[('握柄',0),('末端',25),('',90),('',-60)])
def test_tool_part_binding(monkeypatch,requested,angle):
    import cv2
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.interaction import contact_region as cr
    image=np.zeros((240,240,3),np.uint8)
    part=np.zeros(image.shape[:2],np.uint8)
    cv2.fillConvexPoly(part,cv2.boxPoints(((120,120),(88,18),angle)).astype(np.int32),1)
    mask=part.astype(bool)
    owner=np.zeros_like(mask)
    owner[57:183,65:175]=True
    scene=dict(name='工具',box=[65,57,175,183],mask=owner)
    p=NS(qwen=None,segmenter=object())
    monkeypatch.setattr(cr,'query',lambda *a:dict(部位=requested or '把手',部件框=[270,270,730,730]))
    monkeypatch.setattr(cr,'segment_box',lambda *a:dict(mask=mask))
    assert cr.select_part(p,dict(image=image),scene,requested,'独立握持部')==(requested or '把手')
    for line in scene['part_lines']:
        xy=np.rint(np.linspace(*line,11)).astype(int)
        assert mask[xy[:,1],xy[:,0]].all()
        v=np.diff(line,axis=0)[0]
        assert abs(v@np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]))>.98*np.linalg.norm(v)


def test_named_part_rejects_unrelated_component_and_plain_body_is_fast(monkeypatch):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.interaction import contact_region as cr
    body=np.zeros((240,240),bool)
    body[60:160,60:160]=True
    piece=np.zeros_like(body)
    piece[175:196,40:140]=True
    assert not cr.has_extension(body)
    scene=dict(name='工具',box=[60,60,160,160],mask=body)
    p=NS(qwen=None,segmenter=object())
    frame=dict(image=np.zeros((*body.shape,3),np.uint8))
    monkeypatch.setattr(cr,'query',lambda *a:pytest.fail('ordinary body should not require another query'))
    assert cr.select_part(p,frame,scene)==''
    monkeypatch.setattr(cr,'query',lambda *a:dict(部位='把手',部件框=[155,725,560,810]))
    monkeypatch.setattr(cr,'segment_box',lambda *a:dict(mask=piece))
    assert cr.select_part(p,frame,scene,'','独立握持部')==''
    assert 'part_lines' not in scene and np.array_equal(body,scene['mask'])


@pytest.mark.parametrize('sign',[-1,1])
def test_upright_shaft_width_and_heading(sign):
    from autolife_atlas_operations.gripper_contact_geometry import overhead_attitude,part_width
    up=np.array([0.,0.,1.])
    y,x=np.mgrid[:80,:40]
    uv=np.column_stack((x.ravel(),y.ravel()))
    xyz=np.column_stack((np.full(x.size,.4),x.ravel()*.001,sign*y.ravel()*.001))
    _,g=measure(xyz,uv,[[20,20],[20,60]])
    m=g['part_model']
    pose=overhead_attitude(m['part_axis'],up,0.)
    assert pose[0,0]>.95 and abs(pose[:,1]@m['part_axis'])<1e-8
    assert .033<part_width(m,pose[:,1],up)<.042


def test_draped_contact_needs_measured_lip_and_clearance_uses_both(monkeypatch):
    from autolife_atlas_operations.interaction import source_container as sc
    grid=np.linspace(0.,.3,50)
    item=np.array([[x,.15,.185] for x in np.linspace(.27,.42,80)])
    other=np.zeros((2,3),bool)
    other[1,2]=True
    region=np.zeros_like(other)
    region[0,1]=True
    mask=np.zeros_like(other)
    mask[0,0]=True
    def sample(m,*args):
        if m[0,0]:return None,item
        shift,top=(.3,.21) if m[1,2] else (0.,.18)
        return None,np.array([(x+shift,y,z) for z in (.01,top) for d in grid
                         for x,y in ((d,0),(0,d),(d,.3),(.3,d))])
    monkeypatch.setattr(sc,'surface',sample)
    main=sc.measure_source({},None,{},mask,region)
    both=sc.measure_source({},None,{},mask,region,other)
    assert main['rim_height']==pytest.approx(.18)
    assert both['rim_height']==pytest.approx(.21)
    assert len(both['walls'])>len(main['walls'])
    item[:,2]+=.15
    assert sc.measure_source({},None,{},mask,region) is None


def test_low_entry_adds_only_the_needed_clearance_waypoint():
    from types import SimpleNamespace as NS
    from scipy.spatial import cKDTree
    from autolife_atlas_operations.interaction.source_container import SourceClearance
    check=SourceClearance.__new__(SourceClearance)
    check.vertices=np.array([[0.,0.,-.05]])
    check.wall_xy=cKDTree([[.5,0.]])
    check.tcp=np.zeros(3)
    planner=NS(names=['x','z'],guard=NS(check=lambda q:None),
               pose=lambda q,tcp:(np.array([q['x'],0.,q['z']]),np.eye(3)),
               solve=lambda q,tcp,xyz,rot:dict(x=xyz[0],z=xyz[2]))
    start=dict(x=0.,z=.65)
    goal=dict(gripper='open',joints_deg=dict(x=1.,z=.95))
    head=[goal]
    assert check.approach(planner,start,head,np.eye(4),.64) is None
    assert head==[goal]
    via=check.approach(planner,start,head,np.eye(4),.8)
    assert len(head)==2 and head[1]==goal
    assert via[2]-.05>.8 and head[0]['gripper']=='open'


def test_part_proposal_with_background_uses_owners_pixels(monkeypatch):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.interaction import contact_region as cr
    a=np.zeros((200,200),bool)
    a[80:180,30:180]=True
    a[20:100,52:65]=True
    bad=np.zeros_like(a)
    bad[20:80,37:55]=True
    layer=dict(mask=a.copy(),box=[30,20,180,180],name='用具')
    monkeypatch.setattr(cr,'query',lambda *a:dict(部位='握柄',部件框=[170,90,350,395]))
    monkeypatch.setattr(cr,'segment_box',lambda *a:dict(mask=bad))
    cr.select_part(NS(qwen=None,segmenter=True),dict(image=np.zeros((200,200,3),np.uint8)),layer,'握柄')
    assert np.array_equal(layer['mask'],a)
    for line in layer['part_lines']:
        uv=np.rint(np.linspace(*line,9)).astype(int)
        assert a[uv[:,1],uv[:,0]].all()
