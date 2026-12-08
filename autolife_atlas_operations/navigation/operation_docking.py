"""抓放停靠选点：纯模型计算，无底盘输出；执行交给现有停靠链/Nav2。

清理优先原地抓取。调整或返桌前验证链上位姿的完整抓取路径，到位重新取景。
抓取先验证候选停靠位的手臂路径，到位后基于新观测重新规划。
"""
import copy
import importlib.util
import itertools
import json
import math
from pathlib import Path
import time
import uuid
import numpy as np
from .mobile_reach import arm_envelope,waist_allowance,map_point,RepositionRequired


def chain_api():
    # 复用导航自身的采样/指纹定义，不维护第二套线条插值规则。
    from .navigation_logic import NAV
    spec=importlib.util.spec_from_file_location('_operation_parking_chain',NAV/'scripts/parking_chain.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def se2(pose):
    x,y,yaw=map(float,pose);c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])


def transform_product(product,T):
    result=copy.deepcopy(product);R=T[:3,:3];t=T[:3,3]
    if 'bbox_axes_torso' in result:result['bbox_axes_torso']=(R@np.asarray(result['bbox_axes_torso'])).tolist()
    if 'local_contact_torso' in result:result['local_contact_torso']=(R@np.asarray(result['local_contact_torso'])).tolist()
    for key in ('measured_footprint_torso','footprint_vertices_torso'):
        if key in result:result[key]=(np.asarray(result[key])@R.T).tolist()
    result.pop('observed_neighbours_torso',None)
    if 'low_object_support' in result:
        s=result['low_object_support'];normal=R@np.asarray(s['normal'])
        s['normal']=normal.tolist();s['offset']=float(s['offset']+normal@t)
        s['center']=(R@np.asarray(s['center'])+t).tolist()
    return result


def transform_table(table,T):
    """将观察时的桌面变到候选底座系；未知支撑仍然未知。"""
    result=copy.deepcopy(table);R=T[:3,:3];t=T[:3,3]
    def box(item):
        corners=np.array(list(itertools.product(*zip(item['minimum'],item['maximum']))))@R.T+t
        item['minimum']=corners.min(axis=0).tolist();item['maximum']=corners.max(axis=0).tolist()
        if 'center' in item:item['center']=(R@np.asarray(item['center'])+t).tolist()
    box(result)
    for item in result.get('obstacles',[]):box(item)
    a,b,c=table['coef'];normal=R@np.array([-a,-b,1.]);offset=c+normal@t
    if normal[2]<.5:raise ValueError('桌面变换不支持倾覆坐标')
    result['coef']=[-normal[0]/normal[2],-normal[1]/normal[2],offset/normal[2]]
    if 'footprint_support' in result:
        import cv2
        from .placement_support import unpack_support,pack_support
        grid,origin,res=unpack_support(table['footprint_support'])
        corners=np.array([[0,0],[grid.shape[1],0],[0,grid.shape[0]],list(grid.shape[::-1])])*res+origin
        newcorners=corners@R[:2,:2].T+t[:2];neworigin=np.floor(newcorners.min(axis=0)/res)*res
        shape=np.ceil((newcorners.max(axis=0)-neworigin)/res).astype(int)+1
        if np.any(shape>900):raise ValueError('桌面支撑范围过大')
        shift=(R[:2,:2]@(origin+res/2)+t[:2]-neworigin)/res-.5
        matrix=np.column_stack([R[:2,:2],shift])
        warped=cv2.warpAffine(grid.astype(np.uint8),matrix,tuple(map(int,shape)),flags=cv2.INTER_NEAREST,borderValue=0)
        # 旋转后边缘采样不把半个未知格充当完整支撑。
        if abs(R[0,1])>1e-6:warped=cv2.erode(warped,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        result['footprint_support']=pack_support(warped,neworigin,res)
    return result


def grasp_chain(selected,previous,chains):
    if selected:return selected
    if previous and (not chains or previous in chains):return previous
    return next(iter(chains)) if len(chains)==1 else ''


def context(run,cmd):
    path=Path(run)/'navigation_state.json'
    state=json.loads(path.read_text('utf8')) if path.exists() else {}
    if not state.get('ready') or state.get('pose') is None or not 0<=time.time()-state.get('snapshot_time',0)<3:
        raise ValueError('需要调整停靠位置，请先启动导航并确认定位')
    name=cmd.get('operation_chain_name','')
    chain=state.get('parking_chains',{}).get(name)
    if not chain:raise ValueError('需要调整停靠位置：请选择本区域的停靠链，或先执行该停靠链导航')
    api=chain_api();chain=api.validate_chain(chain)
    return dict(chain=chain,map=state['active_map'],pose=state['pose'],chain_sha256=api.chain_fingerprint(chain),
                samples=api.sample_chain(chain))


def approach_goal_tolerance():
    # ChainTrack selects Nav2's goal_checker. Match its XY and yaw tolerance
    # when deciding if another pose is distinct from the current one.
    from .navigation_logic import NAV
    import yaml
    try:
        cfg=yaml.safe_load((NAV/'config/nav2_params.yaml').read_text())
        checker=cfg['controller_server']['ros__parameters']['goal_checker']
        values=tuple(float(checker[k]) for k in ('xy_goal_tolerance','yaw_goal_tolerance'))
        if all(math.isfinite(v) and v>0 for v in values):return values
    except (OSError,TypeError,ValueError,KeyError,yaml.YAMLError):
        pass
    return .05,.05


def visited_cleanup_position(pose,visited):
    return any(math.dist(pose[:2],old[:2])<.08 for old in visited)


def cleanup_reach_cost(contact, shoulder, radius, approach):
    # Distances in metres. Compare both ends of the entry against the useful
    # working zone; an edge-of-reach contact alone is a poor docking target.
    reference=shoulder[:2]+np.array([.72*radius,0.])
    pregrasp=contact-approach
    return max(float(np.linalg.norm(p[:2]-reference))+max(0.,float(np.linalg.norm(p-shoulder))-radius)
               for p in (pregrasp,contact))


def shortlist(ctx,ground,targets,shoulders,view=None,products=None):
    """当前位置不挪；候选至少留6cm链长余量，优先中间工作区而非最小位移。"""
    observation_dock=bool(ctx.get('observation_dock') or ctx.get('cleanup'))
    xy_tol,yaw_tol=ctx.get('arrival_tolerance',(.05,.05))
    position_tolerance,heading_tolerance=(xy_tol,yaw_tol) if observation_dock else (.025,.06)
    rows=[];inverse=np.linalg.inv(ground);before=se2(ctx['pose'])
    cleanup_pick=ctx.get('cleanup') and ctx.get('grasp')
    peer_costs={}
    peers=[inverse @ np.linalg.solve(before,p) for p in ctx.get('return_peers',())]
    counts=dict(samples=len(ctx['samples']),current_position=0,not_visible=0,visited=0,
                insufficient_margin=0,geometric_rows=0,duplicate_rows=0)
    for candidate in ctx['samples']:
        if visited_cleanup_position([candidate['x'],candidate['y']],ctx.get('cleanup_visited',[])):
            counts['visited']+=1
            continue
        distance=math.dist([candidate['x'],candidate['y']],ctx['pose'][:2])
        for side,point in targets.items():
            from .docking_view import candidate_options
            options=candidate_options(candidate,ctx,ground,point,(products or {}).get(side,{}),view)
            if not options:counts['not_visible']+=1
            for chosen,view_score,visibility in options:
                # 同一位置可换朝向；只有位姿都未改变时才不值得再次停靠。
                yaw_change=abs(math.atan2(math.sin(chosen['yaw']-ctx['pose'][2]),math.cos(chosen['yaw']-ctx['pose'][2])))
                if not ctx.get('return_from') and distance<=position_tolerance and yaw_change<=heading_tolerance:
                    counts['current_position']+=1;continue
                if any(math.hypot(chosen['x']-p[0],chosen['y']-p[1])<.08 and abs(math.atan2(math.sin(chosen['yaw']-p[2]),math.cos(chosen['yaw']-p[2])))<.35 for p in ctx.get('visited',[])):
                    counts['visited']+=1;continue
                pose=[chosen[k] for k in ('x','y','yaw')];B=np.linalg.inv(se2(pose))@before;T=inverse@B@ground
                moved=(T@np.r_[point,1.])[:3];shoulder,radius=shoulders[side]
                contact=moved+ctx.get('cleanup_offsets',{}).get(side,0.)
                reach=float(np.linalg.norm(contact-shoulder));margin=radius-reach
                if observation_dock and margin + ctx.get('waist_reach',{}).get(side,0.) < 0:
                    counts['insufficient_margin']+=1
                    continue
                if margin<.06 and not ctx.get('grasp') and not observation_dock:counts['insufficient_margin']+=1;continue
                if cleanup_pick:
                    approach=ctx['approach'][side]
                    score=cleanup_reach_cost(contact,shoulder,radius,approach)
                    if peers:
                        # Keep a second confirmed piece inside a useful working zone
                        # whenever a single stop can serve both. No extra IK call.
                        key=tuple(pose)
                        if key not in peer_costs:
                            peer_costs[key]=min(cleanup_reach_cost(
                                (T @ p)[:3]+ctx['cleanup_offsets'][s],origin,reach_radius,ctx['approach'][s])
                                for p in peers for s,(origin,reach_radius) in shoulders.items())
                        score=max(score,peer_costs[key])
                else:
                    score=4.*abs(reach/radius-.72)+.8*distance+.6*yaw_change+1.5*view_score
                    if observation_dock:
                        delta=contact-shoulder
                        score+=abs(math.atan2(delta[1],delta[0]))+4.*max(0.,.06-margin)/radius
                # Arc tracking can leave a target at the very same point relative
                # to the gripper. Compare both the new contact and viewing angle.
                effect=max(np.linalg.norm(moved-point)/(2.*xy_tol),yaw_change/(4.*yaw_tol))
                travel=math.dist(pose[:2],ctx['return_from'][:2]) if ctx.get('return_from') else distance
                rows.append(dict(travel_m=travel,adjustment_effect=float(effect),candidate=chosen,arm=side,point=moved,T=T,B=B,score=score,margin_m=margin,visibility=visibility))
    if cleanup_pick and rows:
        # Differences within parking precision do not warrant a longer move.
        best=min(row['score'] for row in rows)
        def rank(row,band):
            return (int((row['score']-best)/band),(row.get('visibility') or {}).get('near_edge',False),
                    row['travel_m'],row['score'])
        nearest=min(rows,key=lambda row:rank(row,xy_tol))
        # For a return trip retain the nearer first choice. If it cannot grasp,
        # spend the next probe on better reach rather than another short drive.
        band=min(.01,xy_tol) if ctx.get('return_from') else xy_tol
        rows.sort(key=lambda row:(row is not nearest,rank(row,band)))
    elif observation_dock:
        rows.sort(key=lambda row:(row['adjustment_effect']<1.,max(0.,.06-row['margin_m']),row['score']))
    else:rows.sort(key=lambda row:row['score'])
    counts['geometric_rows']=len(rows)
    # 保留不同朝向；同点另一朝向可能才有底盘净空。导航筛选前不能截断，
    # 否则最优六点被占据会遮住链上其余可用位置。
    selected=[]
    seen=set()
    for row in rows:
        c=row['candidate']
        if observation_dock:
            key=(row['arm'],*(round(c[k],7) for k in ('x','y','yaw')))
            if key in seen:
                counts['duplicate_rows']+=1
                continue
            seen.add(key)
        elif any(row['arm']==r['arm'] and math.hypot(c['x']-r['candidate']['x'],c['y']-r['candidate']['y'])<.07 and
               abs(math.atan2(math.sin(c['yaw']-r['candidate']['yaw']),math.cos(c['yaw']-r['candidate']['yaw'])))<.15 for r in selected):
            counts['duplicate_rows']+=1;continue
        selected.append(row)
    counts['retained_rows']=len(selected)
    ctx.setdefault('diagnostics',{})['geometry']=counts
    return selected


def package(kind,ctx,row,q,anchor,target,elapsed,checks):
    c=row['candidate'];pose=[c[k] for k in ('x','y','yaw')]
    return dict(route_type='parking_chain',kind=kind,token=uuid.uuid4().hex,created=time.monotonic(),
        map=ctx['map'],chain_name=ctx['chain']['name'],chain_sha256=ctx['chain_sha256'],
        candidates=[dict(index=c['index'],score=row['score'],yaw=c['yaw'])],goal_pose=pose,source_map_pose=ctx['pose'],
        source_q=dict(q),base_anchor=list(anchor),target_base=list(target),arm=row['arm'],
        workspace_margin_m=row['margin_m'],path_checked=True,checked_states=int(checks),
        preflight_seconds=round(elapsed,3),decision_stage='operation_chain',visibility=row.get('visibility'))


def navigation_filter(run,ctx,rows,stopped):
    """分批查询最新代价地图；优先点被占据时继续覆盖全链，不发送导航目标。"""
    from .core import atomic_json
    run=Path(run);start=time.monotonic();groups={}
    # 左右臂共享同一个底盘位姿的净空结果，不占用两次查询名额。
    for row in rows:
        c=row['candidate']
        key=tuple(round(float(c[k]),7) for k in ('x','y','yaw')) if all(k in c for k in ('x','y','yaw')) else ('index',c['index'])
        groups.setdefault(key,[]).append(row)
    cleanup_pick=ctx.get('cleanup') and ctx.get('grasp')
    groups=list(groups.values());accepted=[]
    diag=dict(input_rows=len(rows),unique_poses=len(groups),checked_poses=0,allowed_rows=0,
              complete=False,budget_seconds=1.,batches=[])
    ctx.setdefault('diagnostics',{})['navigation']=diag
    try:
        for begin in range(0,len(groups),6):
            token=uuid.uuid4().hex;batch=groups[begin:begin+6]
            atomic_json(run/'operation_screen_request.json',dict(token=token,created=time.monotonic(),map=ctx['map'],
                clearance=0. if cleanup_pick else ctx['chain']['clearance'],candidates=[{**g[0]['candidate'],'index':i} for i,g in enumerate(batch)]))
            record=dict(token=token,candidates=[dict(index=i,chain_index=g[0]['candidate']['index'],
                pose=[g[0]['candidate'].get(k) for k in ('x','y','yaw')],arms=[r.get('arm') for r in g]) for i,g in enumerate(batch)])
            diag['batches'].append(record)
            while time.monotonic()-start<1.:
                if stopped():
                    from .planning_control import PlanningCancelled
                    raise PlanningCancelled('用户已停止规划')
                path=run/'operation_screen_result.json'
                result=json.loads(path.read_text('utf8')) if path.exists() else {}
                if result.get('token')==token:
                    if result.get('error'):
                        record['error']=result['error'];raise ValueError(result['error'])
                    allowed=set(result['allowed']);record['allowed']=sorted(allowed)
                    record['rejected']=result.get('rejected',[dict(index=i,reason='navigation_not_clear') for i in range(len(batch)) if i not in allowed])
                    diag['checked_poses']+=len(batch)
                    for i,g in enumerate(batch):
                        if i in allowed:accepted.extend(g)
                    break
                time.sleep(.02)
            else:
                diag['status']='budget_exhausted';record['status']='no_response_before_deadline'
                if accepted:break
                raise ValueError('操作停靠导航预筛在1秒内未完成，尚不能判断其余候选；请确认导航后台状态')
            if cleanup_pick:
                # Clear positions can still fail IK. Cover the chain within the same deadline.
                continue
            if ctx.get('observation_dock') and accepted:break
            if ctx.get('cleanup'):
                # Check the remaining chain if the only free positions rely on extra waist reach.
                if any(row['margin_m']>=0 for row in accepted):break
            elif len(accepted)>=6:break
        diag['complete']=diag['checked_poses']==len(groups)
        diag.setdefault('status','passed' if accepted else 'all_rejected' if groups else 'no_geometric_candidates')
        # 观察位取已通过的最高排名；放置沿用完整路径候选。
        selected={id(row) for row in accepted}
        ranked=[row for row in rows if id(row) in selected]
        if cleanup_pick:
            result=ranked
        else:
            result=ranked[:(1 if ctx.get('observation_dock') and not ctx.get('require_grasp_path') else 6)]
        diag['allowed_rows']=len(accepted);diag['selected_rows']=len(result)
        return result
    finally:diag['seconds']=round(time.monotonic()-start,3)


def validate(value,token,now=None):
    now=time.monotonic() if now is None else now
    if value.get('route_type')!='parking_chain' or value.get('token')!=token or len(token)!=32:raise ValueError('操作停靠请求无效')
    if not 0<=now-value.get('created',-1e9)<=90:raise ValueError('操作停靠预览已过期，请重新识别')
    if value.get('decision_stage')=='full_path_docking':
        step=value.get('cleanup_step')
        if (value.get('kind')!='grasp' or not value.get('path_checked') or
            value.get('navigation_screened') is False or
            (step and value.get('resume',{}).get('cleanup_step')!=step)):
            raise ValueError('操作停靠路径与抓取步骤不匹配')
    key_checked=(value.get('reach_checked') is True and value.get('decision_stage')=='key_pose_docking' and
                 value.get('reach_evidence',{}).get('status')=='key_poses_passed' and value.get('reach_evidence',{}).get('checked_key_poses')==3)
    if value.get('decision_stage') in ('grasp_observation','cleanup_observation'):
        step=value.get('cleanup_step')
        if ((value['decision_stage']=='cleanup_observation' and (not step or value.get('resume',{}).get('cleanup_step')!=step)) or value.get('kind')!='grasp'
                or value.get('path_checked') is not False or value.get('checked_states')!=0
                or value.get('navigation_screened') is not True or value.get('reach_checked') is not False
                or not (value.get('visibility') or {}).get('pixel')):
            raise ValueError('抓取观察位缺少步骤、视野或导航预筛记录')
    else:
        if not value.get('path_checked') and not key_checked:raise ValueError('操作点尚未通过可达验证')
        if not value.get('checked_states'):raise ValueError('操作点没有模型检查记录')
    if not value.get('chain_name') or len(value.get('chain_sha256',''))!=64:raise ValueError('操作停靠链缺失')
    if not np.isfinite(value['goal_pose']).all() or len(value['goal_pose'])!=3:raise ValueError('操作停靠位姿无效')
    return value


def grasp_outside(pool,q,point,cfg):
    """只在连腰臂上界都超出时直接选点；范围内不改变原规划。"""
    sides=('left','right') if cfg.get('auto_arm_selection',True) else (cfg['arm'],)
    for side in sides:
        c,tcp=pool.arm_config(side,cfg);shoulder,radius=arm_envelope(pool.fk,q,tcp,side)
        center=np.asarray(point)+np.asarray(c.get('target_offset_torso_mm',[0,0,0]))/1000
        if np.linalg.norm(center-shoulder)<=radius+waist_allowance(pool.fk,q,shoulder,c):return False
    return True


def distinct_reach_first(rows,spacing):
    """Try distinct arm/parking configurations before neighbours with nearly identical reach."""
    first=[];near=[]
    for row in rows:
        c=row['candidate']
        neighbours=(r['candidate'] for r in first if r['arm']==row['arm'])
        redundant=any(math.hypot(c['x']-v['x'],c['y']-v['y'])<spacing
                      and abs(math.remainder(c['yaw']-v['yaw'],2*math.pi))<.45 for v in neighbours)
        (near if redundant else first).append(row)
    return first+near


def grasp(run,cmd,pool,q,point,product,cfg,anchor,stopped,on_status,observation,view=None):
    from autolife_handeye_calibration_306.core import TORSO
    from .planning_control import PlanningCancelled,PlanningControl,PlanningTimeout
    from .vendor_grasp_trajectory import validate_blocks
    from .core import diagnostic_json
    ctx=context(run,cmd);ctx['visited']=cmd.get('_operation_visited',[]);ground=pool.fk.fk('Link_Zero_Point',TORSO,q)
    ctx['cleanup_visited']=cmd.get('_cleanup_visited',[])
    if cmd.get('_cleanup_chain_sha') and (cmd['_cleanup_chain_sha']!=ctx['chain_sha256'] or cmd.get('_cleanup_map')!=ctx['map']):
        raise ValueError('本轮清理的地图或停靠链已改变，跳过该停靠候选')
    sides=('left','right') if cfg.get('auto_arm_selection',True) else (cfg['arm'],)
    cleanup=bool(cmd.get('cleanup_step'))
    cfg={**cfg,'cleanup_planning':cleanup,'up_torso':ground[2,:3].tolist()}
    targets={};shoulders={};configs={};products={}
    for side in sides:
        c,tcp=pool.arm_config(side,cfg);p,obj=observation(side,c) if observation else (point,product)
        targets[side]=p;products[side]=obj;configs[side]=(c,tcp)
        shoulders[side]=arm_envelope(pool.fk,q,tcp,side)
    if cmd.get('action')=='return_pick_preview':
        saved=cmd['target']
        if (ctx['map'],ctx['chain_sha256'])!=(saved['map'],saved['fingerprint']):
            raise ValueError('返桌记忆的地图或停靠链已变化')
        ctx['return_from'],ctx['pose']=ctx['pose'],saved['pose']
        ctx['return_peers']=[np.r_[p,1.] for p in cmd.get('_return_peers',())]
    ctx['cleanup']=cleanup
    ctx['grasp']=True
    ctx['observation_dock']=True
    ctx['require_grasp_path']=True
    if cleanup:
        from .bottle import horizontal_basis
        from .core import straight_entry_direction
        ctx['approach']={}
        for side,(config,_) in configs.items():
            forward,_,up=horizontal_basis(ground[2,:3],math.radians(config['approach_yaw_deg']))
            ctx['approach'][side]=config['pregrasp_m']*straight_entry_direction(forward,up)
    ctx['arrival_tolerance']=approach_goal_tolerance()
    if view is None:raise ValueError('当前相机视野不可用')
    ctx['cleanup_offsets']={side:np.asarray(configs[side][0].get('target_offset_torso_mm',[0,0,0]))/1000 for side in sides}
    ctx['waist_reach']={side:waist_allowance(pool.fk,q,shoulders[side][0],configs[side][0]) for side in sides}
    started=time.monotonic()
    if stopped():raise PlanningCancelled('用户已停止规划')
    diag=dict(status='checking',stage='geometry',chain_name=ctx['chain']['name'],source_map_pose=ctx['pose'],
              visited=ctx['visited'],key_pose_checks=[],request_id=cmd.get('request_id',cmd.get('id')))
    ctx['diagnostics']=diag
    try:
        candidates=shortlist(ctx,ground,targets,shoulders,view,products)
        if cleanup:
            diag['reach_ranking']=[dict(chain_index=row['candidate']['index'],arm=row['arm'],
                                       cost_m=round(row['score'],4)) for row in candidates]
        diag['stage']='navigation'
        rows=navigation_filter(run,ctx,candidates,stopped)
        if not candidates:
            diag['stage']='geometry'
            raise ValueError('本停靠链没有满足视野、工作范围且未尝试的停靠位姿，请查看本轮停靠诊断。')
        if not rows:
            raise ValueError('本停靠链的可见候选均未通过导航净空检查（障碍、未知区域或地图边界）；未进行关键抓取位姿检查，请查看停靠诊断。')
        if stopped():raise PlanningCancelled('用户已停止规划')
        if cleanup:
            spacing=max(config['pregrasp_m'] for config,_ in configs.values())
            rows=distinct_reach_first(rows,spacing)
        deadline=min(time.monotonic()+(8. if cleanup else 6.), cmd.get('_return_deadline', float('inf')))
        diag['stage']='grasp_path'
        for row in rows:
            if stopped():raise PlanningCancelled('用户已停止规划')
            remaining=deadline-time.monotonic()
            if remaining<=0:break
            side=row['arm'];c,tcp=configs[side]
            center=row['point']+ctx['cleanup_offsets'][side]
            obj=transform_product(products[side],row['T'])
            check=dict(arm=side,chain_index=row['candidate']['index'],adjustment_effect=round(row.get('adjustment_effect',0.),3))
            diag['key_pose_checks'].append(check)
            began=time.monotonic()
            control=PlanningControl(stopped,on_status,timeout_sec=min(2.6 if cleanup and len(rows)>1 else 4.,remaining))
            try:
                planner=pool.native_planner(c,control)
                planner.preferred_grasp_yaw=None
                path=planner.plan(q,tcp,center,obj)
                validate_blocks(dict(path,config=c))
                control.checkpoint()
            except (ValueError,PlanningTimeout) as exc:
                check.update(status='timeout' if isinstance(exc,PlanningTimeout) else 'rejected',reason=str(exc))
                if stopped():raise PlanningCancelled('用户已停止规划') from exc
                continue
            finally:
                check['seconds']=round(time.monotonic()-began,3)
            check.update(status='full_path_passed',checked_states=path['native_checked_states'])
            target=(ground@np.r_[targets[side],1.])[:3]
            result=package('grasp',ctx,row,q,anchor,target,time.monotonic()-started,check['checked_states'])
            contact=path['segments'][1]['waypoints'][-1]
            result.update(decision_stage='full_path_docking',navigation_screened=True,
                arrival_hint=dict(arm=side,yaw_offset_deg=float(path['approach_yaw_deg']-c['approach_yaw_deg']),
                                  pregrasp_profile=path.get('pregrasp_profile'),
                                  pregrasp_seed={n:path['segments'][0]['waypoints'][-1][n] for n in planner.names},
                                  contact_seed={n:contact[n] for n in planner.names}))
            if cleanup:result['cleanup_step']=cmd['cleanup_step']
            diag.update(status='selected',selected_arm=side,selected_pose=result['goal_pose'],chain_index=check['chain_index'])
            return result
        checks=diag['key_pose_checks']
        reasons=list(dict.fromkeys(c['reason'] for c in checks if c['status']=='rejected'))
        timed=sum(c['status']=='timeout' for c in checks)
        if timed:reasons.append(f'{timed} 次候选预测达到时限')
        if len(checks)<len(rows):reasons.append('剩余候选尚未检查')
        raise ValueError('停靠候选未取得完整抓取路径：'+'；'.join(reasons[:3])+'，底盘保持原位')
    except Exception as exc:
        diag.update(status='failed',reason=str(exc));raise
    finally:
        diag['seconds']=round(time.monotonic()-started,3)
        if cleanup:
            diag['target_by_arm']={s:np.asarray(p).tolist() for s,p in targets.items()}
        diagnostic_json(Path(run)/'operation_diagnostics.json',diag)
        if type(cmd.get('request_id')) is int:
            # Retain the real observation BEFORE moving. The live grasp input
            # is replaced after arrival, which can change both depth and hull.
            if cleanup and not ctx.get('return_from'):
                try:
                    source=json.loads((Path(run)/'grasp_input.json').read_text('utf8'))
                except (OSError,ValueError):source={}
                if source.get('request_id')==cmd['request_id']:
                    source['arm_products']={s:{k:v for k,v in obj.items() if k not in ('features','examples')}
                                            for s,obj in products.items()}
                    source['reach_hint']=cmd.get('_operation_reach_hint')
                    diag['stationary_input']=source
            diagnostic_json(Path(run)/f"operation_diagnostics_{cmd['request_id']}.json",diag)


def place(run,cmd,planner,q,tcp,grasp_plan,points,table,settings,anchor,stopped,on_status):
    from autolife_handeye_calibration_306.core import TORSO
    from .demo_config import carried_height
    from .planning_control import PlanningControl
    ctx=context(run,cmd);ground=planner.fk.fk('Link_Zero_Point',TORSO,q);inv=np.linalg.inv(ground)
    side=planner.cfg['arm'];shoulder,radius=arm_envelope(planner.fk,q,tcp,side)
    # 以可放区域中值筛选停靠点；最终仍调用完整桌面候选搜索，不固定这个落点。
    point=(inv@np.r_[np.median(points,axis=0),1.])[:3]
    point+=ground[:3,:3].T@np.array([0,0,carried_height(grasp_plan['product'])/2+settings['place_clearance_m']])
    control=PlanningControl(stopped,on_status,timeout_sec=12.);planner.context=control;failures=[]
    rows=navigation_filter(run,ctx,shortlist(ctx,ground,{side:point},{side:(shoulder,radius)}),stopped)
    for row in rows:
        control.checkpoint();on_status('检查操作停靠点的完整放置与退离路径…')
        B=row['B'];moved=np.asarray(points)@B[:3,:3].T+B[:3,3]
        try:plan=planner.plan_place(q,tcp,grasp_plan,moved,transform_table(table,B),settings)
        except ValueError as exc:failures.append(str(exc));continue
        return package('place',ctx,row,q,anchor,np.median(points,axis=0),time.monotonic()-control.started,plan.get('checked_states',1))
    raise ValueError('本停靠链尚无具有操作余量且放置路径通过的位置。'+(failures[-1] if failures else ''))
