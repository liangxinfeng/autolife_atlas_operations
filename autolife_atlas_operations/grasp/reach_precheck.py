"""当前全身姿态下的抓取关键位姿预判；仅计算，不发布控制命令。

与正式规划共用指尖、倾角、桌面和腰臂限位。关键点通过不等于整条路径
通过；求解超时也不等于物理不可达。所有尝试计入本次配置的原地总预算。
"""
import time
import numpy as np
from .planning_control import PlanningControl,PlanningTimeout,VENDOR_IK_POSITION_TOLERANCE_M
from .low_object_grasp import grasp_scope,enabled,support


STATIONARY_SECONDS=10.
SCREEN_SECONDS=1.5


def inward_entry_yaw(fk,source,tcp,center,side):
    """Order low-object approaches by how far the active arm must reach across the torso."""
    from .mobile_reach import arm_envelope
    shoulder,radius=arm_envelope(fk,source,tcp,side)
    sign=1 if side=='right' else -1
    lateral=sign*center[1]
    forward=center[0]-shoulder[0]
    if forward<=0 or lateral<=-abs(shoulder[1]):
        return None
    if lateral>max(abs(shoulder[1])/2,forward/4):
        return sign*80.
    # Within the horizontal reach of a bent arm (right-angle elbow for
    # equal links), try entry from its own side before folding past the waist.
    horizontal=np.hypot(forward,center[1]-shoulder[1])
    return sign*65. if horizontal<radius/np.sqrt(2.) else None


def slice_control(parent,seconds,on_status):
    """子阶段预算不续期；任何子阶段都先检查整个请求和用户取消。"""
    parent.checkpoint()
    def stopped():
        parent.checkpoint()
        return False
    def status(text):
        # 界面显示整次原地预算的累计时间，不在换手时看起来重新计时。
        on_status(text.split(' · 已用')[0]+f' · 原地累计{parent.clock()-parent.started:.1f}/{parent.timeout_sec:g}秒')
    return PlanningControl(stopped,status,timeout_sec=max(.001,min(seconds,parent.deadline-parent.clock())),
                           clock=parent.clock,budget_name='本阶段规划')


def model_probe(planner):
    """仅用已加载模型作快速数值预判，不启动/重配原厂IK子进程。

    预判解不会进入执行器；正式规划仍使用原厂IK及完整路径验证。
    """
    from .vendor_grasp_planning import VendorGraspPlanner
    from .bounded_grasp_ik import BoundedPoseResidual
    from .planning import IKFailure
    from scipy.optimize import least_squares
    class Probe(VendorGraspPlanner):
        configure_source=VendorGraspPlanner.configure_model
        def solve(self,source,tcp,point,rotation,*args,**kwargs):
            self.context.checkpoint()
            key=(tuple(np.round(tcp,8)),tuple(np.round(point,8)),tuple(np.round(rotation.ravel(),8)))
            if key in self._solve_cache:
                result=self._solve_cache[key]
                if isinstance(result,str):raise IKFailure(result)
                return dict(result)
            residual=BoundedPoseResidual(self,source,tcp,point,rotation)
            lo,hi=self.bounds;seed=np.clip(np.deg2rad([source[n] for n in self.names]),lo,hi)
            result=least_squares(residual.fun,seed,jac=residual.jac,bounds=(lo,hi),max_nfev=35,
                                 ftol=1e-5,xtol=1e-5,gtol=1e-5)
            error=residual.fun(result.x)
            if np.linalg.norm(error[:3])>.03 or np.linalg.norm(error[3:])>np.deg2rad(2.):
                reason='快速关键位姿逆解未收敛（不等于绝对不可达）'
                self._solve_cache[key]=reason;raise IKFailure(reason)
            q={**source,**dict(zip(self.names,np.rad2deg(result.x).tolist()))}
            self._solve_cache[key]=dict(q);return q
    probe=object.__new__(Probe);probe.__dict__=dict(planner.__dict__)
    probe._reach_quick_probe=True
    return probe


def native_key_poses(planner,source,tcp,center,product,source_ready=False,stationary=False):
    """停靠和原地预判使用正式原厂逆解，避免数值预判可达、正式逆解却失败。"""
    old=getattr(planner,'_reach_quick_probe',False)
    planner._reach_quick_probe=True
    try:return check_key_poses(planner,source,tcp,center,product,source_ready,stationary)
    finally:planner._reach_quick_probe=old


def contact_bounds(tcp,product,config):
    """Whole reachable contact allowance shared by local and mobile screening."""
    from .gripper_contact_geometry import contact_tcp
    from types import SimpleNamespace
    longest=np.asarray(tcp)
    extra=VENDOR_IK_POSITION_TOLERANCE_M
    if enabled(product,config):
        gripper=SimpleNamespace(cfg=config)
        offset=np.asarray(product.get('object_center_offset_wrist',[0.,0.,0.]))
        # Contact depth varies linearly with finger fraction. Its maximum norm
        # over the whole interval is attained at an endpoint, for any tool mount.
        longest=max((contact_tcp(gripper,longest-offset,f)+offset for f in (.5,.95)),key=np.linalg.norm)
        if config.get('urdf_path'):
            from .gripper_contact_geometry import gripper_geometry
            geometry=gripper_geometry(gripper)
            if geometry['method']=='s3_linkage_sweep':
                swept=geometry['vertices']+offset
                tip=swept[np.linalg.norm(swept,axis=1).argmax()]
                longest=max((longest,tip),key=np.linalg.norm)
        extra+=float(product['height_m'])/2  # 允许物体内上移接触点。
    return longest,extra


def broad_margin(pool,source,tcp,center,product,config):
    from .reach_envelope import current_margin
    longest,extra=contact_bounds(tcp,product,config)
    return current_margin(pool.fk,source,longest,config['arm'],config,center,extra)+extra


def horizontal_docking_height(pool,source,cfg,observation):
    """Changing x, y or heading leaves height in the base frame invariant."""
    from autolife_handeye_calibration_306.core import TORSO
    from .reach_envelope import shoulder_envelope
    ground=pool.fk.fk('Link_Zero_Point',TORSO,source)
    up=ground[2,:3]
    arms=('left','right') if cfg.get('auto_arm_selection',True) else (cfg['arm'],)
    rows=[]
    for side in arms:
        c,tcp=pool.arm_config(side,cfg)
        point,obj=observation(side,c)
        tool,extra=contact_bounds(tcp,obj,c)
        shoulders,radius=shoulder_envelope(pool.fk,source,tool,side,c)
        # Compare the corrected target against the most permissive height of
        # any shoulder and any allowed contact, including grid interpolation.
        z=float(up@(np.asarray(point)+np.asarray(c.get('target_offset_torso_mm',[0,0,0]))/1000)+ground[2,3])
        heights=shoulders@up+ground[2,3]
        lo=float(min(heights)-radius-extra);hi=float(max(heights)+radius+extra)
        rows.append(dict(arm=side,height_m=z,minimum_m=lo,maximum_m=hi,possible=lo<=z<=hi))
    return rows


def orientation_envelope(planner,source,tcp,center,product,yaws):
    """抓取方向约束下的腕部外包络，以选定的物体中心为目标。

    不能把完整指长加到任意方向：斜抓时手指向下，水平够取距离变短。
    这里只排除所有允许朝向都在包络外的目标，不生成可执行逆解。
    """
    from .reach_envelope import shoulder_envelope,margin
    from .planning import IKFailure
    from .vendor_grasp_planning import VendorGraspPlanner
    if not enabled(product,planner.cfg):return None
    positions,radius=shoulder_envelope(planner.fk,source,np.zeros(3),planner.cfg['arm'],planner.cfg,1.)
    tested=[]
    class Envelope(VendorGraspPlanner):
        def grasp_attitude_feasible(self,q,tool,point,R,obj):
            value=margin(positions,radius,np.asarray(point)-R@tool);tested.append(value)
            return value>=-1e-9
    probe=object.__new__(Envelope);probe.__dict__=dict(planner.__dict__)
    for yaw in yaws:
        planner.context.checkpoint()
        try:
            g=probe.route_geometry(source,tcp,center,product,False,yaw)
            # 高物体orientation不调用grasp_attitude_feasible，补做同一判断。
            if probe.grasp_attitude_feasible(source,g[8],center,g[9],g[7]):return None
        except IKFailure:continue
    if tested and max(tested)<-1e-9:
        return dict(status='outside_workspace',reason='所有允许夹取朝向的腕部位置均超出当前腰臂工作包络',
                    best_margin_m=round(max(tested),6),orientation_checks=len(tested))
    return None


@grasp_scope
def check_key_poses(planner,source,tcp,center,product,source_ready=False,stationary=False):
    import copy
    from .object_extent import coarse_yaws
    from .planning import IKFailure,CollisionFailure
    from .grasp_candidate_hint import request_key,joint_transit
    planner._reach_candidate_hint=None
    planner.bounded_seed_recoveries=0;planner._attitude_cache={}
    if not source_ready:planner.configure_source(source)
    planner.guard.begin_fixed_neck(source)
    if enabled(product,planner.cfg):product=support(product,center,planner.cfg['up_torso'])
    # A reachable endpoint cannot repair an already colliding crouched source.
    try:planner.check(source,tcp,False,product)
    except (IKFailure,CollisionFailure) as exc:
        return dict(status='unresolved',reason=str(exc),failure_stage='source')
    key=request_key(source,tcp,center,product,planner.cfg)
    yaws=[0.,-10.,10.,-20.,20.,-35.,35.,-50.,50.,-60.,60.]
    preferred=getattr(planner,'preferred_grasp_yaw',None)
    # Previously a fractional predicted yaw was silently discarded when a
    # fresh segmentation rotated the object's measured principal axes.
    if preferred is not None and yaws:
        preferred=min(yaws,key=lambda yaw:abs((yaw-preferred+180.)%360.-180.))
    front=getattr(planner,'front_entry_yaw',None)
    if front is not None:yaws=[front,*yaws]
    yaws=list(dict.fromkeys(coarse_yaws(yaws,(front,preferred))+yaws))
    if yaws and (product.get('grip_hint') or {}).get('weight') and getattr(planner,'_arrival_contact_seed',None) is None:
        from .interaction.grip_guide import nearest
        guide=nearest(yaws,product['grip_hint'],planner.cfg.get('approach_yaw_deg',0.))
        yaws=list(dict.fromkeys([guide,*yaws]))
    # 初筛使用稀疏朝向；未收敛交给当前停靠位置的完整路径搜索。
    if not getattr(planner,'_reach_quick_probe',False):
        outside=orientation_envelope(planner,source,tcp,center,product,yaws)
        if outside is not None:return outside
    from .planning import PadContactFailure
    failures=[];pad_only=True
    for yaw in yaws:
        planner.context.checkpoint()
        try:
            geometry=planner.route_geometry(source,tcp,center,product,False,yaw)
            obj,virtual,rotation,st=geometry[7],geometry[8],geometry[9],geometry[15]
            # 先看最苛刻的接触点，再检查预抓和抬离；不构建密集轨迹。
            solutions={};transit_checks=0
            # Continuous return validates the actual held path after contact;
            # a standalone lift IK is optional in that mode. Dock proposals
            # retain their original three-pose proof.
            indices=(1,0) if stationary and geometry[16] else (1,0,2)
            for index in indices:
                if index>=len(st):continue
                planner._candidate_stage=index
                # Solve the pregrasp and lift from the same contact branch.
                seed=source if index==1 else solutions[1]
                arrival=getattr(planner,'_arrival_contact_seed',None)
                if index==1 and yaw==preferred and arrival:
                    try:
                        q=planner.solve({**source,**arrival},virtual,st[index][1],rotation,global_goal=True)
                        planner.check(q,virtual,False,obj)
                    except (IKFailure,CollisionFailure):
                        q=planner.solve(seed,virtual,st[index][1],rotation,global_goal=True)
                else:q=planner.solve(seed,virtual,st[index][1],rotation,global_goal=True)
                planner.check(q,virtual,index>=2,obj)
                solutions[index]=q
                if index==0:
                    # Reject a blocked source->pregrasp branch before spending
                    # time solving its lift. The full planner still checks the
                    # Cartesian paths and dense native interpolation.
                    for transit_q in joint_transit(source,q,planner.names):
                        planner.check(transit_q,virtual,False,obj);transit_checks+=1
            planner._reach_candidate_hint=copy.deepcopy(dict(request_key=key,
                yaw_offset_deg=float(yaw),geometry=geometry,key_poses=solutions))
            return dict(status='key_poses_passed',yaw_offset_deg=float(yaw),checked_key_poses=len(solutions),
                checked_pregrasp_transit_states=transit_checks,approach_pitch_deg=float(geometry[11]),
                low_object_finger_contact_fraction=None if geometry[17] is None else float(geometry[17]),
                grasp_rotation=rotation.tolist(),virtual_tcp=virtual.tolist())
        except (IKFailure,CollisionFailure) as exc:
            failures.append(str(exc))
            pad_only=pad_only and isinstance(exc,PadContactFailure)
    # 局部接触路径仍可能可行，不能把中心点失败当成绝对不可达。
    return dict(status='unresolved',reason=failures[-1] if failures else '需检查局部夹取区域',failures=failures,
                pad_contact_only=bool(failures) and pad_only)


def screen(pool,source,point,product,cfg,order,parent,on_status,observation,hint=None,prefer_first=False):
    from .core import corrected_target
    from .vendor_ik_process import VendorSolverExited
    def geometry(side):
        config,tcp=pool.arm_config(side,cfg)
        p,obj=observation(side,config) if observation else (point,product)
        center,_=corrected_target(p,config.get('target_offset_torso_mm',[0.,0.,0.]))
        return config,tcp,center,obj,broad_margin(pool,source,tcp,center,obj,config)

    rows=[];screen_used=0.;available={}
    if prefer_first and hint is None and hasattr(getattr(pool,'fk',None),'joints'):
        # The full planner checks contact, entry and return together. Repeating
        # an abbreviated IK search first consumes time and discards useful work.
        for side in order:
            parent.checkpoint()
            try:
                margin=geometry(side)[-1]
            except (ValueError,OSError) as exc:
                rows.append(dict(arm=side,status='unresolved',reason=str(exc)))
                continue
            rows.append(dict(arm=side,status='outside_workspace' if margin<0 else 'in_workspace',
                             best_margin_m=round(margin,6)))
            if margin>=0:
                break
        return rows
    if cfg.get('cleanup_planning'):
        for side in order:
            parent.checkpoint();begin=time.monotonic()
            try:
                projected=geometry(side);margin=projected[-1]
            except (ValueError,OSError) as exc:
                rows.append(dict(arm=side,status='unresolved',reason=str(exc),seconds=round(time.monotonic()-begin,3)))
                continue
            if margin<0:
                rows.append(dict(arm=side,status='outside_workspace',best_margin_m=round(margin,6),
                                 reason='当前腰臂完整外包络仍无法覆盖物体接触区域',seconds=round(time.monotonic()-begin,3)))
            else:available[side]=projected
        order=sorted(available,key=lambda side:(side!=(hint or {}).get('arm'),-available[side][-1]))
    for i,side in enumerate(order):
        remaining=SCREEN_SECONDS-screen_used
        if remaining<=0:break
        planner=None;probe_started=None;begin=time.monotonic()
        try:
            config,tcp,center,obj,distance_margin=available[side] if side in available else geometry(side)
            if distance_margin<0:
                row=dict(status='outside_workspace',reason='当前腰臂完整外包络仍无法覆盖物体接触区域',best_margin_m=round(distance_margin,6))
            elif (prefer_first and hasattr(getattr(pool,'fk',None),'joints') and enabled(obj,config)
                  and inward_entry_yaw(pool.fk,source,tcp,center,side)):
                # The abbreviated solver checks a level entry; here the full planner
                # can validate an inward, inclined approach within the same budget.
                row=dict(status='in_workspace',best_margin_m=round(distance_margin,6))
            else:
                # 配置、包络与模型冷加载计入整次总预算；短时逆解额度只累计实际预判，
                # 避免首次加载吞掉额度而把同一可达位置错误地推荐再次移位。
                planner=pool.native_planner(config,parent)
                planner._reach_candidate_hint=None
                planner.configure_source(source)
                parent.checkpoint()
                remaining=SCREEN_SECONDS-screen_used
                # Interactive planning will execute one arm. Give that arm time to
                # finish a useful IK branch; an early miss leaves the rest for the next arm.
                allocation=remaining if prefer_first else remaining/(len(order)-i)
                child=slice_control(parent,max(.001,allocation),on_status)
                planner.context=child
                child.set_stage('可抓范围：接触、预抓和抬离位姿',arm=side)
                if hasattr(getattr(pool,'fk',None),'joints'):
                    from .mobile_reach import arm_envelope
                    shoulder,_=arm_envelope(pool.fk,source,tcp,side)
                    delta=center-shoulder
                    angle=np.rad2deg(np.arctan2(delta[1],delta[0]))-config.get('approach_yaw_deg',0.)
                    planner.preferred_grasp_yaw=min((0.,-10.,10.,-20.,20.,-35.,35.,-50.,50.,-60.,60.),
                                                    key=lambda yaw:abs((yaw-angle+180)%360-180))
                if hint and hint.get('arm')==side:planner.preferred_grasp_yaw=hint.get('yaw_offset_deg')
                probe_started=time.monotonic()
                from .dock_arrival import contact_seed
                planner._arrival_contact_seed=contact_seed(hint,side,getattr(planner,'names',()))
                try:row=native_key_poses(planner,source,tcp,center,obj,True,True)
                finally:planner._arrival_contact_seed=None
                if row['status']=='unresolved' and row.get('failures') and not row.get('pad_contact_only'):
                    row['key_pose_miss']=True
        except PlanningTimeout as exc:
            parent.checkpoint()  # 总预算耗尽时退出，不把它变成可继续的子超时。
            row=dict(status='unresolved',reason=str(exc),key_pose_budget_used=probe_started is not None)
        except VendorSolverExited as exc:
            row=dict(status='unresolved',reason=str(exc),solver_exit=exc.details)
        except (ValueError,OSError) as exc:
            row=dict(status='unresolved',reason=str(exc))
        finally:
            if probe_started is not None:screen_used+=time.monotonic()-probe_started
        rows.append(dict(arm=side,seconds=round(time.monotonic()-begin,3),**row))
        if row['status']=='key_poses_passed' or 'solver_exit' in row:break
    return rows
