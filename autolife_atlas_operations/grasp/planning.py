"""Position-first grasp IK with bounded orientation relaxation and path checks.

No motion publishers. Scene scope is deliberately the user's isolated tabletop
experiment, not arbitrary cluttered shelves. Unknown external objects are NOT
claimed to have been checked.
"""
import time
import numpy as np
from .auto_grasp import CandidateUnavailable, StationaryPathsExhausted
from .low_object_grasp import grasp_scope
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from autolife_handeye_calibration_306.core import Kinematics, ARMS, TORSO
from autolife_handeye_calibration_306.verification_core import wrist_frame
from .grasp_collision import CollisionGuard
from autolife_handeye_calibration_306.verification_trajectory import JointPath
from control_center_joint_control.joint_definitions import GROUPS
from .core import departure_clearance,stages,unit
from .bottle import horizontal_basis
from .motion import configure_grasp_path,configure_reset_path
from .joint_limits import load_arm_policy,check_pose
from .carry import carry_goal,departure_gain,level_carry_rise
from .object_extent import projected_width,bbox


def approach_candidates(yaws=None):
    """Keep small yaw ahead of large yaw, trying arm/path alternatives first."""
    if yaws is None:yaws=[yaw for magnitude in range(0,61,5) for yaw in ([0.] if magnitude==0 else [float(-magnitude),float(magnitude)])]
    for yaw in yaws:
        for flexible in [False,True]:
            for profile in ['direct','joint_direct','joint_elbow_positive','joint_elbow_negative',
                            'elbow_positive','elbow_negative','outward_4','outward_8']:
                yield yaw,flexible,profile


def reference_position(start,end,t,offset):
    return start+t*(end-start)+np.sin(np.pi*t)*offset


def distance_to_polyline(point,points):
    starts=points[:-1];lines=np.diff(points,axis=0)
    t=np.clip(np.sum((point-starts)*lines,axis=1)/np.maximum(1e-12,np.sum(lines*lines,axis=1)),0.,1.)
    return float(np.min(np.linalg.norm(point-(starts+t[:,None]*lines),axis=1)))


def withdrawal_freedom(distance):
    """Keep 6 cm of straight back-out, then release orientation over 4 cm.

    This is an orientation envelope, not commanded rotation or a claim that
    the gripper has cleared an unknown shelf. Every accepted curve is checked.
    """
    return float(np.clip((distance-.06)/.04,0.,1.))


class Planner:
    guard_factory=CollisionGuard
    def __init__(self,cfg,*,for_reset=False):
        cfg=dict(cfg)
        # 复位直接执行已保存的关节/夹爪位置量，不进行物体宽度换算。
        if not for_reset:
            from .grip_width import calibrated_max_width
            cfg['gripper_max_width_m']=calibrated_max_width(cfg)
        self.cfg=cfg;self.fk=Kinematics(cfg['urdf_path'])
        # 普通抓取无标定板，仅使用机器人的真实碰撞模型。
        self.guard=self.guard_factory(cfg)
        self.names=ARMS[cfg['arm']]
        limits={n:(lo,hi) for n,_,lo,hi in GROUPS[cfg['arm']+'_arm']['joints']}
        self.joint_limit_policy=load_arm_policy(cfg,self.names,limits)
        usable=self.joint_limit_policy['bounds_deg']
        self.bounds=np.deg2rad(np.array([(max(usable[n][0],np.rad2deg(self.guard.kin.lower[self.guard.kin.joint_q[n]])),
                            min(usable[n][1],np.rad2deg(self.guard.kin.upper[self.guard.kin.joint_q[n]]))) for n in self.names]).T)
        # Same configured URDF and torso-relative TCP, evaluated in compiled FK.
        # The previous Python FK reconstructed the chain for every numerical
        # Jacobian sample (thousands of times per candidate).
        self.pose_model=pin.buildModelFromUrdf(cfg['urdf_path'])
        self.pose_data=self.pose_model.createData()
        self.pose_q=pin.neutral(self.pose_model)
        self.pose_indices=[];self.pose_velocity_indices=[]
        for name in self.names:
            if not self.pose_model.existJointName(name):raise ValueError('URDF缺少关节 '+name)
            joint=self.pose_model.joints[self.pose_model.getJointId(name)]
            if joint.nq!=1:raise ValueError('抓取FK需要单自由度旋转关节 '+name)
            self.pose_indices.append(joint.idx_q)
            self.pose_velocity_indices.append(joint.idx_v)
        self.torso_frame=self.pose_model.getFrameId(TORSO)
        self.wrist_frame=self.pose_model.getFrameId(wrist_frame(cfg))
        if max(self.torso_frame,self.wrist_frame)>=self.pose_model.nframes:raise ValueError('URDF缺少抓取坐标系')

    def candidates(self,yaws=None):
        return approach_candidates(yaws)

    def has_common_carry_target(self):
        return True

    def carry_target(self,source):
        return carry_goal(self.cfg,source,self.names)

    def reset_plan(self,source):
        if self.cfg.get('workspace_reset_joints'):
            from .workspace_reset import build_plan
            return build_plan(self,source)
        from autolife_handeye_calibration_306.core import NECK
        from .reset_recovery import recovery_target,check_recovery_geometry
        names=ARMS['left']+ARMS['right']+NECK;goal=dict(source)
        for group,ns in [('left_arm',ARMS['left']),('right_arm',ARMS['right']),('neck',NECK)]:
            goal.update(zip(ns,self.cfg['initial_pose_deg'][group]))
        self.guard.begin_fixed_neck(source,goal)
        # User empties jaws before reset. Opening runs concurrently; the tool
        # envelope covers the full jaw sweep rather than just the closed model.
        reset_source,changes=recovery_target(source,goal,self.guard.kin)
        checked=0;segments=[]
        if changes:
            recovery=JointPath(names,[source,reset_source])
            checked+=check_recovery_geometry(self.guard,source,recovery,changes)
            segments.append({'name':'颈部轻微越界，先向限位内回退','waypoints':[source,reset_source],
                             'neck_recovery':changes,'speed_scale':.1})
        path=configure_reset_path(JointPath(names,[reset_source,goal]),self.cfg)
        self.guard.cache.clear()
        for values in path.checks():
            self.guard.check({**source,**values});checked+=1
        segments.append({'name':'复位至初始姿态','waypoints':[reset_source,goal],'max_speed_deg_s':path.max_speed})
        return {'kind':'prepare','source_q':source,'end_q':goal,'checked_states':checked,
                'segments':segments,
                'open_both_grippers_deg':self.cfg['gripper_open_deg'],'urdf_sha256':self.fk.sha,
                'self_collision_checked':True,'table_height_checked':False,'config':dict(self.cfg),
                'created_monotonic':time.monotonic()}

    def pose(self,q,tcp):
        values=np.deg2rad([q[n] for n in self.names])
        if not np.isfinite(values).all():raise ValueError('关节反馈包含无效值')
        self.pose_q[self.pose_indices]=values
        pin.forwardKinematics(self.pose_model,self.pose_data,self.pose_q)
        root=pin.updateFramePlacement(self.pose_model,self.pose_data,self.torso_frame)
        tip=pin.updateFramePlacement(self.pose_model,self.pose_data,self.wrist_frame)
        T=root.inverse()*tip
        return T.translation+T.rotation@tcp,T.rotation.copy()

    def pose_jacobian(self,q,tcp):
        position,rotation=self.pose(q,tcp)
        pin.computeJointJacobians(self.pose_model,self.pose_data,self.pose_q)
        world=pin.getFrameJacobian(self.pose_model,self.pose_data,self.wrist_frame,
                                  pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:,self.pose_velocity_indices]
        root=self.pose_data.oMf[self.torso_frame];tip=self.pose_data.oMf[self.wrist_frame]
        offset=tip.rotation@tcp
        linear=root.rotation.T@(world[:3]-pin.skew(offset)@world[3:])
        angular=root.rotation.T@world[3:]
        return position,rotation,linear,angular

    def solve(self,source,tcp,point,rotation,flexible=False,limit_deg=None,posture_target=None,
              global_goal=False,retreat_freedom=0.,free_heading=False):
        seed=np.deg2rad([source[n] for n in self.names]);lo,hi=self.bounds
        if np.any(seed<lo-1e-9) or np.any(seed>hi+1e-9):
            raise ValueError('当前手臂已在厂商限位保护区附近，请先“复位并准备”再规划')
        seed=np.clip(seed,lo,hi)
        # Bound each local solve, rather than finding a remote redundant branch
        # then discarding it as a jump. Cartesian subdivision handles curvature.
        if not global_goal:
            step=np.deg2rad(8.);lo=np.maximum(lo,seed-step);hi=np.minimum(hi,seed+step)
        angle_limit=np.deg2rad(limit_deg if limit_deg is not None else self.cfg.get('orientation_relax_deg',30.) if flexible else 3.)
        # Aim inside the hard boundary, not exactly on it: numerical residuals
        # at 3.0001/5.0001 degrees otherwise discard an almost feasible route.
        preferred_limit=max(0.,angle_limit-np.deg2rad(.25))
        def qval(x):return {**source,**dict(zip(self.names,np.rad2deg(x)))}
        analytic=hasattr(self,'pose_model');cached={}
        def evaluate(x):
            if 'x' in cached and np.array_equal(x,cached['x']):return cached['residual']
            if analytic:p,R,Jp,Jw=self.pose_jacobian(qval(x),tcp)
            else:p,R=self.pose(qval(x),tcp)
            error=Rotation.from_matrix(rotation.T@R).as_rotvec()
            # Soft orientation preference, hard acceptance envelope. Position
            # accuracy is never relaxed to manufacture a successful grasp.
            posture=[] if posture_target is None else .004*(x-posture_target)
            residual=np.r_[p-point,(.01 if flexible else .10)*error,
                           max(0.,np.linalg.norm(error)-preferred_limit),.001*(x-seed),posture]
            if analytic:
                Jr=pin.Jlog3(rotation.T@R)@R.T@Jw
                norm=np.linalg.norm(error)
                barrier=error@Jr/norm if norm>preferred_limit and norm>1e-12 else np.zeros(len(seed))
                jac=np.vstack([Jp,(.01 if flexible else .10)*Jr,barrier,.001*np.eye(len(seed))])
                if posture_target is not None:jac=np.vstack([jac,.004*np.eye(len(seed))])
                cached['jac']=jac
            if retreat_freedom>0 or free_heading:
                # Placement frees heading only (5-degree upright envelope);
                # grasp/withdrawal retain their existing acceptance limits.
                # Keep position primary. Prefer upright carrying but let the
                # solver choose heading, rather than replaying 12 guessed yaws.
                up=np.asarray(self.cfg['up_torso']);target_up=rotation.T@up;actual_up=R.T@up
                tilt_error=actual_up-target_up;tilt_norm=np.linalg.norm(tilt_error)
                tilt_limit=2*np.sin(np.deg2rad(4.75 if free_heading else 2.75+retreat_freedom*12.)/2)
                heading_limit=np.pi if free_heading else np.deg2rad(2.75+retreat_freedom*87.)
                residual=np.r_[p-point,.01*tilt_error,max(0.,tilt_norm-tilt_limit),
                               .001*error,max(0.,np.linalg.norm(error)-heading_limit),.001*(x-seed)]
                if analytic:
                    Jtilt=pin.skew(actual_up)@R.T@Jw
                    tilt_bar=tilt_error@Jtilt/tilt_norm if tilt_norm>tilt_limit else np.zeros(len(seed))
                    heading_bar=error@Jr/norm if norm>heading_limit else np.zeros(len(seed))
                    cached['jac']=np.vstack([Jp,.01*Jtilt,tilt_bar,.001*Jr,heading_bar,.001*np.eye(len(seed))])
            cached.update(x=x.copy(),residual=residual)
            return residual
        def jacobian(x):evaluate(x);return cached['jac']
        result=least_squares(evaluate,seed,jac=jacobian if analytic else '2-point',
                            bounds=(lo,hi),max_nfev=70,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        q=qval(result.x);p,R=self.pose(q,tcp)
        error=np.linalg.norm(p-point);angle=Rotation.from_matrix(rotation.T@R).magnitude()
        if retreat_freedom>0 or free_heading:
            up=np.asarray(self.cfg['up_torso'])
            tilt=np.arccos(np.clip(np.dot(R.T@up,rotation.T@up),-1.,1.))
            if (error>.004 or tilt>np.deg2rad(5. if free_heading else 3.+retreat_freedom*12.) or
                    angle>(np.pi if free_heading else np.deg2rad(3.+retreat_freedom*87.))+1e-6):
                raise IKFailure(('放置' if free_heading else '收回')+f'位置误差{error*1000:.1f}mm，倾斜{np.rad2deg(tilt):.1f}°')
            return q
        if error>.004 or angle>angle_limit+1e-6:raise IKFailure(f'位置误差{error*1000:.1f}mm，方向偏差{np.rad2deg(angle):.1f}°')
        return q

    def check(self,q,tcp,carrying,product,*,feedback_policy=None):
        try:check_pose(self.joint_limit_policy if feedback_policy is None else feedback_policy,
                       q,feedback=feedback_policy is not None)
        except ValueError as exc:raise IKFailure(str(exc)) from exc
        try:self.guard.check(q)
        except ValueError as exc:
            if '碰撞' in str(exc) or '包络' in str(exc):raise CollisionFailure(str(exc)) from exc
            raise
        from .low_object_grasp import check_clearance
        check_clearance(self,q,tcp,product)
        if carrying:
            # Conservative held-bottle envelope against the body/other arm.
            # Use the collision-model frame (not torso-frame coordinates).
            import pinocchio as pin
            import hppfcl as fcl
            from autolife_handeye_calibration_306.core import BODY,NECK
            groups={'leg_waist':[q[n] for n in BODY],'neck':[q[n] for n in NECK],
                    'left_arm':[q[n] for n in ARMS['left']],'right_arm':[q[n] for n in ARMS['right']]}
            kin=self.guard.kin;raw=kin.q_from_feedback(groups,clip=False)
            pin.forwardKinematics(kin.model,kin.data,raw);pin.updateFramePlacements(kin.model,kin.data)
            pin.updateGeometryPlacements(kin.model,kin.data,kin.geom_model,kin.geom_data)
            wrist=kin.data.oMf[self.guard.frame];center=wrist.translation+wrist.rotation@tcp
            collision_height=product.get('collision_height_m',product['height_m'])
            radius=(float(np.hypot(collision_height*.5,product['diameter_m']*.5))+.005
                    if product.get('geometry','cylinder')=='cylinder' else
                    float(np.linalg.norm([collision_height,product['diameter_m'],product['depth_m']]))*.5+.005)
            if 'bbox_axes_torso' in product:radius=float(np.linalg.norm(bbox(product)[1]))*.5+.005
            if product.get('geometry')=='bag_edge':
                # User selects the upper rim; bag hangs below it. Shift the
                # carried envelope with gravity, not camera/torso +Z.
                torso_rotation=kin.data.oMf[kin.model.getFrameId(TORSO)].rotation
                center=center-(torso_rotation@np.asarray(self.cfg['up_torso']))*product['height_m']*.5
                radius+=.015 # allowance for a soft bag; not a swinging-body model
            bottle=fcl.Sphere(radius);transform=fcl.Transform3f(np.eye(3),center)
            if product.get('payload_frame_wrist') is not None:
                axes=wrist.rotation@np.asarray(product['payload_frame_wrist'])
                center=center+axes@product['payload_offset']
                size=np.asarray(product['payload_size'])
                radius=np.linalg.norm(size)/2
                bottle=fcl.Box(*size)
                transform=fcl.Transform3f(axes,center)
            if product.get('carried_shape')=='measured_cylinder' and 'cylinder_axis_wrist' in product:
                axis=wrist.rotation@unit(product['cylinder_axis_wrist'])
                radial=product['diameter_m']/2+.005
                half=collision_height/2+.005
                x,y,z=horizontal_basis(axis,np.pi/2 if abs(axis[0])>.9 else 0.)
                bottle=fcl.Cylinder(radial,2*half)
                transform=fcl.Transform3f(np.column_stack((x,y,z)),center)
                radius=float(np.hypot(radial,half))
            from .held_broadphase import nearby_geometries
            for i in nearby_geometries(self.guard,center,radius+.005):
                obj=kin.geom_model.geometryObjects[i];t=kin.geom_data.oMg[i]
                distance=fcl.distance(bottle,transform,obj.geometry,fcl.Transform3f(t.rotation,t.translation),fcl.DistanceRequest(),fcl.DistanceResult())
                if distance<.005:raise CollisionFailure('携带饮料可能碰到机器人：'+obj.name)

    @grasp_scope
    def plan(self,source,tcp,center,product):
        from .low_object_grasp import enabled,support
        from .grasp_candidate_hint import matching_hint
        if enabled(product,self.cfg):product=support(product,center,self.cfg['up_torso'])
        self._active_reach_candidate=matching_hint(self,source,tcp,center,product)
        self.guard.begin_fixed_neck(source)
        started=time.monotonic();failures=[];late_failures=set()
        self.candidate_failures=failures
        if self.cfg.get('fixed_carry_enabled',False) and self.has_common_carry_target():
            # A bad common endpoint cannot be repaired by searching grasp yaws.
            # The precise cylinder orientation is known at contact. Its endpoint
            # and every intervening state are checked with the attached shape.
            self.check(self.carry_target(source),tcp,product.get('carried_shape')!='measured_cylinder' and 'part_axis' not in product,product)
        def ordered_candidates():
            deferred=[]
            for candidate in self.candidates(None):
                yaw,flexible,profile=candidate
                if (yaw,flexible) in late_failures and not profile.startswith('joint_'):
                    deferred.append(candidate)
                else:yield candidate
            # A distinct pregrasp can enter a different IK branch later.
            yield from deferred

        rejected_headings=set()
        for yaw_offset,flexible,profile in ordered_candidates():
            entry_geometry={'joint_steep':'steep','joint_raised':'raised','joint_contact_entry':'contact',
                            'joint_level_high':'level_high','joint_level_entry':'level','joint_frontal_pads':'frontal_pads'}.get(profile,'normal')
            heading=(yaw_offset,flexible,entry_geometry)
            if heading in rejected_headings and profile!='joint_prechecked':
                continue
            self._candidate_stage=0
            try:
                plan=self._route(source,tcp,center,product,flexible,started,yaw_offset,profile)
                plan['candidate_failures']=failures
                return plan
            except (IKFailure,CollisionFailure) as exc:
                if isinstance(exc,ContactGeometryFailure):
                    rejected_headings.add(heading)
                failures.append({'yaw_offset_deg':yaw_offset,'flexible':flexible,
                                 'pregrasp_profile':profile,'stage_index':self._candidate_stage,'reason':str(exc),
                                 'pad_contact_only':isinstance(exc,PadContactFailure)})
                if self._candidate_stage>0 and not profile.startswith('joint_'):late_failures.add((yaw_offset,flexible))
        raise exhausted_paths('多方向路径均未通过：'+failure_summary(failures),failures)

    def _departure_gain(self,tcp,product,point,rotation,up):
        vertices=None
        if getattr(self,'check_pregrasp_height',False):
            from .low_object_grasp import gripper_vertices
            vertices=gripper_vertices(self)-tcp
        return departure_gain(product,point,rotation,up,vertices)

    def _carry_segment(self,source,tcp,product,grasp_rotation,started,clearance_waypoints=None):
        return self._checked_carry_segment(source,tcp,product,grasp_rotation,started,clearance_waypoints)

    def candidate_states(self,path):
        return path.checks()

    def level_carry_point(self, previous, tcp, point, rotation, start, goal, fraction):
        return self.solve(previous,tcp,point,rotation,global_goal=True)

    def _checked_carry_segment(self,source,tcp,product,grasp_rotation,started,clearance_waypoints=None):
        """Check one continuous return to the carry location with the jaws closed."""
        goal=self.carry_target(source)
        # Clearance is a bend in ONE checked curve, not a stop or a separate
        # retreat. Recheck the new PCHIP: appending the goal changes curvature.
        waypoints=[source,goal] if clearance_waypoints is None else [*clearance_waypoints,goal]
        up=np.asarray(self.cfg['up_torso'],float)
        level_payload=product.get('payload_frame_wrist') is not None and 'part_axis' in product
        level_exit=bool(clearance_waypoints and product.get('source_container') and
                        'part_axis' not in product and getattr(self,'_container_pitch',0.)>=65.)
        if level_exit or (level_payload and not product.get('source_container')):
            # Reverse the entry before returning to the ready TCP with the same load attitude.
            waypoints=list(clearance_waypoints) if level_exit else [source]
            origin=waypoints[-1]
            start=self.pose(origin,tcp)[0]
            end=self.pose(goal,tcp)[0]
            end=end+level_carry_rise(product,up,up@(end-start))*up
            for t in np.linspace(0.,1.,max(3,int(np.ceil(np.linalg.norm(end-start)/.025))+1))[1:]:
                point=(1-t)*start+t*end+.036*np.sin(np.pi*t)*up
                q=self.level_carry_point(waypoints[-1],tcp,point,grasp_rotation,origin,goal,t)
                self.check(q,tcp,True,product)
                waypoints.append(q)
            goal=waypoints[-1]
        path=configure_grasp_path(JointPath(self.names,waypoints),self.cfg)
        start_position,_=self.pose(source,tcp);end_position,_=self.pose(goal,tcp)
        floor=min(float(start_position@up),float(end_position@up))-.005
        gain=(self._departure_gain(tcp,product,start_position,grasp_rotation,up)
              if len(waypoints)>2 else None)
        max_tilt=0.;checked=0
        for values in self.candidate_states(path):
            if time.monotonic()-started>45:raise ValueError('固定持物路径检查超时，请重新规划')
            q={**source,**values};self.check(q,tcp,True,product);checked+=1
            position,rotation=self.pose(q,tcp)
            if float(position@up)<floor:raise IKFailure('持物路径向下绕行，拒绝低位收回')
            if gain is not None:
                delta=position-start_position
                horizontal=delta-up*float(delta@up)
                # Without a sensed support surface, do not descend through
                # the original object footprint while taking it off the table.
                if np.linalg.norm(horizontal)<.10 and float(delta@up)<-.002:
                    raise IKFailure('起瓶区域内路径下降，拒绝压向支撑面')
                planar = np.linalg.norm(horizontal)
                if planar < .10 and gain(position,rotation) < departure_clearance(planar) - .002:
                    raise IKFailure('起瓶区域内物品底部抬离不足')
            tilt=float(np.rad2deg(np.arccos(np.clip(np.dot(rotation.T@up,grasp_rotation.T@up),-1.,1.))))
            if tilt>min(float(self.cfg.get('carry_max_tilt_deg',45.)),4. if level_payload or level_exit else 180.):
                raise IKFailure('持物路径倾斜过大，请调整抓取方向')
            max_tilt=max(max_tilt,tilt)
        return {'name':'直接收回复位姿态' if len(waypoints)==2 else '连续起瓶并收回复位姿态',
                'phase':'carry','waypoints':waypoints,
                'return_strategy':('level_container_exit' if level_exit else 'level_payload' if level_payload
                                   else 'direct' if len(waypoints)==2 else 'continuous_clearance'),
                'tcp_goal':end_position.tolist(),'max_speed_deg_s':path.max_speed,
                'max_tilt_deg':round(max_tilt,2)},checked

    def route_geometry(self,source,tcp,center,product,flexible,yaw_offset=0.):
        """预判与正式路径共用目标、物理指尖、倾角和桌面几何，不访问硬件。"""
        cfg=self.cfg;self.guard.cache.clear()
        yaw=np.deg2rad(cfg['approach_yaw_deg']+yaw_offset)
        width=product['depth_m'] if product.get('geometry')=='bag_edge' else product['diameter_m']
        has_outline='bbox_axes_torso' in product
        route_cfg=cfg
        from .low_object_grasp import orientation,enabled
        physical_tcp=np.asarray(tcp)-np.asarray(product.get('object_center_offset_wrist',[0.,0.,0.]))
        low_contact=enabled(product,cfg);contact_fraction=None
        part_entry='part_axis' in product
        if part_entry:
            from .gripper_contact_geometry import overhead_attitude,part_width
            tool=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
            # The edge has two equivalent tangent directions. Explore modest true
            # rotations about each instead of repeatedly snapping a requested yaw to the same edge.
            base_yaw=np.deg2rad(cfg['approach_yaw_deg'])
            reverse=abs(yaw_offset)>90
            offset=(yaw_offset+90)%180-90
            attitude_tool=overhead_attitude(product['part_axis'],cfg['up_torso'],
                base_yaw+(np.pi if reverse else 0.),np.deg2rad(np.clip(offset,-25.,25.)))
            width=part_width(product,attitude_tool[:,1],cfg['up_torso'])
            pitch=float(np.rad2deg(np.arcsin(-attitude_tool[:,0]@unit(cfg['up_torso']))))
            attitude=(attitude_tool@tool.T,attitude_tool[:,0],pitch,None,0.)
            low_contact=False
        elif low_contact and not (product.get('source_container') and getattr(self,'_from_above',False)):
            from .low_object_grasp import contact_orientation
            product={**product,'object_center_offset_wrist':product.get('object_center_offset_wrist',[0.,0.,0.])}
            physical_tcp,attitude,contact_fraction=contact_orientation(self,source,physical_tcp,
                product['object_center_offset_wrist'],center,product,yaw)
            tcp=physical_tcp+np.asarray(product['object_center_offset_wrist'])
        elif product.get('source_container'):
            low_contact=False
            forward,side,up=horizontal_basis(cfg['up_torso'],yaw)
            pitch=getattr(self,'_container_pitch',34.)
            radians=np.deg2rad(pitch)
            tips=forward*np.cos(radians)-up*np.sin(radians)
            wrist=np.column_stack((tips,side,np.cross(tips,side)))
            tool=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
            attitude=(wrist@tool.T,tips,pitch,None,0.)
        else:attitude=orientation(self,source,tcp,center,product,yaw,adjust_height=True)
        desired,approach,pitch,low_clearance,height_shift=attitude
        if height_shift:
            offset=np.asarray(product.get('object_center_offset_wrist',[0.,0.,0.]))-desired.T@np.asarray(cfg['up_torso'])*height_shift
            product={**product,'object_center_offset_wrist':offset.tolist()}
            tcp=physical_tcp+offset
        if pitch:
            flexible=False  # 低物体不允许柔性朝向退回水平伸入。
        # Back out along the calibrated gripper axis by the configured distance.
        tool=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        direction=unit((desired@tool)[:,0])
        route_cfg={**cfg,'grasp_tool_axis':direction}
        if part_entry:
            from .gripper_contact_geometry import overhead_standoff,upright_grip
            up=unit(cfg['up_torso'])
            path=direction if upright_grip(product['part_axis'],up) else -up
            route_cfg.update(grasp_tool_axis=path,pregrasp_m=overhead_standoff(cfg))
        st=stages(center,yaw,route_cfg)
        source_container=product.get('source_container')
        if source_container:
            from .interaction.source_container import clear_height
            up=unit(cfg['up_torso'])
            pre=np.asarray(center)+up*(max(clear_height(source_container,float(center@up)),float(center@up)+.065)-float(center@up))
            st[0]=('篮口上方',pre)
            st[2]=('竖直提离篮口',pre)
            st[3]=('离篮收回',pre-min(.12,cfg['withdraw_m'])*horizontal_basis(up,yaw)[0])
            flexible=False
        continuous=cfg.get('fixed_carry_enabled',False) and cfg.get('carry_return_mode')=='continuous_reset'
        if continuous:st=st[:3]  # No mandatory 20 cm withdrawal detour.
        return (cfg,yaw,width,has_outline,route_cfg,physical_tcp,low_contact,product,tcp,desired,approach,pitch,low_clearance,height_shift,flexible,st,continuous,contact_fraction)

    def _route(self,source,tcp,center,product,flexible,started,yaw_offset=0.,profile='direct'):
        import copy
        from .grasp_candidate_hint import joint_transit
        hint=getattr(self,'_active_reach_candidate',None) if profile=='joint_prechecked' else None
        if hint is not None and abs(hint['yaw_offset_deg']-yaw_offset)>1e-7:hint=None
        try:
            geometry=copy.deepcopy(hint['geometry']) if hint is not None else self.route_geometry(source,tcp,center,product,flexible,yaw_offset)
        except IKFailure as exc:
            if isinstance(exc,PadContactFailure):raise
            # A different transit profile cannot change this contact geometry.
            raise ContactGeometryFailure(str(exc)) from exc
        (cfg,yaw,width,has_outline,route_cfg,physical_tcp,low_contact,product,tcp,desired,approach,pitch,low_clearance,height_shift,flexible,st,continuous,contact_fraction) = geometry
        toolR=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        previous=dict(source);p0,R0=self.pose(source,tcp)
        forward,side,up=horizontal_basis(cfg['up_torso'],yaw)
        # Bias redundancy only, never teleport to a different IK seed. Local
        # 8-degree steps and every collision/interpolation check still apply.
        posture=None
        if profile.startswith('elbow_'):
            posture=np.deg2rad([source[n] for n in self.names])
            posture[getattr(self,'arm_bias_index',1)]+=np.deg2rad(20. if profile=='elbow_positive' else -20.)
            posture=np.clip(posture,*self.bounds)
        if not profile.startswith('joint_') and np.linalg.norm(st[0][1]-p0)>.65:
            raise IKFailure('直线接近距离过长，改查其他进场路径')
        route=[];pending_checks=[];checked=0;nominal=desired.copy();max_deviation=0.
        max_grasp_deviation=0.;max_withdraw_tilt=0.
        approach_guard=None
        contact_entry=None
        for index,(label,endpoint) in enumerate(st):
            self._candidate_stage=index
            if index==2 and 'part_axis' in product:
                contact_rotation=self.pose(previous,tcp)[1]
                if abs((contact_rotation@toolR)[:,1]@product['part_axis'])>.6:
                    raise IKFailure('夹爪闭合方向未跨过所选部位')
                product={**product,'payload_frame_wrist':contact_rotation.T.tolist()}
            if index==2 and product.get('carried_shape')=='measured_cylinder':
                contact_rotation=self.pose(previous,tcp)[1]
                product={**product,'cylinder_axis_wrist':(contact_rotation.T@up).tolist()}
            if continuous and index==2:
                # Closure is followed by one joint-space return to the carry pose.
                break
            if time.monotonic()-started>45:raise ValueError('规划超时，请调整物体位置后重试')
            if index==0 and profile.startswith('joint_'):
                # A straight TCP line from folded reset may hit the torso even
                # when the pregrasp itself is reachable. Solve that endpoint,
                # then validate a continuous joint-space transit from measured
                # source; this is not a direct jump to a remote IK seed.
                if profile=='joint_traced_entry':
                    contact_entry=self.contact_entry_states(source,tcp,center,endpoint,desired,product)
                    goal=contact_entry[0]
                elif hint is not None:
                    goal=dict(hint['key_poses'][0])
                else:
                    seed={**source,**(getattr(self,'_dock_pregrasp_seed',None) or {})}
                    if profile=='joint_from_grasp':
                        seed=self.pregrasp_from_contact(source,tcp,center,endpoint,desired,product)
                    elif profile in ('joint_elbow_positive','joint_elbow_negative'):
                        values=np.deg2rad([source[n] for n in self.names])
                        values[getattr(self,'arm_bias_index',1)]+=np.deg2rad(20. if profile=='joint_elbow_positive' else -20.)
                        seed.update(zip(self.names,np.rad2deg(np.clip(values,*self.bounds))))
                    goal=self.solve(seed,tcp,endpoint,desired,flexible,global_goal=True)
                if getattr(self,'check_pregrasp_height',False):
                    from .pregrasp_clearance import PregraspClearance
                    approach_guard=PregraspClearance(self,tcp,product,source,goal,center)
                    waypoints=approach_guard.transit(source,goal,self.names)
                else:
                    waypoints=list(joint_transit(source,goal,self.names))
                if getattr(self,'validate_native_join',False):
                    # The native planner shapes this transit after solving the entry.
                    # Validate its final timed interpolation once it exists.
                    pending_checks.append(None)
                    speed=cfg['max_joint_speed_deg_s']
                else:
                    for q in waypoints:self.check(q,tcp,False,product)
                    checked+=len(waypoints)
                    path=configure_grasp_path(JointPath(self.names,waypoints),cfg)
                    reference=np.array([self.pose(q,tcp)[0] for q in waypoints])
                    pending_checks.append((path,reference,desired.copy()))
                    speed=path.max_speed
                route.append({'name':label,'phase':'pregrasp','waypoints':waypoints,
                              'tcp_goal':endpoint.tolist(),'max_speed_deg_s':speed})
                previous=waypoints[-1]
                continue
            current,R=self.pose(previous,tcp);distance=np.linalg.norm(endpoint-current)
            offset=np.zeros(3)
            if index==0 and profile.startswith('outward_'):
                outward=np.cross(up,forward)*(1. if cfg['arm']=='left' else -1.)
                offset=outward*(.04 if profile=='outward_4' else .08)+up*.02
            angle=Rotation.from_matrix(R.T@desired).magnitude()
            count=max(2,int(np.ceil((distance+np.pi*np.linalg.norm(offset))/.008))+1,
                      int(np.ceil(angle/np.deg2rad(2)))+1)
            reference=np.array([reference_position(current,endpoint,t,offset) for t in np.linspace(0,1,count)])
            rotations=Slerp([0.,1.],Rotation.from_matrix([R,desired]))
            reference_rotation=lambda t,slerp=rotations:slerp(t).as_matrix()
            waypoints=[dict(previous)]
            # If a small Cartesian interval is ill-conditioned, subdivide it.
            # No unchecked shortcut, approximate goal or joint jump is accepted.
            def advance(qprev,start_t,end_t,depth=0):
                if time.monotonic()-started>45:raise ValueError('规划超时，请缩短接近距离或调整起始姿态')
                freedom=withdrawal_freedom(end_t*distance) if index==3 else 0.
                try:q=self.solve(qprev,tcp,reference_position(current,endpoint,end_t,offset),
                                 reference_rotation(end_t),flexible,
                                 5. if flexible and index>=2 else None,posture if index==0 else None,
                                 retreat_freedom=freedom)
                except IKFailure:
                    if depth>=3:raise
                    mid=(start_t+end_t)/2
                    middle=advance(qprev,start_t,mid,depth+1)
                    return middle+advance(middle[-1],mid,end_t,depth+1)
                return [q]
            if index==1 and contact_entry is not None:
                waypoints=contact_entry
                checked+=len(waypoints)
                previous=waypoints[-1]
            else:
                previous_t=0.
                for t in np.linspace(0,1,count)[1:]:
                    chunk=advance(previous,previous_t,t);previous_t=t
                    for q in chunk:
                        self.check(q,tcp,index>=2,product);checked+=1
                        waypoints.append(q)
                    previous=chunk[-1]
            if index==0 and getattr(self,'check_pregrasp_height',False):
                from .pregrasp_clearance import PregraspClearance
                approach_guard=PregraspClearance(self,tcp,product,source,waypoints[-1],center)
            path=configure_grasp_path(JointPath(self.names,waypoints),cfg)
            pending_checks.append((path,reference,desired.copy()))
            route.append({'name':label,'phase':['pregrasp','grasp','lift','withdraw'][index],
                          'waypoints':waypoints,'tcp_goal':endpoint.tolist(),
                          'max_speed_deg_s':min(path.max_speed,cfg['max_joint_speed_deg_s'])})
            # After grasp, anchor orientation there (at most 5deg compliance in
            # flexible mode), never straighten the bottle toward nominal again.
            if index==1:
                desired=self.pose(previous,tcp)[1]
                if getattr(getattr(self,'context',None),'finish_budget',None):
                    self.context.finish_validated_approach()
        # Do dense interpolation checks only after the Cartesian IK stages succeed.
        # Nothing is executable until EVERY check below has passed. Failed
        # carry endpoints no longer waste dense checks of the preceding stages.
        for index,pending in enumerate(pending_checks):
            if pending is None:continue
            path,reference,desired=pending
            self._candidate_stage=index
            for v in self.candidate_states(path):
                if time.monotonic()-started>45:raise ValueError('规划超时，请调整物体位置后重试')
                q={**source,**v};self.check(q,tcp,index>=2,product);checked+=1
                if index==0 and approach_guard is not None:approach_guard.check(q)
                p,Rcheck=self.pose(q,tcp)
                if distance_to_polyline(p,reference)>.010:raise IKFailure('平滑轨迹偏离预设路径')
                deviation=Rotation.from_matrix(desired.T@Rcheck).magnitude()
                permitted=np.deg2rad(cfg.get('orientation_relax_deg',30.) if flexible and index==1 else 5. if flexible and index>=2 else 4.)
                if index==3:
                    line=reference[-1]-reference[0];length=np.linalg.norm(line)
                    progress=float(np.clip(np.dot(p-reference[0],line)/max(length,1e-9),0.,length))
                    freedom=withdrawal_freedom(progress)
                    permitted=np.deg2rad(4.+87.*freedom)
                    tilt=float(np.arccos(np.clip(np.dot(Rcheck.T@up,desired.T@up),-1.,1.)))
                    if tilt>np.deg2rad(3.2+freedom*12.):raise IKFailure('平滑收回倾斜超出允许范围')
                    max_withdraw_tilt=max(max_withdraw_tilt,float(np.rad2deg(tilt)))
                if index>0 and deviation>permitted:raise IKFailure('平滑轨迹方向超出允许范围')
                if index>0:max_deviation=max(max_deviation,float(np.rad2deg(Rotation.from_matrix(nominal.T@Rcheck).magnitude())))
                if index==1:max_grasp_deviation=max(max_grasp_deviation,float(np.rad2deg(deviation)))
        carry_metadata={}
        if cfg.get('fixed_carry_enabled',False):
            self._candidate_stage=4
            grasp_rotation=self.pose(route[1]['waypoints'][-1],tcp)[1]
            if continuous:
                contact=route[1]['waypoints'][-1]
                if getattr(self,'context',None):
                    self.context.set_stage('持物直收',arm=cfg['arm'])
                clearance=(list(reversed(route[1]['waypoints'])) if product.get('source_container') else None)
                segment,count=self._checked_carry_segment(contact,tcp,product,grasp_rotation,started,clearance)
                if clearance and segment['return_strategy']!='level_container_exit':
                    segment['return_strategy']='vertical_container_exit'
            else:
                segment,count=self._carry_segment(previous,tcp,product,grasp_rotation,started)
            route.append(segment);checked+=count
            target=segment['waypoints'][-1]
            carry_metadata={'carry_protocol_version':2 if continuous else 1,
                            'carry_pose_deg':[target[n] for n in self.names]}
        grasp_q=next(s for s in route if s.get('phase')=='grasp')['waypoints'][-1]
        if has_outline:
            width=projected_width(product,(self.pose(grasp_q,tcp)[1]@toolR)[:,1])
        return {'source_q':source,'segments':route,'tcp':np.asarray(tcp).tolist(),'center':np.asarray(center).tolist(),
                'grasp_width_m':float(width),
                'minimum_opening_m':float(width),
                'product':{k:v for k,v in product.items() if k not in ('features','examples','part_surface','part_band')},
                'checked_states':checked,'seconds':round(time.monotonic()-started,2),
                'self_collision_checked':True,'table_height_checked':False,
                'support_required':False,'up_torso':up.tolist(),'geometry_version':2,
                'joint_limit_policy':self.joint_limit_policy,
                'orientation_mode':'pitched' if pitch else 'flexible' if flexible else 'horizontal',
                'approach_pitch_deg':pitch,'low_object_target_clearance_m':low_clearance,
                'low_object_grasp_raise_m':height_shift,
                **({'low_object_gripper_model':'full_urdf_parallel_jaw_sweep',
                    'low_object_finger_contact_fraction':contact_fraction} if low_contact else {}),
                **({'physical_tcp':physical_tcp.tolist(),'grasp_contact_mode':'low_pitched'} if height_shift or low_contact else {}),
                'low_object_support':product.get('low_object_support'),
                'approach_yaw_deg':float(cfg['approach_yaw_deg']+yaw_offset),
                'pregrasp_profile':profile,
                'withdraw_orientation_mode':'fixed_carry' if carry_metadata else 'adaptive',
                **carry_metadata,
                'max_withdraw_tilt_deg':round(max_withdraw_tilt,2),
                'max_grasp_orientation_deviation_deg':round(max_grasp_deviation,2),
                'max_orientation_deviation_deg':round(max_deviation,2),
                'external_objects_checked':False,'execution_scope':'isolated_tabletop_only',
                'urdf_sha256':self.fk.sha}


class IKFailure(ValueError):
    """Kinematic failure of one candidate; all alternative paths are checked."""


class ContactGeometryFailure(IKFailure):
    """The shared contact failed before solving any profile-specific transit."""


class PadContactFailure(ContactGeometryFailure):
    """No physical pad contact was found in the observed target."""


def exhausted_paths(message,failures):
    if failures and all(f.get('pad_contact_only') for f in failures):
        return CandidateUnavailable('已检查当前物体的指腹接触位置，跳过此物体')
    return StationaryPathsExhausted(message)


class CollisionFailure(ValueError):
    """A rejected path, never an instruction to disable collision checking."""

def failure_summary(failures):
    """Report deepest completed stage, not the last unrelated search failure."""
    if not failures:return '未找到有可靠几何依据的接近路径'
    best=max(failures,key=lambda f:f.get('stage_index',0))
    phase={0:'接近物体',1:'伸入夹取',2:'抬起',3:'退离',4:'持物收回'}.get(best.get('stage_index',0),'规划')
    collisions=sum('碰撞' in f.get('reason','') for f in failures)
    return f"{phase}阶段：{best['reason']}（已检查{len(failures)}条候选，{collisions}条因碰撞拒绝）"
