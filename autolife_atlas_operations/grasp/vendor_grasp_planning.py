"""原厂 KDL 逆解：固定膝踝，腰部和所选手臂共同求解；本文件没有运动输出。

保留现有物品几何与整条路径预检。抓点绑定规划瞬间的躯干坐标，
再转换到固定底座系，不能在弯腰后把目标重新绑定到移动的躯干。
"""
import json
import xml.etree.ElementTree as ET

import numpy as np
from .low_object_grasp import grasp_scope
import pinocchio as pin
from scipy.spatial.transform import Rotation
from autolife_handeye_calibration_306.core import ARMS, BODY, NECK, TORSO, Kinematics
from autolife_handeye_calibration_306.verification_core import wrist_frame
from .core import departure_clearance,straight_entry_direction
from .planning import Planner, IKFailure, CollisionFailure
from .vendor_ik_process import NoIKSolution
from .planning_control import VENDOR_IK_POSITION_TOLERANCE_M
from .carry import carry_goal,departure_gain
from .grasp_collision import CollisionGuard
from .resources import add_vendor_import_paths,vendor_control_path


BASE = 'Link_Zero_Point'


class WaistAwareCollisionGuard(CollisionGuard):
    """腰部共同转动不改变颈胸相对位置；只沿用已登记的同一静态重叠。"""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.relative_fk = Kinematics(cfg['urdf_path'])

    def begin_fixed_neck(self, source, goal=None):
        super().begin_fixed_neck(source, goal)
        self.reference_relative = self.relative_fk.fk(TORSO, 'Link_Neck_Pitch_to_Neck_Yaw', source)
        self._neck_key=tuple(source[n] for n in NECK);self._neck_relative=self.reference_relative

    def blocking_pairs(self, pairs, values):
        source = getattr(self, 'fixed_neck_source', None)
        if source is None:
            return pairs
        if any(abs(values[n]-source[n]) > .05 for n in NECK):
            contact = getattr(self, 'head_contact', None)
            if (contact is not None and getattr(self,'measured_fixed_neck',False)
                    and any(p in self.boot_head_notes for p in pairs)
                    and contact.matches(values)):
                return [p for p in pairs if p not in self.boot_head_notes]
            return pairs
        if getattr(self, 'measured_fixed_neck', False):
            # A head-stationary native arm command cannot drive the neck.
            # The bound above is against the original plan, never the last
            # sample. Only pairs already present and accepted there qualify.
            return [pair for pair in pairs if pair not in self.static_neck_pairs]
        # 躯干到颈部链仅依赖颈部关节；颈部数值不变时复用完全相同的FK。
        key=tuple(values[n] for n in NECK)
        if key!=self._neck_key:
            self._neck_relative=self.relative_fk.fk(TORSO, 'Link_Neck_Pitch_to_Neck_Yaw', values);self._neck_key=key
        relative=self._neck_relative
        if not np.allclose(relative, self.reference_relative, atol=1e-8):
            return pairs
        return self.stationary_overlaps(pairs,values)


def vendor_imports(cfg):
    """使用本机已安装的原厂库；不拷贝二进制、不创建原厂硬件控制实例。"""
    add_vendor_import_paths(cfg)


class VendorGraspPlanner(Planner):
    check_pregrasp_height=True
    validate_native_join=True
    guard_factory=WaistAwareCollisionGuard
    def __init__(self, cfg, context=None):
        from .planning_control import PlanningControl
        self.context=context or PlanningControl()
        self.context.set_stage("加载原厂IK",arm=cfg["arm"])
        super().__init__(cfg)
        # 父类直接创建本类碰撞检查器，避免同一请求重复加载两套网格。
        self.arm_names = list(self.names)
        self.names = BODY[2:] + self.arm_names
        self.arm_bias_index = self.names.index(self.arm_names[1])
        self.anchor = None
        self.solver = None
        self.full_pose_indices=[(str(name),self.pose_model.joints[i].idx_q)
                                for i,name in enumerate(self.pose_model.names)
                                if i and self.pose_model.joints[i].nq==1]

    def close(self):
        if self.solver is not None:self.solver.close();self.solver=None

    def candidates(self, yaws=None):
        if getattr(self,'_source_container_grasp',False):
            direction=1 if self.cfg['arm']=='right' else -1
            angles=(0.,20.*direction,-20.*direction,45.*direction,-45.*direction)
            if yaws is not None:
                angles=tuple(yaws)
            profiles=('container_vertical','container_vertical_shallow')
            hint=getattr(self,'_grip_hint',None)
            if hint and hint['weight'] and angles:
                from .interaction.grip_guide import nearest
                first=nearest(angles,hint,self.cfg.get('approach_yaw_deg',0.))
                angles=tuple(dict.fromkeys((first,*angles)))
            entries=[]
            if not getattr(self,'_named_contact',False) and yaws is None and self.cfg.get('carry_return_mode')=='continuous_reset':
                from .interaction.grip_guide import top_entries
                base=self.cfg.get('approach_yaw_deg',0.)
                entries=[(f'container_top_{pitch}',yaw-base) for pitch,yaw in top_entries(direction,hint)
                         if pitch>=65]
                if self.cfg.get('carry_max_tilt_deg',45.)>=42.:
                    entries.append(('container_top_42',20.*direction-base))
            entries.extend((profile,yaw) for profile in profiles for yaw in angles)
            self.total_candidates=len(entries)
            for index,(profile,yaw) in enumerate(entries,1):
                self.current_candidate=index
                yield yaw,False,profile
            return
        from .object_extent import coarse_yaws
        if getattr(self,'_named_contact',False) and yaws is None:
            inward=20. if self.cfg['arm']=='right' else -20.
            headings=(0.,inward,-inward,180.,180.+inward,180.-inward)
            profiles=('joint_level_entry','joint_direct','joint_elbow_positive','joint_elbow_negative')
            self.total_candidates=len(headings)*len(profiles)
            self.current_candidate=0
            for profile in profiles:
                for yaw in headings:
                    self.current_candidate+=1
                    self.context.set_stage('候选路径',arm=self.cfg['arm'],
                        candidate=self.current_candidate,total_candidates=self.total_candidates)
                    yield yaw,False,profile
            return
        if yaws is None:
            yaws=[0.,-10.,10.,-20.,20.,-35.,35.,-50.,50.,-60.,60.]
            if getattr(self,'_inward_entry_yaw',None) is not None:
                yaws.append(self._inward_entry_yaw)
        yaws=list(dict.fromkeys(yaws))
        hint=getattr(self,'_active_reach_candidate',None)
        preferred=getattr(self,'preferred_grasp_yaw',None)
        hinted_yaw=hint['yaw_offset_deg'] if hint else None
        broad=coarse_yaws(yaws,(hinted_yaw,getattr(self,'front_entry_yaw',None),preferred))
        priority=[]
        if broad and hinted_yaw is not None and abs(broad[0]-hinted_yaw)<1e-7:
            priority.append((broad[0],'joint_prechecked'))
        side_sign=1 if self.cfg['arm']=='right' else -1
        low=getattr(self,'_allow_steep_entry',False)
        raised=getattr(self,'_raised_entry',False)
        contact_routes=[(min(yaws,key=lambda v:abs(v-side_sign*angle)),'joint_contact_entry')
                        for angle in (65.,15.)] if broad and (low or raised) else []
        if broad and getattr(self,'_prefer_level',False):
            # A level hand can descend along its own vertical approach plane.
            # Probe a frontal entry first. Keep oblique approaches as alternatives.
            preferred_angles=(0.,) if low else (0.,side_sign*35.,-side_sign*35.)
            for angle in preferred_angles:
                heading=min(yaws,key=lambda v:abs(v-angle))
                priority.append((heading,'joint_level_entry'))
                if raised:priority.append((heading,'joint_level_high'))
        if low:
            if broad and getattr(self,'_prefer_level',False):
                frontal=getattr(self,'front_entry_yaw',None) or 0.
                priority.insert(0,(min(yaws,key=lambda v:abs(v-frontal)),'joint_frontal_pads'))
            priority.extend(contact_routes)
        if broad and getattr(self,'_raised_entry',False):
            # Approach a standing tabletop object over the near rim, with the
            # wrist facing slightly inward from the active arm.
            inward=15. if self.cfg['arm']=='right' else -15.
            tucked='joint_elbow_negative' if self.cfg['arm']=='right' else 'joint_elbow_positive'
            priority.append((min(yaws,key=lambda v:abs(v-inward)),tucked))
            priority.extend(contact_routes)
            for desired in (inward,-inward,0.):
                yaw=min(yaws,key=lambda v:abs(v-desired))
                priority.append((yaw,'joint_raised'))
        if broad and getattr(self,'_allow_steep_entry',False):
            # Give the working arm an approach from its own side before
            # exhausting several near-frontal headings around the torso.
            side_yaw=min(yaws) if self.cfg['arm']=='left' else max(yaws)
            priority.extend([(broad[0],'joint_direct'),(side_yaw,'joint_steep')])
        if low and broad and hinted_yaw is None:
            # 矮物体先保留正面夹取，再从所选手同侧接近，避免在躯干前反复试相似方向。
            middle=min(yaws,key=lambda yaw:abs(yaw-side_sign*35.))
            outer=max(yaws) if side_sign>0 else min(yaws)
            if getattr(self,'_prefer_level',False):
                priority.insert(0,(min(yaws,key=abs),'joint_level_entry'))
            priority[1:1]=[(middle,'joint_steep'),(outer,'joint_direct'),(outer,'joint_steep')]
        if low and broad and getattr(self,'_inward_entry_yaw',None) is not None and hinted_yaw is None:
            inward=min(yaws,key=lambda yaw:abs(yaw-self._inward_entry_yaw))
            priority.insert(0,(inward,'joint_steep'))
        for yaw in broad:
            priority.append((yaw,'joint_direct'))
            if getattr(self,'_allow_steep_entry',False):
                priority.append((yaw,'joint_steep'))
        profiles=('joint_direct','joint_from_grasp','joint_elbow_positive','joint_elbow_negative','direct','outward_8')
        fine_yaws=[yaw for yaw,_ in priority[:1]]+yaws
        order=dict.fromkeys(priority+[(yaw,profile) for yaw in fine_yaws for profile in profiles])
        arrival=getattr(self,'arrival_hint',None) or {}
        # Retry the successful approach using the new observation and full path checks.
        choices=[pair for pair in order if pair[1]==arrival.get('pregrasp_profile')]
        if choices and isinstance(arrival.get('yaw_offset_deg'),(int,float)):
            first=min(choices,key=lambda p:abs(p[0]-arrival['yaw_offset_deg']))
            order=dict.fromkeys([first,*order])
        guide=getattr(self,'_grip_hint',None)
        if guide and not arrival and hinted_yaw is None and order and len(yaws):
            from .interaction.grip_guide import nearest
            target=nearest(yaws,guide,self.cfg.get('approach_yaw_deg',0.))
            profile='joint_steep' if guide['top'] and low else 'joint_direct' if guide['top'] else 'joint_level_entry'
            if (target,profile) in order:
                order=dict.fromkeys([(target,profile),*order])
        self.total_candidates=len(order)
        self.current_candidate=0
        for index,(yaw,profile) in enumerate(order,1):
            self.current_candidate=index
            self.context.set_stage('候选路径',arm=self.cfg['arm'],
                candidate=self.current_candidate,total_candidates=self.total_candidates)
            yield yaw,False,profile

    def grasp_attitude_feasible(self,source,tcp,center,rotation,product):
        """先排除抓点不可达或收回终点不兼容的朝向；同一请求不重复逆解。"""
        self.context.checkpoint()
        key=(tuple(np.round(tcp,9)),tuple(np.round(center,9)),tuple(np.round(rotation.ravel(),9)))
        cached=self._attitude_cache.get(key)
        if cached is not None:return cached
        if hasattr(self,'_wrist_envelope') and not self.wrist_reachable(center,rotation,tcp):
            self._attitude_cache[key]=False;return False
        if self.cfg.get('fixed_carry_enabled',False) and self.has_common_carry_target():
            _,end_R=self.pose(self.carry_target(source),tcp)
            up=np.asarray(self.cfg['up_torso'])
            tilt=np.rad2deg(np.arccos(np.clip((end_R.T@up)@(rotation.T@up),-1.,1.)))
            if tilt>float(self.cfg.get('carry_max_tilt_deg',45.)):
                self._attitude_cache[key]=False;return False
        from .planning import CollisionFailure
        try:
            q=self.solve(source,tcp,center,rotation,global_goal=True)
            self.check(q,tcp,False,product)
        except (IKFailure,CollisionFailure):self._attitude_cache[key]=False;return False
        self._attitude_cache[key]=True;return True

    def contact_entry_states(self,source,tcp,center,endpoint,rotation,product,*,validated_contact=True):
        """Trace one continuous arm branch outward, then return its approach knots."""
        if product.get('source_container') and getattr(self,'_from_above',False):
            # Solve from above, as in transfer. Solving from contact first can
            # select a folded wrist branch before the arm has reached the lip.
            if not self.wrist_reachable(endpoint,rotation,tcp):
                raise IKFailure('垂直预抓点超出当前腰臂范围')
            count=max(3,1+int(np.ceil(np.linalg.norm(endpoint-center)/.012)))
            knots=[]
            for point in np.linspace(endpoint,center,count):
                q=self.solve(knots[-1] if knots else source,tcp,point,rotation)
                self.check(q,tcp,False,product)
                knots.append(q)
            return knots
        if validated_contact:
            previous=self.solve({**source,**(getattr(self,'_dock_contact_seed',None) or {})},tcp,center,rotation,global_goal=True)
            # A redundant waist turn that is still settling at the pregrasp can
            # move the pads sideways. Prefer the current waist for the contact
            # when the arm alone reaches it; retain the full-body solution otherwise.
            from .bounded_grasp_ik import entry_seed
            seed_q={**previous,**{n:source[n] for n in self.names[:2]}}
            seed=np.deg2rad([seed_q[n] for n in self.names])
            arm_seed=entry_seed(self,seed_q,tcp,center,rotation,seed,*self.bounds,iterations=18)
            if arm_seed is not None:
                seed_q.update(zip(self.names,np.rad2deg(arm_seed)))
                try:
                    arm_goal=self.solve(seed_q,tcp,center,rotation)
                    self.check(arm_goal,tcp,False,product)
                    previous=arm_goal
                except (IKFailure,CollisionFailure):
                    pass
            self.check(previous,tcp,False,product)
        else:
            previous=self.solve(source,tcp,center,rotation)
        knots=[previous]
        count=max(2,int(np.ceil(np.linalg.norm(endpoint-center)/.008))+1)
        for t in np.linspace(0,1,count)[1:]:
            previous=self.solve(previous,tcp,center+t*(endpoint-center),rotation,entry=True)
            self.check(previous,tcp,False,product)
            knots.append(previous)
        return knots[::-1]

    def pregrasp_from_contact(self,source,tcp,center,endpoint,rotation,product):
        return self.contact_entry_states(source,tcp,center,endpoint,rotation,product,validated_contact=False)[0]

    def carry_target(self, source):
        goal = carry_goal(self.cfg, source, self.arm_names)
        # 收回到准备时的腰角，避免后续放置仍按旧身体坐标执行。
        goal.update({n: self.source[n] for n in BODY})
        return goal

    def level_carry_point(self, previous, tcp, point, rotation, start, goal, fraction):
        # Return the waist continuously while the arm keeps the payload level.
        waist={n:float((1-fraction)*start[n]+fraction*goal[n]) for n in BODY[2:]}
        from .bounded_grasp_ik import entry_seed,level_carry_seed
        source={**previous,**waist}
        # Bias the redundant elbow towards its carry posture before the wrist reaches the torso.
        weight=.1*fraction
        for name in self.arm_names:
            source[name]+=weight*(goal[name]-previous[name])
        seed=np.deg2rad([source[n] for n in self.names])
        hint=entry_seed(self,source,tcp,point,rotation,seed,*self.bounds,iterations=18)
        if hint is None:
            level=level_carry_seed(self,source,tcp,point,rotation,seed,*self.bounds)
            if level is None:raise IKFailure('保持准备腰角时载物收回位置不可达')
            hint,rotation=level
        source.update(zip(self.names,np.rad2deg(hint)))
        q=self.solve(source,tcp,point,rotation,global_goal=True)
        if any(abs(q[n]-value)>1e-6 for n,value in waist.items()):
            raise IKFailure('载物收回逆解偏离本段腰部目标')
        return q

    def _carry_segment(self, source, tcp, product, grasp_rotation, started, clearance_waypoints=None):
        """先保持瓶身朝向抬离并退出物品原占地，再连续衔接收回姿态。

        不能从抓点直接做大范围关节插值：即使终点较高，中间瓶底仍可能下探。
        这里的采样只是离线几何预检，执行不在采样点停止或等待反馈。
        """
        from .bottle import horizontal_basis
        from .planning import CollisionFailure
        self.context.set_stage('持物收回',arm=self.cfg['arm'])
        try:
            return super()._carry_segment(source,tcp,product,grasp_rotation,started,clearance_waypoints)
        except (IKFailure,CollisionFailure):
            if product.get('payload_frame_wrist') is not None and 'part_axis' in product:
                raise  # This path already generates and checks its own clearance curve.
            pass  # 短斜退不可行时才扩展退离距离。
        up=np.asarray(self.cfg['up_torso'],float)
        start,rotation=self.pose(source,tcp)
        tool=Rotation.from_quat(self.cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        forward=(rotation@tool)[:,0]
        forward=forward-up*np.dot(forward,up);forward/=np.linalg.norm(forward)
        last_error=None
        for lift,retreat in ((max(.07,float(self.cfg['lift_m'])),.12),(.10,.18)):
            previous=dict(source);points=[previous]
            try:
                target=start+up*lift-forward*retreat
                count=max(2,int(np.ceil(np.linalg.norm(target-start)/.008))+1)
                for t in np.linspace(0.,1.,count)[1:]:
                    previous=self.solve(previous,tcp,start+t*(target-start),rotation)
                    self.check(previous,tcp,True,product)
                    points.append(previous)
                segment,count=self._checked_carry_segment(source,tcp,product,grasp_rotation,started,points)
                segment['name']='连续抬离并恢复已保存手臂姿态'
                segment['return_strategy']='clear_then_saved_arm'
                return segment,count
            except (IKFailure,CollisionFailure) as exc:
                last_error=exc
        raise last_error

    def pose(self, q, tcp):
        # 同一完整URDF的编译FK；每次更新全身反馈，不能遗漏腰腿或另一只手。
        values=tuple(q.get(name,0.) for name,_ in self.full_pose_indices)
        if values!=getattr(self,'_last_fk_values',None):
            for value,(_,index) in zip(values,self.full_pose_indices):
                self.pose_q[index]=value*(np.pi/180.)
            pin.forwardKinematics(self.pose_model,self.pose_data,self.pose_q)
            pin.updateFramePlacement(self.pose_model,self.pose_data,self.torso_frame)
            pin.updateFramePlacement(self.pose_model,self.pose_data,self.wrist_frame)
            self._last_fk_values=values
        wrist=self.pose_data.oMf[self.wrist_frame]
        if self.anchor is None:
            torso=self.pose_data.oMf[self.torso_frame]
            rotation=torso.rotation.T@wrist.rotation
            position=torso.rotation.T@(wrist.translation-torso.translation)
        else:
            rotation=self.anchor[:3,:3].T@wrist.rotation
            position=self.anchor[:3,:3].T@(wrist.translation-self.anchor[:3,3])
        return position+rotation@tcp,rotation.copy()

    def wrist_reachable(self,point,rotation,tcp):
        from .reach_envelope import WristEnvelope
        if self._wrist_envelope is None:self._wrist_envelope=WristEnvelope(self,self.source)
        return self._wrist_envelope.allows(point,rotation,tcp)

    def configure_model(self, source):
        self._solve_cache={}
        self._wrist_envelope=None
        self._heading_cache={}
        self._route_geometry_cache={}
        self.source = dict(source)
        self.anchor = self.fk.fk(BASE, TORSO, source)
        # Invert horizontal_basis: choose a wrist heading that faces down the
        # straight entry line even when the source waist is already turned.
        forward,up=self.anchor[0,:3],self.anchor[2,:3]
        self.entry_direction_torso=straight_entry_direction(forward,up)
        horizontal=forward*up[2]-up*forward[2]
        if up[2]<0:horizontal=-horizontal
        self.front_entry_yaw=float((np.rad2deg(np.arctan2(horizontal[1],horizontal[0]))-
                                    self.cfg['approach_yaw_deg']+180.)%360.-180.)
        tree = ET.parse(self.cfg['urdf_path']).getroot()
        vendor_config = vendor_control_path(self.cfg)
        dead = json.loads(vendor_config.read_text())['MOTOR_DEAD_ZONE']
        waist_bounds = []
        for i, name in enumerate(BODY[2:], 2):
            limit = tree.find(f"joint[@name='{name}']/limit")
            reach = float(self.cfg.get('vendor_grasp_waist_range_deg', [12., 8.])[i-2])
            if not 0 < reach <= 20:
                raise ValueError('抓取腰部参与范围必须在0～20度内')
            lo = max(np.rad2deg(float(limit.get('lower'))) +
                     dead['LEG_WAIST_LOWER_DEAD_ZONE'][i] + .5, source[name]-reach)
            hi = min(np.rad2deg(float(limit.get('upper'))) -
                     dead['LEG_WAIST_UPPER_DEAD_ZONE'][i] - .5, source[name]+reach)
            if not lo <= source[name] <= hi:
                raise ValueError('当前腰部位于原厂限位保护区，请先调整姿态')
            waist_bounds.append([lo, hi])
        self.bounds = np.deg2rad(np.array(waist_bounds + [
            self.joint_limit_policy['bounds_deg'][n] for n in self.arm_names]).T)

    def configure_source(self, source):
        self.configure_model(source)
        from .vendor_ik_process import VendorIKProcess
        locked={n:source[n] for n in BODY[:2]}
        checkpoint=lambda:self.context.checkpoint()
        if self.solver is None or self.solver._closed:
            self.solver = VendorIKProcess(self.cfg,self.cfg['urdf_path'],BASE,wrist_frame(self.cfg),
                                         locked,checkpoint=checkpoint)
        else:
            self.solver.checkpoint=checkpoint
            try:self.solver.request('configure',locked=locked)
            except BaseException:self.close();raise
        try:
            # 先核对原厂链的顺序和坐标，不能把错误次序送给真机。
            q0 = np.deg2rad([source[n] for n in self.names])
            actual = np.asarray(self.solver.request('fk',q=q0.tolist()))
            expected = self.fk.fk(BASE, wrist_frame(self.cfg), source)
            if (np.linalg.norm(actual[:3]-expected[:3, 3]) > 1e-6 or
                    Rotation.from_matrix(expected[:3, :3].T @
                        Rotation.from_quat(actual[3:]).as_matrix()).magnitude() > 1e-6):
                raise ValueError('原厂IK链顺序或模型坐标不一致，未生成轨迹')
        except BaseException:
            self.close();raise

    @grasp_scope
    def plan(self, source, tcp, center, product):
        from .low_object_grasp import enabled
        from .reach_precheck import inward_entry_yaw
        self._named_contact='part_axis' in product
        self._source_container_grasp=bool(product.get('source_container'))
        self._allow_steep_entry = enabled(product,self.cfg)
        self._inward_entry_yaw = inward_entry_yaw(self.fk,source,tcp,center,self.cfg['arm']) if self._allow_steep_entry else None
        self._raised_entry = (not self._allow_steep_entry and 'bbox_axes_torso' in product
                              and bool(product.get('low_object_support')) and not product.get('partial_geometry'))
        self._prefer_level=True
        self.bounded_seed_recoveries=0;self._attitude_cache={}
        self.configure_source(source)
        if 'observed_neighbours_torso' in product:
            product={k:v for k,v in product.items() if k!='observed_neighbours_torso'}
        self._grip_hint=None if self._named_contact else product.get('grip_hint')
        try:
            return super().plan(source, tcp, center, product)
        except BaseException:
            self.close();raise
        finally:self._grip_hint=None

    def route_geometry(self,source,tcp,center,product,flexible,yaw_offset=0.):
        # Every approach profile for the same grasp uses identical contact
        # geometry. Keep separate entries for low-cost screening and full IK.
        cache=getattr(self,'_route_geometry_cache',None)
        if cache is None:return super().route_geometry(source,tcp,center,product,flexible,yaw_offset)
        key=(id(product),tuple(tcp),tuple(center),flexible,yaw_offset,type(self),tuple(self.entry_direction_torso),getattr(self,'_container_pitch',34.),
             getattr(self,'_reach_quick_probe',False),getattr(self,'_native_seed_only',False),getattr(self,'_level_hand',False),getattr(self,'_contact_rise',0.),getattr(self,'_frontal_pad_entry',False))
        if key not in cache:
            try:result=super().route_geometry(source,tcp,center,product,flexible,yaw_offset)
            except IKFailure as exc:result=type(exc)(str(exc))
            cache[key]=(product,result)
        result=cache[key][1]
        if isinstance(result,IKFailure):raise type(result)(str(result))
        from copy import deepcopy
        return deepcopy(result)

    def _route(self,source,tcp,center,product,flexible,started,yaw_offset=0.,profile='direct'):
        normal = self.entry_direction_torso
        contact_profile=profile=='joint_contact_entry'
        inclined=profile in ('joint_steep','joint_raised') or contact_profile
        previous_level=getattr(self,'_level_hand',False)
        self._level_hand=profile in ('joint_level_entry','joint_level_high')
        self._contact_rise=min(.032,.24*float(product['height_m'])) if profile=='joint_level_high' else 0.
        self._frontal_pad_entry=profile=='joint_frontal_pads'
        if self._level_hand or self._frontal_pad_entry:
            from .bottle import horizontal_basis
            yaw=np.deg2rad(self.cfg['approach_yaw_deg']+yaw_offset)
            forward,_,up=horizontal_basis(self.cfg['up_torso'],yaw)
            slope=2. if self._contact_rise else .8
            self.entry_direction_torso=(forward-slope*up)/np.hypot(1.,slope)
        elif inclined:
            # More vertical entry keeps the folded forearm farther from the waist.
            slope = 1.2 if profile=='joint_steep' or (contact_profile and self._allow_steep_entry) else .8
            self.entry_direction_torso = (self.anchor[0,:3]-slope*self.anchor[2,:3])/np.hypot(1.,slope)
        self._from_above=profile.startswith('container_top_')
        self._container_pitch=(float(profile.rsplit('_',1)[1]) if self._from_above
                               else 34. if profile=='container_vertical' else 20.)
        try:
            route_profile={'joint_frontal_pads':'joint_direct','joint_level_high':'joint_traced_entry','joint_level_entry':'joint_traced_entry','joint_contact_entry':'joint_traced_entry','joint_raised':'joint_direct',
                           'joint_steep':'joint_direct'}.get(profile,profile)
            arrival=getattr(self,'arrival_hint',None) or {}
            if arrival.get('pregrasp_profile')==profile and abs(arrival.get('yaw_offset_deg',0)-yaw_offset)<1e-5:
                from .dock_arrival import contact_seed
                self._dock_pregrasp_seed=contact_seed(arrival,self.cfg['arm'],self.names,key='pregrasp_seed')
                self._dock_contact_seed=contact_seed(arrival,self.cfg['arm'],self.names)
            if product.get('source_container'):
                route_profile='joint_traced_entry'
            plan=super()._route(source,tcp,center,product,flexible,started,yaw_offset,route_profile)
            plan['pregrasp_profile']=profile
        finally:
            self._dock_pregrasp_seed=self._dock_contact_seed=None
            self.entry_direction_torso=normal
            self._level_hand=previous_level
            self._contact_rise=0.
            self._frontal_pad_entry=False
            self._container_pitch=34.
            self._from_above=False
        # Reject this candidate inside the search so the next stationary
        # approach can still succeed if native interpolation changes clearance.
        self._candidate_stage=0
        # 与原有持物、界面协议兼容：这里只登记7轴复位臂形。
        if 'carry_pose_deg' in plan:
            plan['carry_pose_deg'] = [plan['segments'][-1]['waypoints'][-1][n] for n in self.arm_names]
        plan.update(execution_backend='vendor_trajectory_v1',
                    ik_backend='autolife_robot_sdk.KdlSolver.nr_jl',
                    controlled_joints=list(self.names),
                    source_torso_to_base=self.anchor.tolist(),
                    waist_bounds_deg={n: list(np.rad2deg(self.bounds[:, i]))
                                      for i, n in enumerate(BODY[2:])})
        from .vendor_grasp_trajectory import build_blocks
        self.context.set_stage('原厂轨迹定时与复核',arm=self.cfg['arm'])
        # Keep the solved pregrasp as a knot in the continuous native path.
        # Cutting across this knot moved the actual pregrasp after calibration.
        from .pregrasp_clearance import shape_descent
        pre,entry=plan['segments'][:2]
        # An overhead pinch must be allowed to rise while travelling to the rim.
        # The full open-jaw transit is still checked against the offset object below.
        overhead='part_axis' in plan['product'] or bool(plan['product'].get('source_container'))
        descent=None if overhead else shape_descent(self,pre,entry,plan)
        # A delayed joint changes the contact point transversely when the waist
        # and arm contribute opposing Cartesian velocities. Slow only those
        # portions of the checked approach which magnify that lag.
        from .vendor_grasp_trajectory import entry_speed_profile
        plan['entry_speed_profile']=entry_speed_profile(self,plan,pre,entry)
        plan['carry_timing_version'] = 3 if product.get('interaction_pick') else 2
        boundary=[]
        plan['vendor_blocks'] = build_blocks(plan, self.cfg, pregrasp_boundary=boundary)
        from .pregrasp_clearance import PregraspClearance
        pre=plan['segments'][0]
        if pre['phase']!='pregrasp' or len(boundary)!=1:
            raise ValueError('预抓轨迹边界无效')
        observed=plan['product']
        if product.get('part_surface'):
            observed=dict(observed,part_surface=product['part_surface'])
        approach_guard=PregraspClearance(self,plan['tcp'],observed,source,pre['waypoints'][-1],np.asarray(plan['center']))
        product=plan['product']
        # 真机执行的是原厂线性插值；必须检查它，而非只检查旧PCHIP曲线。
        checks = 0
        grasp_q=next(s for s in plan['segments'] if s['phase']=='grasp')['waypoints'][-1]
        grasp_position,grasp_rotation=self.pose(grasp_q,np.asarray(plan['tcp']))
        end_position,_=self.pose(plan['segments'][-1]['waypoints'][-1],np.asarray(plan['tcp']))
        up=np.asarray(self.cfg['up_torso'],float)
        direct_return=plan['segments'][-1].get('return_strategy')=='direct'
        gain=(None if direct_return else departure_gain(product,grasp_position,grasp_rotation,up,approach_guard.vertices))
        requested_grasp=np.asarray(plan['center'])
        container_check=None
        if product.get('source_container'):
            from .interaction.source_container import SourceClearance
            container_check=SourceClearance(self,plan['tcp'],product['source_container'])
            plan['source_container_checked']=True
        entry=np.asarray(pre['tcp_goal'])-requested_grasp
        tool=Rotation.from_quat(self.cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        tool_side=tool[:,1]
        forward,side,normal=up@(grasp_rotation@tool)
        plan['grasp_roll_deg']=float(np.degrees(np.arctan2(side,normal)))
        plan['grasp_pitch_deg']=float(np.degrees(np.arcsin(np.clip(-forward,-1.,1.))))
        from .low_object_grasp import needs_downward_grasp
        if needs_downward_grasp(product) and plan['grasp_pitch_deg']<10.:
            raise IKFailure('低于8厘米的目标需指尖向下，尝试其他进爪姿态')
        max_line_error=max_lateral=max_pad_error=0.
        length_sq=max(float(entry@entry),1e-12)
        lowest_entry=float('inf')
        for block in plan['vendor_blocks']:
            for interval,(a,b) in enumerate(zip(block['waypoints'],block['waypoints'][1:])):
                count = max(2, int(np.ceil(max(abs(b[n]-a[n]) for n in self.names)/.5))+1)
                # 相邻区间共享端点只检查一次，间隔仍不超过原来的0.5度。
                times=np.linspace(0,1,count)[1 if interval else 0:]
                if not block['carrying'] and interval<boundary[0]<interval+1:
                    times=np.unique(np.append(times,boundary[0]-interval))
                for t in times:
                    q={**source,**{n:(b[n] if t==1 else a[n] if t==0 else a[n]+t*(b[n]-a[n])) for n in self.names}}
                    self.check(q, np.asarray(plan['tcp']), block['carrying'], product)
                    if container_check is not None:
                        try:
                            point,rotation=self.pose(q,np.asarray(plan['tcp']))
                            container_check.check(point,rotation)
                        except ValueError as exc:
                            raise CollisionFailure(str(exc)) from exc
                    if not block['carrying'] and descent is not None and interval+t<=boundary[0]:
                        descent(q)
                    if not block['carrying'] and interval+t<=boundary[0]:
                        approach_guard.check(q)
                    if not block['carrying'] and interval+t>=boundary[0]:
                        point,rotation=self.pose(q,np.asarray(plan['tcp']))
                        if overhead:
                            height=float(point@up)
                            if height>lowest_entry+.001:raise IKFailure('上方进爪中途回升')
                            lowest_entry=min(lowest_entry,height)
                        delta=point-requested_grasp
                        fraction=np.clip(float(delta@entry)/length_sq,0.,1.)
                        max_line_error=max(max_line_error,float(np.linalg.norm(delta-fraction*entry)))
                        max_lateral=max(max_lateral,abs(float(delta@self.anchor[1,:3])))
                        max_pad_error=max(max_pad_error,abs(float(delta@(rotation@tool_side))))
                        if max(max_line_error,max_pad_error)>VENDOR_IK_POSITION_TOLERANCE_M:
                            raise IKFailure('原厂插值偏离斜向进爪路径')
                    if block['carrying']:
                        position,rotation=self.pose(q,np.asarray(plan['tcp']))
                        delta=position-grasp_position
                        horizontal=delta-up*float(delta@up)
                        if float(position@up)<min(float(grasp_position@up),float(end_position@up))-.005:
                            raise IKFailure('原厂插值持物路径向下绕行')
                        if gain is not None and np.linalg.norm(horizontal)<.10 and (
                                float(delta@up)<-.002 or gain(position,rotation)<departure_clearance(np.linalg.norm(horizontal))-.002):
                            raise IKFailure('原厂插值在起瓶范围内使物品底部下降')
                        tilt=np.rad2deg(np.arccos(np.clip(np.dot(rotation.T@up,grasp_rotation.T@up),-1.,1.)))
                        limit=float(self.cfg.get('carry_max_tilt_deg',45.))
                        if plan['segments'][-1].get('return_strategy') in ('level_payload','level_container_exit'):limit=min(limit,4.)
                        if tilt>limit:
                            raise IKFailure('原厂插值持物倾角超出配置')
                    checks += 1
        plan['entry_line_check_mm']=dict(line=1000*max_line_error,chassis_lateral=1000*max_lateral,
                                         between_pads=1000*max_pad_error)
        plan['entry_begin_fraction']=boundary[0]/(len(plan['vendor_blocks'][0]['waypoints'])-1)
        plan['native_checked_states'] = checks
        plan['pregrasp_clearance_version']=1
        plan['bounded_seed_recoveries']=self.bounded_seed_recoveries
        return plan

    def candidate_states(self,path):
        # Preview the candidate curve and every solved knot. The timed native
        # trajectory is independently checked at every command and at most 0.5
        # degrees between checks in _route before any plan is returned.
        samples=np.linspace(0.,path.length,max(2,int(np.ceil(path.length/.4))+1))
        return (path.values(float(s)) for s in np.union1d(path.s,samples))

    def check(self,q,tcp,carrying,product,*,feedback_policy=None):
        self.context.checkpoint()
        return super().check(q,tcp,carrying,product,feedback_policy=feedback_policy)

    def solve(self, source, tcp, point, rotation, flexible=False, limit_deg=None,
              posture_target=None, global_goal=False, retreat_freedom=0., free_heading=False, entry=False):
        self.context.checkpoint()
        entry=entry or (getattr(self,'_candidate_stage',0)==1 and not global_goal)
        key=(tuple(sorted(source.items())),tuple(np.asarray(tcp)),tuple(np.asarray(point)),tuple(np.asarray(rotation).ravel()),
             flexible,limit_deg,global_goal,retreat_freedom,free_heading,getattr(self,'_native_seed_only',False),entry,
             None if posture_target is None else tuple(np.asarray(posture_target).ravel()))
        cache=getattr(self,'_solve_cache',None)
        if cache is None:self._solve_cache=cache={}
        hit=cache.get(key)
        if hit is not None:
            if isinstance(hit,str):raise IKFailure(hit)
            return dict(hit)
        try:
            result=self._solve_uncached(source,tcp,point,rotation,flexible,limit_deg,posture_target,global_goal,retreat_freedom,free_heading,entry)
        except IKFailure as exc:cache[key]=str(exc);raise
        def clear(q):
            try:self.guard.check(q)
            except ValueError as exc:
                if '自碰撞' in str(exc):return False
                raise
            return True
        if global_goal and getattr(self,'_low_object_grasp_active',False) and not clear(result):
            for bend in (20.,-20.,40.,-40.):
                n=self.arm_names[1];i=self.names.index(n)
                seed={**source,n:float(np.clip(source[n]+bend,*np.rad2deg(self.bounds[:,i])))}
                try:alternate=self._solve_uncached(seed,tcp,point,rotation,flexible,limit_deg,posture_target,global_goal,retreat_freedom,free_heading)
                except IKFailure:continue
                if clear(alternate):
                    result=alternate
                    break
        cache[key]=dict(result);return result

    def _solve_uncached(self, source, tcp, point, rotation, flexible=False, limit_deg=None,
              posture_target=None, global_goal=False, retreat_freedom=0., free_heading=False, entry=False):
        """所有关节逆解交给原厂KDL；独立FK复核，不凭求解返回值判定到点。"""
        if not getattr(self.context,'external_stages',False):
            phase={0:'预抓取',1:'进入抓点',2:'抬离',3:'退离',4:'持物收回'}.get(getattr(self,'_candidate_stage',0),'逆解')
            self.context.set_stage(phase,arm=self.cfg['arm'])
        target = np.eye(4)
        target[:3, :3] = rotation
        target[:3, 3] = np.asarray(point)-rotation@tcp
        target = self.anchor@target
        pose = np.r_[target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_quat()]
        chain_names = self.names
        seed = np.deg2rad([source[n] for n in chain_names])
        lo, hi = self.bounds
        if np.any(seed < lo-1e-7) or np.any(seed > hi+1e-7):
            raise IKFailure('原厂IK初值超出本次腰臂范围')
        candidate_seed = seed
        if entry:
            from .bounded_grasp_ik import entry_seed
            hint = entry_seed(self, source, tcp, point, rotation, seed, lo, hi)
            if hint is not None:candidate_seed=hint
        try:
            result = self.solver.request('ik',pose=pose.tolist(),seed=candidate_seed.tolist(),
                lower=lo.tolist(),upper=hi.tolist())
            values = np.asarray(result, float)
        except NoIKSolution as exc:
            if getattr(self,'_native_seed_only',False):raise IKFailure(str(exc)) from exc
            if hasattr(self,'_wrist_envelope') and not self.wrist_reachable(point,rotation,tcp):
                raise IKFailure('目标腕部朝向超出当前腰臂几何范围') from exc
            from .bounded_grasp_ik import recover_seed
            improved=recover_seed(self,source,tcp,point,rotation,seed,lo,hi)
            try:
                values=np.asarray(self.solver.request('ik',pose=pose.tolist(),seed=improved.tolist(),lower=lo.tolist(),upper=hi.tolist()),float)
            except NoIKSolution as retry:raise IKFailure('有界初值的原厂IK复核失败：'+str(retry)) from retry
            self.bounded_seed_recoveries=getattr(self,'bounded_seed_recoveries',0)+1
        if values.shape != seed.shape or not np.isfinite(values).all():
            raise ValueError('原厂IK未返回完整腰臂关节')
        if np.any(values < lo-1e-6) or np.any(values > hi+1e-6):
            raise IKFailure('原厂IK结果超限')
        q = {**source, **dict(zip(chain_names, np.rad2deg(values).tolist()))}
        position, actual_rotation = self.pose(q, tcp)
        error = np.linalg.norm(position-point)
        angle = Rotation.from_matrix(rotation.T@actual_rotation).magnitude()
        if error > VENDOR_IK_POSITION_TOLERANCE_M or angle > np.deg2rad(2.):
            raise IKFailure(f'原厂IK位置残差{error*1000:.1f}mm，方向残差{np.rad2deg(angle):.1f}°')
        return q
