"""Keep the open gripper above the pregrasp level during free-space transit."""
import numpy as np

from .grasp_candidate_hint import joint_transit
from .low_object_grasp import gripper_vertices
from .planning_control import VENDOR_IK_POSITION_TOLERANCE_M


class PregraspClearance:
    def __init__(self, planner, tcp, product, start, goal, target=None):
        self.planner = planner
        self.container_entry = bool(product.get('source_container'))
        self.tcp = np.asarray(tcp)
        surface = product.get("low_object_support") or {}
        normal = np.asarray(surface.get("normal", planner.cfg["up_torso"]), dtype=float)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or normal @ planner.cfg['up_torso']<=0:
            raise ValueError("预抓支撑面法向无效")
        self.normal = normal / np.linalg.norm(normal)
        self.surface_floor=None
        if 'offset' in surface and 'normal' in surface and np.isfinite(surface['offset']):
            self.surface_floor=float(surface['offset'])/np.linalg.norm(normal)+float(planner.cfg.get('low_object_table_clearance_m',.003))
        self.vertices = gripper_vertices(planner) - self.tcp
        self.hull_planes=None
        self.target=target
        self.part_surface=None
        if target is not None and product.get('part_surface'):
            from .interaction.source_container import SourceClearance
            self.part_surface=SourceClearance(planner,tcp,dict(walls=product['part_surface']))
        self.outline=None
        if (target is not None and product.get('grasp_outline_measured')
                and product.get('measured_footprint_torso') is not None):
            from .local_contact import prism
            self.outline=prism(product)[0]
            # The measured outline is relative to the observation; hand-specific
            # TCP compensation moves the grasp goal, not the observed obstacle.
            self.target=np.asarray(surface.get('center',target),dtype=float)
            self.outline_shapes=None
        if target is not None:
            from .bottle import horizontal_basis
            self.axes=np.column_stack(horizontal_basis(planner.cfg['up_torso']))
            if 'payload_offset' in product and 'payload_size' in product:
                # A pinch site lies on the rim. The whole object occupies an offset box.
                self.target=np.asarray(target)+product['payload_offset']
                self.axes=np.eye(3)
                extent=np.asarray(product['payload_size'])
                if 'part_axis' in product and planner.cfg.get('target_offset_torso_mm') is not None:
                    # The commanded pinch point includes the hand's empirical correction.
                    # During transit cover BOTH the sensed and corrected object boxes.
                    delta=np.asarray(planner.cfg['target_offset_torso_mm'],float)*.001
                    self.target=self.target-.5*delta
                    extent=extent+np.abs(delta)
            elif 'bbox_axes_torso' in product:
                from .object_extent import bbox
                self.axes,extent=bbox(product)
            else:
                width=product['diameter_m']
                extent=np.array([width,product.get('depth_m',width),product['height_m']])
            self.half=(np.max(np.abs(self.outline@self.axes),axis=0) if self.outline is not None
                       else np.asarray(extent)*.5)
        self.start, self.start_height = self.measure(start)
        end, self.end_height = self.measure(goal)
        travel = end - self.start
        self.travel = np.linalg.norm(travel - self.normal * (travel @ self.normal))

    def height(self, point, rotation):
        height = point @ self.normal + np.min(self.vertices @ (rotation.T @ self.normal))
        if not np.isfinite(height):
            raise ValueError("预抓夹爪模型高度无效")
        return float(height)

    def measure(self, q):
        point, rotation = self.planner.pose(q, self.tcp)
        return point, self.height(point, rotation)

    def outline_overlap(self,point,rotation):
        import hppfcl as fcl
        if self.outline_shapes is None:
            def hull(points):
                vertices=fcl.StdVec_Vec3s()
                for vertex in points:vertices.append(vertex)
                return fcl.ConvexBase.convexHull(vertices,True,'Qt')
            self.outline_shapes=(hull(self.vertices),hull(self.outline),fcl.CollisionRequest())
        jaws,outline,request=self.outline_shapes
        return fcl.collide(jaws,fcl.Transform3s(rotation,point-self.target),
                           outline,fcl.Transform3s(),request,fcl.CollisionResult())>0

    def check(self, q):
        from .planning import IKFailure
        point, rotation = self.planner.pose(q, self.tcp)
        if self.target is not None:
            jaws=(point-self.target)@self.axes+self.vertices@(rotation.T@self.axes)
            if np.all(jaws.min(axis=0)<self.half) and np.all(jaws.max(axis=0)>-self.half):
                if self.part_surface is not None:
                    # The empty space above a low body beside a tall grip is not solid.
                    try:self.part_surface.check(point,rotation)
                    except ValueError as exc:raise IKFailure("预抓途中夹爪扫到实测目标表面") from exc
                elif self.outline is not None:
                    if self.outline_overlap(point,rotation):
                        raise IKFailure("移至预抓点途中夹爪扫入实测物体轮廓")
                else:
                    # The three box axes alone give false overlap at a diagonal.
                    # A separating gripper face proves the full solids disjoint.
                    if self.hull_planes is None:
                        from scipy.spatial import ConvexHull, QhullError
                        try:self.hull_planes=ConvexHull(self.vertices).equations
                        except QhullError:self.hull_planes=np.empty((0,4))
                    normals=self.hull_planes[:,:3]
                    object_center=rotation.T@(self.target-point)
                    box_radius=np.abs(normals@rotation.T@self.axes)@self.half
                    if not np.any(normals@object_center+self.hull_planes[:,3]>box_radius+1e-9):
                        raise IKFailure("移至预抓点途中夹爪扫入目标包络")
        height = self.height(point, rotation)
        floor = self.end_height
        if self.start_height < floor:
            delta = point - self.start
            horizontal = np.linalg.norm(delta - self.normal * (delta @ self.normal))
            # A low start may rise in place. Reach transit height within the
            # first 4 cm of horizontal travel, or sooner on short approaches.
            progress = min(1., horizontal / max(.001, min(.04, self.travel)))
            floor = self.start_height + progress * (floor - self.start_height)
        # An ideal IK endpoint is only accurate to the solver tolerance. Apply that
        # tolerance only when the entire jaw envelope clears the support margin.
        tolerance=.001
        if self.surface_floor is not None and height>=self.surface_floor:
            tolerance=VENDOR_IK_POSITION_TOLERANCE_M
        if height < floor - tolerance:
            raise IKFailure("预抓进场夹爪下探，改走高位接近路径")

    def transit(self, start, goal, names):
        from .planning import IKFailure, CollisionFailure
        direct = list(joint_transit(start, goal, names))
        try:
            for q in direct:
                self.check(q)
            return direct
        except IKFailure:
            pass
        if self.container_entry:
            # Folding the wrist to point down can lower the fingertips halfway
            # through the transit. Lift the midpoint, keeping its wrist branch.
            mid={**start,**{n:(start[n]+goal[n])*.5 for n in names}}
            point,rotation=self.planner.pose(mid,self.tcp)
            rise=max(0.,self.end_height-self.height(point,rotation))+.05
            try:
                via=self.planner.solve(mid,self.tcp,point+self.normal*rise,rotation)
                path=list(joint_transit(start,via,names))[:-1]+list(joint_transit(via,goal,names))
                for q in path:self.check(q)
                return path
            except (IKFailure,CollisionFailure):
                pass
        # Connect backwards from the selected pregrasp IK branch so the
        # final descent cannot jump between elbow configurations.
        point, rotation = self.planner.pose(goal, self.tcp)
        last_error = None
        for height in (.05, .09):
            try:
                descent = [goal]
                for rise in np.linspace(0., height, int(np.ceil(height/.008))+1)[1:]:
                    descent.append(self.planner.solve(descent[-1], self.tcp,
                        point + rise * self.normal, rotation))
                lift = [start]
                if self.start_height < self.end_height:
                    start_point, start_rotation = self.planner.pose(start, self.tcp)
                    dz = self.end_height + height - self.start_height
                    for rise in np.linspace(0., dz, int(np.ceil(dz/.008))+1)[1:]:
                        lift.append(self.planner.solve(lift[-1], self.tcp,
                            start_point + rise * self.normal, start_rotation))
                path = lift[:-1] + list(joint_transit(lift[-1], descent[-1], names)) + descent[-2::-1]
                for q in path:
                    self.check(q)
                return path
            except (IKFailure, CollisionFailure) as exc:
                last_error = exc
        raise last_error


def descent_geometry(planner, tcp, product):
    normal=np.asarray((product.get('low_object_support') or {}).get('normal',planner.cfg['up_torso']),float)
    normal=normal/np.linalg.norm(normal)
    vertices=gripper_vertices(planner)
    def levels(wrist,rotation):
        vertical=rotation.T@normal
        return float(wrist@normal)+np.array([0.,tcp@vertical,np.min(vertices@vertical)])
    return normal,levels


def shape_descent(planner,pre,entry,plan):
    """Set the wrist, TCP and jaw envelope heights together before native retiming."""
    from .planning import IKFailure
    if len(pre['waypoints'])<2:return None
    tcp=np.asarray(plan['tcp'])
    normal,levels=descent_geometry(planner,tcp,plan['product'])
    zero=np.zeros(3)
    poses=[planner.pose(q,zero) for q in pre['waypoints']]
    heights=np.array([levels(*p) for p in poses])
    final=levels(*planner.pose(entry['waypoints'][-1],zero))
    if np.min(heights[0]-final)<=0.:return None
    # Forward kinematics of a straight joint blend can dip even when its
    # endpoints descend. Budget the available fall across the rotating tool.
    relative=heights-heights[:,0:1]
    cost=np.max(np.diff(relative,axis=0),axis=1)
    slack=heights[0,0]-heights[-1,0]-cost.sum()
    if slack<-.001:
        raise IKFailure('当前腕部转向需要回升，重新选择下降进场')
    xyz=np.array([p[0] for p in poses])
    travel=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    weights=travel/max(travel.sum(),1e-12)
    target=heights[0,0]-np.r_[0.,np.cumsum(cost+slack*weights)]
    for i,(wrist,rotation) in enumerate(poses[1:-1],1):
        shift=target[i]-heights[i,0]
        if abs(shift)>.00015:
            pre['waypoints'][i]=planner.solve(pre['waypoints'][i],zero,wrist+normal*shift,rotation,global_goal=True)
    minimum=heights[0].copy()
    def verify(q):
        current=levels(*planner.pose(q,zero))
        if np.any(current-minimum>.001):
            raise IKFailure('原厂插值在夹取前产生回升，重新选择下降进场')
        np.minimum(minimum,current,out=minimum)
    return verify
