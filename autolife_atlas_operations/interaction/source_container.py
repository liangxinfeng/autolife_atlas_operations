"""Measure a source container independently of the requested final destination."""
import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from .basket_transfer import measured_rim, surface

LIP_CLEARANCE_M = .065
POINT_MARGIN_M = .008


def sampled_points(points, spacing=.010):
    cells = np.floor(points / spacing).astype(np.int32)
    _, indices = np.unique(cells, axis=0, return_index=True)
    return points[indices]


def measure_source(frame, view, cfg, item_mask, source_mask, adjacent=None):
    """Return source-container geometry in the gravity-aligned base frame."""
    if adjacent is not None:
        main=measure_source(frame,view,cfg,item_mask,source_mask)
        if main is None:return None
        try:other=measure_source(frame,view,cfg,item_mask,adjacent)
        except ValueError:other=None
        if other:
            main['rim_height']=max(main['rim_height'],other['rim_height'])
            main['walls']=np.vstack((main['walls'],other['walls']))
        return main
    _, item = surface(item_mask, frame, view, cfg)
    _, container = surface(source_mask & ~item_mask, frame, view, cfg)
    if len(item) < 3 or len(container) < 12:
        raise ValueError('来源容器没有足够的配对深度')
    hull, mouth = measured_rim(container)
    xy = np.median(item[:, :2], axis=0)
    bottom = float(np.percentile(item[:, 2], 5))
    source_bottom = float(np.percentile(container[:, 2], 5))
    inside = cv2.pointPolygonTest(hull, tuple(xy), True)
    if bottom < source_bottom - .025:return None
    if inside <= 0. or bottom > mouth[2] + POINT_MARGIN_M:
        # Draped articles can have their centre outside the opening. Require
        # support near the measured lip, not just overlapping image boxes.
        from .basket_transfer import distances_to_boundary
        patch=item[::max(1,len(item)//1024)]
        dist=distances_to_boundary(patch,hull)
        near=(dist>=-.012) & (np.abs(patch[:,2]-mouth[2])<=.04)
        if near.sum()<max(3,.025*len(patch)) or np.mean(dist>0.)<.05:return None
    # Keep the measured walls and overhead obstructions. The floor is handled
    # by the existing support clearance, which allows contact with the item.
    walls = container[container[:, 2] >= min(source_bottom + .025, mouth[2] - .020)]
    if len(walls) < 3:
        raise ValueError('来源容器的篮壁深度不完整')
    top=float(np.percentile(container[:,2],98))
    return dict(rim_height=top,bottom=bottom,walls=sampled_points(walls))


def clear_height(source, contact_height):
    return float(source['rim_height'] + LIP_CLEARANCE_M + max(0., contact_height - source['bottom']))


def in_torso(source, base_torso):
    """Transform observed vertices into the fixed planning frame at start."""
    rot, origin = base_torso[:3, :3], base_torso[:3, 3]
    return dict(rim_height=source['rim_height'] - origin[2], bottom=source['bottom'] - origin[2],
                walls=((source['walls'] - origin) @ rot).tolist())


class SourceClearance:
    """Check the observed parts of the basket against the full gripper."""
    def __init__(self, planner, tcp, source):
        from ..low_object_grasp import gripper_vertices
        self.tcp = np.asarray(tcp)
        self.walls = np.asarray(source['walls'])
        self.tree = cKDTree(self.walls)
        vertices = gripper_vertices(planner) - self.tcp
        self.vertices=vertices
        if 'rim_height' in source:self.wall_xy=cKDTree(self.walls[:,:2])
        self.radius = np.linalg.norm(vertices, axis=1).max() + POINT_MARGIN_M
        # A compact conservative volume avoids sampling only the fingertip.
        self.planes = ConvexHull(vertices).equations
        directions = np.vstack((np.eye(3), -np.eye(3)))
        primary = np.unique(np.argmax(self.planes[:, :3] @ directions.T, axis=0))
        secondary = np.delete(self.planes, primary, axis=0)
        self.hull_checks = [self.planes[primary], *np.array_split(secondary, max(1, len(secondary)//32))]
        self.hull_checks = [(np.ascontiguousarray(p[:, :3]), p[:, 3]) for p in self.hull_checks if len(p)]

    def prepare_queries(self):
        """Batch repeated interaction probes without reducing the gripper mesh."""
        # Broadly distributed hull planes reject exterior points early. Every
        # remaining plane is kept. One interior witness already proves contact.
        planes = self.planes
        if len(planes) < 256:
            return
        indices = np.linspace(0, len(planes)-1, 32, dtype=int)
        self._witness = (np.ascontiguousarray(planes[:, :3]), planes[:, 3])
        self.hull_checks = [self.hull_checks[0], (planes[indices, :3], planes[indices, 3]),
                            *[(p[:, :3], p[:, 3]) for p in np.array_split(planes, 16)]]

    def approach(self,planner,source,head,base,rim):
        """Raise the low point of a joint-space entry before crossing the lip."""
        rotation,origin=base[:3,:3],base[:3,3]
        goal=head[0]['joints_deg']
        low=None
        for f in (.2,.35,.5,.65,.8,.9):
            q={**source,**{n:source[n]+f*(v-source[n]) for n,v in goal.items()}}
            xyz,wrist=planner.pose(q,self.tcp)
            p=rotation@xyz+origin
            height=p[2]+np.min(self.vertices@(rotation@wrist)[2])
            if height>=rim+.018:continue
            # Do not add bends when the arm starts low but is still outside.
            if self.wall_xy.query(p[:2])[0]>.105:continue
            if low is None or height<low[0]:low=height,q,xyz,wrist
        if low is None:return
        height,q,xyz,wrist=low
        target=xyz+rotation[2]*(rim+.045-height)
        try:
            via=planner.solve(q,self.tcp,target,wrist)
            planner.guard.check(via)
        except ValueError:
            # The original path still needs full swept gripper validation.
            return
        head.insert(0,dict(entry=False,gripper='open',joints_deg={n:via[n] for n in planner.names}))
        return rotation@planner.pose(via,self.tcp)[0]+origin

    def check(self, point, rotation):
        if self._intersects(point, rotation, POINT_MARGIN_M):
            raise ValueError('夹爪路径会扫到实测篮壁或提手')

    def unavoidable(self, point, rotation):
        """Only rule out contacts that persist over the complete allowed IK error."""
        from ..planning_control import VENDOR_IK_POSITION_TOLERANCE_M
        # A wall point inside the query radius moves by at most the position
        # tolerance plus the chord of the vendor solver's two-degree tolerance.
        tolerance = VENDOR_IK_POSITION_TOLERANCE_M + 2.*self.radius*np.sin(np.deg2rad(1.))
        return self._intersects(point, rotation, POINT_MARGIN_M - tolerance)

    def _intersects(self, point, rotation, margin):
        near = self.tree.query_ball_point(point, self.radius)
        if near:
            local = (self.walls[near] - point) @ rotation
            # Test axial separators first, then keep only points that pass
            # every tested plane. The hull and its margin are unchanged.
            for i, (normals, offsets) in enumerate(self.hull_checks):
                signed = np.einsum('ij,kj->ik', local, normals) + offsets
                local = local[np.all(signed <= margin, axis=1)]
                if not len(local):
                    break
                if i == 1 and hasattr(self, '_witness'):
                    normals, offsets = self._witness
                    if np.all(np.einsum('ij,j->i', normals, local[len(local)//2]) + offsets <= margin):
                        break
            return bool(len(local))
        return False
