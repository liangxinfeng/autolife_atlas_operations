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


def measure_source(frame, view, cfg, item_mask, source_mask):
    """Return source-container geometry in the gravity-aligned base frame."""
    _, item = surface(item_mask, frame, view, cfg)
    _, container = surface(source_mask & ~item_mask, frame, view, cfg)
    if len(item) < 3 or len(container) < 12:
        raise ValueError('来源容器没有足够的配对深度')
    hull, mouth = measured_rim(container)
    xy = np.median(item[:, :2], axis=0)
    bottom = float(np.percentile(item[:, 2], 5))
    source_bottom = float(np.percentile(container[:, 2], 5))
    inside = cv2.pointPolygonTest(hull, tuple(xy), True)
    if inside <= 0. or not source_bottom - .025 <= bottom <= mouth[2] + POINT_MARGIN_M:
        return None
    # Keep the measured walls and overhead obstructions. The floor is handled
    # by the existing support clearance, which allows contact with the item.
    walls = container[container[:, 2] >= min(source_bottom + .025, mouth[2] - .020)]
    if len(walls) < 3:
        raise ValueError('来源容器的篮壁深度不完整')
    return dict(rim_height=float(mouth[2]), bottom=bottom, walls=sampled_points(walls))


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
        self.radius = np.linalg.norm(vertices, axis=1).max() + POINT_MARGIN_M
        # A compact conservative volume avoids sampling only the fingertip.
        self.planes = ConvexHull(vertices).equations
        directions = np.vstack((np.eye(3), -np.eye(3)))
        primary = np.unique(np.argmax(self.planes[:, :3] @ directions.T, axis=0))
        secondary = np.delete(self.planes, primary, axis=0)
        self.hull_checks = [self.planes[primary], *np.array_split(secondary, max(1, len(secondary)//32))]
        self.hull_checks = [(np.ascontiguousarray(p[:, :3]), p[:, 3]) for p in self.hull_checks if len(p)]

    def check(self, point, rotation):
        near = self.tree.query_ball_point(point, self.radius)
        if near:
            local = (self.walls[near] - point) @ rotation
            # Test axial separators first, then keep only points that pass
            # every tested plane. The hull and its margin are unchanged.
            for normals, offsets in self.hull_checks:
                signed = np.einsum('ij,kj->ik', local, normals) + offsets
                local = local[np.all(signed <= POINT_MARGIN_M, axis=1)]
                if not len(local):
                    break
            if len(local):
                raise ValueError('夹爪路径会扫到实测篮壁或提手')
