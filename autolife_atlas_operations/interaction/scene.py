"""Share RGB-D geometry for one observation. No cross-frame or cross-camera cache."""
from dataclasses import dataclass, field
import numpy as np


def observed_center(region, nominal):
    """Return an alternate seed on the measured surface if the fitted center
    misses the visible body. Do not infer points in holes or off the object."""
    cloud = region[4]
    if len(cloud) < 8:
        return nominal
    middle = np.median(cloud, axis=0)
    # Keep well-supported original centers, including partially visible objects.
    distances = np.linalg.norm(cloud[:,:2] - nominal[:2], axis=1)
    if np.partition(distances, 3)[3] < .015:
        return nominal
    return cloud[np.argmin(np.linalg.norm(cloud - middle, axis=1))]


@dataclass
class TransferScene:
    root: object
    frame: dict
    cfg: dict
    layers: list
    grip: str
    candidate: dict | None
    contact_camera: object = None
    contact_model: dict | None = None
    destinations: dict = field(default_factory=dict, init=False)

    _misses: dict = field(default_factory=dict, init=False)

    def measure(self, calibration_key, view):
        # Calibration and frame stay fixed throughout this request. Cache both valid
        # measurements and deterministic misses, never another arm's TCP offsets.
        if calibration_key in self._misses:
            raise ValueError(self._misses[calibration_key])
        if calibration_key not in self.destinations:
            try:
                result = self._measure(view)
            except ValueError as exc:
                self._misses[calibration_key] = str(exc)
                raise
            self.destinations[calibration_key] = result
        return self.destinations[calibration_key]

    def _measure(self, view):
        from .basket_transfer import destination
        from .source_container import measure_source
        item, receiver = self.layers
        candidate = self.candidate or {}
        origin = item.get('origin_mask')
        # Table, object and rim measurement share exactly the same point cloud.
        frame = dict(self.frame, _item_surface=[item['mask'], None])
        table = None
        if candidate.get('surface_release'):
            from .table_transfer import release_geometry
            from ..demo_config import load
            table = release_geometry(frame, view, self.cfg, item['mask'], receiver['mask'],
                                     origin, load(self.root))
        result = destination(frame, view, self.cfg, item['mask'], receiver['mask'], self.grip,
                             item.get('body_mask'), receiver.get('release_sites', ()),
                             holder_contact=self.contact_camera if candidate.get('rim_pick') else None,
                             table_geometry=table)
        result['vertical_departure'] = bool(candidate.get('vertical_departure'))
        if origin is not None:
            source = measure_source(frame, view, self.cfg, item['mask'], origin, item.get('adjacent_mask'))
            if source is None:
                raise ValueError('未从深度确认所指物品在来源容器内')
            result['source_container'] = source
        if self.contact_model is not None:
            result['grip_site'] = self.contact_model
            if result.get('payload_xy_from_grip') is None:
                result['payload_xy_from_grip'] = np.asarray(self.contact_model['payload_offset'][:2])
        return result
