"""Recognise an existing head/housing mesh overlap during a head-stationary arm trajectory."""
from itertools import product
import math
import numpy as np

import hppfcl as fcl
import pinocchio as pin

from autolife_handeye_calibration_306.core import NECK
from .grasp_collision import FIXED_EPS_DEG, GROUPS
from .reset_collision_scope import BOOT_HEAD_PAIR


class StaticHeadContact:
    @classmethod
    def for_plan(cls, guard, source):
        kin = guard.kin
        geometry = kin.geom_model
        ids = [geometry.getGeometryId(name) for name in sorted(BOOT_HEAD_PAIR)]
        if any(i >= geometry.ngeoms for i in ids):
            return None
        links = [geometry.geometryObjects[i] for i in ids]
        # Exclude models in which a commanded arm or waist joint changes the
        # relative pose of this pair. A link name alone is insufficient.
        paths = [set(kin.model.supports[link.parentJoint]) for link in links]
        relative_joints = {kin.model.names[i] for i in paths[0] ^ paths[1]}
        if not relative_joints or not relative_joints.issubset(NECK):
            return None
        if not all(hasattr(link.geometry,'tri_indices') for link in links):
            return None
        links.sort(key=lambda link:len(kin.model.supports[link.parentJoint]))
        checker = cls(kin,links,source)
        return checker if checker.faces else None

    def __init__(self, kin, links, source):
        self.kin = kin
        self.links = links
        self.data = kin.model.createData()
        self.source = dict(source)
        self.neck = tuple(source[n] for n in NECK)
        self.cache = {}
        self.last_check = None
        self.request = fcl.CollisionRequest()
        self.request.enable_contact = True
        self.request.num_max_contacts = 128
        self.faces = {}
        box = links[1].geometry.aabb_local
        self.corners = np.array(list(product(*zip(box.min_,box.max_))))
        self.origin = self.placement(self.neck)
        self.noise_m = 0.
        if self.origin is None:
            return
        self.depth = 0.
        # Freeze the reference at plan entry. Sample only the sensor variation
        # the existing executor already accepts; runtime contacts never expand it.
        offsets = product((-FIXED_EPS_DEG,0.,FIXED_EPS_DEG),repeat=3)
        for offset in [(0.,)*3, *(item for item in offsets if any(item))]:
            relative = self.placement(tuple(a+b for a,b in zip(self.neck,offset)))
            if relative is None:
                continue
            self.noise_m = max(self.noise_m,self.displacement(relative))
            info = self.profile(relative)
            if info is None:
                self.faces.clear()
                return
            pairs = info
            if offset == (0.,)*3 and not pairs:
                return
            for pair, depth in pairs.items():
                self.faces[pair] = max(self.faces.get(pair,depth),depth)
        self.depth = max(self.faces.values(),default=0.)

    def placement(self, neck):
        values = {**self.source, **dict(zip(NECK,neck))}
        q = self.kin.q_from_feedback({g:[values[n] for n in ns] for g,ns in GROUPS.items()},clip=False)
        if not np.isfinite(q).all() or np.any(q<self.kin.lower-1.e-6) or np.any(q>self.kin.upper+1.e-6):
            return None
        pin.forwardKinematics(self.kin.model,self.data,q)
        a,b = self.links
        A,B = (self.data.oMi[g.parentJoint]*g.placement for g in (a,b))
        return A.inverse()*B

    def displacement(self, relative):
        change = (self.corners @ (relative.rotation-self.origin.rotation).T
                  + relative.translation-self.origin.translation)
        return float(np.max(np.linalg.norm(change,axis=1)))

    def profile(self, relative):
        a,b = self.links
        result = fcl.CollisionResult()
        fcl.collide(a.geometry,fcl.Transform3f(),b.geometry,
                    fcl.Transform3f(relative.rotation,relative.translation),self.request,result)
        contacts = result.getContacts()
        if len(contacts) >= self.request.num_max_contacts:
            return None
        pairs = {}
        for c in contacts:
            if min(c.b1,c.b2)<0 or not math.isfinite(c.penetration_depth):
                return None
            pair = (c.b1,c.b2)
            pairs[pair] = max(pairs.get(pair,0.),abs(c.penetration_depth))
        return pairs

    def matches(self, values):
        neck = tuple(values[n] for n in NECK)
        if neck not in self.cache:
            relative = self.placement(neck)
            displacement = self.displacement(relative) if relative is not None else None
            within_jitter = displacement is not None and displacement <= self.noise_m+1.e-6
            # The reference already contains this housing pair. Within the measured
            # stationary envelope a new mesh triangle is not a new robot link.
            info = self.profile(relative) if relative is not None and not within_jitter else None
            pairs = info or {}
            depth = max(pairs.values(),default=None)
            growth = max((v-self.faces.get(k,-math.inf) for k,v in pairs.items()),default=0.)
            ok = within_jitter or (bool(pairs) and (growth <= 1.e-6 or
                (growth <= self.noise_m+1.e-6 and displacement <= 2*self.noise_m+1.e-6)))
            if len(self.cache)>=128:
                self.cache.clear()
            self.cache[neck] = ok,dict(reference_neck_deg=self.neck,measured_neck_deg=neck,
                reference_depth_mm=self.depth*1000,measured_depth_mm=None if depth is None else depth*1000,
                head_displacement_mm=None if displacement is None else 1000*displacement,reference_jitter_mm=1000*self.noise_m,
                within_reference_jitter=within_jitter,
                new_triangle_pairs=None if info is None else len(pairs.keys()-self.faces.keys()),complete=info is not None)
        accepted,self.last_check = self.cache[neck]
        return accepted

