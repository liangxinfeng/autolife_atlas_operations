"""Check how sensitive a predicted grasp is to the navigation arrival tolerance."""
import math
import numpy as np

from .planning import CollisionFailure, IKFailure
from .planning_control import PlanningControl


def contact_seed(hint,side,names,*,key='contact_seed'):
    if not hint or hint.get('arm')!=side:return None
    seed=hint.get(key)
    if not isinstance(seed,dict) or set(seed)!=set(names):return None
    if not all(type(v) in (int,float) and math.isfinite(v) for v in seed.values()):return None
    return seed


def check_arrival_margin(planner,path,ground,center,shoulder,control):
    from .operation_docking import se2,transform_product
    # Probe two edge cases around the same validated branch. Geometry is
    # expressed in torso coordinates; rotation error is about the base origin.
    towards=ground[:3,:3]@(np.asarray(center)-shoulder)
    distance=np.linalg.norm(towards[:2])
    if distance<1e-8:return False
    shift=.05*towards[:2]/distance
    previous=planner.context
    control.checkpoint()
    planner.context=PlanningControl(lambda:(control.checkpoint() or False),
        timeout_sec=min(.45,max(.001,control.deadline-control.clock())))
    try:
        tcp=np.asarray(path['tcp'])
        for yaw in (-.05,.05):
            transform=np.linalg.solve(ground,se2([*shift,yaw])@ground)
            obj=transform_product(path['product'],transform)
            for segment in path['segments'][:2]:
                planner.context.checkpoint()
                seed=segment['waypoints'][-1]
                point,rotation=planner.pose(seed,tcp)
                target=transform[:3,:3]@point+transform[:3,3]
                q=planner.solve(seed,tcp,target,transform[:3,:3]@rotation)
                planner.check(q,tcp,False,obj)
        return True
    except (IKFailure,CollisionFailure):
        return False
    finally:
        planner.context=previous

