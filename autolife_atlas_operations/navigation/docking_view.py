"""停靠前预测目标在头部相机中的完整位置；不移动相机或底盘。"""
import itertools
import numpy as np
import cv2


def observation(ground,T,frame):
    h,w=frame['image'].shape[:2]
    return dict(camera_ground=(ground@T).tolist(),K=np.asarray(frame['K']).tolist(),D=np.asarray(frame['D']).tolist(),width=w,height=h)


def quality(point,product,T,view,*,cleanup=False):
    """清理按已确认的抓点预测可见性；其他操作沿用整件物品的视野余量。"""
    corners=point[None,:]
    if not cleanup:
        extent=np.asarray(product.get('bbox_extents_m',[product.get('diameter_m',.06),product.get('depth_m',.06),product.get('height_m',.06)]))
        axes=np.asarray(product.get('bbox_axes_torso',np.eye(3)))
        offsets=np.array(list(itertools.product((-1.,1.),repeat=3)))*extent/2
        corners=np.vstack([point,point+offsets@axes.T])
    cam=corners@T[:3,:3].T+T[:3,3]
    if not np.isfinite(cam).all() or np.any(cam[:,2]<.20) or np.any(cam[:,2]>1.8):return None
    uv=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),np.asarray(view['K'],dtype=float),np.asarray(view['D'],dtype=float))[0][:,0,:]
    if not np.isfinite(uv).all():return None
    w,h=view['width'],view['height']
    if (uv[:,0]<0).any() or (uv[:,0]>=w).any() or (uv[:,1]<0).any() or (uv[:,1]>=h).any():return None
    near_edge=bool((uv[:,0]<.08*w).any() or (uv[:,0]>.92*w).any() or (uv[:,1]<.08*h).any() or (uv[:,1]>.92*h).any())
    if near_edge and not cleanup:return None
    norm=(uv[0]-np.array([w/2,h/2]))/np.array([w/2,h/2])
    return dict(score=float(norm@norm),pixel=uv[0].tolist(),near_edge=near_edge,edge_margin_px=float(min(uv[:,0].min(),w-uv[:,0].max(),uv[:,1].min(),h-uv[:,1].max())))


def candidate_options(candidate,ctx,ground,point,product,view):
    from .operation_docking import se2
    if view is None:return [(dict(candidate),0.,None)]
    # Evaluate visibility at the very same heading that navigation will execute.
    pose=[candidate[k] for k in ('x','y','yaw')]
    camera=np.asarray(view['camera_ground'])
    transform=np.linalg.inv(camera) @ np.linalg.inv(se2(pose)) @ se2(ctx['pose']) @ ground
    value=quality(np.asarray(point),product,transform,view,cleanup=ctx.get('cleanup') and ctx.get('grasp'))
    return [] if value is None else [(dict(candidate),value['score'],value)]
