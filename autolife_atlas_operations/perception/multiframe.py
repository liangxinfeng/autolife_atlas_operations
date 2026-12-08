"""Bounded majority fusion: tolerate isolated depth tails, not missing geometry."""
import numpy as np

CENTER_TOLERANCE_M = .010


def consensus_indices(centers, heights=None):
    points=np.asarray(centers,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points):
        raise ValueError('有效深度帧不足，请重试')
    if not np.isfinite(points).all():raise ValueError('物体中心含无效深度')
    if len(points)==2 and np.linalg.norm(points[1]-points[0])>CENTER_TOLERANCE_M:
        raise ValueError('两次观测的抓点互相矛盾，请重新取景')
    keep=np.linalg.norm(points-np.median(points,axis=0),axis=1)<=CENTER_TOLERANCE_M
    if heights is not None:
        height=np.asarray(heights,float)
        if height.shape!=(len(points),) or not np.isfinite(height).all() or np.any(height<=0):
            raise ValueError('物体高度数据无效')
        median=float(np.median(height));tolerance=max(.008,median*.15)+.001
        if len(height)==2 and abs(height[1]-height[0])>tolerance:
            raise ValueError('两次观测的高度互相矛盾，请重新取景')
        keep&=np.abs(height-median)<=tolerance
    minimum=len(points)//2+1
    if keep.sum()<minimum:
        raise ValueError('当前观测的尺寸或中心互相矛盾，请重新取景')
    center=np.median(points[keep],axis=0)
    keep&=np.linalg.norm(points-center,axis=1)<=CENTER_TOLERANCE_M
    if keep.sum()<minimum:raise ValueError('多帧物体中心仍在变化，请保持物体和机器人不动后重试')
    return np.flatnonzero(keep).tolist()
