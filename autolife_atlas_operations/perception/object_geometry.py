"""Lightweight non-cylinder RGB-D targets; never infer hidden thickness blindly."""
import numpy as np
from .bottle import object_points,horizontal_basis,image_cropped,DepthQualityError,SparseTargetDepth
from .core import unit


def measured_relief(points):
    """A depth-varying single plane still represents only a single surface."""
    p=np.asarray(points,float)
    local=p-np.mean(p,axis=0)
    _,axes=np.linalg.eigh(local.T@local/len(p))
    coordinates=local@axes
    plane=coordinates[:,1:]
    low,high=np.percentile(plane,[1,99],axis=0)
    cells=np.clip(((plane-low)/np.maximum(high-low,1e-6)*5).astype(int),0,4)
    ids=cells[:,0]*5+cells[:,1]
    # A noisy tilted wall has nearly identical cell medians after subtracting
    # its plane. Real surface relief stays spatially coherent.
    patches=[np.median(coordinates[ids==i,0]) for i in np.flatnonzero(np.bincount(ids,minlength=25)>=4)]
    return len(patches)>=3 and float(np.ptp(np.percentile(patches,[10,90])))>.004


def front_contact(points,up,camera,*,round_body=False):
    """Locate the visible midsection using the current observation in metric space."""
    p=np.asarray(points,float);u,v,n=horizontal_basis(up)
    z=p@n;lo,hi=np.percentile(z,[1,99]);span=hi-lo
    if span<.025:raise SparseTargetDepth('当前可见高度不足以拟合前侧接触面')
    middle=p[(z>=lo+.25*span)&(z<=lo+.75*span)]
    if len(middle)<40:raise SparseTargetDepth('当前前侧接触面采样不足')
    xy=np.column_stack([middle@u,middle@v]);mid=np.median(xy,axis=0)
    away=unit(mid-np.array([camera@u,camera@v]))
    side=np.array([-away[1],away[0]]);across=xy@side
    left,right=np.percentile(across,[1,99]);middle_line=(left+right)/2
    strip=np.abs(across-middle_line)<max(.002,(right-left)*.22)
    if not np.any(strip):raise SparseTargetDepth('前侧中央未返回接触面深度')
    depth=xy@away
    radius=(right-left)*.5
    if round_body:
        # The bottle axis is behind the front face. Infer the radius from the
        # current silhouette instead of moving it with the stored SKU width.
        center_depth=np.median(depth[strip])+radius
    else:
        # For a flat or incomplete solid the visible surface can be all we know.
        center_depth=np.mean(np.percentile(depth,[1,99]))
    center_xy=side*middle_line+away*center_depth
    center=center_xy[0]*u+center_xy[1]*v+(lo+hi)*.5*n
    return center,{'observed_height_mm':float(span*1000),'radius_m':float(radius),'points':len(p)}


def solid_center(points,up,product,camera):
    center,stats=front_contact(points,up,camera)
    return center,dict(stats,geometry='solid',center_source='visible_midsection')


def bag_edge_target(points,pixels,point,up,product,camera):
    distances=np.linalg.norm(pixels-np.asarray(point),axis=1)
    local=points[distances<=10]
    if len(local)<18:raise ValueError('袋口选点附近有效深度不足，请选实体边缘而非细提绳')
    center=np.median(local,axis=0)
    keep=np.linalg.norm(local-center,axis=1)<.018
    if keep.mean()<.70:raise ValueError('袋口附近混入背景，请重新选点')
    center=np.median(local[keep],axis=0)
    up=unit(up);away=center-camera;away=unit(away-up*np.dot(away,up))
    center+=away*product['depth_m']/2
    return center,{'observed_height_mm':product['height_m']*1000,'geometry':'bag_edge',
        'center_source':'operator_selected_rim_patch','points':int(keep.sum())}


def estimate_object(frame,mask,T,up,product,cfg,grasp_pixel=None):
    w,h,d=(float(product[k]) for k in ('diameter_m','height_m','depth_m'))
    if not np.isfinite([w,d]).all() or min(w,d)<=0 or not 0<h<=.4:
        raise ValueError('物品尺寸配置无效')
    points,pixels,_=object_points(frame,mask,T,cfg,False)
    if product.get('geometry')=='bag_edge':
        if grasp_pixel is None:raise ValueError('请先在图像中选择袋口实体边缘夹取点')
        return bag_edge_target(points,pixels,grasp_pixel,up,product,T[:3,3])
    if h<float(cfg.get('low_object_height_m',.10)) and not image_cropped(mask):
        # 已录入的矮物体与直接识别共用几何链，不能被旧25mm门槛二次拦截。
        from .unregistered import solid_observation
        center,stats,_,_=solid_observation(frame,mask,T,up,product,cfg,points,pixels)
        stats.pop('temporary_product',None)
        return center,stats
    center,stats=solid_center(points,up,product,T[:3,3])
    stats['image_cropped']=image_cropped(mask)
    return center,stats
