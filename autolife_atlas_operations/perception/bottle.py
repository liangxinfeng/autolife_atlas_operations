"""Bottle-only 3D geometry. No support-plane estimate or clicked height.

Vectors are in the URDF torso frame, whose +Z is NOT assumed to point up.
"""
import cv2
import numpy as np
from .core import unit


class DepthQualityError(ValueError):
    """A fresh frame may recover; invalid configuration/alignment is not this."""


class SparseTargetDepth(DepthQualityError):
    """The dense estimator has too few samples; aligned raw pixels remain usable."""


def horizontal_basis(up,yaw=0.):
    up=unit(up);forward=np.array([np.cos(yaw),np.sin(yaw),0.])
    forward=unit(forward-up*np.dot(forward,up))
    return forward,unit(np.cross(up,forward)),up


def foreground_at_support(points,pixels,plane):
    """Remove impossible RGB-D returns without discarding the rest of the mask."""
    normal=np.asarray(plane['normal'])
    tolerance=max(.003,.003*float(plane['fit_residual_mm']))
    keep=points@normal-plane['offset']>=-tolerance
    if not np.any(keep):raise SparseTargetDepth('当前轮廓只测到背景回波')
    return points[keep],pixels[keep]


def object_points(frame,mask,T,cfg,dense=True):
    """抓取尺寸估计要求稠密深度；纠偏可取稀疏真深度，再由配准验证。

    dense=False不填补无效像素、不估算假深度，也不代表物体定位已通过。
    """
    from autolife_handeye_calibration_306.depth_target import aligned_depth
    if frame.get('depth') is None:raise ValueError('等待同帧深度')
    aligned_depth(frame['image'],frame['depth'],frame['frame_id'],frame['depth_id'],frame['intrinsics'],frame['depth_intrinsics'])
    if mask.shape!=frame['depth'].shape:raise ValueError('分割与深度尺寸不同')
    if np.any(np.abs(frame['D'])>1e-9) and frame['intrinsics']['model_id'] not in (0,4):
        raise ValueError('深度畸变模型未支持')
    y,x=np.where(mask)
    if not len(x):raise DepthQualityError('分割区域为空')
    if len(x)<100:raise SparseTargetDepth('分割区域过小，无法进行稠密拟合')
    h,w=mask.shape
    safe=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    # Cropped objects are allowed; omit image-edge depth rather than rejecting
    # the entire visible object or padding unobserved pixels with fake geometry.
    safe[:2,:]=False;safe[-2:,:]=False;safe[:,:2]=False;safe[:,-2:]=False
    rows,cols=np.where(safe);rows,cols=rows[::2],cols[::2]
    z=frame['depth'][rows,cols].astype(float)*cfg['depth_scale_m']
    lo,hi=cfg['depth_range_m'];valid=np.isfinite(z)&(z>=lo)&(z<=hi)
    if valid.sum()<80:
        raise SparseTargetDepth('目标稠密拟合所需深度不足')
    if dense and valid.mean()<.50:raise SparseTargetDepth('瓶身反光，稠密拟合采样不足')
    rows,cols,z=rows[valid],cols[valid],z[valid]
    # Unlike the old global +/-65mm optical-depth cut, preserve vertical bottle
    # extent at oblique viewing angles. Radial rejection happens in 3D below.
    rays=cv2.undistortPoints(np.column_stack([cols,rows]).astype(float)[:,None,:],frame['K'],frame['D']).reshape(-1,2)
    points=np.column_stack([rays*z[:,None],z])@T[:3,:3].T+T[:3,3]
    return points,np.column_stack([cols,rows]),(int(y.min()),int(y.max()))


def center_from_points(points,up,product,camera):
    """Robust known-radius cylinder fit + observed vertical midpoint.

    Recorded height is reference-only; target height is the visible midpoint.
    Neck/cap points are excluded from the radius fit but used for vertical extent.
    """
    from scipy.optimize import least_squares
    p=np.asarray(points,float);u,v,n=horizontal_basis(up)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<80 or not np.isfinite(p).all():raise ValueError('瓶身点云不足')
    diameter=float(product['diameter_m']);height=float(product['height_m']);r=diameter/2
    if not np.isfinite(diameter) or diameter<=0 or not .04<=height<=.40:raise ValueError('商品尺寸无效')
    z=p@n;low,high=np.percentile(z,[1,99]);xy=np.column_stack([p@u,p@v])
    body=(z>low+(high-low)*.18)&(z<low+(high-low)*.70)
    if body.sum()<40:raise DepthQualityError('瓶身中央深度不足')
    middle=np.median(xy[body],axis=0)
    camera_xy=np.array([np.dot(camera,u),np.dot(camera,v)])
    away=unit(middle-camera_xy);seed=middle+r*away
    body_xy=xy[body]
    # Only local foreground data participates in the fit, not a reflection's
    # distant background. A substantial inlier population remains mandatory.
    local=np.linalg.norm(body_xy-middle,axis=1)<diameter*1.3
    body_xy=body_xy[local];body_z=z[body][local]
    if len(body_xy)<40:raise DepthQualityError('瓶身深度混入背景')
    def residual(c):return np.r_[np.linalg.norm(body_xy-c,axis=1)-r,.08*(c-seed)]
    fit=least_squares(residual,seed,bounds=(seed-r*.8,seed+r*.8),loss='soft_l1',f_scale=.003,max_nfev=40)
    err=np.abs(np.linalg.norm(body_xy-fit.x,axis=1)-r)
    fit_center=fit.x;method='soft_l1';consensus={}
    if not fit.success or np.median(err)>.006 or np.percentile(err,80)>.012:
        failure=(f'瓶身深度拟合不稳定：录入直径{diameter*1000:.0f}mm，'
                         f'拟合偏差{np.median(err)*1000:.1f}mm/P80 {np.percentile(err,80)*1000:.1f}mm；'
                         '请检查瓶身遮挡、反光及实际尺寸')
        # Transparent plastic can yield interior/behind-surface depths. Recover
        # only a spatially distributed, majority foreground shell, not the best
        # few pixels. Normal opaque bottles keep their existing fast path.
        result=foreground_cylinder(body_xy,body_z,r,seed,away,low,high,int(body.sum()))
        if result is None:raise DepthQualityError(failure+'；前表面一致证据不足')
        fit_center,consensus=result;method='foreground_consensus'
    if np.dot(fit_center-middle,away)<r*.15:raise DepthQualityError('瓶身中心方向不确定')
    inliers=np.linalg.norm(xy-fit_center,axis=1)<r+.010
    low,high=np.percentile(z[inliers],[.5,99.5]);span=high-low
    if span<.025:raise DepthQualityError('可见瓶身有效深度高度不足25mm，无法稳定确定夹取中心')
    center=fit_center[0]*u+fit_center[1]*v+(low+high)*.5*n
    stats={'observed_height_mm':float(span*1000),'height_source':'visible_bottle_midpoint',
           'reference_height_mm':height*1000,
           'radius_m':r,'cylinder_median_mm':float(np.median(err)*1000),'points':len(p),
           'cylinder_method':method,**consensus}
    return center,stats,inliers


def foreground_cylinder(points,heights,r,seed,away,low,high,total):
    """Bounded known-radius consensus; reject sparse or ambiguous evidence.

    Circle pairs generate hypotheses; three lateral AND three height bands
    must support the same camera-facing shell. A rejected frame remains
    retryable. No missing depths are filled and the known radius is not changed.
    """
    from scipy.optimize import least_squares
    if len(points)<80:return None
    side=np.array([-away[1],away[0]])
    width=np.diff(np.percentile(points@side,[5,95]))[0]
    if not 1.4*r<=width<=2.5*r:return None
    rng=np.random.default_rng(12);pair=rng.integers(0,len(points),(256,2))
    a,b=points[pair[:,0]],points[pair[:,1]];d=b-a;length=np.linalg.norm(d,axis=1)
    ok=(length>.6*r)&(length<1.95*r);a,b,d,length=a[ok],b[ok],d[ok],length[ok]
    mid=(a+b)*.5;perp=np.column_stack([-d[:,1],d[:,0]])/length[:,None]
    delta=perp*np.sqrt(r*r-length[:,None]**2*.25)
    candidates=np.concatenate([mid+delta,mid-delta,seed[None]],axis=0)
    candidates=candidates[(np.abs(candidates-seed)<r*.8).all(axis=1)]
    def support(center):
        error=np.abs(np.linalg.norm(points-center,axis=1)-r)
        return (error<.006)&((points-center)@away<.003),error
    # Scoring one hypothesis at a time bounds memory even at native resolution.
    ranked=sorted(((int(support(c)[0].sum()),i) for i,c in enumerate(candidates)),reverse=True)
    solutions=[];tested=[]
    for count,i in ranked:
        if count<max(80,.45*total):break
        c=candidates[i]
        if any(np.linalg.norm(c-old)<.002 for old in tested):continue
        tested.append(c)
        keep,_=support(c)
        fitted=least_squares(lambda x:np.linalg.norm(points[keep]-x,axis=1)-r,c,
            bounds=(seed-r*.8,seed+r*.8),loss='soft_l1',f_scale=.002,max_nfev=30)
        c=fitted.x;keep,error=support(c);count=int(keep.sum())
        lateral=(points-c)@side
        bins=np.digitize(lateral,[-r*.35,r*.35])
        bands=np.digitize(heights,[low+.35*(high-low),low+.52*(high-low)])
        coverage=[int(np.sum(keep&(idx==j))) for idx in (bins,bands) for j in range(3)]
        if (fitted.success and count>=80 and count>.50*total and min(coverage)>=max(12,.05*total)
                and np.median(error[keep])<=.003 and np.percentile(error[keep],80)<=.0045):
            solutions.append((count,c,dict(cylinder_support_ratio=count/total,
                cylinder_support_points=count,cylinder_support_median_mm=float(np.median(error[keep])*1000))))
        if len(tested)>=8:break
    if not solutions:return None
    solutions.sort(key=lambda x:x[0],reverse=True);best=solutions[0]
    if any(np.linalg.norm(c-best[1])>.010 and count>=best[0]-.05*total for count,c,_ in solutions[1:]):return None
    return best[1],best[2]


def cylinder_foreground(points,pixels,up,max_width=None):
    """Select the measured contiguous horizontal surface, retaining its full height.

    max_width remains accepted for older callers. Sampling resolution, not
    gripper stroke, governs whether neighbouring returns form one surface.
    """
    if len(points)<80:raise SparseTargetDepth('瓶身有效深度不足')
    u,v,_=horizontal_basis(up)
    xy=np.asarray(points)@np.column_stack([u,v])
    # Use the same centimetre scale as local RGB-D surface connectivity.
    # Projecting out height preserves cap/shoulder returns at different depths.
    cells=np.floor((xy-xy.min(axis=0))/.012).astype(np.int32)
    x,y=cells.T
    occupied=np.zeros((int(y.max())+1,int(x.max())+1),np.uint8)
    occupied[y,x]=1
    _,labels=cv2.connectedComponents(occupied,connectivity=8)
    ids=labels[y,x]
    keep=ids==np.argmax(np.bincount(ids))
    if keep.sum()<max(80,len(points)*.70):
        raise DepthQualityError('瓶身深度缺少一致主体，反光或背景占比过高')
    return keep


def estimate(frame,mask,T,up,product,cfg,observed=None):
    if observed is None:
        points,pixels,bounds=object_points(frame,mask,T,cfg,dense=False)
        keep=cylinder_foreground(points,pixels,up)
        points,pixels=points[keep],pixels[keep];ratio=float(keep.mean())
    else:
        points,pixels,bounds,ratio=observed
    from .object_geometry import front_contact,measured_relief
    # Reject a mask whose only returns describe a flat background.
    if not measured_relief(points):
        raise SparseTargetDepth('分割区域的深度仅覆盖一个平面，需从周围背景或轮廓复核')
    lateral_crop=bool(np.any(mask[:,:2]) or np.any(mask[:,-2:]))
    center,stats=front_contact(points,up,T[:3,3],round_body=not lateral_crop)
    stats.update(height_source='measured_body_contact',
                 center_source='front_depth_and_cross_section')
    ys=pixels[:,1];y0,y1=bounds;span=max(1,y1-y0)
    top,bottom=np.percentile(ys,[1,99])
    if top>y0+span*.12 or bottom<y1-span*.12:
        # Keep the measured body contact. Bound the carried silhouette separately.
        outline=mask.astype(np.uint8)-cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))
        rows,cols=np.where(outline)
        pixels=np.column_stack([cols,rows]).astype(float)[:,None,:]
        ray_xy=cv2.undistortPoints(pixels,frame['K'],frame['D']).reshape(-1,2)
        rays=np.column_stack([ray_xy,np.ones(len(rows))])@T[:3,:3].T
        vertical=unit(up);offset=center-T[:3,3]
        normal=unit(offset-vertical*(vertical@offset));projection=rays@normal
        if not np.all(projection>0):raise DepthQualityError('瓶身轮廓无法投影到拟合深度')
        depth=normal@offset;radius=stats['radius_m']
        heights=(rays@vertical/projection)[:,None]*(depth+np.array([-radius,radius]))-offset@vertical
        stats['collision_height_m']=float(2*np.max(np.abs(heights))+.006)
        stats['placement_bottom_observed']=False
        stats['height_source']='measured_body_contact'
    stats['image_cropped']=image_cropped(mask)
    stats['bottle_foreground_ratio']=ratio
    return center,stats


def image_cropped(mask):
    return bool(np.any(mask[:2]) or np.any(mask[-2:]) or np.any(mask[:,:2]) or np.any(mask[:,-2:]))


def planning_product(product,geometry):
    """Do not overwrite the catalog or shrink the unseen carried-object volume.

    Full-view objects use measured height. For image-cropped objects, catalog
    height remains only a conservative hidden-extent estimate for collisions;
    it never moves the measured visible midpoint or blocks height mismatch.
    """
    result=dict(product)
    if geometry.get('part_model'):
        return dict(result,**geometry['part_model'])
    if geometry.get('measured_support'):
        result['low_object_support']=dict(geometry['measured_support'])
    if geometry.get('sparse_target'):
        result['grasp_position_source']=geometry['center_source']
    if product.get('geometry','cylinder')=='bag_edge':return result
    observed=float(geometry['observed_height_mm'])/1000.
    if not np.isfinite(observed) or observed<=0:raise ValueError('物体高度数据无效')
    result['reference_height_m']=product['height_m']
    result['height_m']=observed
    # A clipped top/bottom may put the grasp point away from the whole object's
    # midpoint. Bound that asymmetry instead of assuming symmetric half-height.
    if geometry.get('image_cropped'):
        bound=float(product.get('height_upper_bound_m',product['height_m']))
        if not np.isfinite(bound) or bound<product['height_m'] or bound>.4:
            raise ValueError('局部物品包络高度上界无效')
        result['collision_height_m']=observed+2*max(0.,bound-observed)
    else:result['collision_height_m']=observed
    if geometry.get('collision_height_m'):
        result['collision_height_m']=max(result['collision_height_m'],geometry['collision_height_m'])
    if geometry.get('placement_bottom_observed') is False:
        result['placement_bottom_observed']=False
        if product.get('geometry','cylinder')=='cylinder':
            result['carried_shape']='measured_cylinder'
    return result


def combine(samples, indices=None):
    if not samples:raise ValueError('没有可定位的物体深度')
    from .multiframe import consensus_indices
    observed=len(samples)
    if indices is None:indices=consensus_indices([s[0] for s in samples])
    if not len(indices) or len(set(indices))!=len(indices) or any(i<0 or i>=observed for i in indices):
        raise ValueError('多帧融合索引无效')
    samples=[samples[i] for i in indices]
    sparse=[s for _,s in samples if s.get('sparse_target')]
    if sparse and len(sparse)==len(samples) and all((s['points']<3 or s.get('minority_foreground'))
            and not s.get('reference_corroborated') for s in sparse):
        if len({s['frame_id'] for s in sparse})<2:
            raise ValueError('稀疏定位已有候选，等待另一配对帧确认位置')
        if all(s.get('minority_foreground') for s in sparse):
            pixels=np.array([p for s in sparse for p in s['foreground_pixels']])
            if len(pixels)==0 or np.max(np.ptp(pixels,axis=0))<2:
                raise ValueError('桌面上只有孤立的重复像素，等待其他位置的前景回波')
    points=np.array([s[0] for s in samples]);center=np.median(points,axis=0)
    spread=float(np.max(np.linalg.norm(points-center,axis=1)))
    shape=samples[0][1].get('geometry','cylinder')
    sparse_stats={}
    if sparse:
        sparse_stats=dict(sparse_target=True,center_source=sparse[0]['center_source'],
                          sparse_frame_count=len(sparse),foreground_points=[s['points'] for s in sparse])
    planes=[s['measured_support'] for _,s in samples if s.get('measured_support') and
            all(k in s['measured_support'] for k in ('normal','offset'))]
    if planes:
        # Use the observed plane nearest the median at this object's position.
        heights=[np.dot(center,p['normal'])-p['offset'] for p in planes]
        sparse_stats['measured_support']=planes[int(np.argmin(np.abs(heights-np.median(heights))))]
    sources={stats.get('center_source') for _,stats in samples}
    if len(sources)==1 and None not in sources:
        sparse_stats['center_source']=sources.pop()
    if samples[0][1].get('part_model'):
        nearest=int(np.argmin(np.linalg.norm(points-center,axis=1)))
        sparse_stats['part_model']=samples[nearest][1]['part_model']
    return center,{'source':'bottle_only_rgbd' if shape=='cylinder' else shape+'_rgbd','frames':len(samples),
                  'observed_frames':observed,'fusion_inlier_indices':indices,'center_spread_mm':spread*1000,
                  'observed_height_mm':float(np.median([s[1]['observed_height_mm'] for s in samples])),
                  'height_source':samples[0][1].get('height_source','visible_midpoint'),
                  'image_cropped':any(s[1].get('image_cropped',False) for s in samples),
                  **({'placement_bottom_observed':False,'collision_height_m':max(
                      s[1].get('collision_height_m',s[1]['observed_height_mm']/1000.) for s in samples)+2*spread}
                     if any(s[1].get('placement_bottom_observed') is False for s in samples) else {}),
                  **sparse_stats,
                  'support_required':False}
