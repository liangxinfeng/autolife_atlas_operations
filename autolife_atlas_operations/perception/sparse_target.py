"""Metric grasp localization from a fresh silhouette, sparse Z16 and nearby support."""
import cv2
import numpy as np
from .bottle import DepthQualityError, SparseTargetDepth, horizontal_basis, image_cropped


def measure(frame,mask,T,up,product,cfg,*,temporary,reference=None,grasp_pixel=None):
    if product.get('contact_segment_px') is not None:
        from .bottle import object_points
        from .interaction.contact_region import measure as measure_contact
        points,pixels,_=object_points(frame,mask,T,cfg,dense=False)
        return measure_contact(points,pixels,product['contact_segment_px'])
    from .bottle import estimate
    from .object_geometry import estimate_object
    from .unregistered import estimate_temporary
    try:
        if temporary:result=estimate_temporary(frame,mask,T,up,product,cfg,reference)
        elif product.get('geometry','cylinder')=='cylinder':result=estimate(frame,mask,T,up,product,cfg)
        else:result=estimate_object(frame,mask,T,up,product,cfg,grasp_pixel)
    except DepthQualityError as error:
        if product.get('geometry')=='bag_edge':raise
        if image_cropped(mask):
            if product.get('geometry')!='solid':raise
            from .unregistered import visible_solid_result
            result=sparse_position(frame,mask,T,up,product,cfg,None,
                     dense_error=None if isinstance(error,SparseTargetDepth) else error)
            return visible_solid_result(*result,frame)
        refs=(reference() if callable(reference) else reference) if temporary else product
        return sparse_position(frame,mask,T,up,product,cfg,complete_reference(refs,product),
                               dense_error=None if isinstance(error,SparseTargetDepth) else error)
    if product.get('geometry')=='bag_edge' or image_cropped(mask):return result
    # A dense fit can succeed on a coherent reflection behind the object.
    # Reuse that fit unless its center is in the background of a measured support.
    try:
        observation=observe_region(frame,mask,T,up,cfg)
    except DepthQualityError:
        return result
    plane=observation[-1]
    if plane is None:return result
    if float(result[0]@plane[0])-plane[1]>max(.002,3*plane[2]):
        center,stats=result
        model=stats.get('temporary_product') or {}
        high=stats.get('observed_height_mm',0.)/1000.
        if (not temporary or model.get('geometry')!='solid' or not stats.get('measured_support')
                or not 0<high<cfg.get('low_object_height_m',.10)):
            return result
        try:
            contact,_,_,_=outline_contact(frame,mask,T,observation[0],plane[0],plane[1],high,cfg['depth_range_m'],correct_perspective=True)
        except DepthQualityError:
            return result
        # Re-express the measured envelope about the new contact. Keep all its original volume.
        axes=np.asarray(model['bbox_axes_torso'])
        shift=center-contact
        vertices=np.asarray(model['footprint_vertices_torso'])+shift
        model['footprint_vertices_torso']=(vertices-np.outer(vertices@axes[:,2],axes[:,2])).tolist()
        model['bbox_extents_m']=(np.asarray(model['bbox_extents_m'])+2*np.abs(shift@axes)).tolist()
        stats.update(center_source='support_outline_midpoint',measured_support={
            **stats['measured_support'],'center':contact.tolist(),'normal':plane[0].tolist(),'offset':float(plane[1])})
        return contact,stats
    refs=(reference() if callable(reference) else reference) if temporary else product
    return sparse_position(frame,mask,T,up,product,cfg,complete_reference(refs,product),observation=observation)


def complete_reference(ref,product):
    if not ref or ref.get('geometry','cylinder')!=product.get('geometry','cylinder'):
        return None
    diameter=ref.get('diameter_m')
    depth=ref.get('depth_m',diameter if ref.get('geometry','cylinder')=='cylinder' else None)
    try:
        dims=np.array([diameter,depth,ref.get('height_m')],float)
    except (TypeError,ValueError):
        return None
    if not np.all(np.isfinite(dims)&(dims>0)&(dims<=.4)):
        return None
    return dict(ref,depth_m=float(dims[1]))


def _rays(frame,pixels,R):
    uv=cv2.undistortPoints(np.asarray(pixels,float)[:,None,:],frame['K'],frame['D']).reshape(-1,2)
    return np.column_stack([uv,np.ones(len(uv))])@R.T


def local_plane(points,pixels,center_uv,up):
    """Fit the surrounding support and verify that its inliers surround the target."""
    if len(points)<6:raise DepthQualityError('目标附近缺少可测量的支撑平面')
    u,v,n=horizontal_basis(up)
    xy=points@np.column_stack([u,v]);z=points@n
    # A bounded set of three-point hypotheses also handles gently inclined desks.
    index=np.random.default_rng(0).integers(len(z),size=(64,3))
    normals=np.cross(points[index[:,1]]-points[index[:,0]],points[index[:,2]]-points[index[:,0]])
    norms=np.linalg.norm(normals,axis=1)
    good=np.abs(normals@n)>np.cos(np.deg2rad(15))*norms
    if not np.any(good):raise DepthQualityError('目标邻域未测到近水平桌面')
    normals=normals[good]/norms[good,None]
    offsets=np.sum(points[index[good,0]]*normals,axis=1)
    error=np.abs(points@normals.T-offsets)
    best=np.argmax(np.sum(error<.005,axis=0))
    keep=error[:,best]<.005
    if keep.sum()<max(6,len(points)*.55):raise DepthQualityError('目标周围的深度来自多个不同表面')
    area=cv2.convexHull(pixels[keep].astype('float32'))
    if cv2.pointPolygonTest(area,tuple(map(float,center_uv)),False)<0:
        raise DepthQualityError('实测支撑面只在目标一侧，无法定位其底部')
    A=np.column_stack([xy[keep],np.ones(keep.sum())])
    a,_,rank,_=np.linalg.lstsq(A,z[keep],rcond=None)
    if rank!=3 or np.linalg.norm(a[:2])>np.tan(np.deg2rad(15)):raise DepthQualityError('局部桌面方向不确定')
    norm=np.sqrt(1+np.dot(a[:2],a[:2]))
    normal=(n-u*a[0]-v*a[1])/norm
    offset=float(a[2]/norm)
    residual=float(np.median(np.abs(points[keep]@normal-offset)))
    return normal,offset,residual


def reference_contact(frame,mask,T,up,points,uv,ring,product,reference):
    """With no measurable table, recover a known object's front contact in free space."""
    if not reference or not len(points) or not len(ring) or reference.get('geometry','cylinder')!=product.get('geometry','cylinder'):
        raise DepthQualityError('缺少实测桌面和可核对的目标前景，无法确定夹取深度')
    w,h,d=(float(reference[k]) for k in ('diameter_m','height_m','depth_m'))
    if not all(np.isfinite([w,h,d])) or min(w,h,d)<=0 or h>.4:
        raise DepthQualityError('参考物体尺寸无效')
    z=(points-T[:3,3])@T[:3,2];background=(ring-T[:3,3])@T[:3,2]
    fg=z<np.percentile(background,20)-.015
    if not np.any(fg):raise DepthQualityError('目标与周围背景没有可核对的深度差')
    depth=float(np.median(z[fg]))
    if np.percentile(np.abs(z[fg]-depth),75)>max(.008,.025*depth):
        raise DepthQualityError('稀疏前景存在多个不一致的深度')
    y,x=np.where(mask);pixel=np.median(np.column_stack([x,y]),axis=0)
    i,j=np.rint(pixel).astype(int)
    if not mask[j,i]:raise DepthQualityError('中心视线落在目标轮廓外')
    contour=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0]
    rays=_rays(frame,contour.reshape(-1,2),np.eye(3))
    vertical=(T[:3,:3].T@up)[:2]
    if np.linalg.norm(vertical)<.6:raise DepthQualityError('俯视时无法仅凭前表面确认参考物体高度')
    vertical=vertical/np.linalg.norm(vertical);across=np.array([-vertical[1],vertical[0]])
    span=np.ptp((rays[:,:2]*depth)@np.column_stack([across,vertical]),axis=0)
    if not np.isclose(span[1],h,rtol=.3,atol=.012):
        raise DepthQualityError('当前稀疏前景轮廓与可用参考尺寸不符')
    ray=_rays(frame,[pixel],T[:3,:3])[0]
    center=T[:3,3]+ray*depth
    model=dict(product,diameter_m=w,depth_m=d,height_m=h)
    return center,dict(temporary_product=model,geometry=product.get('geometry','cylinder'),observed_height_mm=h*1000,
        height_source='matched_reference',center_source='sparse_foreground_reference',image_cropped=False,
        points=int(fg.sum()),mask_depth_points=len(points),frame_id=int(frame['frame_id']),sparse_target=True)


def foreground_without_plane(frame,mask,T,up,points,uv,ring,product,cfg,reference):
    """An observed three-dimensional object can locate itself without a table fit."""
    if product.get('geometry','cylinder')=='solid' and len(points)>=80:
        from .unregistered import solid_observation
        try:
            center,stats,_,_=solid_observation(frame,mask,T,up,product,cfg,points,uv)
            model=stats['temporary_product']
            thickness=np.sqrt(max(0.,np.linalg.eigvalsh(np.cov(points.T))[0]))
            if stats.get('surface_evidence') == 'visible_face':
                return center,stats
            if thickness>.004 and min(model['bbox_extents_m'])>.008:
                stats.update(center_source='measured_object_without_table',sparse_target=True,
                    mask_depth_points=len(points),frame_id=int(frame['frame_id']))
                return center,stats
        except DepthQualityError:
            pass
    return reference_contact(frame,mask,T,up,points,uv,ring,product,reference)


def observe_region(frame,mask,T,up,cfg):
    # The dense entry point already checked pairing. Also validate here for replay
    # and direct callers, before using a pixel in either the target or the ring.
    from autolife_handeye_calibration_306.depth_target import aligned_depth
    depth=frame['depth']
    aligned_depth(frame['image'],depth,frame['frame_id'],frame['depth_id'],frame['intrinsics'],frame['depth_intrinsics'])
    if np.any(np.abs(frame['D'])>1e-9) and frame['intrinsics']['model_id'] not in (0,4):raise ValueError('不支持的深度畸变模型')
    if mask.shape!=depth.shape:raise ValueError('分割与深度尺寸不同')
    mask=np.asarray(mask,bool)
    if image_cropped(mask):
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
        if count>2:
            sizes=stats[1:,cv2.CC_STAT_AREA];main=int(sizes.argmax())+1
            if sizes.sum()-sizes[main-1]<=max(3,.01*sizes[main-1]):
                mask=labels==main
    contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)!=1 or len(contours[0])<3:
        raise DepthQualityError('深度定位需要当帧可分离的物体轮廓')
    x,y,w,h=cv2.boundingRect(contours[0]);pad=max(12,min(96,max(w,h)//2))
    x0=max(0,x-pad);y0=max(0,y-pad);x1=min(mask.shape[1],x+w+pad);y1=min(mask.shape[0],y+h+pad)
    roi=mask[y0:y1,x0:x1]
    dist=cv2.distanceTransform((~roi).astype('uint8'),cv2.DIST_L2,5)
    ranges=depth[y0:y1,x0:x1].astype(float)*cfg['depth_scale_m']
    lo,hi=cfg['depth_range_m'];valid=np.isfinite(ranges)&(ranges>=lo)&(ranges<=hi)&(ranges>0)
    R=T[:3,:3];camera=T[:3,3]
    def cloud(region,limit=None):
        yy,xx=np.where(valid&region)
        if limit and len(xx)>limit:
            pick=np.linspace(0,len(xx)-1,limit,dtype=int);yy,xx=yy[pick],xx[pick]
        uv=np.column_stack([xx+x0,yy+y0])
        if not len(uv):return np.empty((0,3)),uv
        return camera+_rays(frame,uv,R)*ranges[yy,xx,None],uv
    ring,ring_px=cloud((dist>=3)&(dist<=pad),600)
    yy,xx=np.where(roi);middle=[np.median(xx)+x0,np.median(yy)+y0]
    points,uv=cloud(roi)
    try:plane=local_plane(ring,ring_px,middle,up)
    except DepthQualityError:plane=None
    return contours[0],points,uv,ring,plane


def outline_contact(frame,mask,T,contour,normal,offset,high,depth_range,*,correct_perspective):
    """Locate the middle of the current silhouette at half the measured height."""
    R=T[:3,:3];camera=T[:3,3];lo,hi=depth_range
    contour=contour.reshape(-1,2)
    rays=_rays(frame,contour,R);slope=rays@normal
    if np.any(slope>=-.05):raise DepthQualityError('视线与桌面过于平行，轮廓无法稳定投影')
    z=(offset+high*.5-camera@normal)/slope
    if not np.all((z>=lo)&(z<=hi)):raise DepthQualityError('轮廓投影超出相机有效量程')
    projected=camera+rays*z[:,None]
    u,v,_=horizontal_basis(normal);basis=np.column_stack([u,v]);xy=projected@basis
    middle_xy,sides,angle=cv2.minAreaRect(xy.astype('float32'))
    if not np.isfinite(sides).all() or min(sides)<=0:raise DepthQualityError('投影轮廓无法形成可用抓取包络')
    a=np.deg2rad(angle);axis=u*np.cos(a)+v*np.sin(a)
    if sides[0]>sides[1]:axis=np.cross(normal,axis)
    axes=np.column_stack([axis,np.cross(normal,axis),normal])
    if correct_perspective:
        # Near and far silhouette edges may come from different heights. Undo the
        # opposing half-height projection scales along each footprint axis.
        local=projected@axes[:,:2]
        origin=camera@axes[:,:2]
        camera_height=float(camera@normal-offset)
        scale=high/(2*camera_height-high)
        bias=(np.abs(local.min(axis=0)-origin)-np.abs(local.max(axis=0)-origin))*scale/2
        middle_xy=np.asarray(middle_xy)+basis.T@axes[:,:2]@bias
    center=basis@np.array(middle_xy)+normal*(offset+high*.5)
    camera_center=(center-camera)@R
    center_px=cv2.projectPoints(camera_center[None],np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0].ravel()
    i,j=np.rint(center_px).astype(int)
    if not (0<=i<mask.shape[1] and 0<=j<mask.shape[0] and mask[j,i]):
        raise DepthQualityError('抓点投影落在物体轮廓以外')
    hull=cv2.convexHull(xy.astype('float32')).reshape(-1,2)
    vertices=(hull-np.asarray(middle_xy))@basis.T
    return center,sides,axes,vertices


def sparse_position(frame,mask,T,up,product,cfg,reference=None,dense_error=None,observation=None):
    contour,points,uv,ring,plane=observation or observe_region(frame,mask,T,up,cfg)
    if plane is None:
        if dense_error is not None and not (product.get('geometry') == 'solid' and len(points) >= 80):
            raise dense_error
        return foreground_without_plane(frame,mask,T,up,points,uv,ring,product,cfg,reference)
    normal,offset,noise=plane
    elevations=points@normal-offset
    # Reject table returns and isolated high tails before estimating height.
    above=elevations>max(.003,3*noise)
    below=elevations < -max(.003,3*noise)
    heights=elevations[above]
    # A dense mask can contain thousands of table returns and just a few
    # real object returns. Do not reinterpret a rejected dense 3-D object.
    recoverable_background=bool(np.count_nonzero(below)>=max(1,.01*len(points)) and
                                (len(heights) or (reference and np.all(below))))
    if dense_error is not None and not recoverable_background and not (0<len(heights)<80 and len(heights)<len(points)*.25
                and np.mean(np.abs(elevations)<=max(.004,3*noise))>.6):
        raise dense_error
    if len(points) and not len(heights) and not (reference and np.all(below)):
        raise DepthQualityError('目标区域只测到背景，缺少可独立定位的物体回波或尺寸')
    minority=bool(len(heights) and len(heights)<len(points)*.25)
    if len(heights):
        order=np.argsort(heights)
        gaps=np.diff(heights[order])
        split=np.flatnonzero(gaps>max(.015,6*noise,.35*float(np.median(heights))))
        if len(split):
            groups=np.split(order,split+1)
            main=max(groups,key=len)
            if len(main)<=len(order)/2:
                raise DepthQualityError('稀疏前景存在多个分离的高度，等待下一帧确认')
            chosen=np.flatnonzero(above)[main]
            above[:]=False;above[chosen]=True
            heights=elevations[above]
        high=float(np.median(heights)) if len(heights)<4 else float(np.percentile(heights,85))
    else:
        if not reference or reference.get('geometry','cylinder')!=product.get('geometry','cylinder'):
            raise DepthQualityError('目标无有效回波，已找到桌面，仍缺少可信物体高度')
        high=float(reference['height_m'])
    if not np.isfinite(high) or not 0<high<=.4:raise DepthQualityError('目标凸起超出可建模范围')
    # For an enrolled, fully visible object the known extent also bounds the
    # unobserved portion. Do not shrink an object to the height of a lone side pixel.
    if reference and not product.get('temporary') and reference.get('geometry','cylinder')==product.get('geometry','cylinder'):
        high=max(high,float(reference['height_m']))
    if not np.isfinite(high) or high>.4:raise DepthQualityError('参考高度无效')
    center,sides,axes,vertices=outline_contact(frame,mask,T,contour,normal,offset,high,cfg['depth_range_m'],
        correct_perspective=bool(product.get('temporary') and product.get('geometry')=='solid'
                                 and high<cfg.get('low_object_height_m',.10)))
    reference_agrees=False
    if reference and reference.get('geometry','cylinder')==product.get('geometry','cylinder'):
        dims=sorted([float(reference['diameter_m']),float(reference['depth_m'])])
        reference_agrees=all(abs(a-b)<=max(.012,.3*b) for a,b in zip(sorted(sides),dims))
        if not len(heights) and not reference_agrees:
            raise DepthQualityError('无目标回波，当前轮廓与参考尺寸不一致')
        if len(heights):
            reference_agrees=reference_agrees and abs(float(np.max(heights))-float(reference['height_m']))<=max(.006,4*noise)
            if not reference_agrees and high>np.max(heights)+max(.006,4*noise):
                raise DepthQualityError('参考尺寸与当前稀疏轮廓或高度矛盾')

    extent=2*np.max(np.abs(vertices@axes[:,:2]),axis=0)
    model=dict(product,diameter_m=float(extent[0]),depth_m=float(extent[1]),height_m=high,
               bbox_axes_torso=axes.tolist(),bbox_extents_m=[*(extent+.004),high],
               footprint_vertices_torso=vertices.tolist())
    if product.get('geometry','cylinder')=='cylinder':
        model=dict(product,diameter_m=float(min(sides)),depth_m=float(min(sides)),height_m=high)
    src='sparse_foreground_outline' if len(heights) else 'reference_height_on_measured_table'
    plane=dict(normal=normal.tolist(),offset=offset,center=center.tolist(),radius_m=.23,
               fit_residual_mm=noise*1000,source='local_rgbd_plane')
    return center,dict(temporary_product=model,geometry=product.get('geometry','cylinder'),
        observed_height_mm=high*1000,height_source=src,center_source=src,image_cropped=False,
        points=len(heights),mask_depth_points=len(points),frame_id=int(frame['frame_id']),
        minority_foreground=minority,foreground_pixels=uv[above][:64].tolist() if minority else [],
        reference_corroborated=bool(reference_agrees and len(heights) and not minority),
        discarded_below_support=int(np.count_nonzero(below)),measured_support=plane,sparse_target=True)

